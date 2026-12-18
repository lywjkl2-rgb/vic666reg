import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from eval.contract_checker import verify_env_contract
from rl.mock_env import MockEnv
from rl.ppo import PPO, entropy_schedule, gae
from rl.rewards import terminal
from rl.vec_env import SubprocVecEnv, SyncVecEnv


def test_gae_boundary():
    # Reset state at t=2 must not contribute to either trajectory at t=1.
    rewards = torch.tensor([[0.0, 0.0], [1.0, 0.0], [100.0, 100.0]])
    values = torch.tensor([[0.0, 0.0], [0.0, 0.0], [77.0, 77.0]])
    term = torch.tensor([[False, False], [True, False], [False, False]])
    cut = torch.tensor([[False, False], [False, True], [False, False]])
    args = (rewards, values, term, torch.tensor([2.0, 2.0]))
    _, ret = gae(
        *args,
        gamma=0.5,
        lam=1.0,
        truncated=cut,
        final_values=torch.full_like(values, 8.0),
        bootstrap_on_truncation=True,
    )
    torch.testing.assert_close(
        ret, torch.tensor([[0.5, 2.0], [1.0, 4.0], [101.0, 101.0]])
    )
    _, ancient = gae(*args, truncated=cut)
    assert ancient[1].tolist() == [1.0, 0.0]
    with pytest.raises(ValueError):
        gae(*args, truncated=cut, bootstrap_on_truncation=True)


@pytest.mark.parametrize("vec", [SyncVecEnv, SubprocVecEnv])
def test_pre_reset_observation(vec):
    with vec(MockEnv, {"stage": "classical", "max_turns": 1}, 1) as env:
        env.reset(11)
        obs, _, term, cut, infos = env.step([0])
        assert cut[0] and not term[0]
        assert infos[0]["final_obs"]["action_mask"].sum() == 1
        assert obs["action_mask"][0, 93]


def test_collect_bootstraps_only_terminal_observation():
    agent = PPO()

    def forward(x):
        mask = x["action_mask"]
        value = (mask.sum(1, keepdim=True) == 1).float() * 4.0
        return torch.zeros_like(mask, dtype=torch.float32).masked_fill(
            ~mask, -1e9
        ), value

    agent.forward = forward
    env = SyncVecEnv(MockEnv, {"stage": "classical", "max_turns": 1}, 1)
    _, _, targets, scores = agent.collect(
        env, env.reset(11), 1, "sparse", bootstrap_on_truncation=True
    )
    assert scores == [0.0]
    assert targets[-1].item() == pytest.approx(0.99 * 4)


def test_classical_contract_and_actions():
    report = verify_env_contract(
        lambda: MockEnv(stage="classical"), contract_version="0.2"
    )
    assert report.overall_status.startswith("✅"), report.to_markdown()
    env = MockEnv(stage="classical")
    obs, _ = env.reset(seed=42)
    assert env.max_turns == 55
    for t in range(1, 37):
        if t == 31:
            assert obs["global"][26] == 1 and obs["tech_civic"][27] == 1
        a = {1: 93, 2: 92, 4: 94, 31: 40, 33: 95, 36: 1}.get(t, 0)
        assert obs["action_mask"][a]
        obs, r, term, cut, info = env.step(a)
        assert not cut and term == (t == 36)
    assert r == 1 and obs["global"][31] == pytest.approx(1 / 3)
    m = info["episode_metrics"]
    assert (
        m["wars_declared_by_player"]
        == m["legions_trained"]
        == m["captured_ai_capitals"]
        == 1
    )
    with pytest.raises(ValueError):
        env.step(0)


def test_rewards_and_floor():
    env = MockEnv(stage="classical")
    env.reset(seed=11)
    for _ in range(55):
        _, r, term, cut, info = env.step(0)
    assert cut and not term and r == 0
    metrics = info["episode_metrics"]
    mode = "stage3_conquest_anneal"
    metrics["captured_enemy_cities"] = 1
    assert (
        terminal(metrics, mode, 0)
        > terminal(metrics, mode, 0.5)
        > terminal(metrics, mode, 1)
        == terminal(metrics)
        == 0.0
    )
    for p in (0.0, 0.5, 1.0):
        for reward in ("sparse", mode):
            assert terminal(metrics | {"captured_ai_capitals": 1}, reward, p) == 1.0
            assert terminal(metrics | {"survived": False}, reward, p) == -1.0
    assert entropy_schedule(0) == 0.02 and entropy_schedule(2) == 0.005


def test_warm_start_cli(tmp_path):
    source = PPO()
    env = SyncVecEnv(MockEnv, n=2)
    _, batch, targets, _ = source.collect(env, env.reset(), 8)
    source.update(batch, targets, epochs=1)
    path = tmp_path / "ancient.pt"
    source.save(path)
    child = PPO()
    child.restore(path, weights_only=True)
    assert child.iteration == 0 and not child.opt.state and source.opt.state
    for a, b in zip(source.model.parameters(), child.model.parameters(), strict=True):
        torch.testing.assert_close(a, b)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "rl.ppo",
            "--env",
            "mock",
            "--stage",
            "classical",
            "--workers",
            "1",
            "--steps",
            "64",
            "--updates",
            "1",
            "--eval-seeds",
            "2",
            "--mode",
            "stage3_conquest_anneal",
            "--init-weights",
            str(path),
            "--out",
            str(tmp_path),
        ],
        check=True,
    )
    row = json.loads((tmp_path / "train.jsonl").read_text())
    assert row["iteration"] == 1 and row["bootstrap_on_truncation"]
    assert (
        row["stage"] == "classical"
        and 0 <= row["conquest_rate"] <= row["survival_rate"] <= 1
    )


def test_rejected_update_keeps_iteration_and_restores_weights(tmp_path, monkeypatch):
    from rl.ppo import train

    def validate(agent, *args, **kwargs):
        agent.eval_metrics = {}
        return (0.6 if agent.iteration == 1 else 0.0), np.zeros(4)

    monkeypatch.setattr(PPO, "evaluate", validate)
    train(
        factory=MockEnv,
        workers=1,
        steps=16,
        updates=2,
        max_score_drop=0.05,
        rollback_patience=1,
        out=tmp_path,
    )
    latest = torch.load(tmp_path / "latest.pt", weights_only=True, map_location="cpu")
    best = torch.load(tmp_path / "best_ppo.pt", weights_only=True, map_location="cpu")
    assert latest["iteration"] == 2 and best["iteration"] == 1
    torch.testing.assert_close(best["model"], latest["model"])
    torch.testing.assert_close(best["optimizer"], latest["optimizer"])


def test_stochastic_eval_isolated_and_repeatable():
    agent = PPO()
    state = torch.get_rng_state()
    cfg = {"stage": "classical"}
    a = agent.evaluate(MockEnv, cfg, 4, greedy=False, temperature=0.7)
    b = agent.evaluate(MockEnv, cfg, 4, greedy=False, temperature=0.7)
    assert a[0] == b[0] and (a[1] == b[1]).all()
    assert torch.equal(state, torch.get_rng_state())
    with pytest.raises(ValueError):
        agent.evaluate(MockEnv, cfg, 1, greedy=False, temperature=0)


def test_kl_stops_before_large_update():
    agent = PPO()
    env = SyncVecEnv(MockEnv, n=1)
    _, batch, targets, _ = agent.collect(env, env.reset(), steps=8)
    targets[1] -= 1
    agent.update(batch, targets, target_kl=0.01)
    assert agent.kl_stopped and not agent.opt.state
