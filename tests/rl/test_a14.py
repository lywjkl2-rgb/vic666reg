"""S13 public HP relay, worker grouping, inference and optimizer handoff."""

import json

import numpy as np
import pytest
import torch

from rl.mock_env import MockEnv
from rl.ppo import PPO, train
from rl.relay import generate, load_pool
from rl.sil import SILBuffer
from rl.vec_env import SubprocVecEnv, SyncVecEnv
from sim.env import Civ6EraEnv
from sim.snapshot_pool import siege_contact


def test_hp_contact_and_sil(tmp_path, capsys):
    path = tmp_path / "hp.jsonl"
    generate(
        path,
        size=1,
        seed_start=1400006,
        stage="medieval",
        difficulty="prince",
        policies="conquest",
        target="siege_contact",
        max_known_hp=25.0,
    )
    output = capsys.readouterr().out
    for text in (
        "conquest",
        "max_known_hp=25",
        "1400006..1400006",
        "Saved 1",
        "turns=",
    ):
        assert text in output
    pool = load_pool(path, "medieval", "prince", "siege_contact")
    with pytest.raises(ValueError, match="relay_mode"):
        load_pool(path, "medieval", "prince", "era")
    with pytest.raises(ValueError, match="difficulty"):
        load_pool(path, "medieval", "king", "siege_contact")
    (snap,) = pool
    assert snap["turn"] <= 79 and snap["relay_mode"] == "siege_contact"
    config = {"stage": "medieval", "difficulty": "prince"}
    env = SyncVecEnv(Civ6EraEnv, config, n=1, envs_per_worker=2, relay_pool=path)
    obs = env.reset(2000000)
    assert siege_contact(env.envs[0].env.world, max_known_hp=25)
    torch.set_num_threads(1)
    torch.manual_seed(42)
    agent = PPO()
    sil = SILBuffer(obs)
    # The seeded siege can still be in progress after 48 decisions on Windows.
    _, batch, targets, scores = agent.collect(env, obs, 128, "sparse", sil=sil)
    assert 1 in scores and agent.rollout_conquests > 0 and sil.best_return == 1
    agent.update(batch, targets, epochs=1)
    assert np.isfinite(agent.imitate(sil, 0.1, 2))
    from rl.contact_eval import diagnose

    checkpoint = tmp_path / "agent.pt"
    agent.save(checkpoint)
    report = diagnose(path, [checkpoint])
    assert not report["official"] and report["snapshot_seeds"] == [1400006]
    assert [r["episodes"] for r in report["results"]] == [1, 1]


@pytest.mark.parametrize("hp", [-1, float("nan"), float("inf")])
def test_invalid_hp(tmp_path, hp):
    with pytest.raises(ValueError, match="max_known_hp"):
        generate(tmp_path / "bad.jsonl", target="siege_contact", max_known_hp=hp)


def test_sub_batch_and_seeds():
    cfg = {"max_turns": 1}
    with (
        SubprocVecEnv(MockEnv, cfg, n=2, envs_per_worker=2) as group,
        SyncVecEnv(MockEnv, cfg, 4) as ref,
    ):
        assert group.n == 4 and group.worker_torch == [False, False]
        start = 2000000
        actual = group.reset(start)
        seen = set()
        for turn in range(4):
            first = start + 4 * turn
            seeds = set(range(first, first + 4))
            assert not seen.intersection(seeds)
            seen.update(seeds)
            expected = ref.reset(first)
            for key in actual:
                np.testing.assert_array_equal(actual[key], expected[key])
            assert group.next_seed == first + 4
            actual, _, term, trunc, infos = group.step([0] * 4)
            assert (term | trunc).all() and all("final_obs" in i for i in infos)


def test_inference_gae_and_update():
    torch.set_num_threads(1)
    agent = PPO(rollout_device="cpu")
    cfg = {"stage": "classical", "max_turns": 1}
    env = SyncVecEnv(MockEnv, cfg, 2, envs_per_worker=2)
    original = agent.forward

    def forward(x):
        assert torch.is_inference_mode_enabled()
        mask = x["action_mask"]
        value = (mask.sum(1, keepdim=True) == 1).float() * 4
        return torch.zeros_like(mask, dtype=torch.float32).masked_fill(
            ~mask, -1e9
        ), value

    agent.forward = forward
    _, batch, targets, scores = agent.collect(
        env, env.reset(), 3, "sparse", bootstrap_on_truncation=True
    )
    assert len(scores) == 12 and batch["global"].shape == (12, 32)
    torch.testing.assert_close(
        targets[-1], torch.tensor([3.96 if r == 0 else r for r in scores])
    )
    assert not any(t.is_inference() for t in [*targets, *batch.values()])
    agent.forward = original
    assert np.isfinite(agent.update(batch, targets, epochs=1))
    assert agent.profile(batch, targets)["buffer_bytes"] == 12 * 18640
    with pytest.raises(ValueError, match="rollout_device"):
        PPO(rollout_device="invalid")
    if not torch.cuda.is_available():
        with pytest.raises(ValueError, match="CUDA"):
            PPO(rollout_device="cuda")


def test_resume_sub_batch(tmp_path):
    opts = {
        "workers": 2,
        "envs_per_worker": 2,
        "steps": 8,
        "updates": 1,
        "out": tmp_path,
        "eval_seeds": 1,
        "env_seed_start": 2000000,
        "rollout_device": "cpu",
    }
    train(**opts)
    train(**opts, resume=True)
    rows = list(map(json.loads, (tmp_path / "train.jsonl").read_text().splitlines()))
    assert [r["next_env_seed"] for r in rows] == [2000036, 2000072]
    for row in rows:
        assert row["envs_per_worker"] == 2 and row["worker_torch"] == [False, False]
        assert row["rollout_transitions"] == 32 and row["collect_steps_per_second"] > 0
        assert row["rollout_device"] == "cpu"


def test_rollout_copy_refreshes_on_collect():
    # Stand in for a frozen second device on CPU-only CI.
    torch.set_num_threads(1)
    agent = PPO()
    from copy import deepcopy

    agent.rollout_model = deepcopy(agent.model).eval().requires_grad_(False)
    env = SyncVecEnv(MockEnv, n=1)
    obs = env.reset()
    for _ in range(2):
        with torch.no_grad():
            next(agent.model.parameters()).add_(0.01)
        obs, *_ = agent.collect(env, obs, 2, "sparse")
        torch.testing.assert_close(
            next(agent.rollout_model.parameters()), next(agent.model.parameters())
        )
