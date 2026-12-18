import random
import time

import numpy as np
import pytest
import torch
from torch.distributions import Categorical

from eval.contract_checker import verify_env_contract
from rl.map_elites import Archive
from rl.mock_env import MockEnv
from rl.ppo import PPO, gae, tensors
from rl.rewards import terminal
from rl.vec_env import SubprocVecEnv, SyncVecEnv

torch.set_num_threads(2)


def test_contract():
    report = verify_env_contract(MockEnv)
    assert report.overall_status.startswith("✅"), report.to_markdown()
    rng = np.random.default_rng(42)
    env = MockEnv()
    start = time.perf_counter()
    for seed in range(100):
        obs, _ = env.reset(seed=seed)
        for t in range(30):
            assert not obs["action_mask"][92:].any()
            obs, r, end, cut, info = env.step(
                rng.choice(np.flatnonzero(obs["action_mask"]))
            )
            assert (end or cut) == (t == 29)
            assert r == (-1.0 if end else 0.0)
        assert len(info["episode_metrics"]) == 16
        assert all(0 <= v <= 1 for v in info["behavior_descriptor"])
    print("steps/s", 3000 / (time.perf_counter() - start))


def test_mask():
    model = PPO().model
    x = tensors(SyncVecEnv(MockEnv).reset(), "cpu")
    x["action_mask"][0, 1:] = False
    x["units"].fill_(float("nan"))
    logits, v = model(x)
    assert logits.shape == (4, 96) and v.shape == (4, 1)
    dist = Categorical(logits=logits)
    assert (dist.probs[~x["action_mask"]] == 0).all()
    assert torch.isfinite(dist.entropy()).all() and torch.isfinite(dist.logits).all()
    (dist.log_prob(dist.sample()) + v[:, 0] + dist.entropy()).mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    x["action_mask"].zero_()
    with pytest.raises(ValueError):
        model(x)


def test_gae_and_rewards():
    r = torch.ones(3, 1)
    a, _ = gae(
        r, r * 0, torch.tensor([[False], [True], [False]]), torch.tensor([2.0]), 1, 1
    )
    assert a.tolist() == [[2.0], [1.0], [3.0]]
    env = MockEnv({"max_turns": 1})
    env.reset(seed=1)
    m = env.step(0)[-1]["episode_metrics"]
    assert terminal(m, "anneal", 1) == -1
    m["survived"] = True
    assert terminal(m, "anneal", 0.5) == terminal(m, "stage1_neutral_end") / 2 > 0
    assert terminal(m, "anneal", 1) == terminal(m) == 0.0


def test_archive(tmp_path):
    a = Archive((0, 1, 3))
    bd = [1, 0, 0, 1]
    assert a.insert(bd, 1, "p")
    assert not a.insert(bd, 0, "q")
    assert a.insert(bd, 2, "r")
    a.evolve(
        random.Random(0), lambda p: p + "m", lambda p: p + "r", lambda p: ([0] * 4, 1)
    )
    assert a.cells[(0, 0, 0)]["checkpoint"] == "rmr"
    assert a.stats() == {"coverage": 2 / 512, "qd_score": 3}
    path = tmp_path / "a.json"
    a.save(path)
    assert Archive.load(path).cells == a.cells


def test_parallel():
    with SubprocVecEnv(MockEnv, {"max_turns": 1}, 2) as env:
        env.reset()
        obs, _, term, cut, infos = env.step([0, 0])
        assert term.all() and not cut.any() and obs["action_mask"].any(1).all()
        assert infos[0]["episode_metrics"]
        with pytest.raises(ValueError):
            env.step([95, 0])


def test_learning(tmp_path):
    torch.manual_seed(42)
    agent = PPO()
    cfg = {"max_turns": 8, "reward_mode": "stage1_neutral_end"}
    baseline = agent.evaluate(MockEnv, cfg, 128, True)[0]
    initial = agent.evaluate(MockEnv, cfg, 128)[0]
    env = SyncVecEnv(MockEnv, {"max_turns": 8}, 8)
    obs = env.reset()
    for _ in range(8):
        obs, batch, targets, _ = agent.collect(env, obs, 32, "stage1_neutral_end", 0.0)
        agent.update(batch, targets)
    result = agent.evaluate(MockEnv, cfg, 128)[0]
    print("random, initial, trained", baseline, initial, result)
    profile = agent.profile(batch, targets)
    print(profile)
    assert 1e6 <= profile["parameters"] <= 3e6
    assert result > baseline + 0.2 and result > initial + 0.1
    path = tmp_path / "agent.pt"
    agent.save(path)
    restored = PPO()
    restored.restore(path)
    assert restored.iteration == 8 and restored.opt.state
    assert restored.evaluate(MockEnv, cfg, 128)[0] == result
