"""S06 era starts, PPO batch accounting and validation guards."""

import json

import numpy as np
import pytest

from rl.mock_env import MockEnv
from rl.ppo import PPO, train
from rl.relay import generate, load_pool
from rl.vec_env import SubprocVecEnv, SyncVecEnv
from sim.env import Civ6EraEnv


def test_kl_counts_partial_batches_and_excludes_rejection():
    agent = PPO()
    env = SyncVecEnv(MockEnv, n=1)
    _, batch, targets, _ = agent.collect(env, env.reset(7), steps=65)
    agent.update(batch, targets, epochs=2, target_kl=None)
    assert agent.kl_batches_completed == agent.kl_batches_total == 4
    targets[1] -= 10
    agent.update(batch, targets, epochs=2, target_kl=0.02)
    assert agent.kl_stopped
    assert agent.kl_batches_completed == 0
    assert agent.kl_batches_total == 4


def test_guard_resets_on_recovery_and_survives_resume(tmp_path, monkeypatch):
    scores = iter([0.75, 0.25, 0.72, 0.25, 0.3, 0.35, 0.25])

    def validate(agent, *args, **kwargs):
        agent.eval_metrics = {}
        return next(scores), np.zeros(4)

    monkeypatch.setattr(PPO, "evaluate", validate)
    args = {"workers": 1, "steps": 8, "out": tmp_path, "max_score_drop": 0.05}
    train(**args, updates=5)
    train(**args, updates=2, resume=True, lr=3e-5)
    rows = [
        json.loads(line) for line in (tmp_path / "train.jsonl").read_text().splitlines()
    ]
    assert [r["drop_streak"] for r in rows] == [0, 1, 0, 1, 2, 3, 1]
    assert [r["iteration"] for r in rows if r["rolled_back"]] == [6]
    assert rows[5]["retained_fitness"] == 0.75
    assert rows[5]["lr"] == rows[6]["lr"] == 3e-5
    stops = 0
    for i, row in enumerate(rows, 1):
        stops += row["kl_stopped"]
        assert row["target_kl"] == 0.02
        assert row["kl_stop_rate"] == pytest.approx(stops / i)
        assert row["kl_batch_fraction"] == row["kl_batches_completed"] / 3


def test_invalid_patience():
    with pytest.raises(ValueError, match="rollback_patience"):
        train(rollback_patience=0)


def test_s06_medieval_relay(tmp_path):
    pool = tmp_path / "t56.jsonl"
    generate(pool, size=1, seed_start=1200000, stage="medieval", target_era=2)
    assert next(iter(load_pool(pool, "medieval")))["turn"] == 56
    config = {"stage": "medieval", "max_turns": 80}
    with SubprocVecEnv(Civ6EraEnv, config, 1, relay_pool=pool) as env:
        obs = env.reset(1200000)
        assert env.worker_torch == [False]
        assert obs["global"][0, 0] == pytest.approx(56 / 80)
        assert obs["global"][0, 26] == 2
        obs, *_ = env.step(obs["action_mask"].argmax(axis=1))
        assert obs["action_mask"].any()
    full, info = Civ6EraEnv(config).reset(seed=250000)
    assert info["turn"] == 1 and full["global"][0] == pytest.approx(1 / 80)
