"""A17 per-pool rollout attribution and S17 §1.4 edge-case hardening tests."""

import json

import numpy as np
import pytest
import torch

from rl.ppo import PPO, train
from rl.relay import generate
from rl.vec_env import RelayEnv, SyncVecEnv
from sim.env import Civ6EraEnv

CFG = {"stage": "medieval", "difficulty": "prince"}


class _CaptureDummy:
    def __init__(self):
        self.turn = 1
        self.capture = False

    def load_snapshot(self, snap):
        self.turn = snap["turn"]
        self.capture = bool(snap["capture"])
        return self.obs(), {}

    def reset(self, *, seed):
        self.turn = 1
        self.capture = False
        return self.obs(), {}

    def obs(self):
        return {
            "global": np.array([self.turn], np.float32),
            "action_mask": np.ones(1, bool),
        }

    def step(self, action):
        self.turn += 1
        cap = 1 if self.capture else 0
        return (
            self.obs(),
            float(cap),
            True,
            False,
            {
                "turn": self.turn,
                "episode_metrics": {"captured_ai_capitals": cap, "survived": True},
            },
        )


class _SnapPool:
    def __init__(self, capture):
        self.capture = capture

    def sample(self, rng):
        return {"turn": 40, "capture": self.capture}


def test_per_pool_attribution_and_fresh_slice():
    env = SyncVecEnv(lambda _: _CaptureDummy(), n=1)
    relay = RelayEnv(
        _CaptureDummy(),
        [_SnapPool(False), _SnapPool(True)],
        ratio=0.8,
        weights=[0.5, 0.5],
    )
    env.envs = [relay]
    agent = PPO()
    agent.forward = lambda x: (
        torch.zeros_like(x["action_mask"], dtype=torch.float32),
        x["global"],
    )
    agent.collect(env, env.reset(seed=7), 40, "sparse")
    assert sum(agent.rollout_pool_episodes.values()) == 40
    assert "0" in agent.rollout_pool_episodes and "1" in agent.rollout_pool_episodes
    assert "fresh" in agent.rollout_pool_episodes
    assert agent.rollout_pool_conquests.get("0", 0) == 0
    assert agent.rollout_pool_conquests.get("fresh", 0) == 0
    assert agent.rollout_pool_conquests["1"] == agent.rollout_pool_episodes["1"]
    assert agent.rollout_pool_conquests["1"] == agent.rollout_conquests


def test_s17_review_edge_cases(tmp_path):
    # R1: overlapping bands rejected
    for spec in ("0:50,25:100", "0:25,none:25", "25:50,40:none"):
        with pytest.raises(ValueError, match="disjoint"):
            generate(output_prefix=tmp_path / "ov", ladder_bands=spec, **CFG)
    # R2: none:none rejected
    with pytest.raises(ValueError, match="none:none"):
        generate(output_prefix=tmp_path / "nn", ladder_bands="none:none", **CFG)
    # R4: multi-pool validation RelayEnv rejected
    with pytest.raises(ValueError, match="single pool"):
        RelayEnv(_CaptureDummy(), [_SnapPool(False), _SnapPool(True)], validation=True)
    # R6: bool max_seeds rejected
    with pytest.raises(ValueError, match="max_seeds"):
        generate(
            output=tmp_path / "b.jsonl",
            target="siege_contact",
            size=1,
            max_seeds=True,
            seed_start=1400005,
            **CFG,
        )


def test_train_logs_pool_modes_and_attribution(tmp_path):
    prefix = tmp_path / "p"
    generate(
        output_prefix=prefix,
        ladder_bands="0:25,50:100",
        size=1,
        seed_start=1400005,
        **CFG,
    )
    p0 = prefix.with_name("p_b50_100.jsonl")
    p1 = prefix.with_name("p_b0_25.jsonl")
    out = tmp_path / "run"
    train(
        factory=Civ6EraEnv,
        workers=1,
        steps=64,
        updates=1,
        eval_seeds=1,
        relay_pool=f"{p0},{p1}",
        relay_pool_weights="0.5,0.5",
        relay_max_turns=1,
        out=out,
        **CFG,
    )
    row = json.loads((out / "train.jsonl").read_text().splitlines()[-1])
    assert row["relay_pool_modes"] == ["siege_contact", "siege_contact"]
    assert row["rollout_pool_episodes"] is not None
    assert sum(row["rollout_pool_episodes"].values()) == row["completed_episodes"]
    assert sum(row["rollout_pool_conquests"].values()) == row["rollout_conquests"]
