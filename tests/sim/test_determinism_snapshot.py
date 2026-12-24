"""L1: seed determinism (state_hash) and snapshot export/restore."""

from __future__ import annotations

import json

import numpy as np

from sim.env import Civ6EraEnv
from tests.sim.conftest import random_rollout


def test_same_seed_same_actions_same_hash() -> None:
    e1, e2 = Civ6EraEnv(), Civ6EraEnv()
    e1.reset(seed=42)
    e2.reset(seed=42)
    assert e1.state_hash() == e2.state_hash()
    actions, _, _ = random_rollout(e1, seed=42, policy_seed=9)
    e2.reset(seed=42)
    for a in actions:
        e2.step(a)
    assert e1.state_hash() == e2.state_hash()
    assert len(e1.state_hash()) == 64


def test_trajectory_hashes_match_stepwise() -> None:
    e1, e2 = Civ6EraEnv(), Civ6EraEnv()
    rng = np.random.default_rng(1)
    o1, _ = e1.reset(seed=7)
    o2, _ = e2.reset(seed=7)
    for _ in range(120):
        a = int(rng.choice(np.flatnonzero(o1["action_mask"])))
        o1, *_ = e1.step(a)
        o2, *_ = e2.step(a)
        for k in o1:
            np.testing.assert_array_equal(o1[k], o2[k])
    assert e1.state_hash() == e2.state_hash()


def test_different_seeds_differ() -> None:
    e1, e2 = Civ6EraEnv(), Civ6EraEnv()
    e1.reset(seed=1)
    e2.reset(seed=2)
    assert e1.state_hash() != e2.state_hash()


def test_snapshot_json_roundtrip_and_continuation() -> None:
    env = Civ6EraEnv()
    rng = np.random.default_rng(4)
    obs, _ = env.reset(seed=99)
    for checkpoint in (0, 37, 140):
        for _ in range(checkpoint):
            a = int(rng.choice(np.flatnonzero(obs["action_mask"])))
            obs, _r, term, trunc, _ = env.step(a)
            if term or trunc:
                break
        if env.done:
            break
        snap = env.export_snapshot()
        snap_json = json.loads(json.dumps(snap))  # must be JSON-serialisable
        h = env.state_hash()
        restored = Civ6EraEnv()
        r_obs, _r_info = restored.reset(seed=123456, options={"snapshot": snap_json})
        assert restored.state_hash() == h
        for k in obs:
            np.testing.assert_array_equal(obs[k], r_obs[k])
        # continuing both with identical actions keeps them identical (RNG state restored)
        sub = np.random.default_rng(checkpoint)
        o_a, _o_b = obs, r_obs
        e_tmp = Civ6EraEnv()
        e_tmp.reset(options={"snapshot": snap})
        for _ in range(60):
            a = int(sub.choice(np.flatnonzero(o_a["action_mask"])))
            o_a, ra, ta, tra, _ = e_tmp.step(a)
            _o_b, rb, tb, trb, _ = restored.step(a)
            assert (ra, ta, tra) == (rb, tb, trb)
            if ta or tra:
                break
        assert e_tmp.state_hash() == restored.state_hash()
        # the original env was not mutated by exporting
        assert env.state_hash() == h


def test_snapshot_is_isolated_from_later_mutation() -> None:
    env = Civ6EraEnv()
    random_rollout(env, seed=5, n_steps=30)
    snap = env.export_snapshot()
    h = env.state_hash()
    rng = np.random.default_rng(0)
    obs = env._build_obs()
    for _ in range(20):
        obs, *_ = env.step(int(rng.choice(np.flatnonzero(obs["action_mask"]))))
    e2 = Civ6EraEnv()
    e2.reset(options={"snapshot": snap})
    assert e2.state_hash() == h
