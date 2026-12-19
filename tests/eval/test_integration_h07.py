"""H07 cross-AI integration tests verifying S06 medieval stage & T56 relay pool."""

from __future__ import annotations

import numpy as np

from bridge.classic_policy import VICClassicConquestPolicy, VICClassicPolicy
from bridge.l2_calibrator import STATUS_PASS
from eval.ab_verifier import audit_anti_bias
from eval.contract_checker import verify_env_contract
from sim.env import Civ6EraEnv
from sim.snapshot_pool import SnapshotPool, play_to_era_relay


def test_h07_s06_medieval_passes_v03_contract_and_t56_relay_determinism() -> None:
    report = verify_env_contract(
        lambda: Civ6EraEnv({"stage": "medieval"}),
        target_name="S06-Medieval-Civ6EraEnv",
        seed=42,
        max_steps=2500,
        contract_version="0.3",
    )
    assert report.overall_status == STATUS_PASS
    assert report.steps_tested > 400

    env = Civ6EraEnv({"stage": "medieval"})
    policy = VICClassicPolicy()
    snap = play_to_era_relay(env, policy.select_action, seed=0, target_era=2)
    assert snap is not None

    pool = SnapshotPool([snap])
    sampled = pool.sample(np.random.default_rng(7))
    env_a = Civ6EraEnv({"stage": "medieval"})
    env_b = Civ6EraEnv({"stage": "medieval"})
    obs_a, _ = env_a.load_snapshot(sampled)
    _obs_b, _ = env_b.load_snapshot(sampled)
    assert env_a.state_hash() == env_b.state_hash()
    assert obs_a["global"][26] == np.float32(2.0)  # Medieval era active at T56


def test_h07_vic_classic_conquest_runs_cleanly_on_s06_medieval_and_passes_anti_bias() -> None:
    env = Civ6EraEnv({"stage": "medieval"})
    obs, _ = env.reset(seed=0)
    policy = VICClassicConquestPolicy()
    inter_rewards: list[float] = []
    done = False
    while not done:
        obs, r, term, trunc, info = env.step(policy.select_action(obs))
        done = term or trunc
        if not done:
            inter_rewards.append(r)

    metrics = info["episode_metrics"]
    assert 1 <= metrics["ended_turn"] <= 80
    assert audit_anti_bias(inter_rewards, reward_mode="sparse").status == STATUS_PASS
