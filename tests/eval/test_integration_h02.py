"""H02 cross-AI L1/L2 integration tests (sim + rl + bridge + eval)."""

from __future__ import annotations

import numpy as np
import pytest

from bridge.classic_policy import (
    ACT_CITY_PROD_START,
    ACT_PASS,
    ACT_POLICY_START,
    VICClassicPolicy,
)
from bridge.l2_calibrator import STATUS_PASS, calibrate_trajectories
from eval.ab_verifier import audit_anti_bias
from eval.contract_checker import verify_env_contract
from rl.ppo import PPO
from rl.vec_env import SyncVecEnv
from sim.env import Civ6EraEnv


def test_h02_s01_passes_full_contract_audit() -> None:
    report = verify_env_contract(
        lambda: Civ6EraEnv(),
        target_name="S01-Civ6EraEnv",
        seed=42,
        max_steps=600,
    )
    assert report.overall_status == STATUS_PASS
    assert report.steps_tested > 50


def test_h02_vic_classic_does_not_overwrite_active_production_or_oscillate_policies() -> None:
    policy = VICClassicPolicy()
    obs = {
        "global": np.zeros((32,), dtype=np.float32),
        "local_map": np.zeros((17, 17, 14), dtype=np.float32),
        "cities": np.zeros((8, 16), dtype=np.float32),
        "cities_mask": np.zeros((8,), dtype=np.bool_),
        "units": np.zeros((24, 16), dtype=np.float32),
        "units_mask": np.zeros((24,), dtype=np.bool_),
        "tech_civic": np.zeros((32,), dtype=np.float32),
        "action_mask": np.zeros((96,), dtype=np.bool_),
    }

    # City revisit with active production (mask[ACT_PASS] == True) must PASS when no gold buy
    obs["global"][11 + 4] = 1.0
    obs["action_mask"][ACT_PASS] = True
    obs["action_mask"][ACT_CITY_PROD_START : ACT_CITY_PROD_START + 5] = True
    assert policy.select_action(obs) == ACT_PASS

    # Policy phase: once Discipline(0) & Urban Planning(3) are equipped, confirm with ACT_PASS
    obs["global"][11 + 4] = 0.0
    obs["global"][11 + 2] = 1.0
    obs["action_mask"][:] = False
    obs["action_mask"][ACT_PASS] = True
    obs["action_mask"][ACT_POLICY_START + 0] = True
    obs["action_mask"][ACT_POLICY_START + 3] = True
    obs["tech_civic"][18 + 0] = 1.0
    obs["tech_civic"][18 + 3] = 1.0
    assert policy.select_action(obs) == ACT_PASS


def test_h02_vic_classic_expands_and_passes_rome_monument_l2_invariant_on_s01() -> None:
    cities_counts: list[int] = []
    l2_summaries_seed0: list[dict] = []
    for seed in range(5):
        env = Civ6EraEnv()
        obs, _ = env.reset(seed=seed)
        policy = VICClassicPolicy()
        done = False
        inter_rewards: list[float] = []
        while not done:
            act = policy.select_action(obs)
            obs, r, term, trunc, info = env.step(act)
            done = term or trunc
            if not done:
                inter_rewards.append(r)
            if seed == 0 and info.get("l2_turn_summaries"):
                l2_summaries_seed0.extend(info["l2_turn_summaries"])
        cities_counts.append(int(info["episode_metrics"]["cities_count"]))
        if seed == 0:
            assert audit_anti_bias(inter_rewards, reward_mode="sparse").status == STATUS_PASS

    # Fixed VIC-Classic should settle at least a 2nd city in some seeds (was stuck at 1.00 before)
    assert max(cities_counts) >= 2
    # Self-calibration verifies non-negative resources and Rome free Monument culture floor
    cal = calibrate_trajectories(l2_summaries_seed0, l2_summaries_seed0, check_rome_monument=True)
    assert cal.overall_status == STATUS_PASS


def test_h02_live_s01_and_a01_ppo_integration_smoke() -> None:
    env = SyncVecEnv(Civ6EraEnv, {"reward_mode": "sparse"}, 2)
    obs = env.reset(0)
    agent = PPO("cpu")
    obs, batch, targets, scores = agent.collect(env, obs, 128, "stage1_neutral_end", 0.0)
    loss = agent.update(batch, targets, entropy=0.01, epochs=1)
    prof = agent.profile(batch, targets)
    assert np.isfinite(loss)
    assert prof["rss_bytes"] < 4e9
    assert prof["parameters"] == 1_179_497
