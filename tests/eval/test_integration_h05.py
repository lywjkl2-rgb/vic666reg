"""H05 cross-AI Stage 4 integration tests (S04 v0.2.1 + SnapshotPool + v0.3 checker)."""

from __future__ import annotations

import numpy as np

from bridge.classic_policy import (
    ACT_DECLARE_WAR,
    VICClassicConquestPolicy,
    VICClassicPolicy,
)
from bridge.l2_calibrator import STATUS_PASS
from eval.ab_verifier import audit_anti_bias
from eval.contract_checker import validate_info, verify_env_contract
from sim.env import Civ6EraEnv
from sim.snapshot_pool import SnapshotPool, play_to_era_relay


def test_h05_s04_classical_passes_v02_contract_and_t31_relay_snapshot_determinism() -> None:
    report = verify_env_contract(
        lambda: Civ6EraEnv({"stage": "classical"}),
        target_name="S04-Classical-Civ6EraEnv",
        seed=42,
        max_steps=1500,
        contract_version="0.2",
    )
    assert report.overall_status == STATUS_PASS

    env = Civ6EraEnv({"stage": "classical"})
    policy = VICClassicPolicy()
    snap = play_to_era_relay(env, policy.select_action, seed=0)
    assert snap is not None

    pool = SnapshotPool([snap])
    assert len(pool) == 1
    sampled = pool.sample(np.random.default_rng(7))

    env_a = Civ6EraEnv({"stage": "classical"})
    env_b = Civ6EraEnv({"stage": "classical"})
    obs_a, _ = env_a.load_snapshot(sampled)
    _obs_b, _ = env_b.load_snapshot(sampled)
    assert env_a.state_hash() == env_b.state_hash()
    assert obs_a["global"][26] == np.float32(1.0)  # Classical era active at T31


def test_h05_vic_classic_conquest_policy_declares_war_and_runs_cleanly_on_s04() -> None:
    # Unit check: declares war when combat force >= 3 + ram >= 1 and enemy city observed
    g = np.zeros((32,), dtype=np.float32)
    g[11 + 4] = 1.0  # PH_CITY
    units = np.zeros((24, 16), dtype=np.float32)
    u_mask = np.zeros((24,), dtype=np.bool_)
    for i in range(3):
        u_mask[i] = True
        units[i, 1] = 1.0  # own
        units[i, 5] = 1.0  # melee
    u_mask[3] = True
    units[3, 1] = 1.0
    units[3, 8] = 1.0  # battering ram (support)
    cities = np.zeros((8, 16), dtype=np.float32)
    c_mask = np.zeros((8,), dtype=np.bool_)
    c_mask[0] = True
    cities[0, 1] = 0.0  # foreign
    cities[0, 2] = 0.0  # major AI
    cities[0, 3] = 1.0  # capital
    cities[0, 4] = 4.0 / 16.0
    mask = np.zeros((96,), dtype=np.bool_)
    mask[ACT_DECLARE_WAR] = True
    mask[0] = True

    obs_unit = {
        "global": g,
        "local_map": np.zeros((17, 17, 14), dtype=np.float32),
        "cities": cities,
        "cities_mask": c_mask,
        "units": units,
        "units_mask": u_mask,
        "tech_civic": np.zeros((32,), dtype=np.float32),
        "action_mask": mask,
    }
    conq = VICClassicConquestPolicy()
    assert conq.select_action(obs_unit) == ACT_DECLARE_WAR

    # Live S04 smoke episode
    env = Civ6EraEnv({"stage": "classical"})
    obs, _ = env.reset(seed=0)
    conq.reset()
    inter_rewards: list[float] = []
    done = False
    while not done:
        obs, r, term, trunc, info = env.step(conq.select_action(obs))
        done = term or trunc
        if not done:
            inter_rewards.append(r)
    assert 1 <= info["episode_metrics"]["ended_turn"] <= 55
    assert audit_anti_bias(inter_rewards, reward_mode="sparse").status == STATUS_PASS


def test_h05_contract_checker_supports_v03_info_validation() -> None:
    metrics = {
        "survived": True,
        "ended_turn": 80,
        "cities_count": 4,
        "total_pop": 18,
        "cumulative_science": 400.0,
        "cumulative_culture": 420.0,
        "cumulative_production": 600.0,
        "cumulative_gold": 800.0,
        "military_strength": 240,
        "units_lost": 2,
        "enemies_killed": 9,
        "camps_cleared": 3,
        "era_score": 22,
        "golden_age_achieved": True,
        "dark_age_triggered": False,
        "captured_enemy_cities": 2,
        "captured_ai_capitals": 1,
        "wars_declared_by_player": 1,
        "legions_trained": 4,
    }
    info = {
        "turn": 80,
        "decision_phase": 4,
        "turn_ended": False,
        "l2_turn_summary": None,
        "episode_metrics": metrics,
        "behavior_descriptor": [0.6, 0.7, 0.25, 0.6],
    }
    assert validate_info(info, episode_done=True, contract_version="0.3") == []
