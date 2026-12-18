"""H06 verification tests for CONTRACT v0.3.1 specifications and evaluation tools."""

from __future__ import annotations

import numpy as np

from eval.ab_verifier import EpisodeOutcome, compare_strategies
from eval.contract_checker import validate_info, validate_observation


def test_h06_v031_observation_and_medieval_info_contract() -> None:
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
    obs["global"][26] = 2.0  # Medieval era
    obs["tech_civic"][26:31] = np.array([0.5, 0.75, 1.0, 0.25, 1.0], dtype=np.float32)
    obs["action_mask"][32] = True  # slot 2: CATAPULT/TREBUCHET
    obs["action_mask"][39] = True  # slot 9: SIEGE_TOWER
    obs["action_mask"][95] = True  # UNIT_UPGRADE
    assert validate_observation(obs, contract_version="0.3") == []

    info = {
        "turn": 80,
        "decision_phase": 4,
        "turn_ended": False,
        "l2_turn_summary": None,
        "episode_metrics": {
            "survived": True,
            "ended_turn": 80,
            "cities_count": 5,
            "total_pop": 24,
            "cumulative_science": 500.0,
            "cumulative_culture": 480.0,
            "cumulative_production": 720.0,
            "cumulative_gold": 900.0,
            "military_strength": 310,
            "units_lost": 2,
            "enemies_killed": 12,
            "camps_cleared": 3,
            "era_score": 20,
            "golden_age_achieved": True,
            "dark_age_triggered": False,
            "captured_enemy_cities": 2,
            "captured_ai_capitals": 1,
            "wars_declared_by_player": 1,
            "legions_trained": 3,
        },
        "behavior_descriptor": [4 / 6.0, 0.65, 3 / 10.0, 320 / 550.0],
    }
    assert validate_info(info, episode_done=True, contract_version="0.3") == []


def test_h06_ab_verifier_detects_conquest_advantage_cleanly() -> None:
    cand = [
        EpisodeOutcome(seed=i, won=(i % 3 == 0), score=(1.0 if i % 3 == 0 else 0.0), behavior_descriptor=(0.5, 0.7, 0.3, 0.5))
        for i in range(30)
    ]
    base = [
        EpisodeOutcome(seed=i, won=False, score=(-1.0 if i % 10 == 0 else 0.0), behavior_descriptor=(0.3, 0.3, 0.1, 0.4))
        for i in range(30)
    ]
    rep = compare_strategies("VIC-Zero-Medieval", cand, "VIC-Classic", base)
    assert rep.win_rate_diff > 0.25
    assert rep.score_diff_mean > 0.35
    assert rep.score_p_value < 0.01
