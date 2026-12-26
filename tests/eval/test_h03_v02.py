"""H03 unit tests for VIC-Classic AI war defense and CONTRACT v0.2 checker."""

from __future__ import annotations

import numpy as np

from bridge.classic_policy import (
    ACT_CITY_PROD_START,
    ACT_CITY_STRIKE,
    ACT_FORTIFY,
    ACT_MOVE_START,
    ACT_UNIT_UPGRADE,
    VICClassicPolicy,
)
from eval.contract_checker import validate_info, validate_observation


def _blank_obs(phase: int) -> dict[str, np.ndarray]:
    g = np.zeros((32,), dtype=np.float32)
    g[11 + phase] = 1.0
    return {
        "global": g,
        "local_map": np.zeros((17, 17, 14), dtype=np.float32),
        "cities": np.zeros((8, 16), dtype=np.float32),
        "cities_mask": np.zeros((8,), dtype=np.bool_),
        "units": np.zeros((24, 16), dtype=np.float32),
        "units_mask": np.zeros((24,), dtype=np.bool_),
        "tech_civic": np.zeros((32,), dtype=np.float32),
        "action_mask": np.zeros((96,), dtype=np.bool_),
    }


def test_vic_classic_defends_against_ai_war_rush_and_supports_v02_actions() -> None:
    policy = VICClassicPolicy()

    # 1) Active AI war -> city prioritizes Walls(13) when queue empty
    obs_c = _blank_obs(phase=4)
    obs_c["global"][24] = 1.0 / 7.0  # at war with 1 AI civ
    obs_c["action_mask"][ACT_CITY_PROD_START + 0] = True  # Scout
    obs_c["action_mask"][ACT_CITY_PROD_START + 13] = True  # Ancient Walls
    assert policy.select_action(obs_c) == ACT_CITY_PROD_START + 13

    # 2) CONTRACT v0.2 city ranged strike takes top priority in PH_CITY
    obs_c["action_mask"][ACT_CITY_STRIKE] = True
    assert policy.select_action(obs_c) == ACT_CITY_STRIKE

    # 3) Active AI war + combat unit garrisoned on own capital -> FORTIFY to hold +CS
    obs_u = _blank_obs(phase=5)
    obs_u["global"][24] = 1.0 / 7.0
    obs_u["cities_mask"][0] = True
    obs_u["cities"][0, 1] = 1.0  # is_own
    obs_u["cities"][0, 3] = 1.0  # is_capital
    obs_u["cities"][0, 4] = 0.0  # rel_dq = 0 (unit on capital)
    obs_u["cities"][0, 5] = 0.0  # rel_dr = 0
    obs_u["units_mask"][0] = True
    obs_u["units"][0, 0] = 1.0  # active
    obs_u["units"][0, 5] = 1.0  # melee class (index 2+3=5)
    obs_u["units"][0, 11] = 1.0  # full HP
    obs_u["action_mask"][ACT_MOVE_START : ACT_MOVE_START + 6] = True
    obs_u["action_mask"][ACT_FORTIFY] = True
    assert policy.select_action(obs_u) == ACT_FORTIFY

    # 4) CONTRACT v0.2 unit upgrade takes priority before movement
    obs_u["action_mask"][ACT_UNIT_UPGRADE] = True
    assert policy.select_action(obs_u) == ACT_UNIT_UPGRADE


def test_contract_checker_v02_allows_slots_92_to_95_and_checks_v02_metrics() -> None:
    obs = _blank_obs(phase=4)
    obs["action_mask"][93] = True  # DIPLO_DECLARE_WAR_NEAREST
    obs["action_mask"][94] = True  # CITY_RANGED_STRIKE

    assert any("92..95" in e for e in validate_observation(obs, contract_version="0.1"))
    assert validate_observation(obs, contract_version="0.2") == []

    base_metrics = {
        "survived": True,
        "ended_turn": 55,
        "cities_count": 3,
        "total_pop": 10,
        "cumulative_science": 200.0,
        "cumulative_culture": 220.0,
        "cumulative_production": 300.0,
        "cumulative_gold": 400.0,
        "military_strength": 160,
        "units_lost": 1,
        "enemies_killed": 5,
        "camps_cleared": 2,
        "era_score": 18,
        "golden_age_achieved": False,
        "dark_age_triggered": False,
        "captured_enemy_cities": 1,
    }
    info_missing = {
        "turn": 55,
        "decision_phase": 4,
        "turn_ended": False,
        "l2_turn_summary": None,
        "episode_metrics": base_metrics,
        "behavior_descriptor": [0.4, 0.6, 0.25, 0.5],
    }
    assert validate_info(info_missing, episode_done=True, contract_version="0.1") == []
    errs_v02 = validate_info(info_missing, episode_done=True, contract_version="0.2")
    assert any("captured_ai_capitals" in e for e in errs_v02)

    info_v02 = dict(info_missing)
    info_v02["episode_metrics"] = {
        **base_metrics,
        "captured_ai_capitals": 1,
        "wars_declared_by_player": 1,
        "legions_trained": 3,
    }
    assert validate_info(info_v02, episode_done=True, contract_version="0.2") == []
    assert validate_info(info_v02, episode_done=True, contract_version="0.4") == []
    assert validate_info(info_v02, episode_done=True, contract_version="0.6") == []


def test_contract_checker_v06_cities_columns_20_fow() -> None:
    obs = _blank_obs(phase=4)
    obs["action_mask"][0] = True
    obs["cities"] = np.zeros((8, 20), dtype=np.float32)
    obs["cities_mask"][0] = True
    obs["cities"][0, 1] = 1.0  # own city
    obs["cities"][0, 16] = 0.85  # loyalty
    obs["cities"][0, 17] = -0.25  # loyalty_delta
    obs["cities"][0, 18] = 0.4  # amenity_surplus in [-2, 2]
    obs["cities"][0, 19] = 0.6  # own war_weariness in [0, 2]
    obs["cities_mask"][1] = True
    obs["cities"][1, 1] = 0.0  # foreign city
    obs["cities"][1, 19] = 1.0  # public diplo (at war)
    assert validate_observation(obs, contract_version="0.6", cities_columns=20) == []
    # Own amenity_surplus out of [-2.0, 2.0] rejected
    obs["cities"][0, 18] = 2.5
    errs_amen = validate_observation(obs, contract_version="0.6", cities_columns=20)
    assert any("column 18" in e for e in errs_amen)
    obs["cities"][0, 18] = 0.4
    # Own war_weariness out of [0.0, 2.0] rejected
    for bad_ww in (-0.1, 2.1):
        obs["cities"][0, 19] = bad_ww
        errs_ww = validate_observation(obs, contract_version="0.6", cities_columns=20)
        assert any("column 19" in e for e in errs_ww)
    obs["cities"][0, 19] = 0.6
    # Foreign private loyalty/amenity cols 16..18 must stay 0
    obs["cities"][1, 16] = 0.5
    errs = validate_observation(obs, contract_version="0.6", cities_columns=20)
    assert any("columns 16..18" in e for e in errs)
    # Invalid column count rejected
    assert any(
        "Unsupported cities_columns" in e
        for e in validate_observation(obs, contract_version="0.6", cities_columns=18)
    )
