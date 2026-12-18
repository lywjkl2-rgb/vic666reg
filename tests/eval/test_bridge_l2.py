"""L1 unit tests for bridge.idle_importer, bridge.l2_calibrator, and bridge.classic_policy."""

from __future__ import annotations

import numpy as np
import pytest

from bridge.classic_policy import (
    ACT_CITY_BUY_START,
    ACT_CITY_PROD_START,
    ACT_IMPROVE,
    ACT_MOVE_START,
    ACT_PASS,
    ACT_SETTLE,
    ACT_TECH_START,
    VICClassicPolicy,
)
from bridge.idle_importer import parse_idle_stream_lines, validate_no_forbidden_keys
from bridge.l2_calibrator import (
    STATUS_CHECK,
    STATUS_FAIL,
    STATUS_INTENDED,
    STATUS_PASS,
    STATUS_UNOBSERVED,
    calibrate_trajectories,
)


def test_parse_idle_stream_filters_free_cities_and_preserves_unobserved() -> None:
    lines = [
        "VIC666Collector: vic666 collector loaded (C01 v0.1)",
        'VIC666Collector: VIC666|{"v":1,"kind":"turn_start","turn":1,"cities":0}',
        'VIC666Collector: VIC666|{"v":1,"kind":"turn_start","turn":2,"cities":1}',
        'VIC666Collector: VIC666S|{"v":2,"turn":2,"visible":12,"revealed":22,"sites":[],"lands":[],"points":[[5,6,"camp",4]],"hint":null,"contacts":[[1,"major","그리스"],[2,"major","자유 도시"],[10,"minor","모헨조다로"]]}',
        'VIC666Journal: VIC666J|{"v":1,"turn":2,"kind":"yield_snapshot","total_pop":1,"culture_pt":2.3,"science_pt":2.5}',
        'VIC666Journal: VIC666J|{"v":1,"turn":5,"kind":"tech_completed","name":"축산"}',
    ]
    parsed = parse_idle_stream_lines(lines)
    assert [r["turn"] for r in parsed] == [1, 2, 5]

    t2 = parsed[1]
    assert t2["cities_count"] == 1
    assert t2["explored_tiles"] == 22
    assert t2["known_civs"] == 1  # Free Cities excluded (R008 fix)
    assert t2["known_city_states"] == 1
    assert t2["barb_camps_seen"] == 1
    assert t2["culture_pt"] == pytest.approx(2.3)
    assert t2["gold"] is None  # Unobserved stays None, never fabricated as 0
    assert parsed[2]["techs_completed"] == 1


def test_forbidden_private_key_rejected() -> None:
    with pytest.raises(ValueError, match="Forbidden non-public field"):
        validate_no_forbidden_keys({"turn": 1, "nested": {"map_seed": 12345}})

    bad_stream = ['VIC666|{"v":1,"kind":"turn_start","turn":1,"cities":1,"fog_unit_positions":[]}']
    with pytest.raises(ValueError, match="Forbidden non-public field"):
        parse_idle_stream_lines(bad_stream)


def test_l2_calibrator_pass_fail_unobserved_and_rome_monument_invariant() -> None:
    real = [
        {"turn": 1, "cities_count": 1, "culture_pt": 2.3, "science_pt": 2.5, "explored_tiles": 18},
        {"turn": 5, "cities_count": 1, "culture_pt": 2.6, "science_pt": 3.0, "explored_tiles": 42},
    ]
    sim_ok = [
        {"turn": 1, "cities_count": 1, "culture_pt": 2.3, "science_pt": 2.7, "explored_tiles": 20},
        {"turn": 5, "cities_count": 1, "culture_pt": 2.6, "science_pt": 3.1, "explored_tiles": 45},
    ]
    rep = calibrate_trajectories(sim_ok, real, check_rome_monument=True)
    assert rep.overall_status == STATUS_PASS
    assert rep.aligned_turns == [1, 5]
    by_metric = {m.metric: m for m in rep.metrics}
    assert by_metric["cities_count"].status == STATUS_PASS
    assert by_metric["gold"].status == STATUS_UNOBSERVED
    assert "L2 Sim-to-Real Calibration Report" in rep.to_markdown()

    # Rome free Monument missing -> culture_pt = 1.3 < 2.0 * 1 -> invariant FAIL
    sim_missing_monument = [
        {"turn": 1, "cities_count": 1, "culture_pt": 1.3, "science_pt": 2.5, "explored_tiles": 18},
    ]
    rep_bad = calibrate_trajectories(sim_missing_monument, real, check_rome_monument=True)
    assert rep_bad.overall_status == STATUS_FAIL
    assert any("기념비" in inv.name and inv.status == STATUS_FAIL for inv in rep_bad.invariants)

    # Borderline drift -> STATUS_CHECK, overridden with intended_changes -> STATUS_INTENDED
    sim_drift = [
        {"turn": 1, "cities_count": 1, "culture_pt": 4.8, "science_pt": 2.5, "explored_tiles": 18},
    ]
    rep_check = calibrate_trajectories(sim_drift, real, check_rome_monument=True)
    assert rep_check.overall_status == STATUS_CHECK
    rep_intended = calibrate_trajectories(
        sim_drift,
        real,
        intended_changes={"culture_pt": "문화 산출 모델 의도적 변경"},
        check_rome_monument=True,
    )
    assert {m.metric: m.status for m in rep_intended.metrics}["culture_pt"] == STATUS_INTENDED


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


def test_vic_classic_policy_obeys_mask_and_g10_barb_response() -> None:
    policy = VICClassicPolicy()

    # 1) Tech phase picks Animal Husbandry (offset 1) over Pottery (offset 0)
    obs = _blank_obs(phase=0)
    obs["action_mask"][ACT_TECH_START + 0] = True
    obs["action_mask"][ACT_TECH_START + 1] = True
    assert policy.select_action(obs) == ACT_TECH_START + 1

    # 2) Unit phase: Settler settles immediately on T1
    obs_u = _blank_obs(phase=5)
    obs_u["action_mask"][ACT_SETTLE] = True
    obs_u["action_mask"][ACT_MOVE_START : ACT_MOVE_START + 6] = True
    assert policy.select_action(obs_u) == ACT_SETTLE

    # 3) Unit phase: Builder prefers permanent improvement over chop
    obs_b = _blank_obs(phase=5)
    obs_b["units_mask"][0] = True
    obs_b["units"][0, 0] = 1.0  # active
    obs_b["units"][0, 3] = 1.0  # builder class
    obs_b["action_mask"][ACT_IMPROVE] = True
    obs_b["action_mask"][ACT_IMPROVE + 1] = True  # chop
    assert policy.select_action(obs_b) == ACT_IMPROVE

    # 4) City phase with nearby barbarian camp triggers emergency Slinger buy/prod
    obs_c = _blank_obs(phase=4)
    obs_c["local_map"][8, 10, 0] = 1.0   # explored
    obs_c["local_map"][8, 10, 13] = 1.0  # barb_camp at dist=2 <= 6
    obs_c["action_mask"][ACT_CITY_PROD_START + 0] = True  # Scout
    obs_c["action_mask"][ACT_CITY_BUY_START + 2] = True   # Emergency Slinger gold buy
    assert policy.select_action(obs_c) == ACT_CITY_BUY_START + 2

    # 5) Fallback safety when only PASS is legal
    obs_p = _blank_obs(phase=4)
    obs_p["action_mask"][ACT_PASS] = True
    assert policy.select_action(obs_p) == ACT_PASS
