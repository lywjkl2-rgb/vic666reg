"""S26: counterfactual ``obs["units"]`` slot layouts for a CONTRACT v0.4 decision (diagnostic only).

Pins that the S26 comparator rebuilds layout ``A`` byte-identically to ``Civ6EraEnv._obs_units`` (contract
v0.3.5) on every replayed step; that layouts ``B`` (16 + 8) and ``C`` (14 + 10) use exactly the same public rows
(own units + units on visible tiles), keep the shape ``(24, 16)``, put the active unit first and follow the quota /
refill rule; that on a 24+ own-unit capture (seed 1,400,006) ``B`` / ``C`` list the enemy units next to the
target that ``A`` drops; that the comparator is read only and deterministic; and that the deity 90/90
fingerprints are byte-identical (``sim/env.py`` is untouched).
"""

from __future__ import annotations

import copy
import json
from functools import cache
from typing import Any

import numpy as np
import pytest

from bridge.classic_policy import VICClassicConquestPolicy
from sim.env import LEGACY_OBS_LAYOUTS, PH_UNIT, Civ6EraEnv
from sim.hexgrid import hex_dist
from sim.obs_audit import (
    UNIT_LAYOUTS,
    compare_layouts,
    format_slot_table,
    layout_units,
    main,
    trace_capture_window,
    trace_turn_from_snapshot,
)
from sim.snapshot_pool import play_to_siege_contact
from tests.sim.deity_fp import DeityFingerprints
from tests.sim.test_s16_medieval_walls_v035 import DEITY_FINGERPRINTS

SEED_CLEAN = 1_400_003  # prince k=1: 9 own units at the capture
SEED_FULL = 1_400_006  # prince k=1: 31 own units at the capture, 2 enemies next to the target cut by layout A
SEED_DEITY = 1_700_362  # deity: first public assembly on T65 (medieval walls)


@cache
def _trace(seed: int) -> dict[str, Any]:
    tr = trace_capture_window(seed)
    assert tr is not None
    return tr


def _tgt(tr: dict[str, Any]) -> tuple[int, int]:
    _o, r, c, _hp = tr["steps"][-1]["cities"][tr["city_id"]]
    return r, c


def _cands(n_own: int, n_for: int, active: int = 0) -> dict[str, Any]:
    row = np.zeros(16, dtype=np.float32)
    own = [(i, 0, i, 2 * (n_own - i), row) for i in range(n_own)]  # higher id = nearer
    foreign = [(100 + j, 5, j, 2 * j + 1, row) for j in range(n_for)]
    return {"active": active, "centre": (0, 0), "own": own, "foreign": foreign}


# ---------------------------------------------------------------- ① A == env, public rows, 24 slots
@pytest.mark.parametrize("seed", [SEED_CLEAN, SEED_FULL])
def test_layout_a_rebuilds_the_env_units_and_b_c_use_the_same_public_rows(seed: int) -> None:
    tr = _trace(seed)
    for s in tr["steps"]:
        cands = s["unit_cands"]
        uids, arr, msk = layout_units(cands, "A")
        assert np.array_equal(arr, s["obs"]["units"]) and np.array_equal(msk, s["obs"]["units_mask"])
        rows = {x[0]: x[4] for x in cands["own"] + cands["foreign"]}
        vis = {uid for uid, _o, _r, _c in s["foreign_visible"]}
        assert {x[0] for x in cands["foreign"]} == vis  # foreign rows = units on visible tiles only
        for lay in ("B", "C"):
            u2, a2, m2 = layout_units(cands, lay)
            assert a2.shape == (24, 16) and a2.dtype == np.float32 and m2.shape == (24,)
            assert len(u2) == len(set(u2)) == int(m2.sum()) == min(24, len(rows))
            assert set(u2) <= set(rows)
            for i, uid in enumerate(u2):
                assert np.array_equal(a2[i], rows[uid])
            assert not a2[len(u2):].any()
            if s["phase"] == PH_UNIT:
                assert u2[0] == uids[0] == cands["active"] and a2[0, 0] == 1.0
            assert layout_units(cands, lay)[0] == u2  # deterministic
    with pytest.raises(ValueError, match="unknown layout"):
        layout_units(tr["steps"][0]["unit_cands"], "D")


def test_quota_and_refill_rule() -> None:
    assert UNIT_LAYOUTS == {"A": None, "B": 8, "C": 10}
    for (n_own, n_for), want in {(31, 3): {"A": (24, 0), "B": (21, 3), "C": (21, 3)},
                                 (31, 12): {"A": (24, 0), "B": (16, 8), "C": (14, 10)},
                                 (5, 30): {"A": (5, 19), "B": (5, 19), "C": (5, 19)},
                                 (10, 4): {"A": (10, 4), "B": (10, 4), "C": (10, 4)}}.items():
        c = _cands(n_own, n_for)
        for lay, (wo, wf) in want.items():
            uids = layout_units(c, lay)[0]
            assert (sum(u < 100 for u in uids), sum(u >= 100 for u in uids)) == (wo, wf), (n_own, n_for, lay)
    uids = layout_units(_cands(31, 12, active=3), "B")[0]
    assert uids[0] == 3 and uids[1:16] == list(range(30, 15, -1))  # active, then nearest own (ties by id)
    assert uids[16:] == list(range(100, 108))  # nearest visible foreign
    assert layout_units(_cands(31, 12, active=3), "A")[0][:4] == [3, 0, 1, 2]  # contract order: active, by id


# ---------------------------------------------------------------- ② 24+ own units: B / C keep the enemies near the target
def test_reserved_slots_list_the_enemies_next_to_the_target() -> None:
    tr = _trace(SEED_FULL)
    cap = tr["steps"][-1]
    tr_, tc = _tgt(tr)
    cands = cap["unit_cands"]
    assert len(cands["own"]) == 31
    near = {x[0] for x in cands["foreign"] if hex_dist(x[1] - tr_, x[2] - tc) <= 1}
    assert len(near) == 2
    assert not near & set(layout_units(cands, "A")[0])
    for lay in ("B", "C"):
        assert near <= set(layout_units(cands, lay)[0])
    cmp_ = compare_layouts(tr["steps"], (tr_, tc))
    assert cmp_["a_matches_env"] == cmp_["steps"] == len(tr["steps"])
    lay = cmp_["layouts"]
    assert lay["A"]["capture"]["enemy_in"] < lay["B"]["capture"]["enemy_in"] == lay["B"]["capture"]["enemy_vis"]
    assert lay["C"]["capture"]["enemy_in"] == lay["C"]["capture"]["enemy_vis"]
    assert lay["B"]["capture"]["own_front_in"] == lay["B"]["capture"]["own_front"]  # nearest own also kept


# ---------------------------------------------------------------- ③ read only / deterministic
def test_comparator_is_read_only_and_deterministic() -> None:
    tr = _trace(SEED_FULL)
    frozen = copy.deepcopy(tr["steps"])
    a = compare_layouts(tr["steps"], _tgt(tr))
    b = compare_layouts(trace_capture_window(SEED_FULL)["steps"], _tgt(tr))  # type: ignore[index]
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    for s0, s1 in zip(frozen, tr["steps"], strict=True):
        assert all(np.array_equal(s0["obs"][k], s1["obs"][k]) for k in s0["obs"])
        assert s0["unit_cands"]["active"] == s1["unit_cands"]["active"]


def test_assembly_turn_trace_matches_the_env_on_deity() -> None:
    env = Civ6EraEnv({"stage": "medieval", "difficulty": "deity", **LEGACY_OBS_LAYOUTS})
    snap = play_to_siege_contact(env, VICClassicConquestPolicy().select_action, SEED_DEITY, max_turn=79,
                                 min_units=4, max_dist=2)
    assert snap is not None
    frozen = json.dumps(snap, sort_keys=True)
    steps = trace_turn_from_snapshot(snap, difficulty="deity")
    assert json.dumps(snap, sort_keys=True) == frozen
    assert steps and {s["turn"] for s in steps} == {snap["turn"]}
    obs, _ = env.load_snapshot(dict(snap))
    assert all(np.array_equal(obs[k], steps[0]["obs"][k]) for k in obs)
    for s in steps:
        assert np.array_equal(layout_units(s["unit_cands"], "A")[1], s["obs"]["units"])


def test_slot_compare_cli(tmp_path: Any, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "slots.json"
    assert main(["--slot-compare", "k1", "--n", "1", "--seed-start", str(SEED_FULL), "--max-seeds", "1",
                 "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert text.startswith("seeds: 1 / 1 tried, A == env obs on ")
    assert "| 단계 | 지표 | A (현행) | B (16+8) | C (14+10) |" in text
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["diagnostic_only"] is True and data["seeds"] == [SEED_FULL]
    assert data["total"]["a_matches_env"] == data["total"]["steps"]
    assert "| capture |" in format_slot_table(data)


# ---------------------------------------------------------------- ④ deity 90/90 fingerprints
@pytest.mark.parametrize("stage", ["ancient", "classical", "medieval"])
@pytest.mark.slow
def test_deity_fingerprints_unchanged(stage: str, deity_fp: DeityFingerprints) -> None:
    n, want = DEITY_FINGERPRINTS[stage]
    digest, out = deity_fp.legacy(stage)
    assert len(out) == 2 * n
    assert digest == want
