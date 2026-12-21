"""S28: decision density, high-difficulty ``obs["cities"]`` cut and the v0.4 checklist (read only).

Pins that the S28 diagnostics (``trace_density``, ``cities_cut_scan``, ``stage_fingerprint``, ``baseline_scores``)
are deterministic and leave their inputs untouched; that ``obs_units_layout`` never changes the game (a mask-only
random policy plays the same state hashes on both layouts and ``obs["cities"]`` is identical); that the audit only
grades rows the observation shows (counts never exceed the hidden totals, cities checks only use known capitals);
that ``stage_fingerprint`` reproduces the pinned legacy deity 90/90 fingerprints and the recorded expected
``nearest_14_10`` values; and that the default ``"legacy"`` deity 90/90 fingerprints are byte-identical.
"""

from __future__ import annotations

import json
from functools import cache
from typing import Any

import numpy as np
import pytest

from bridge.classic_policy import VICClassicConquestPolicy
from sim.env import LEGACY_OBS_LAYOUTS, Civ6EraEnv
from sim.obs_audit import (
    baseline_scores,
    cities_cut_scan,
    stage_fingerprint,
    trace_density,
)
from sim.random_agent import VICRandomPolicy
from sim.snapshot_pool import dumps, play_to_capture_countdown
from tests.sim.deity_fp import DeityFingerprints
from tests.sim.test_s16_medieval_walls_v035 import DEITY_FINGERPRINTS

SEED_K1 = 1_400_006  # prince: capital taken on T48 with 31 own units (k=1 snapshot on T47)
NEAREST_FINGERPRINTS = {  # expected v0.4 values if nearest_14_10 became the default (S28 §3, not in effect)
    "ancient": "c4f8b37074ed2bb6cd5752e8",
    "classical": "34ec53fe42008e1e64ff419e",
    "medieval": "7bbac47b306dad7b13e4b4fb",
}


@cache
def _k1() -> tuple[dict[str, Any], tuple[int, int]]:
    env = Civ6EraEnv({"stage": "medieval", "difficulty": "prince", **LEGACY_OBS_LAYOUTS})
    info: dict[str, Any] = {}
    out = play_to_capture_countdown(env, VICClassicConquestPolicy().select_action, SEED_K1, max_turn=79, info=info)
    snap = out[1]
    assert snap is not None
    ct = env.world.cities[info["city_id"]]
    return snap, (int(ct["r"]), int(ct["c"]))


# ---------------------------------------------------------------- ① decision density
def test_trace_density_is_deterministic_and_read_only() -> None:
    snap, tgt = _k1()
    frozen = dumps(snap)
    for lay in ("legacy", "nearest_14_10"):
        for pol in ("conquest", "random"):
            a = trace_density(snap, tgt, difficulty="prince", layout=lay, policy=pol, policy_seed=7)
            b = trace_density(snap, tgt, difficulty="prince", layout=lay, policy=pol, policy_seed=7)
            assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
            assert sum(a["zones"].values()) == a["steps"] == sum(a["target_in_cities"].values())
            assert sum(v for k, v in a["actions"].items()) == sum(v for k, v in a["zones"].items()
                                                                   if k.startswith("unit_"))
            for key, total in a["own_front_rows"].items():
                if key.endswith(":total"):
                    assert a["own_front_rows"][key.replace(":total", ":seen")] <= total
            assert a["turns_elapsed"] <= 4
    assert dumps(snap) == frozen
    cq = trace_density(snap, tgt, difficulty="prince", layout="legacy", policy="conquest")
    assert cq["captured"] and cq["turns_elapsed"] <= 1
    rnd = trace_density(snap, tgt, difficulty="prince", layout="nearest_14_10", policy="random", policy_seed=7)
    assert rnd["steps"] > cq["steps"]  # a policy that does not capture fills the relay limit


def test_layout_never_changes_the_game_or_the_cities_rows() -> None:
    snap, _tgt = _k1()
    a = Civ6EraEnv({"stage": "medieval", "difficulty": "prince", **LEGACY_OBS_LAYOUTS})
    b = Civ6EraEnv({"stage": "medieval", "difficulty": "prince", "obs_units_layout": "nearest_14_10",
                    "obs_cities_layout": "legacy"})
    oa, _ = a.load_snapshot(snap)
    ob, _ = b.load_snapshot(snap)
    pa, pb = VICRandomPolicy(3).select_action, VICRandomPolicy(3).select_action
    for _ in range(150):
        assert a.state_hash() == b.state_hash()
        for k in ("cities", "cities_mask", "local_map", "global", "tech_civic", "action_mask"):
            assert np.array_equal(oa[k], ob[k]), k
        x, y = int(pa(oa)), int(pb(ob))
        assert x == y  # mask-only policy: same action on both layouts
        oa, *_ = a.step(x)
        ob, *_ = b.step(y)
        if a.done:
            break


# ---------------------------------------------------------------- ② obs["cities"] cut scan
def test_cities_cut_scan_is_deterministic_and_counts_known_capitals_only() -> None:
    r1 = cities_cut_scan(1_700_008, difficulty="deity", t_from=50, t_to=53)
    r2 = cities_cut_scan(1_700_008, difficulty="deity", t_from=50, t_to=53)
    assert r1 == r2 and r1["steps"] > 0
    assert r1.get("capitals_in", 0) <= r1.get("capitals", 0)
    assert r1.get("nearest_in", 0) <= r1.get("steps_with_capital", 0) <= r1["steps"]
    assert r1.get("steps_over8", 0) <= r1["steps"] and r1["max_candidates"] >= 1


# ---------------------------------------------------------------- ③ v0.4 checklist
@pytest.mark.slow
def test_stage_fingerprint_reproduces_legacy_and_records_nearest_ancient() -> None:
    n, want = DEITY_FINGERPRINTS["ancient"]
    assert stage_fingerprint("ancient", n) == want
    assert stage_fingerprint("ancient", n, obs_units_layout="nearest_14_10") == NEAREST_FINGERPRINTS["ancient"]


def test_baseline_scores_are_deterministic() -> None:
    a = baseline_scores(difficulty="prince", seeds=[0, 1], obs_units_layout="nearest_14_10")
    b = baseline_scores(difficulty="prince", seeds=[0, 1], obs_units_layout="nearest_14_10")
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert set(a) == {"classic", "conquest"} and a["classic"]["n"] == 2
    # S33 🔄: the CONTRACT v0.4 default is the bundle (was "legacy"); the audit above names its layouts explicitly
    assert Civ6EraEnv({"stage": "medieval"}).obs_units_layout == "nearest_14_10"


# ---------------------------------------------------------------- ④ deity 90/90 fingerprints (default legacy)
@pytest.mark.parametrize("stage", ["ancient", "classical", "medieval"])
@pytest.mark.slow
def test_deity_fingerprints_unchanged(stage: str, deity_fp: DeityFingerprints) -> None:
    n, want = DEITY_FINGERPRINTS[stage]
    digest, out = deity_fp.legacy(stage)
    assert len(out) == 2 * n
    assert digest == want
