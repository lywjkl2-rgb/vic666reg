"""S30: opt-in ``config["obs_cities_layout"] = "legacy" | "cap_reserve_1"`` (S29 plan B).

Pins that the default / explicit ``"legacy"`` layout leaves observations, ``env.config``, snapshots and
``state_hash()`` byte-identical; that ``"cap_reserve_1"`` writes exactly the S29 layout ``B`` rows
(``sim.obs_audit.layout_cities(city_candidates(env), "B")``) on every decision of a full deity game while every
other obs key, reward, flag and ``state_hash()`` stays equal to legacy; that on the S29 cut seed legacy drops the
nearest known AI capital and ``cap_reserve_1`` keeps it on every decision; that legacy snapshots load both ways
with the same ``state_hash()``; that unknown values raise ``ValueError``; that the ``nearest_14_10 +
cap_reserve_1`` bundle reproduces the S29 expected fingerprints; and that the default deity 90/90 fingerprints are
byte-identical.
"""

from __future__ import annotations

import json
from functools import cache
from typing import Any

import numpy as np
import pytest

from bridge.classic_policy import VICClassicConquestPolicy
from sim.env import OBS_CITIES_LAYOUTS, OBS_UNITS_LAYOUTS, PH_CITY, Civ6EraEnv
from sim.obs_audit import (
    city_candidates,
    layout_cities,
    layout_units,
    stage_fingerprint,
    unit_candidates,
)
from sim.random_agent import VICRandomPolicy
from sim.snapshot_pool import dumps
from tests.sim.deity_fp import DeityFingerprints
from tests.sim.test_s16_medieval_walls_v035 import DEITY_FINGERPRINTS

SEED_CUT = 1_700_021  # S29: deity medieval, 2 known AI capitals on T50, the nearest cut from legacy on 14/34 decisions
BUNDLE_FINGERPRINTS = {  # S29 §4 expected values of nearest_14_10 + cap_reserve_1, now produced by sim/env.py
    "ancient": "c4f8b37074ed2bb6cd5752e8",
    "classical": "a504c9e069b33e570fb9f669",
    "medieval": "2c4bbae21c3eb18ce322b16c",
}
CITIES = ("cities", "cities_mask")


def _env(cities: str = "legacy", *, units: str | None = None, difficulty: str = "deity",
         stage: str = "medieval") -> Civ6EraEnv:
    # S33: the reference env names "legacy" for both layouts (the CONTRACT v0.4 default is now the bundle);
    # ``units=None`` means legacy units, so this file keeps testing the cities layout alone unless asked.
    cfg: dict[str, Any] = {"stage": stage, "difficulty": difficulty, "obs_cities_layout": cities,
                           "obs_units_layout": units or "legacy"}
    return Civ6EraEnv(cfg)


def _obs_bytes(obs: Any, skip: tuple[str, ...] = ()) -> bytes:
    return b"".join(np.ascontiguousarray(obs[k]).tobytes() for k in sorted(obs) if k not in skip)


def _layout_b(env: Civ6EraEnv) -> tuple[np.ndarray, np.ndarray]:
    _chosen, arr, msk = layout_cities(city_candidates(env), "B")
    return arr, msk


@cache
def _late_snapshot() -> str:
    """Deity medieval SEED_CUT played by the conquest baseline (legacy env) to T50: > 8 candidate rows."""
    env = _env()
    pol = VICClassicConquestPolicy().select_action
    obs, _ = env.reset(seed=SEED_CUT)
    while env.world.turn < 50:
        obs, *_ = env.step(int(pol(obs)))
    return dumps(env.export_snapshot())


# ---------------------------------------------------------------- ① legacy byte-identical
@pytest.mark.slow
def test_explicit_legacy_is_byte_identical_and_kept_in_config() -> None:
    # S33 🔄 (was test_legacy_is_the_default_and_byte_identical): "legacy" is no longer the default; an explicit
    # "legacy" (any case) is kept in env.config (S32 §3.3 plan B) and still gives byte-identical legacy envs.
    envs = [_env(), _env("legacy"), _env("LEGACY"), _env("Legacy")]
    for e in envs:
        assert e.obs_cities_layout == "legacy" and e.config["obs_cities_layout"] == "legacy"
    assert all(e.config == envs[0].config for e in envs)
    default = Civ6EraEnv({"stage": "medieval"})
    assert default.obs_cities_layout == "cap_reserve_1" and default.config["obs_cities_layout"] == "cap_reserve_1"
    assert default.config != Civ6EraEnv({"stage": "medieval", "obs_cities_layout": "legacy"}).config
    obs = [e.load_snapshot(json.loads(_late_snapshot()))[0] for e in envs]
    pol = VICClassicConquestPolicy().select_action
    n = 0
    while not envs[0].done and n < 600:
        assert len({_obs_bytes(o) for o in obs}) == 1
        assert len({e.state_hash() for e in envs}) == 1
        _, arr, msk = layout_cities(city_candidates(envs[0]), "A")  # legacy == the S29 comparator's layout A
        assert arr.tobytes() == obs[0]["cities"].tobytes() and msk.tobytes() == obs[0]["cities_mask"].tobytes()
        act = int(pol(obs[0]))
        obs = [e.step(act)[0] for e in envs]
        n += 1
    assert n == 600
    assert len({dumps(e.export_snapshot()) for e in envs}) == 1


# ---------------------------------------------------------------- ② cap_reserve_1 == S29 layout B
def _lockstep(seed: int, cities: str, units: str | None = None) -> dict[str, int]:
    """Play ``seed`` (deity medieval) with the conquest baseline on a legacy env and replay the same actions on a
    ``cities`` (+ ``units``) env, checking every decision."""
    a, b = _env(), _env(cities, units=units)
    oa, _ = a.reset(seed=seed)
    ob, _ = b.reset(seed=seed)
    pol = VICClassicConquestPolicy().select_action
    skip = CITIES + (("units", "units_mask") if units else ())
    st = {"steps": 0, "differ": 0, "over8": 0, "city_phase": 0}
    while not a.done:
        assert a.state_hash() == b.state_hash()
        arr, msk = _layout_b(b)
        assert ob["cities"].tobytes() == arr.tobytes() and ob["cities_mask"].tobytes() == msk.tobytes()
        assert ob["cities"].shape == (8, 16) and ob["cities"].dtype == np.float32 and ob["cities_mask"].dtype == np.bool_
        assert _obs_bytes(ob) == _obs_bytes(b.get_observation())
        assert _obs_bytes(oa, skip) == _obs_bytes(ob, skip)
        if units:
            assert ob["units"].tobytes() == layout_units(unit_candidates(b), "C")[1].tobytes()
        if b.phase == PH_CITY:  # the active city stays row 0
            assert ob["cities"][0, 0] == 1.0 and ob["cities"][0, 4] == 0.0 and ob["cities"][0, 5] == 0.0
            st["city_phase"] += 1
        st["steps"] += 1
        st["differ"] += int(oa["cities"].tobytes() != ob["cities"].tobytes())
        st["over8"] += int(len(city_candidates(b)["rows"]) > 8)
        act = int(pol(oa))
        ra, rb = a.step(act), b.step(act)
        assert ra[1:4] == rb[1:4]  # reward / terminated / truncated
        oa, ob = ra[0], rb[0]
    assert b.done and a.state_hash() == b.state_hash()
    return st


@pytest.mark.slow
def test_cap_reserve_1_writes_layout_b_and_nothing_else_changes() -> None:
    st = _lockstep(SEED_CUT, "cap_reserve_1")
    assert st["steps"] > 1000 and st["over8"] > 0 and 0 < st["differ"] <= st["over8"] and st["city_phase"] > 0


def test_cap_reserve_1_random_game_and_determinism() -> None:
    def run() -> list[bytes]:
        env = _env("cap_reserve_1", difficulty="prince")
        obs, _ = env.reset(seed=3)
        pol = VICRandomPolicy(3).select_action
        out = []
        while not env.done and env.world.turn <= 40:
            arr, msk = _layout_b(env)
            assert obs["cities"].tobytes() == arr.tobytes() and obs["cities_mask"].tobytes() == msk.tobytes()
            out.append(_obs_bytes(obs))
            obs, *_ = env.step(int(pol(obs)))
        return out

    first = run()
    assert len(first) > 200 and first == run()


# ---------------------------------------------------------------- ③ the cut capital survives
def test_cap_reserve_1_keeps_the_nearest_known_capital_legacy_drops() -> None:
    snap = json.loads(_late_snapshot())
    a, b = _env(), _env("cap_reserve_1")
    oa, _ = a.load_snapshot(snap)
    ob, _ = b.load_snapshot(snap)
    pol = VICClassicConquestPolicy().select_action
    n = legacy_in = reserve_in = 0
    while not a.done and a.world.turn <= 50:
        rows = city_candidates(a)["rows"]
        caps = [x for x in rows if x["major_capital"]]
        assert len(caps) == 2
        near = min(caps, key=lambda x: x["d"])  # the nearest known AI capital (S29 audit target)
        f = np.asarray(near["f"], dtype=np.float32).tobytes()
        legacy_in += int(any(oa["cities_mask"][i] and oa["cities"][i].tobytes() == f for i in range(8)))
        reserve_in += int(any(ob["cities_mask"][i] and ob["cities"][i].tobytes() == f for i in range(8)))
        assert ob["cities_mask"].sum() == oa["cities_mask"].sum() == 8
        # own cities are never dropped for the capital (the cut takes the farthest foreign row)
        assert (ob["cities"][:, 1] == 1.0).sum() == (oa["cities"][:, 1] == 1.0).sum() == sum(x["own"] for x in rows)
        act = int(pol(oa))
        oa, ob = a.step(act)[0], b.step(act)[0]
        n += 1
    assert n == 34
    assert legacy_in == n - 14 and reserve_in == n


# ---------------------------------------------------------------- ④ snapshot pools are reusable both ways
@pytest.mark.parametrize("units", [None, "nearest_14_10"])
def test_legacy_snapshots_round_trip_with_the_same_state_hash(units: str | None) -> None:
    frozen = _late_snapshot()
    snap = json.loads(frozen)
    a, b = _env(), _env("cap_reserve_1", units=units)
    oa, _ = a.load_snapshot(snap)
    ob, _ = b.load_snapshot(json.loads(frozen))
    assert dumps(snap) == frozen  # input untouched
    assert a.state_hash() == b.state_hash()
    skip = CITIES + (("units", "units_mask") if units else ())
    assert _obs_bytes(oa, skip) == _obs_bytes(ob, skip)
    arr, msk = _layout_b(b)
    assert ob["cities"].tobytes() == arr.tobytes() and ob["cities_mask"].tobytes() == msk.tobytes()
    assert oa["cities"].tobytes() != ob["cities"].tobytes()  # T50 on SEED_CUT: the reservation is active
    eb = b.export_snapshot()
    assert "obs_cities_layout" not in eb["config"] and "obs_units_layout" not in eb["config"]
    assert dumps(eb) == dumps(a.export_snapshot())  # the opt-in env exports the same snapshot bytes
    c = _env()
    oc, _ = c.load_snapshot(eb)  # and back into a legacy env
    assert c.state_hash() == a.state_hash() and _obs_bytes(oc) == _obs_bytes(oa)
    assert b.config["obs_cities_layout"] == "cap_reserve_1" and b.obs_cities_layout == "cap_reserve_1"


# ---------------------------------------------------------------- ⑤ invalid values
@pytest.mark.parametrize("bad", ["cap_reserve", "cap_reserve_2", "B", "", None, 1, "legacy ", ["legacy"]])
def test_unknown_layout_raises(bad: Any) -> None:
    with pytest.raises(ValueError, match="obs_cities_layout"):
        Civ6EraEnv({"stage": "medieval", "obs_cities_layout": bad})
    assert OBS_CITIES_LAYOUTS == ("legacy", "cap_reserve_1")
    assert OBS_UNITS_LAYOUTS == ("legacy", "nearest_14_10")


def test_layout_works_on_every_stage() -> None:
    for stage in ("ancient", "classical", "medieval"):
        env = _env("Cap_Reserve_1", stage=stage, difficulty="prince")
        obs, _ = env.reset(seed=3)
        assert env.obs_cities_layout == "cap_reserve_1" and obs["cities"].shape == (8, 16)
        ref = _env(stage=stage, difficulty="prince")
        ref.reset(seed=3)
        assert ref.state_hash() == env.state_hash()


# ---------------------------------------------------------------- ⑥ bundle == S29 expected fingerprints
@pytest.mark.slow
def test_bundle_lockstep_with_nearest_14_10() -> None:
    st = _lockstep(SEED_CUT, "cap_reserve_1", units="nearest_14_10")
    assert st["steps"] > 1000 and st["differ"] > 0


@pytest.mark.parametrize("stage", ["ancient", "classical", "medieval"])
@pytest.mark.slow
def test_bundle_fingerprints_match_s29(stage: str) -> None:
    n, _legacy = DEITY_FINGERPRINTS[stage]
    got = stage_fingerprint(stage, n, obs_units_layout="nearest_14_10", obs_cities_layout="cap_reserve_1")
    assert got == BUNDLE_FINGERPRINTS[stage]


# ---------------------------------------------------------------- ⑦ deity 90/90 fingerprints (default legacy)
@pytest.mark.parametrize("stage", ["ancient", "classical", "medieval"])
@pytest.mark.slow
def test_deity_fingerprints_unchanged(stage: str, deity_fp: DeityFingerprints) -> None:
    n, want = DEITY_FINGERPRINTS[stage]
    digest, out = deity_fp.legacy(stage)
    assert len(out) == 2 * n
    assert digest == want
    assert stage_fingerprint(stage, n, obs_cities_layout="legacy") == want
