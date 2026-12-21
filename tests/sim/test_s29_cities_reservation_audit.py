"""S29: counterfactual ``obs["cities"]`` capital-row reservation audit (read only).

Pins that layout A of ``sim.obs_audit.layout_cities`` is byte-identical to the real ``env.get_observation()``
``cities`` / ``cities_mask`` (late-game conquest scan, a random T1 game with city-phase decisions and a contact
relay replay); that layouts B / C (``cap_reserve_1`` / ``cap_reserve_2``) keep ``shape=(8, 16)``, only ever emit
rows built from the player's own cities and ``world.known_cities`` memory, never move the active city off row 0
and ignore hidden state; that on a deity seed where the nearest known AI capital is cut from layout A, B and C
keep it on every decision (C keeps both known capitals); that the audit never changes the game; and that the
default ``"legacy"`` env and the deity 90/90 fingerprints are untouched.
"""

from __future__ import annotations

from collections import Counter
from functools import cache
from typing import Any

import numpy as np
import pytest

from sim.env import LEGACY_OBS_LAYOUTS, PH_CITY, Civ6EraEnv
from sim.obs_audit import (
    CITY_RESERVE,
    CitiesLayoutEnv,
    cities_reserve_scan,
    cities_reserve_step,
    cities_reserve_trace,
    city_candidates,
    collect_contact_pool,
    layout_cities,
    stage_fingerprint,
    summarize_reserve,
)
from sim.random_agent import VICRandomPolicy
from sim.world import PLAYER
from tests.sim.deity_fp import DeityFingerprints
from tests.sim.test_s16_medieval_walls_v035 import DEITY_FINGERPRINTS

BUNDLE_FINGERPRINTS = {  # S29 §4: expected deity 90/90 values of nearest_14_10 + cap_reserve_1 (B) / _2 (C), not in effect
    "ancient": {"B": "c4f8b37074ed2bb6cd5752e8", "C": "c4f8b37074ed2bb6cd5752e8"},  # == S28 nearest (no change)
    "classical": {"B": "a504c9e069b33e570fb9f669", "C": "35ce98d4117b94c00d466cac"},
    "medieval": {"B": "2c4bbae21c3eb18ce322b16c", "C": "875305767e4b62e024b63339"},
}
SEED_CUT = 1_700_021  # deity: 2 known AI capitals on T50, the nearest one cut from layout A on 14/34 decisions


@cache
def _cut_scan() -> dict[str, Any]:
    return cities_reserve_scan(SEED_CUT, difficulty="deity", t_from=50, t_to=50)


# ---------------------------------------------------------------- ① layout A == the real observation
def test_layout_a_matches_env_obs_late_scan() -> None:
    r = _cut_scan()
    assert r["steps"] == 34 and r["a_match"] == r["steps"]
    assert r["over8"] == r["steps"]  # every decision has more than 8 candidate rows


def test_layout_a_matches_env_obs_random_game_with_city_phase() -> None:
    env = Civ6EraEnv({"stage": "medieval", "difficulty": "prince", **LEGACY_OBS_LAYOUTS})
    obs, _ = env.reset(seed=3)
    pol = VICRandomPolicy(3).select_action
    n = city = 0
    while not env.done and env.world.turn <= 40:
        _, arr, msk = layout_cities(city_candidates(env), "A")
        assert arr.tobytes() == obs["cities"].tobytes() and msk.tobytes() == obs["cities_mask"].tobytes()
        city += int(env.phase == PH_CITY)
        n += 1
        obs, *_ = env.step(int(pol(obs)))
    assert n > 200 and city > 0


@cache
def _deity_contact() -> tuple[dict[str, Any], int]:
    items = collect_contact_pool("contact", difficulty="deity", n=1)
    assert len(items) == 1
    return items[0]


def test_layout_a_matches_env_obs_relay_trace() -> None:
    snap, tgt = _deity_contact()
    r = cities_reserve_trace(snap, tgt, difficulty="deity", policy="random")
    assert r["all|steps"] > 0 and r["all|a_match"] == r["all|steps"]
    assert r["all|with_target"] <= r["all|steps"]
    zones = sum(v for k, v in r.items() if k.endswith("|steps") and not k.startswith("all|"))
    assert zones == r["all|steps"]


# ---------------------------------------------------------------- ② B / C: public inputs only, shape (8, 16)
def _late_env() -> Civ6EraEnv:
    from bridge.classic_policy import VICClassicConquestPolicy

    env = Civ6EraEnv({"stage": "medieval", "difficulty": "deity", **LEGACY_OBS_LAYOUTS})
    pol = VICClassicConquestPolicy().select_action
    obs, _ = env.reset(seed=SEED_CUT)
    while env.world.turn < 50:
        obs, *_ = env.step(int(pol(obs)))
    return env


def test_reserve_layouts_use_public_rows_only() -> None:
    env = _late_env()
    w = env.world
    h0 = env.state_hash()
    cands = city_candidates(env)
    rows = cands["rows"]
    assert len(rows) > 8
    for x in rows:
        if x["own"]:
            assert w.cities[x["cid"]]["owner"] == PLAYER
        else:
            assert x["cid"] in w.known_cities and not x["active"]
            assert x["f"][10:] == [0.0] * 6  # private yields / production never exposed
    feats = {np.asarray(x["f"], dtype=np.float32).tobytes() for x in rows}
    for lay in CITY_RESERVE:
        chosen, arr, msk = layout_cities(cands, lay)
        assert arr.shape == (8, 16) and arr.dtype == np.float32 and msk.shape == (8,) and msk.dtype == np.bool_
        assert msk.sum() == len(chosen) == 8 and chosen == sorted(chosen)
        assert all(arr[i].tobytes() in feats for i in range(8))
        caps = [i for i in chosen if rows[i]["major_capital"]]
        assert len(caps) >= min(CITY_RESERVE[lay], sum(x["major_capital"] for x in rows))
    assert env.state_hash() == h0  # read only

    # hidden state does not move a single byte: true foreign HP / pop and unmet cities are never read
    before = {lay: layout_cities(city_candidates(env), lay)[1].tobytes() for lay in CITY_RESERVE}
    for ct in w.cities.values():
        if ct["owner"] != PLAYER:
            ct["pop"] += 7
            ct["hp"] = 1
    after = {lay: layout_cities(city_candidates(env), lay)[1].tobytes() for lay in CITY_RESERVE}
    assert before == after


def test_reserve_ignores_forgotten_capitals_and_unknown_layout() -> None:
    env = _late_env()
    w = env.world
    for cid in [c for c, kc in w.known_cities.items() if kc["capital"] and kc["owner"] != PLAYER]:
        del w.known_cities[cid]
    cands = city_candidates(env)
    assert not any(x["major_capital"] for x in cands["rows"])
    a = layout_cities(cands, "A")
    for lay in ("B", "C"):  # no known capital -> the reserved rows fall back to the legacy order
        b = layout_cities(cands, lay)
        assert b[0] == a[0] and b[1].tobytes() == a[1].tobytes()
    with pytest.raises(ValueError):
        layout_cities(cands, "D")


def test_short_candidate_lists_are_identical_across_layouts() -> None:
    env = Civ6EraEnv({"stage": "medieval", "difficulty": "prince", **LEGACY_OBS_LAYOUTS})
    env.reset(seed=0)
    cands = city_candidates(env)
    assert len(cands["rows"]) <= 8
    outs = {lay: layout_cities(cands, lay)[1].tobytes() for lay in CITY_RESERVE}
    assert len(set(outs.values())) == 1


# ---------------------------------------------------------------- ③ the far capital survives under B / C
def test_reserve_keeps_the_cut_capital() -> None:
    s = summarize_reserve(_cut_scan())
    assert s["with_capital"] == 34
    assert s["A"]["nearest_in"] < 1.0 and s["A"]["nearest_out"] == 14
    assert s["B"]["nearest_in"] == 1.0 and s["C"]["nearest_in"] == 1.0
    assert s["C"]["capitals_in"] == 1.0 and s["A"]["capitals_in"] < s["B"]["capitals_in"] <= 1.0
    for lay in CITY_RESERVE:
        assert s[lay]["own_in"] == 1.0 and s[lay]["own_dropped_n"] == 0 and s[lay]["active_kept"] == 1.0


def test_step_counter_is_deterministic() -> None:
    env = _late_env()
    obs = env.get_observation()
    a: Counter[str] = Counter()
    b: Counter[str] = Counter()
    cities_reserve_step(env, obs, out=a)
    cities_reserve_step(env, obs, out=b)
    assert a == b and a["a_match"] == 1


# ---------------------------------------------------------------- audit-only env (expected bundle fingerprints)
@pytest.mark.slow
def test_cities_layout_env_changes_only_the_cities_rows() -> None:
    base = Civ6EraEnv({"stage": "medieval", "difficulty": "deity", **LEGACY_OBS_LAYOUTS})
    envs = {lay: CitiesLayoutEnv({"stage": "medieval", "difficulty": "deity"}, cities_layout=lay)
            for lay in CITY_RESERVE}
    snap = _late_env().export_snapshot()  # deity T50: more than 8 candidate rows, the nearest capital cut in A
    ob, _ = base.load_snapshot(snap)
    obs = {lay: e.load_snapshot(snap)[0] for lay, e in envs.items()}
    pol = VICRandomPolicy(5).select_action
    differ: Counter[str] = Counter()
    for _ in range(300):
        for lay, e in envs.items():
            assert e.state_hash() == base.state_hash()
            for k in ob:
                if k not in ("cities", "cities_mask") or lay == "A":
                    assert np.array_equal(obs[lay][k], ob[k]), (lay, k)
            _, arr, msk = layout_cities(city_candidates(e), lay)
            assert arr.tobytes() == obs[lay]["cities"].tobytes() and msk.tobytes() == obs[lay]["cities_mask"].tobytes()
            differ[lay] += int(obs[lay]["cities"].tobytes() != ob["cities"].tobytes())
        a = int(pol(ob))
        ob, *_ = base.step(a)
        obs = {lay: e.step(a)[0] for lay, e in envs.items()}
        if base.done:
            break
    assert differ["A"] == 0 and 0 < differ["B"] <= differ["C"]
    with pytest.raises(ValueError):
        CitiesLayoutEnv({"stage": "medieval"}, cities_layout="D")


@pytest.mark.slow
def test_bundle_fingerprint_ancient_is_unchanged() -> None:
    n, want = DEITY_FINGERPRINTS["ancient"]
    assert stage_fingerprint("ancient", n, cities_layout="B") == want
    assert stage_fingerprint("ancient", n, obs_units_layout="nearest_14_10", cities_layout="B") == \
        BUNDLE_FINGERPRINTS["ancient"]["B"]


# ---------------------------------------------------------------- ④ default (S33: v0.4 bundle) + deity 90/90
def test_default_layout_is_the_v04_bundle() -> None:
    # S33 🔄 (was test_default_layout_is_legacy): the CONTRACT v0.4 default is the bundle; legacy is explicit.
    env = Civ6EraEnv({"stage": "medieval"})
    assert (env.obs_units_layout, env.obs_cities_layout) == ("nearest_14_10", "cap_reserve_1")


@pytest.mark.parametrize("stage", ["ancient", "classical", "medieval"])
@pytest.mark.slow
def test_deity_fingerprints_unchanged(stage: str, deity_fp: DeityFingerprints) -> None:
    n, want = DEITY_FINGERPRINTS[stage]
    digest, out = deity_fp.legacy(stage)
    assert len(out) == 2 * n
    assert digest == want
