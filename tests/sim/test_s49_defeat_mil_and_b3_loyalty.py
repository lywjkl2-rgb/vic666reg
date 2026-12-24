"""S49: ``defeat_mil`` (S48 report §3, option 1) and the ``b3`` step of S45 §5.1 -- ``obs_cities_columns=20`` and
``loyalty``.

Everything is off by default and then without a trace: the deity 90/90 fingerprints and the pinned v0.6a / b1 / b2
games are unchanged.
"""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any

import numpy as np
import pytest

from bridge.classic_policy import VICClassicConquestPolicy
from sim.env import (
    A_DECLARE_WAR,
    A_PEACE,
    A_PRODUCE,
    CONTRACT_VERSION_V06,
    OBS_SPEC,
    PH_CITY,
    V06_DEFAULTS,
    Civ6EraEnv,
    obs_spec,
)
from sim.obs_audit import city_candidates, layout_cities
from sim.random_agent import VICRandomPolicy
from sim.rules import load_rules
from sim.snapshot_pool import SnapshotPool
from sim.world import PLAYER, World
from tests.sim.deity_fp import DeityFingerprints
from tests.sim.test_s16_medieval_walls_v035 import DEITY_FINGERPRINTS
from tests.sim.test_s33_v04_default_bundle import DEFAULT_FINGERPRINTS
from tests.sim.test_s44_v06a_optin import _add_city, _capital, _start
from tests.sim.test_s47_v06b_b1 import (
    EDGE,
    ROME,
    V06A,
    V06A_DIGESTS,
    _digest,
    _game,
    _raze_all,
    _same,
    _view,
)
from tests.sim.test_s48_v06b_b2 import B1_DIGESTS, COOLDOWN, PEACE, TRUCE, _war

LOYAL: dict[str, Any] = {"loyalty": True}
WIDE: dict[str, Any] = {"obs_cities_columns": 20}
OFF: dict[str, Any] = {"loyalty": False, "obs_cities_columns": 16}
ALL_ON: dict[str, Any] = {**V06A, **EDGE, **ROME, **PEACE, **LOYAL, **WIDE}
B2_DIGESTS = {  # pinned from ``main`` f977d84 (before S49)
    "prince": "454ec04f7a1b84e380297e3350a148cea6add27a0c18de5d6d1d9dbafd83eadb",
    "deity": "078f880b357c474b6461f42a14677da40b10a931dbb1bf236a545fc4b8a740d1",
}


# ---------------------------------------------------------------- ① off = main
@pytest.mark.slow
@pytest.mark.parametrize("stage", ["ancient", "classical", "medieval"])
def test_deity_fingerprints_unchanged(stage: str, deity_fp: DeityFingerprints) -> None:
    assert deity_fp.legacy(stage)[0] == DEITY_FINGERPRINTS[stage][1]
    assert deity_fp.bundle(stage) == DEFAULT_FINGERPRINTS[stage]


@pytest.mark.slow
@pytest.mark.parametrize("difficulty", ["prince", "deity"])
@pytest.mark.parametrize("step", ["v06a", "b1", "b2"])
def test_v06a_b1_and_b2_games_unchanged(step: str, difficulty: str) -> None:
    opts: dict[str, Any] = {} if step == "v06a" else {**EDGE, **ROME}
    cfg = {**V06A, "difficulty": difficulty, **opts, **OFF}
    if step != "b2":
        want = V06A_DIGESTS if step == "v06a" else B1_DIGESTS
        assert _digest({**cfg, "peace_treaty": False}) == want[difficulty]
        return
    # with peace_treaty on the new state key is the only difference
    h = hashlib.sha256()
    for seed in range(8):
        env, reward = _game({**cfg, **PEACE}, seed)
        for pl in env.world.players:
            pl.pop("defeat_mil", None)
        h.update(f"{env.state_hash()}{reward!r}".encode())
    assert h.hexdigest() == B2_DIGESTS[difficulty]


@pytest.mark.parametrize(
    "base", [{"stage": "medieval"}, V06A, {**V06A, **EDGE, **PEACE}]
)
def test_off_leaves_no_trace(base: dict[str, Any]) -> None:
    snaps = []
    for cfg in (base, {**base, **OFF}):
        env = Civ6EraEnv(cfg)
        obs, _ = env.reset(seed=1)
        assert not {"loyalty", "obs_cities_columns"} & set(env.config)
        assert "loyalty" not in env.v06
        assert obs["cities"].shape == (8, 16) and env.observation_space == OBS_SPEC
        assert not any(k.startswith("loyalty") for k in env.episode_metrics())
        snaps.append(json.dumps(env.export_snapshot()))
    assert snaps[0] == snaps[1]
    assert not any(
        s in snaps[0]
        for s in ("loyalty", "occupied", "defeat_mil", "obs_cities_columns")
    )


def test_options_are_validated_and_tagged() -> None:
    for bad in (1, "true", None):
        with pytest.raises(ValueError, match="must be a bool"):
            Civ6EraEnv({"stage": "medieval", "loyalty": bad})
    with pytest.raises(ValueError, match="needs stage"):
        Civ6EraEnv({"stage": "ancient", **LOYAL})
    for bad in (17, 0, True, "20", None, 20.0):
        with pytest.raises(ValueError, match="obs_cities_columns"):
            Civ6EraEnv({"obs_cities_columns": bad})
    env = Civ6EraEnv({"stage": "medieval", **LOYAL})
    env.reset(seed=0)
    snap = env.export_snapshot()
    assert {k: v for k, v in snap["config"].items() if k in V06_DEFAULTS} == LOYAL
    assert (
        env.v06["loyalty"] is True and snap["contract_version"] == CONTRACT_VERSION_V06
    )
    # a display option is no rule: no tag, no v06 entry
    env = Civ6EraEnv({"stage": "medieval", **WIDE})
    assert (
        env.contract_version != CONTRACT_VERSION_V06
        and "obs_cities_columns" not in env.v06
    )


def test_numbers_live_in_the_data_table() -> None:
    const = load_rules(stage="medieval").const
    rule = const["loyalty"]
    assert (
        "loyalty" in const["calibration_targets"]
        and "⚠️ 확인 필요" in rule["_unverified"]
    )
    assert (rule["start_founded"], rule["start_captured"], rule["occupied_at_war"]) == (
        100.0,
        50.0,
        -5.0,
    )
    assert [(x["min"], x["yields"], x["growth"]) for x in rule["levels"]] == [
        (75, 1.0, 1.0),
        (25, 0.75, 0.75),
        (0, 0.5, 0.25),
    ]


# ---------------------------------------------------------------- ② defeat_mil
def _arm(w: World, ai: int, player: int) -> None:
    """Civ 1 gets ``ai`` Warriors out of the player's sight, the player ``player`` Warriors."""
    for owner, n in ((1, ai), (PLAYER, player)):
        for uid in w.owner_units(owner):
            w.remove_unit(uid)
        for _ in range(n):
            w.spawn_unit(
                owner, w.WARRIOR, *w.players[owner]["start"], near=True, radius=4
            )


@pytest.mark.parametrize("opt", [EDGE, LOYAL])
@pytest.mark.parametrize(("ai", "player", "accepts"), [(1, 4, True), (4, 1, False)])
def test_a_civ_gone_in_the_fog_answers_like_a_living_one(
    opt: dict[str, Any], ai: int, player: int, accepts: bool
) -> None:
    views = []
    for dead in (False, True):
        env = _war(**opt, **WIDE)
        w = env.world
        w.turn = t0 = 40
        _arm(w, ai, player)
        w.players[2]["met"] = False
        seen = [_view(env)]
        assert not any(w.visible[u["r"], u["c"]] for u in w.units_of(1).values())
        mil = w.owner_military_strength(1)
        if dead:
            _raze_all(w, 1)
            pl = w.players[1]
            assert (
                not pl["alive"]
                and pl["defeat_known"] is False
                and pl["defeat_mil"] == mil > 0
            )
            assert w.owner_military_strength(1) == 0.0
            env.load_snapshot(
                json.loads(json.dumps(env.export_snapshot()))
            )  # survives a restore
            w = env.world
        seen.append(_view(env))
        assert _same(*seen) and seen[0]["action_mask"][A_PEACE]
        obs, reward, *_ = env.step(A_PEACE)
        assert reward == 0.0 and w.players[1]["at_war"] is not accepts
        assert (w.p["peace_count"], w.p["peace_refusals"]) == (
            int(accepts),
            int(not accepts),
        )
        seen.append(obs)
        for turn in (t0, t0 + COOLDOWN - 1, t0 + COOLDOWN, t0 + TRUCE - 1, t0 + TRUCE):
            w.turn = turn
            seen.append(_view(env))
        asks = [bool(v["action_mask"][A_PEACE]) for v in seen[-5:]]
        wars = [bool(v["action_mask"][A_DECLARE_WAR]) for v in seen[-5:]]
        assert asks == ([False] * 5 if accepts else [False, False, True, True, True])
        assert wars == ([False] * 4 + [True] if accepts else [False] * 5)
        views.append(seen)
    assert all(_same(a, b) for a, b in zip(*views, strict=True))


def test_defeat_mil_is_judged_against_the_players_strength_now() -> None:
    env = _war(**EDGE)
    w = env.world
    w.turn = 40
    _arm(w, 2, 1)
    _raze_all(w, 1)
    assert w._ai_superior(1)
    w.spawn_unit(PLAYER, w.WARRIOR, *w.players[PLAYER]["start"], near=True, radius=4)
    assert not w._ai_superior(1)


@pytest.mark.parametrize(
    ("cfg", "visible"), [({**EDGE, **PEACE}, True), (EDGE, False), (PEACE, False)]
)
def test_defeat_mil_needs_the_fog_and_both_options(
    cfg: dict[str, Any], visible: bool
) -> None:
    env = _start(**cfg)
    w = env.world
    w.players[1].update(met=True)
    w._start_war(1)
    _raze_all(w, 1, visible=visible)
    assert not any("defeat_mil" in pl for pl in w.players)


# ---------------------------------------------------------------- ③ 20 columns
@pytest.mark.parametrize(
    "cfg", [{"stage": "medieval"}, {**V06A, **EDGE, **PEACE, **LOYAL}]
)
def test_columns_are_display_only(cfg: dict[str, Any]) -> None:
    """The same game, step by step, and the same snapshot in 16 and 20 columns."""
    narrow, wide = Civ6EraEnv(cfg), Civ6EraEnv({**cfg, **WIDE})
    a, _ = narrow.reset(seed=3)
    b, _ = wide.reset(seed=3)
    pol = VICClassicConquestPolicy()
    own = foreign = False
    for i in range(1500):
        if narrow.done:
            break
        assert a["cities"].shape == (8, 16) and b["cities"].shape == (8, 20)
        assert np.array_equal(a["cities"], b["cities"][:, :16])
        assert all(np.array_equal(a[k], b[k]) for k in a if k != "cities")
        rows = b["cities"][b["cities_mask"]]
        extern = rows[rows[:, 1] == 0.0]
        assert not extern[:, 16:19].any() and not b["cities"][~b["cities_mask"]].any()
        assert not rows[:, 18].any() and not rows[rows[:, 1] == 1.0][:, 19].any()
        own, foreign = own or bool(rows[:, 16].any()), foreign or len(extern) > 0
        if i % 400 == 0:
            assert narrow.state_hash() == wide.state_hash()
            snap = narrow.export_snapshot()
            assert json.dumps(snap) == json.dumps(wide.export_snapshot())
            assert "obs_cities_columns" not in snap["config"]
            SnapshotPool([snap]).check_env(wide)
            c, _ = Civ6EraEnv({**cfg, **WIDE}).load_snapshot(snap, require_version=True)
            assert _same(b, c)
        action = pol.select_action(a)
        a, *_ = narrow.step(action)
        b, *_ = wide.step(action)
    assert foreign and own is ("loyalty" in cfg)


def test_observation_space_belongs_to_the_env() -> None:
    for n in (16, 20):
        env = Civ6EraEnv({"obs_cities_columns": n})
        obs, _ = env.reset(seed=0)
        assert (
            env.observation_space == obs_spec(n)
            and env.config.get("obs_cities_columns", 16) == n
        )
        assert {k: (v.shape, v.dtype) for k, v in obs.items()} == {
            k: (s, np.dtype(t)) for k, (s, t) in env.observation_space.items()
        }
    assert OBS_SPEC["cities"][0] == (
        8,
        16,
    )  # the module constant stays the CONTRACT table


def _foreign_row(env: Civ6EraEnv, cid: int) -> np.ndarray:
    kc = env.world.known_cities[cid]
    ct = _capital(env.world, PLAYER)
    obs = _view(env)
    at = ((kc["r"] - ct["r"]) / 16.0, (kc["c"] - ct["c"]) / 16.0)
    (row,) = [x for x in obs["cities"][obs["cities_mask"]] if np.allclose(x[4:6], at)]
    return row


def test_column_19_is_the_players_own_diplomatic_state() -> None:
    env = _war(pids=(), **WIDE)
    w = env.world
    cid = w.players[1]["capital"]
    w.known_cities = {cid: w.known_cities[cid]}
    assert not _foreign_row(env, cid)[16:].any()
    w._start_war(1)
    assert _foreign_row(env, cid)[16:].tolist() == [0.0, 0.0, 0.0, 1.0]
    w.turn = t0 = 40
    _arm(w, 1, 4)
    assert w.propose_peace_nearest(*w.players[PLAYER]["start"])
    for turn, left in ((t0, 10), (t0 + 3, 7), (t0 + TRUCE - 1, 1), (t0 + TRUCE, 0)):
        w.turn = turn
        assert _foreign_row(env, cid)[19] == pytest.approx(-left / 10.0)
    cs = next(i for i, ct in w.cities.items() if ct["owner"] >= w.n_major)
    w._update_known_cities([cs])
    w.players[w.cities[cs]["owner"]]["at_war"] = True
    assert not _foreign_row(env, cs)[16:].any()


def test_column_19_reads_the_remembered_owner() -> None:
    """A change of owner out of sight does not reach the row, one in sight does."""
    env = _war(**LOYAL, **WIDE)
    w = env.world
    ct = _capital(w, 1)
    w.known_cities = {ct["id"]: w.known_cities[ct["id"]]}
    before = _view(env)
    w._defect_city(ct, 2)
    assert w.cities[ct["id"]]["owner"] == 2 and _same(before, _view(env))
    assert _foreign_row(env, ct["id"])[19] == 1.0
    w._update_known_cities([ct["id"]])
    assert _foreign_row(env, ct["id"])[19] == 0.0


@pytest.mark.parametrize("n", [16, 20])
def test_obs_audit_rebuilds_the_rows(n: int) -> None:
    env = Civ6EraEnv({**ALL_ON, "obs_cities_columns": n, "difficulty": "prince"})
    obs, _ = env.reset(seed=3)
    pol = VICRandomPolicy(seed=3)
    for i in range(1200):
        if env.done:
            break
        if i % 40 == 0 and env.phase == PH_CITY or i % 97 == 0:
            _, arr, msk = layout_cities(city_candidates(env), "B")
            assert np.array_equal(arr, obs["cities"]) and np.array_equal(
                msk, obs["cities_mask"]
            )
        obs, *_ = env.step(pol.select_action(obs))


# ---------------------------------------------------------------- ④ loyalty: pressure
def _bare(
    *cities: tuple[int, int, int, bool], **cfg: Any
) -> tuple[World, dict[str, Any]]:
    """A world whose only cities are ``(owner, distance to the first, pop, capital)`` along one row."""
    w = _start(**LOYAL, **cfg).world
    r, c0 = 20, 20
    w.cities = {}
    for i, (owner, d, pop, cap) in enumerate(cities):
        w.cities[i] = {
            "id": i,
            "owner": owner,
            "orig_owner": owner,
            "r": r,
            "c": c0 + d,
            "pop": pop,
            "capital": cap,
            "bld": [],
            "loyalty": 50.0,
            "occupied": False,
        }
    w.mil[r, c0] = -1
    w._city_owner_cache = None
    return w, w.cities[0]


@pytest.mark.parametrize(
    ("cities", "want"),
    [  # the examples of S45 §1.1: a conquered city of 3 citizens, enemy cities of 5 at distance 4 and 5
        (
            [(0, 0, 3, False), (1, 4, 5, False), (1, 5, 5, False)],
            (3.0, 5.5, -12.142857 + 5.0),
        ),
        ([(0, 0, 3, False), (1, 4, 5, True), (1, 5, 5, False)], (3.0, 8.5, -15.714286)),
        (
            [(0, 0, 3, False), (1, 4, 5, True), (1, 5, 5, False), (0, 8, 6, True)],
            (5.4, 8.5, -5.254237),
        ),
    ],
)
def test_pressure_examples_of_the_design_memo(
    cities: list[Any], want: tuple[float, float, float]
) -> None:
    w, ct = _bare(*cities)
    dom, foreign, to = w._loyalty_pressure()[0]
    assert (dom, foreign, to) == (pytest.approx(want[0]), pytest.approx(want[1]), 1)
    assert w.loyalty_change(ct) == pytest.approx(want[2])


def test_occupation_penalty_garrison_and_peace() -> None:
    w, ct = _bare((0, 0, 3, False), (1, 4, 5, False), (1, 5, 5, False))
    base = w.loyalty_change(ct)
    ct.update(occupied=True, orig_owner=1)
    assert w.loyalty_change(ct) == base  # at peace with the founder
    w.players[1]["at_war"] = True
    assert w.loyalty_change(ct) == pytest.approx(base - 5.0)
    w.spawn_unit(PLAYER, w.WARRIOR, ct["r"], ct["c"], near=False)
    assert w.mil[ct["r"], ct["c"]] >= 0 and w.loyalty_change(ct) == base  # garrisoned
    ct["bld"].append("MONUMENT")
    assert w.loyalty_change(ct) == pytest.approx(base + 1.0)


def test_range_cap_age_ties_and_city_states() -> None:
    w, _ = _bare(
        (0, 0, 1, False),
        (3, 9, 4, False),
        (2, 9, 4, False),
        (4, 10, 50, False),
        (9, 1, 50, True),
    )
    assert w.n_major == 8
    # 10 tiles away: no pressure; city-states: none given or felt; ties: the lowest civ id
    assert w._loyalty_pressure()[0] == (pytest.approx(1.0), pytest.approx(0.8), 2)
    assert 4 not in w._loyalty_pressure()
    w, ct = _bare((0, 0, 1, False), (1, 1, 30, True))
    assert w.loyalty_change(ct) == -20.0
    w, ct = _bare((0, 0, 4, False))
    assert w.loyalty_change(ct) == 20.0 and w._loyalty_pressure()[0] == (4.0, 0.0, -1)
    for age, dom in ((1, 6.0), (0, 4.0), (-1, 2.0)):
        w.p["age"] = age
        assert w._loyalty_pressure()[0][0] == dom


# ---------------------------------------------------------------- ④ loyalty: limits and changes of side
def _press(
    w: World,
    table: dict[int, tuple[float, float, int]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every major's city is calm except those in ``table``."""
    calm = {i: (1.0, 0.0, -1) for i, ct in w.cities.items() if ct["owner"] < w.n_major}
    monkeypatch.setattr(w, "_loyalty_pressure", lambda: {**calm, **table})


def test_bounds_0_and_100(monkeypatch: pytest.MonkeyPatch) -> None:
    w = _start(**LOYAL).world
    ct = _add_city(w, PLAYER)
    assert ct["loyalty"] == 100.0 and ct["occupied"] is False
    _press(w, {}, monkeypatch)
    w._loyalty_turn()
    assert ct["loyalty"] == 100.0
    ct["loyalty"] = 5.0  # falls to 0, but nobody presses for it: it stays
    ct["bld"].clear()
    _press(w, {ct["id"]: (0.0, 9.0, -1)}, monkeypatch)
    w._loyalty_turn()
    assert (
        ct["loyalty"] == 0.0
        and ct["owner"] == PLAYER
        and w.p["loyalty_cities_lost"] == 0
    )
    _press(w, {ct["id"]: (1.0, 1.0, 1)}, monkeypatch)
    ct["loyalty"] = 0.5
    w._loyalty_turn()
    assert ct["loyalty"] == 0.5 and ct["owner"] == PLAYER  # above 0 it holds out


def test_a_city_at_0_joins_at_once_and_is_no_conquest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    w = _start(**LOYAL, **EDGE).world
    ct = _add_city(w, PLAYER, pop=4)
    r, c = ct["r"], ct["c"]
    uid = w.spawn_unit(PLAYER, w.WARRIOR, r, c, near=False)
    ct.update(loyalty=10.0, prod=0)
    hp, bld = ct["hp"], list(ct["bld"])
    keys = (
        "era_score",
        "captured_cities",
        "captured_ai_capitals",
        "units_lost",
        "capital_lost",
    )
    before = [w.p[k] for k in keys]
    _press(w, {ct["id"]: (0.0, 9.0, 3)}, monkeypatch)
    w._loyalty_turn()
    assert (ct["owner"], ct["orig_owner"], ct["loyalty"], ct["occupied"]) == (
        3,
        PLAYER,
        50.0,
        False,
    )
    assert (ct["pop"], ct["hp"], ct["bld"], ct["prod"]) == (4, hp, bld, -1)
    assert [w.p[k] for k in keys] == before and w.p["loyalty_cities_lost"] == 1
    assert w.tile_owner[r, c] == 3 and w.owner_alive_cities(PLAYER) == [
        _capital(w, PLAYER)["id"]
    ]
    assert w.mil[r, c] < 0 and (w.units[uid]["r"], w.units[uid]["c"]) != (
        r,
        c,
    )  # the garrison left
    assert w.mil[w.units[uid]["r"], w.units[uid]["c"]] == uid
    assert (
        w.known_cities[ct["id"]]["owner"] == 3
    )  # public: it was the player's own city


def test_a_gained_city_pays_no_capture_score() -> None:
    w = _start(**LOYAL).world
    ct = _add_city(w, 1)
    w._update_known_cities([ct["id"]])
    before = (w.p["era_score"], w.p["captured_cities"])
    w._defect_city(ct, PLAYER)
    assert (w.p["era_score"], w.p["captured_cities"]) == before
    assert w.p["loyalty_cities_gained"] == 1 and ct["id"] not in w.known_cities
    assert ct["owner"] == PLAYER and "TRADING_POST" not in ct["bld"]


@pytest.mark.parametrize("seen", [False, True])
def test_a_civ_without_a_city_is_eliminated(
    seen: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = _war(**LOYAL)
    w = env.world
    (cid,) = w.owner_alive_cities(1)
    ct = w.cities[cid]
    if seen:
        w.explored[ct["r"], ct["c"]] = w.visible[ct["r"], ct["c"]] = 1
    _arm(w, 1, 1)
    before = None if seen else _view(env)
    ct["loyalty"] = 1.0
    _press(w, {cid: (0.0, 9.0, 2)}, monkeypatch)
    w._loyalty_turn()
    pl = w.players[1]
    assert ct["owner"] == 2 and not pl["alive"] and not w.owner_units(1)
    assert (
        pl["defeat_known"] is seen
        and pl["at_war"] is not seen
        and ("defeat_mil" in pl) is not seen
    )
    assert (
        ct["capital"] is False
        and "PALACE" not in ct["bld"]
        and w.players[2]["capital"] != cid
    )
    if before is not None:
        assert _same(before, _view(env))


def test_losing_the_own_capital_loses_the_game_and_an_original_one_counts_as_held() -> (
    None
):
    env = _start(**LOYAL, victory_capitals=2)
    w = env.world
    cap = _capital(w, 1)
    w._defect_city(cap, PLAYER)
    assert w.p["captured_ai_capitals"] == 1 and w.held_ai_capitals() == [cap["id"]]
    w._defect_city(cap, 2)
    assert w.p["captured_ai_capitals"] == 0
    w._defect_city(_capital(w, PLAYER), 2)
    env._check_defeat(after_end_turn=True)
    assert w.p["capital_lost"] and env.terminated and not env.won


def test_capture_starts_at_50_and_occupied() -> None:
    w = _start(**LOYAL).world
    ct = _add_city(w, 1, pop=3)
    w._capture_city(PLAYER, ct)
    assert (ct["loyalty"], ct["occupied"]) == (50.0, True)
    w._capture_city(1, ct)
    assert (ct["loyalty"], ct["occupied"]) == (50.0, False)  # back with its founder


# ---------------------------------------------------------------- ④ loyalty: effects
def test_levels_cut_yields_and_growth() -> None:
    w = _start(**LOYAL).world
    ct = _capital(w, PLAYER)
    y = {}
    for lo in (100.0, 99.0, 75.0, 74.9, 25.0, 24.9, 0.0):
        ct["loyalty"] = lo
        y[lo] = w._city_yields_calc(ct)
    assert y[100.0]["cul"] - y[99.0]["cul"] == pytest.approx(
        1.0
    )  # the monument's +1 at maximum loyalty
    assert y[99.0] == y[75.0] and y[74.9] == y[25.0] and y[24.9] == y[0.0]
    for k in ("prod", "gold", "sci", "cul", "faith"):
        assert y[25.0][k] == pytest.approx(0.75 * y[75.0][k])
        assert y[0.0][k] == pytest.approx(0.5 * y[75.0][k])
    assert len({v["food"] for v in y.values()}) == 1
    grown = []
    for lo in (75.0, 25.0, 0.0):
        ct.update(loyalty=lo, food=0.0)
        w._grow(ct, 4.0, 2.0)
        grown.append(ct["food"])
    assert grown[1:] == [pytest.approx(0.75 * grown[0]), pytest.approx(0.25 * grown[0])]


@pytest.mark.parametrize("on", [True, False])
def test_the_bath_slot_returns_to_the_monument(on: bool) -> None:
    env = _start(loyalty=on)
    w = env.world
    w.p["tech_done"] = [True] * len(w.p["tech_done"])
    ct = _capital(w, PLAYER)
    (slot,) = [s for s in range(16) if w.r.items[s]["key"] == "MONUMENT"]
    ct["bld"].remove("MONUMENT")
    w.river[ct["r"], ct["c"]] = 1  # fresh water
    assert w.slot_item(PLAYER, slot, ct) == w.BATH and w.can_produce(ct, slot)
    ct["bld"].append("BATH")
    assert w.can_produce(ct, slot) is on
    assert bool(_view(env)["action_mask"][A_PRODUCE + slot]) is on
    if on:
        assert w.slot_item(PLAYER, slot, ct) == slot and w._complete_item(ct, slot)
        assert ct["bld"][-1] == "MONUMENT" and not w.can_produce(ct, slot)


def test_columns_16_and_17_show_the_own_totals() -> None:
    env = _start(**LOYAL, **WIDE)
    w = env.world
    ct = _capital(w, PLAYER)
    ct["loyalty"] = 42.0
    row = _view(env)["cities"][0]
    assert row[16] == pytest.approx(0.42) and row[17] == pytest.approx(
        w.loyalty_change(ct) / 20.0
    )
    assert not row[18:].any()


# ---------------------------------------------------------------- ④ determinism, snapshots, real games
def test_restores_exactly_and_other_options_are_refused() -> None:
    cfg = {**ALL_ON, "difficulty": "prince"}
    env = Civ6EraEnv(cfg)
    obs, _ = env.reset(seed=3)
    pol = VICRandomPolicy(seed=3)
    while env.world.turn < 60:
        obs, *_ = env.step(pol.select_action(obs))
    snap = json.loads(json.dumps(env.export_snapshot()))
    h0, ends = env.state_hash(), []
    for e in (env, Civ6EraEnv(cfg)):
        obs, _ = e.load_snapshot(copy.deepcopy(snap), require_version=True)
        assert e.state_hash() == h0
        pol = VICRandomPolicy(seed=9)
        for _ in range(1500):
            if e.done:
                break
            obs, *_ = e.step(pol.select_action(obs))
        ends.append(e.state_hash())
    assert ends[0] == ends[1] != h0
    off = Civ6EraEnv({**cfg, "loyalty": False})
    off.reset(seed=3)
    for s, e in ((snap, off), (off.export_snapshot(), env)):
        with pytest.raises(ValueError, match="snapshot pool"):
            SnapshotPool([s]).check_env(e)
        with pytest.raises(ValueError, match="mismatch"):
            e.load_snapshot(s)


@pytest.mark.parametrize("seed", [3, 5])
def test_invariants_in_real_games(seed: int, monkeypatch: pytest.MonkeyPatch) -> None:
    turns = []
    end = World._loyalty_turn

    def checked(w: World) -> None:
        score, captured = w.p["era_score"], w.p["captured_cities"]
        owner = {i: ct["owner"] for i, ct in w.cities.items()}
        end(w)
        assert (w.p["era_score"], w.p["captured_cities"]) == (score, captured)
        for i, ct in w.cities.items():
            assert 0.0 <= ct["loyalty"] <= 100.0
            assert ct["owner"] == owner[i] or ct["loyalty"] == 50.0
            for occ in (w.mil, w.civ):  # nobody is left inside a foreign city
                uid = int(occ[ct["r"], ct["c"]])
                assert uid < 0 or w.units[uid]["owner"] == ct["owner"]
        for pid in range(1, w.n_major):
            assert w.players[pid]["alive"] is bool(w.owner_alive_cities(pid))
        turns.append(sum(ct["owner"] != owner[i] for i, ct in w.cities.items()))

    monkeypatch.setattr(World, "_loyalty_turn", checked)
    env, _ = _game({**ALL_ON, "difficulty": "prince"}, seed)
    m = env.episode_metrics()
    assert sum(turns) >= m["loyalty_cities_lost"] + m["loyalty_cities_gained"] > 0
