"""S51: the ``b5`` step of S45 §5.1 -- opt-in ``war_weariness`` (S45 §1.3), needs ``amenities``.

Off by default and then without a trace: the deity 90/90 fingerprints and the pinned v0.6a / b1 / b2 / b3 games are
unchanged, and so are the ``b4`` games with the corrected food multipliers (H56 §1.2 #1).
"""

from __future__ import annotations

import copy
import json
from typing import Any

import numpy as np
import pytest

from bridge.classic_policy import VICClassicConquestPolicy
from sim.env import A_PEACE, CONTRACT_VERSION_V06, V06_DEFAULTS, Civ6EraEnv
from sim.obs_audit import city_candidates, layout_cities
from sim.random_agent import VICRandomPolicy
from sim.rules import load_rules
from sim.snapshot_pool import SnapshotPool
from sim.world import (
    MK_ATTACK_CITY,
    MK_ATTACK_UNIT,
    MK_CAPTURE_CITY,
    MK_CAPTURE_CIV,
    PLAYER,
    World,
)
from tests.sim.deity_fp import DeityFingerprints
from tests.sim.test_s16_medieval_walls_v035 import DEITY_FINGERPRINTS
from tests.sim.test_s33_v04_default_bundle import DEFAULT_FINGERPRINTS
from tests.sim.test_s44_v06a_optin import _add_city, _capital
from tests.sim.test_s47_v06b_b1 import (
    EDGE,
    ROME,
    V06A,
    V06A_DIGESTS,
    _digest,
    _raze_all,
    _view,
)
from tests.sim.test_s48_v06b_b2 import B1_DIGESTS, PEACE, _strength, _war
from tests.sim.test_s50_v06b_b4_amenities import (
    AMEN,
    B2_DIGESTS,
    B3,
    B3_DIGESTS,
    WIDE,
    _clear_luxuries,
    _connect,
)

WEARY: dict[str, Any] = {**AMEN, "war_weariness": True}
OFF: dict[str, Any] = {"war_weariness": False}
B4: dict[str, Any] = {**B3, **AMEN}
ALL_ON: dict[str, Any] = {**B3, **WEARY, **WIDE}
# _digest of 8 VIC-Classic-Conquest games each, pinned from ``main`` aac6b1c with only the food correction applied
B4_DIGESTS = {
    "prince": "563fd7d251a3750d80ebf9c15d348bf9f8b3a0ec2a11129f1e282e446d8d5902",
    "deity": "f5522d9a6c3f6a921de6eb86b83db1bdc2341f1c8ee60d0e7fe3f212e5fc8965",
}


def _w(w: World) -> list[int]:
    return [pl["weariness"] for pl in w.players[1 : w.n_major]]


def _set(w: World, *points: int) -> None:
    for i, pl in enumerate(w.players[1 : w.n_major]):
        pl["weariness"] = points[i] if i < len(points) else 0
    w.yields_dirty = True


def _pair(w: World, tile_owner: int, foe: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """A player warrior next to one of ``foe`` that stands on a tile of ``tile_owner``."""
    for r, c in np.argwhere(w.grid.onmap):
        r, c = int(r), int(c)
        a, b = (r, c), (r, c + 1)
        if all(
            w.grid.onmap[p]
            and w.passable[w.terrain[p]]
            and max(w.mil[p], w.civ[p], w.city_at[p], w.camp[p], w.tile_owner[p]) < 0
            for p in (a, b)
        ):
            break
    w.tile_owner[b] = tile_owner
    ids = [
        w.spawn_unit(o, w.WARRIOR, *p, near=False) for o, p in ((PLAYER, a), (foe, b))
    ]
    return w.units[ids[0]], w.units[ids[1]]


# ---------------------------------------------------------------- ① off = main
@pytest.mark.slow
@pytest.mark.parametrize("stage", ["ancient", "classical", "medieval"])
def test_deity_fingerprints_unchanged(stage: str, deity_fp: DeityFingerprints) -> None:
    assert deity_fp.legacy(stage)[0] == DEITY_FINGERPRINTS[stage][1]
    assert deity_fp.bundle(stage) == DEFAULT_FINGERPRINTS[stage]


@pytest.mark.slow
@pytest.mark.parametrize("difficulty", ["prince", "deity"])
@pytest.mark.parametrize(
    ("opts", "want"),
    [
        (V06A, V06A_DIGESTS),
        ({**V06A, **EDGE, **ROME}, B1_DIGESTS),
        ({**V06A, **EDGE, **ROME, **PEACE}, B2_DIGESTS),
        (B3, B3_DIGESTS),
        (B4, B4_DIGESTS),
    ],
    ids=["v06a", "b1", "b2", "b3", "b4"],
)
def test_earlier_games_unchanged(
    opts: dict[str, Any], want: dict[str, str], difficulty: str
) -> None:
    assert _digest({**opts, "difficulty": difficulty, **OFF}) == want[difficulty]


@pytest.mark.parametrize("base", [{"stage": "medieval"}, V06A, B3, B4])
def test_off_leaves_no_trace(base: dict[str, Any]) -> None:
    snaps = []
    for cfg in (base, {**base, **OFF}):
        env = Civ6EraEnv(cfg)
        env.reset(seed=1)
        assert "war_weariness" not in env.config and "war_weariness" not in env.v06
        snaps.append(json.dumps(env.export_snapshot()))
    assert snaps[0] == snaps[1] and "wear" not in snaps[0]


def test_option_is_validated_and_tagged() -> None:
    for bad in (1, "true", None):
        with pytest.raises(ValueError, match="must be a bool"):
            Civ6EraEnv({"stage": "medieval", **AMEN, "war_weariness": bad})
    with pytest.raises(ValueError, match="needs stage"):
        Civ6EraEnv({"stage": "ancient", "war_weariness": True})
    for cfg in ({}, {"amenities": False}, B3):
        with pytest.raises(ValueError, match="needs amenities=True"):
            Civ6EraEnv({"stage": "medieval", **cfg, "war_weariness": True})
    for stage in ("classical", "medieval"):
        env, off = (Civ6EraEnv({"stage": stage, **o}) for o in (WEARY, AMEN))
        env.reset(seed=0)
        off.reset(seed=0)
        snap = env.export_snapshot()
        on = {k: v for k, v in snap["config"].items() if k in V06_DEFAULTS}
        assert on == WEARY and env.v06["war_weariness"] is True
        assert snap["contract_version"] == CONTRACT_VERSION_V06
        assert env.state_hash() != off.state_hash()


def test_numbers_live_in_the_data_table() -> None:
    const = load_rules(stage="medieval").const
    rule = const["war_weariness"]
    assert "war_weariness" in const["calibration_targets"]
    assert "⚠️ 확인 필요" in rule["_unverified"]
    assert {k: v for k, v in rule.items() if k[0] != "_"} == {
        "era_base": [16, 22, 28],
        "home": 1,
        "away": 2,
        "own_unit_lost": 3,
        "idle_decay": 50,
        "peace_decay": 200,
        "treaty_relief": 2000,
        "points_per_amenity": 400,
        "occupied_cap_mult": 4,  # S52
    }


# ---------------------------------------------------------------- ② points per combat
@pytest.mark.parametrize(("era", "base"), [(0, 16), (1, 22), (2, 28)])
@pytest.mark.parametrize("attacker", [PLAYER, 1])
@pytest.mark.parametrize("ranged", [False, True])
def test_place_death_and_era(era: int, base: int, attacker: int, ranged: bool) -> None:
    """The attacked tile decides on home / away; a lost own unit adds 3, a killed enemy nothing."""
    for owner, mult in ((PLAYER, 1), (-1, 2), (1, 2)):
        for loser in (None, "own", "foe"):
            w = _war(**WEARY).world
            w.p["era"] = era
            own, foe = _pair(w, PLAYER, 1)
            att, dfn = (own, foe) if attacker == PLAYER else (foe, own)
            if ranged and loser is not None and (loser == "own") is (att is own):
                continue  # a ranged attacker cannot die
            w.tile_owner[own["r"], own["c"]] = w.tile_owner[foe["r"], foe["c"]] = 2
            w.tile_owner[dfn["r"], dfn["c"]] = owner
            if loser:
                (own if loser == "own" else foe)["hp"] = 1
            lost = w.p["units_lost"]
            if ranged:
                w.ranged_attack(att, dfn["r"], dfn["c"])
            else:
                assert w.move_kind(att, dfn["r"], dfn["c"]) == MK_ATTACK_UNIT
                w.do_move(att, dfn["r"], dfn["c"], MK_ATTACK_UNIT)
            assert w.p["units_lost"] - lost == (loser == "own")
            want = base * (mult + 3 * (loser == "own"))
            assert _w(w) == [want, 0, 0, 0, 0, 0, 0] and w.p["weary_combat"]


def test_a_lost_stack_counts_once() -> None:
    w = _war(**WEARY).world
    own, foe = _pair(w, -1, 1)
    w.spawn_unit(PLAYER, w.BUILDER, own["r"], own["c"], near=False)
    own["hp"], lost = 1, w.p["units_lost"]
    w.do_move(foe, own["r"], own["c"], MK_ATTACK_UNIT)
    assert w.p["units_lost"] == lost + 2  # the warrior and the builder with it
    assert _w(w)[0] == 16 * (2 + 3)


def test_wars_are_kept_apart() -> None:
    w = _war(pids=(1, 2), **WEARY).world
    for foe, n in ((1, 1), (2, 2)):
        for _ in range(n):
            own, _enemy = _pair(w, -1, foe)
            w.do_move(own, own["r"], own["c"] + 1, MK_ATTACK_UNIT)
    assert _w(w) == [32, 64, 0, 0, 0, 0, 0]


def test_city_combat() -> None:
    """Both strikes and assaults; the place is judged before a capture changes the tile's owner."""
    w = _war(**WEARY).world
    ct = _capital(w, 1)
    for uid in w.owner_units(1):
        w.remove_unit(uid)
    rows, cols = w.grid.disk(ct["r"], ct["c"], 1)
    pos = next(
        p
        for p in zip(rows.tolist(), cols.tolist(), strict=True)
        if p != (ct["r"], ct["c"]) and w._free_tile_for(PLAYER, w.WARRIOR, *p) == p
    )
    u = w.units[w.spawn_unit(PLAYER, w.WARRIOR, *pos, near=False)]
    w._strike(ct, u)  # at a tile of civ 1
    want = 32
    assert _w(w)[0] == want
    u["hp"], ct["hp"] = 100, 200
    w.do_move(u, ct["r"], ct["c"], MK_ATTACK_CITY)
    want += 32
    assert _w(w)[0] == want
    w.ranged_attack(u, ct["r"], ct["c"])
    want += 32
    assert _w(w)[0] == want and ct["owner"] == 1
    ct["hp"], u["hp"] = 0, 100
    w.do_move(u, ct["r"], ct["c"], MK_CAPTURE_CITY)
    assert ct["owner"] == PLAYER and _w(w)[0] == want + 32
    # the enemy takes the city back and destroys its garrison: home, one loss
    foe = w.units[w.spawn_unit(1, w.WARRIOR, *pos, near=False)]
    ct["hp"] = 0
    w.do_move(foe, ct["r"], ct["c"], MK_CAPTURE_CITY)
    assert ct["owner"] == 1 and _w(w)[0] == want + 32 + 16 * (1 + 3)


def test_barbarians_city_states_and_captured_civilians_do_not_count() -> None:
    w = _war(**WEARY).world
    for foe in (
        w.BARB,
        w.n_major,
    ):  # a city-state cannot be at war: call the combat itself
        own, enemy = _pair(w, -1, foe)
        w._fight_end(w._fight_begin(PLAYER, foe, own["r"], own["c"]))
        w._fight_end(w._fight_begin(foe, PLAYER, own["r"], own["c"]))
        if foe == w.BARB:
            own["hp"] = 1
            w.do_move(enemy, own["r"], own["c"], MK_ATTACK_UNIT)
            assert own["id"] not in w.units
    assert w._fight_begin(1, w.BARB, 5, 5) is None  # not the player's combat
    own, enemy = _pair(w, -1, 1)
    pos = enemy["r"], enemy["c"]
    w.remove_unit(enemy["id"])
    w.spawn_unit(1, w.BUILDER, *pos, near=False)
    assert w.move_kind(own, *pos) == MK_CAPTURE_CIV
    w.do_move(own, *pos, MK_CAPTURE_CIV)
    assert _w(w) == [0] * 7 and w.p["weary_combat"] is False


# ---------------------------------------------------------------- ② decay and treaties
@pytest.mark.parametrize(
    ("war", "fought", "before", "after"),
    [
        (True, True, (300, 100), (300, 100)),
        (True, False, (300, 100), (262, 88)),  # 37.5 : 12.5, ties to the lowest id
        (True, False, (30, 10), (0, 0)),  # never below 0
        (True, False, (1, 49, 50), (0, 25, 25)),  # 0.5 : 24.5 : 25
        (False, False, (300, 100), (150, 50)),
        (False, True, (300, 100), (150, 50)),
        (False, False, (150, 0, 49), (0, 0, 0)),
        (False, False, (0,), (0,)),
    ],
)
def test_decay_is_shared_in_proportion(
    war: bool, fought: bool, before: tuple[int, ...], after: tuple[int, ...]
) -> None:
    w = _war(pids=(1,) if war else (), **WEARY).world
    _set(w, *before)
    w.p["weary_combat"] = fought
    w._weariness_turn()
    assert _w(w) == [*after, *[0] * (7 - len(after))]
    assert w.p["weary_combat"] is False


def test_decay_is_exact_for_any_split() -> None:
    w = _war(**WEARY).world
    rng = np.random.default_rng(0)
    for _ in range(500):
        old = rng.integers(0, 60, 7).tolist()
        _set(w, *old)
        w._weariness_turn()
        new = _w(w)
        assert sum(new) == max(0, sum(old) - 50)
        for a, b in zip(old, new, strict=True):
            assert type(b) is int and 0 <= b <= a
            assert abs((a - b) - min(50, sum(old)) * a / max(1, sum(old))) < 1


def test_end_turn_applies_the_decay_once() -> None:
    w = _war(pids=(), **WEARY).world
    _set(w, 1000)
    w.end_turn()
    assert _w(w)[0] == 800


@pytest.mark.parametrize(("points", "left"), [(500, 0), (2000, 0), (2600, 600)])
def test_a_treaty_takes_only_its_own_war(points: int, left: int) -> None:
    env = _war(pids=(1, 2), **WEARY)
    w = env.world
    w.players[2]["war_since"] = 35  # too young: civ 1 is the only candidate
    w.turn = 40
    ct = _capital(w, PLAYER)
    ct["pop"] = 30
    _set(w, points, 2400)
    _strength(w, superior=True)
    _view(env)
    env.step(A_PEACE)  # refused
    assert _w(w)[:2] == [points, 2400]
    _strength(w, superior=False)
    w.turn = 50
    w.players[2]["war_since"] = 45
    _view(env)
    env.step(A_PEACE)
    assert not w.players[1]["at_war"] and w.players[2]["at_war"]
    assert _w(w)[:2] == [left, 2400]
    assert w.city_weariness() == {ct["id"]: (left + 2400) // 400}
    fresh = w.player_yields()["per"][ct["id"]]["amenity"]
    assert fresh == w.amenity_surplus()[ct["id"]]


def test_a_fall_out_of_sight_is_not_peace() -> None:
    """The faster decay must not tell that the last enemy was razed in the fog."""
    for visible, left in ((False, 950), (True, 800)):
        w = _war(**EDGE, **WEARY).world
        _raze_all(w, 1, visible=visible)
        assert not w.players[1]["alive"]
        _set(w, 1000)
        w._weariness_turn()
        assert _w(w)[0] == left


# ---------------------------------------------------------------- ② distribution
def test_populous_cities_first_up_to_their_need() -> None:
    """S52: one own city after the other instead of round by round (without a combat: ties to the lowest id)."""
    w = _war(**WEARY).world
    _clear_luxuries(w)
    cap = _capital(w, PLAYER)
    a, b, c = (_add_city(w, PLAYER, pop=p) for p in (7, 7, 3))
    cap["pop"] = 2  # needs nothing, so it loses nothing
    want = {
        0: (0, 0, 0),
        399: (0, 0, 0),
        400: (1, 0, 0),  # equal population: the lowest id
        800: (2, 0, 0),
        1200: (3, 0, 0),
        1600: (3, 1, 0),
        2400: (3, 3, 0),
        2800: (3, 3, 1),
        99999: (3, 3, 1),
    }
    for points, lost in want.items():
        _set(w, points - points // 3, points // 3)  # the sum of all wars counts
        got = w.city_weariness()
        assert tuple(got.get(x["id"], 0) for x in (a, b, c)) == lost
        assert cap["id"] not in got
        assert w.amenity_surplus() == {
            cap["id"]: 2,
            a["id"]: -3 - lost[0],
            b["id"]: -3 - lost[1],
            c["id"]: -1 - lost[2],
        }
    b["pop"] = 9
    _set(w, 400)
    assert w.city_weariness() == {b["id"]: 1}


def test_weariness_comes_before_the_luxuries() -> None:
    w = _war(**WEARY).world
    _clear_luxuries(w)
    cap = _capital(w, PLAYER)
    cap["pop"] = 1
    ids = [_add_city(w, PLAYER, pop=3)["id"] for _ in range(5)]
    _connect(w, cap, "LUXURY_MINE", 0)
    assert [w.amenity_surplus()[i] for i in ids] == [0, 0, 0, 0, -1]
    w.cities[ids[4]]["pop"] = 4  # the most populous: it alone loses one more
    _set(w, 400)
    assert w.city_weariness() == {ids[4]: 1}
    assert [w.amenity_surplus()[i] for i in ids] == [0, 0, 0, -1, -1]


def test_the_cached_yields_follow_a_combat() -> None:
    w = _war(**WEARY).world
    _clear_luxuries(w)
    ct = _capital(w, PLAYER)
    ct["pop"] = 5
    _set(w, 390)
    before = dict(w.player_yields()["per"][ct["id"]])
    own, _foe = _pair(w, -1, 1)
    w.player_yields()
    w.do_move(own, own["r"], own["c"] + 1, MK_ATTACK_UNIT)
    after = w.player_yields()["per"][ct["id"]]
    assert (before["amenity"], after["amenity"]) == (0, -1)
    assert after["prod"] == pytest.approx(0.9 * before["prod"])


# ---------------------------------------------------------------- ③ column 19
def test_column_19_own_weariness_foreign_diplo() -> None:
    env = _war(**WEARY, **WIDE)
    w = env.world
    ct = _capital(w, PLAYER)
    for pop, points, want in (
        (30, 0, 0.0),
        (30, 800, 0.4),
        (5, 99999, 0.4),
        (30, 99999, 2.0),
    ):
        ct["pop"] = pop
        _set(w, points)
        obs = _view(env)
        rows = obs["cities"][obs["cities_mask"]]
        own, ext = rows[rows[:, 1] == 1.0], rows[rows[:, 1] == 0.0]
        assert own[0, 19] == pytest.approx(want)
        assert sorted(set(ext[:, 19].tolist())) == [0.0, 1.0]  # civ 2 and civ 1
        assert not ext[:, 16:19].any()
        assert env.city_extra_features(own=ct)[3] == pytest.approx(want)
    off = _war(**AMEN, **WIDE)
    assert _view(off)["cities"][0, 19] == 0.0


def test_columns_in_real_games() -> None:
    """16 and 20 columns show the same game; column 19 is always the current value, foreign rows keep diplo."""
    cfg = {**B3, **WEARY, "difficulty": "prince"}
    narrow, wide = Civ6EraEnv(cfg), Civ6EraEnv({**cfg, **WIDE})
    a, _ = narrow.reset(seed=3)
    b, _ = wide.reset(seed=3)
    pol, w = VICClassicConquestPolicy(), wide.world
    shown: set[float] = set()
    diplo: set[float] = set()
    for i in range(2500):
        if wide.done:
            break
        assert np.array_equal(a["cities"], b["cities"][:, :16])
        rows = b["cities"][b["cities_mask"]]
        own, ext = rows[rows[:, 1] == 1.0], rows[rows[:, 1] == 0.0]
        assert not ext[:, 16:19].any()
        assert ((own[:, 19] >= 0.0) & (own[:, 19] <= 2.0)).all()
        ids = w.owner_alive_cities(PLAYER)
        if len(ids) == len(own):
            lost, left = w.city_weariness(), w.amenity_surplus()
            want = sorted((left[i] / 5, lost.get(i, 0) / 5) for i in ids)
            assert np.allclose(sorted(own[:, 18:20].tolist()), want)
        assert min(_w(w)) >= 0
        shown |= set(own[:, 19].tolist())
        diplo |= set(ext[:, 19].tolist())
        if i % 97 == 0:
            _, arr, msk = layout_cities(city_candidates(wide), "B")
            assert np.array_equal(arr, b["cities"])
            assert np.array_equal(msk, b["cities_mask"])
            assert narrow.state_hash() == wide.state_hash()
        action = pol.select_action(a)
        a, *_ = narrow.step(action)
        b, *_ = wide.step(action)
    assert len(shown) > 1 and {0.0, 1.0} <= diplo


def test_what_the_player_cannot_see_changes_nothing() -> None:
    """Units, cities and a combat of unseen civs neither add weariness nor reach the observation."""
    env = _war(**WEARY, **WIDE)
    w = env.world
    _set(w, 900)
    _capital(w, PLAYER)["pop"] = 9
    before = _view(env)
    ct = _capital(w, 3)
    assert not w.visible[ct["r"], ct["c"]]
    ct["pop"] += 9
    own, foe = _pair(w, -1, w.BARB)
    w.remove_unit(own["id"])
    w._strike(ct, foe)
    if foe["id"] in w.units:
        w.remove_unit(foe["id"])
    w.yields_dirty = True
    after = _view(env)
    assert _w(w)[0] == 900 and sum(_w(w)) == 900
    assert np.array_equal(before["cities"], after["cities"])


# ---------------------------------------------------------------- ④ determinism and snapshots
def test_restores_exactly_and_other_options_are_refused() -> None:
    cfg = {**ALL_ON, "difficulty": "prince"}
    env = Civ6EraEnv(cfg)
    obs, _ = env.reset(seed=3)
    pol: Any = VICClassicConquestPolicy()
    while not env.world.p["weary_combat"] or env.world.weariness_amenities() < 1:
        obs, *_ = env.step(pol.select_action(obs))  # in the middle of a turn of war
        assert not env.done
    snap = json.loads(json.dumps(env.export_snapshot()))
    assert snap["p"]["weary_combat"] is True
    points = [pl["weariness"] for pl in snap["players"][1:8]]
    assert points == _w(env.world) and sum(points) >= 400
    assert "weariness" not in snap["players"][PLAYER]
    h0, ends = env.state_hash(), []
    for e in (env, Civ6EraEnv(cfg)):
        obs, _ = e.load_snapshot(copy.deepcopy(snap), require_version=True)
        assert e.state_hash() == h0
        pol = VICRandomPolicy(seed=9)
        for _ in range(1500):
            if e.done:
                break
            obs, *_ = e.step(pol.select_action(obs))
        ends.append((e.state_hash(), obs["cities"].tobytes()))
    assert ends[0] == ends[1] and ends[0][0] != h0
    off = Civ6EraEnv({**cfg, **OFF})
    off.reset(seed=3)
    for s, e in ((snap, off), (off.export_snapshot(), env)):
        with pytest.raises(ValueError, match="snapshot pool war_weariness"):
            SnapshotPool([s]).check_env(e)
        with pytest.raises(ValueError, match="mismatch for 'war_weariness'"):
            e.load_snapshot(s)
    SnapshotPool([snap]).check_env(env)


@pytest.mark.parametrize(
    "cfg", [{"stage": "classical", **WEARY}, {**ALL_ON, "difficulty": "prince"}]
)
def test_a_game_ends_and_repeats(cfg: dict[str, Any]) -> None:
    ends = []
    for _ in range(2):
        env = Civ6EraEnv(cfg)
        obs, _ = env.reset(seed=2)
        pol = VICClassicConquestPolicy()
        while not env.done:
            obs, *_ = env.step(pol.select_action(obs))
        assert np.isfinite(obs["cities"]).all()
        ends.append(env.state_hash())
    assert ends[0] == ends[1]
