"""S50: the ``b4`` step of S45 §5.1 -- opt-in ``amenities`` (S45 §1.2, §5.3 #6).

Off by default and then without a trace: the deity 90/90 fingerprints and the pinned v0.6a / b1 / b2 / b3 games are
unchanged.
"""

from __future__ import annotations

import copy
import json
from typing import Any

import numpy as np
import pytest

from bridge.classic_policy import VICClassicConquestPolicy
from sim.env import CONTRACT_VERSION_V06, PH_CITY, V06_DEFAULTS, Civ6EraEnv
from sim.obs_audit import city_candidates, layout_cities
from sim.random_agent import VICRandomPolicy
from sim.rules import load_rules
from sim.snapshot_pool import SnapshotPool
from sim.world import IMP_NONE, PLAYER, World
from tests.sim.deity_fp import DeityFingerprints
from tests.sim.test_s16_medieval_walls_v035 import DEITY_FINGERPRINTS
from tests.sim.test_s33_v04_default_bundle import DEFAULT_FINGERPRINTS
from tests.sim.test_s44_v06a_optin import _add_city, _capital, _start
from tests.sim.test_s47_v06b_b1 import EDGE, ROME, V06A, V06A_DIGESTS, _digest, _view
from tests.sim.test_s48_v06b_b2 import B1_DIGESTS, PEACE

AMEN: dict[str, Any] = {"amenities": True}
OFF: dict[str, Any] = {"amenities": False}
WIDE: dict[str, Any] = {"obs_cities_columns": 20}
B3: dict[str, Any] = {**V06A, **EDGE, **ROME, **PEACE, "loyalty": True}
ALL_ON: dict[str, Any] = {**B3, **AMEN, **WIDE}
# _digest of 8 VIC-Classic-Conquest games each, pinned from ``main`` dad8d6c (before S50)
B2_DIGESTS = {
    "prince": "d3299ac7e7394c6cfaab1f941298224af13d39fd06498577cd1226ddea600095",
    "deity": "078f880b357c474b6461f42a14677da40b10a931dbb1bf236a545fc4b8a740d1",
}
B3_DIGESTS = {
    "prince": "0a2ff2092ac90a272fefefcf6b0a20ed6f5837c3f5608e13553fbbc2777a855b",
    "deity": "d92100031902b202a7ab9027cfb60225a3bb0be334196449cb7fdc5297dcaa4d",
}
LEVELS = [  # (surplus, yields, food, growth): both ends of every level
    (9, 1.2, 1.0, 1.2),
    (5, 1.2, 1.0, 1.2),
    (4, 1.1, 1.0, 1.1),
    (3, 1.1, 1.0, 1.1),
    (2, 1.0, 1.0, 1.0),
    (0, 1.0, 1.0, 1.0),
    (-1, 0.9, 1.0, 0.85),
    (-2, 0.9, 1.0, 0.85),
    (-3, 0.8, 1.0, 0.7),
    (-4, 0.8, 1.0, 0.7),
    (-5, 0.7, 1.0, 0.0),
    (-6, 0.7, 1.0, 0.0),
    (-7, 0.6, 1.0, 0.0),
    (-40, 0.6, 1.0, 0.0),
]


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
    ],
    ids=["v06a", "b1", "b2", "b3"],
)
def test_earlier_games_unchanged(
    opts: dict[str, Any], want: dict[str, str], difficulty: str
) -> None:
    assert _digest({**opts, "difficulty": difficulty, **OFF}) == want[difficulty]


@pytest.mark.parametrize("base", [{"stage": "medieval"}, V06A, B3])
def test_off_leaves_no_trace(base: dict[str, Any]) -> None:
    snaps = []
    for cfg in (base, {**base, **OFF}):
        env = Civ6EraEnv(cfg)
        env.reset(seed=1)
        assert "amenities" not in env.config and "amenities" not in env.v06
        assert "amenity" not in env.world.city_yields(_capital(env.world, 1))
        snaps.append(json.dumps(env.export_snapshot()))
    assert snaps[0] == snaps[1] and "amenit" not in snaps[0]


def test_option_is_validated_and_tagged() -> None:
    for bad in (1, "true", None):
        with pytest.raises(ValueError, match="must be a bool"):
            Civ6EraEnv({"stage": "medieval", "amenities": bad})
    with pytest.raises(ValueError, match="needs stage"):
        Civ6EraEnv({"stage": "ancient", **AMEN})
    for stage in ("classical", "medieval"):
        env, off = Civ6EraEnv({"stage": stage, **AMEN}), Civ6EraEnv({"stage": stage})
        env.reset(seed=0)
        off.reset(seed=0)
        snap = env.export_snapshot()
        assert {k: v for k, v in snap["config"].items() if k in V06_DEFAULTS} == AMEN
        assert env.v06["amenities"] is True
        assert snap["contract_version"] == CONTRACT_VERSION_V06
        assert env.state_hash() != off.state_hash()


def test_numbers_live_in_the_data_table() -> None:
    const = load_rules(stage="medieval").const
    rule = const["amenities"]
    assert "amenities" in const["calibration_targets"]
    assert "⚠️ 확인 필요" in rule["_unverified"] and "1.05" in rule["_unverified"]
    assert {lv["food"] for lv in rule["levels"]} == {1.0}  # S51 (H56 §1.2 #1)
    keys = ("free_citizens", "citizens_per_amenity", "luxury_cities", "palace", "bath")
    assert [rule[k] for k in keys] == [1, 2, 4, 2, 1]


# ---------------------------------------------------------------- ② surplus
def _clear_luxuries(w: World) -> None:
    """No luxury on the map (tests place their own)."""
    lux = [i for i, cls in w.res_class.items() if cls == "luxury"]
    w.resource[np.isin(w.resource, lux)] = -1
    w._lux_tiles = None


def _connect(w: World, city: dict[str, Any], key: str, nth: int) -> tuple[int, int]:
    """Put an improved ``key`` luxury on the ``nth`` tile around ``city``."""
    rows, cols = np.nonzero(w.tile_city == city["id"])
    pos = [
        (r, c)
        for r, c in zip(rows.tolist(), cols.tolist(), strict=True)
        if (r, c) != (city["r"], city["c"])
    ][nth]
    w.resource[pos] = w.res_by_key[key]
    w.improvement[pos] = w.res_imp[w.res_by_key[key]]
    w._lux_tiles = None
    w._recompute_tile_yields()
    return pos


LUXURIES = ("LUXURY_PLANTATION", "LUXURY_MINE", "LUXURY_CAMP")


def test_need_starts_at_three_citizens() -> None:
    w = _start(**AMEN).world
    _clear_luxuries(w)
    ct = _add_city(w, PLAYER)
    need = []
    for pop in range(1, 12):
        ct["pop"] = pop
        need.append(-w.amenity_surplus()[ct["id"]])
    assert need == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5]


def test_palace_and_bath() -> None:
    w = _start(**AMEN).world
    _clear_luxuries(w)
    cap, ct = _capital(w, PLAYER), _add_city(w, PLAYER)
    assert w.amenity_surplus() == {
        cap["id"]: 2,
        ct["id"]: 0,
    }  # the player's cities only
    for x in (cap, ct):
        x["bld"].append("BATH")
    assert w.amenity_surplus() == {cap["id"]: 3, ct["id"]: 1}


def test_a_luxury_needs_the_improvement_and_the_tile() -> None:
    w = _start(**AMEN).world
    _clear_luxuries(w)
    cap = _capital(w, PLAYER)
    pos = _connect(w, cap, "LUXURY_MINE", 0)
    mine = w.res_by_key["LUXURY_MINE"]
    assert w.connected_luxuries() == [mine] and w.amenity_surplus()[cap["id"]] == 3
    _connect(w, cap, "LUXURY_MINE", 1)  # a second copy gives nothing
    assert w.connected_luxuries() == [mine] and w.amenity_surplus()[cap["id"]] == 3
    _connect(w, cap, "LUXURY_CAMP", 2)
    assert w.amenity_surplus()[cap["id"]] == 4
    _clear_luxuries(w)
    _connect(w, cap, "LUXURY_MINE", 0)
    for imp in (IMP_NONE, w.r.improvement_by_key["FARM"]):  # not or wrongly improved
        w.improvement[pos] = imp
        assert w.connected_luxuries() == []
    w.improvement[pos] = w.r.improvement_by_key["MINE"]
    w.tile_owner[pos] = 1  # another civ's luxury
    assert w.connected_luxuries() == []


def test_a_luxury_goes_to_the_four_cities_that_lack_most() -> None:
    w = _start(**AMEN).world
    _clear_luxuries(w)
    cap = _capital(w, PLAYER)
    ids = [_add_city(w, PLAYER)["id"] for _ in range(6)]
    assert ids == sorted(ids)

    def surplus(pops: list[int]) -> list[int]:
        for i, pop in zip(ids, pops, strict=True):
            w.cities[i]["pop"] = pop
        a = w.amenity_surplus()
        assert a[cap["id"]] == 2  # the capital never lacks most here
        return [a[i] for i in ids]

    _connect(w, cap, LUXURIES[0], 0)
    # the lowest ids win a tie
    assert surplus([1, 1, 1, 1, 1, 1]) == [1, 1, 1, 1, 0, 0]
    assert surplus([1, 5, 1, 9, 7, 3]) == [0, -1, 0, -3, -2, 0]
    assert surplus([3, 1, 3, 3, 3, 3]) == [0, 0, 0, 0, 0, -1]
    # the second kind looks at what is left after the first one
    _connect(w, cap, LUXURIES[1], 1)
    assert surplus([1, 1, 1, 1, 1, 1]) == [2, 2, 1, 1, 1, 1]
    assert surplus([9, 9, 9, 9, 1, 1]) == [-2, -2, -2, -2, 0, 0]
    _connect(w, cap, LUXURIES[2], 2)
    assert surplus([1, 1, 1, 1, 1, 1]) == [2, 2, 2, 2, 2, 2]


def test_the_most_a_city_can_have() -> None:
    """3 luxury groups and no entertainment district: +3, +4 with a bath, +2 more in the capital."""
    w = _start(**AMEN).world
    _clear_luxuries(w)
    cap, ct = _capital(w, PLAYER), _add_city(w, PLAYER)
    for i, key in enumerate(LUXURIES):
        _connect(w, cap, key, i)
    assert w.amenity_surplus() == {cap["id"]: 5, ct["id"]: 3}
    for x in (cap, ct):
        x["bld"].append("BATH")
    assert w.amenity_surplus() == {cap["id"]: 6, ct["id"]: 4}


# ---------------------------------------------------------------- ② effects
@pytest.mark.parametrize("loyalty", [False, True])
def test_levels_scale_yields(loyalty: bool) -> None:
    w = _start(**AMEN, loyalty=loyalty).world
    ct = _capital(w, PLAYER)
    if loyalty:
        ct["loyalty"] = 60.0  # the two penalties multiply
    base = w._city_yields_calc(ct, {ct["id"]: 0})
    assert min(base[k] for k in ("food", "prod", "gold", "sci", "cul")) > 0.0
    w.amenities = False
    assert w._city_yields_calc(ct) == {k: v for k, v in base.items() if k != "amenity"}
    w.amenities = True
    for a, yields, food, _ in LEVELS:
        y = w._city_yields_calc(ct, {ct["id"]: a})
        assert y["amenity"] == a and y["upkeep"] == base["upkeep"]
        assert y["food"] == pytest.approx(food * base["food"])
        for k in ("prod", "gold", "sci", "cul", "faith"):
            assert y[k] == pytest.approx(yields * base[k])


def test_levels_scale_growth() -> None:
    w = _start(**AMEN).world
    ct = _capital(w, PLAYER)
    ct.update(food=0.0)
    w._grow(ct, 3.0, 2.0)
    base = ct["food"]
    assert base > 0.0
    for a, _, _, growth in LEVELS:
        ct.update(food=0.0)
        w._grow(ct, 3.0, 2.0, a)
        assert ct["food"] == pytest.approx(growth * base)


def test_growth_stops_at_minus_five_but_hunger_does_not() -> None:
    w = _start(**AMEN).world
    ct = _capital(w, PLAYER)
    for a, pop in ((-5, 4), (-7, 4), (-4, 5)):
        ct.update(food=500.0, pop=4)  # enough in store to grow at once
        w._grow(ct, 9.0, 8.0, a)
        assert ct["pop"] == pop
        assert (ct["food"] == 500.0) is (pop == 4)
    ct.update(food=1.0, pop=4)
    w._grow(ct, 2.0, 8.0, -7)
    assert (ct["pop"], ct["food"]) == (3, 0.0)


def test_the_turn_uses_the_surplus_of_its_start() -> None:
    """Cities that grow earlier in the same end of turn do not change what the later ones get."""
    w = _start(**AMEN).world
    _clear_luxuries(w)
    cap = _capital(w, PLAYER)
    a, b = _add_city(w, PLAYER, pop=2), _add_city(w, PLAYER, pop=12)
    a.update(food=500.0)
    b.update(food=500.0)
    w.yields_dirty = True
    per = w.player_yields()["per"]
    assert {i: y["amenity"] for i, y in per.items()} == {
        cap["id"]: 2,
        a["id"]: 0,
        b["id"]: -5,
    }
    w.end_turn()
    assert (a["pop"], b["pop"]) == (3, 12) and w.amenity_surplus()[a["id"]] == -1


def test_only_the_player_has_amenities() -> None:
    w, off = _start(**AMEN).world, _start().world
    for pid in range(1, w.BARB):
        x, y = (z.cities[z.owner_alive_cities(pid)[0]] for z in (w, off))
        x["pop"] = y["pop"] = 15
        assert w.city_yields(x) == off.city_yields(y)
    ct = _capital(w, 1)
    w._capture_city(PLAYER, ct)
    assert w.amenity_surplus()[ct["id"]] == -6  # 14 citizens, no palace any more
    assert w.player_yields()["per"][ct["id"]]["amenity"] == -6


# ---------------------------------------------------------------- ③ column 18
def test_column_18_is_the_clipped_surplus() -> None:
    env = _start(**AMEN, **WIDE)
    w = env.world
    _clear_luxuries(w)
    ct = _capital(w, PLAYER)
    for pop, want in ((1, 0.4), (5, 0.0), (6, 0.0), (7, -0.2), (25, -2.0), (40, -2.0)):
        ct["pop"] = pop
        w.yields_dirty = True
        assert _view(env)["cities"][0, 16:].tolist() == pytest.approx([0, 0, want, 0])
    assert env.city_extra_features(own=ct, amenity=30)[2] == 2.0


def test_columns_need_their_own_rule() -> None:
    for cfg, on in (({}, []), (AMEN, [18]), ({"loyalty": True}, [16, 17])):
        row = _view(_start(**cfg, **WIDE))["cities"][0]
        assert [i for i in range(16, 20) if row[i] != 0.0] == on


@pytest.mark.parametrize("cfg", [{**V06A, **AMEN}, {**B3, **AMEN}])
def test_columns_in_real_games(cfg: dict[str, Any]) -> None:
    """16 and 20 columns show the same game; column 18 is always the current surplus, foreign rows hide it."""
    cfg = {**cfg, "difficulty": "prince"}
    narrow, wide = Civ6EraEnv(cfg), Civ6EraEnv({**cfg, **WIDE})
    a, _ = narrow.reset(seed=3)
    b, _ = wide.reset(seed=3)
    pol = VICClassicConquestPolicy()
    signs: set[float] = set()
    foreign = 0
    for i in range(2500):
        if wide.done:
            break
        assert np.array_equal(a["cities"], b["cities"][:, :16])
        rows = b["cities"][b["cities_mask"]]
        own, ext = rows[rows[:, 1] == 1.0], rows[rows[:, 1] == 0.0]
        foreign += len(ext)
        assert not ext[:, 16:19].any() and (np.abs(rows[:, 18]) <= 2.0).all()
        want = sorted(wide.world.amenity_surplus().values())
        if len(want) == len(own):
            assert np.allclose(
                np.sort(own[:, 18]), np.clip(np.array(want) / 5.0, -2, 2)
            )
        signs |= set(np.sign(own[:, 18]).tolist())
        if i % 97 == 0:
            _, arr, msk = layout_cities(city_candidates(wide), "B")
            assert np.array_equal(arr, b["cities"])
            assert np.array_equal(msk, b["cities_mask"])
            assert narrow.state_hash() == wide.state_hash()
        action = pol.select_action(a)
        a, *_ = narrow.step(action)
        b, *_ = wide.step(action)
    assert foreign and signs == {-1.0, 0.0, 1.0}


def test_foreign_population_does_not_reach_the_player() -> None:
    """Growth, a palace or luxuries of an unseen civ change nothing the agent sees."""
    env = _start(**AMEN, **WIDE)
    w = env.world
    before = _view(env)
    for pid in range(1, w.n_major):
        ct = _capital(w, pid)
        assert not w.visible[ct["r"], ct["c"]]
        ct["pop"] += 9
    lux = np.isin(w.resource, [i for i, c in w.res_class.items() if c == "luxury"])
    for r, c in np.argwhere(lux & (w.tile_owner > 0)):
        w.improvement[r, c] = w.res_imp[int(w.resource[r, c])]
    w.yields_dirty = True
    after = _view(env)
    assert all(np.array_equal(before[k], after[k]) for k in before)


# ---------------------------------------------------------------- ④ determinism and snapshots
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
        ends.append((e.state_hash(), obs["cities"].tobytes()))
    assert ends[0] == ends[1] and ends[0][0] != h0
    off = Civ6EraEnv({**cfg, **OFF})
    off.reset(seed=3)
    for s, e in ((snap, off), (off.export_snapshot(), env)):
        with pytest.raises(ValueError, match="snapshot pool"):
            SnapshotPool([s]).check_env(e)
        with pytest.raises(ValueError, match="mismatch"):
            e.load_snapshot(s)
    SnapshotPool([snap]).check_env(env)


def test_alone_or_with_everything_a_game_ends_and_repeats() -> None:
    for cfg in ({"stage": "classical", **AMEN}, {**ALL_ON, "difficulty": "prince"}):
        ends = []
        for _ in range(2):
            env = Civ6EraEnv(cfg)
            obs, _ = env.reset(seed=5)
            pol = VICRandomPolicy(seed=5)
            while not env.done and env.world.turn < 70:
                obs, *_ = env.step(pol.select_action(obs))
                if env.phase == PH_CITY and not env.done:
                    assert np.isfinite(obs["cities"]).all()
            ends.append(env.state_hash())
        assert ends[0] == ends[1]
