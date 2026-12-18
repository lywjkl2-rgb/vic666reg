"""L1: S02 calibration fixes from H02 (P0/P1): harvest formula, 40% boosts, city combat,
Deity early-war pressure, GS historic moments."""

from __future__ import annotations

import numpy as np
import pytest

from sim.env import Civ6EraEnv
from sim.hexgrid import DIRS
from sim.world import PLAYER, World
from tests.sim.test_rules import _settle_capital


class _FixedRoll:
    """Wraps the World RNG; ``random()`` returns a fixed roll, everything else is delegated."""

    def __init__(self, real, roll: float) -> None:
        self._real, self._roll = real, roll

    def random(self, *a, **k):  # noqa: ANN002, ANN003
        return self._roll

    def __getattr__(self, name):  # noqa: ANN001
        return getattr(self._real, name)


def _cap(w: World) -> dict:
    return w.cities[w.players[PLAYER]["capital"]]


# ---------------------------------------------------------------- 1. harvest
@pytest.mark.parametrize("kind,expected", [
    ("WOODS", {"production": 10.0}),
    ("RAINFOREST", {"production": 5.0, "food": 5.0}),
    ("MARSH", {"food": 10.0}),
])
def test_harvest_t1_online_values(env: Civ6EraEnv, kind: str, expected: dict) -> None:
    env.reset(seed=1)
    w = env.world
    assert w.chop_progress() == 0.0
    assert w.chop_yields(kind, 0, 0) == pytest.approx(expected)


def test_harvest_bonus_resource_uses_its_yield_type(env: Civ6EraEnv) -> None:
    env.reset(seed=1)
    w = env.world
    r, c = int(w.grid.tile_rows[0]), int(w.grid.tile_cols[0])
    for key, ykind in (("WHEAT", "food"), ("DEER", "production"), ("STONE", "production")):
        w.resource[r, c] = next(x["id"] for x in env.rules.resources if x["key"] == key)
        assert w.chop_yields("BONUS_RESOURCE", r, c) == pytest.approx({ykind: 12.5})


def test_harvest_scales_with_tech_and_civic_progress(env: Civ6EraEnv) -> None:
    env.reset(seed=1)
    w = env.world
    for i in range(7):
        w.p["tech_done"][i] = True  # 7/77
    for i in range(7):
        w.p["civic_done"][i] = True  # 7/61 > 7/77
    p = 7 / 61
    assert w.chop_progress() == pytest.approx(p)
    assert w.chop_yields("WOODS", 0, 0)["production"] == pytest.approx(20.0 * (1 + 9 * p) * 0.5)


def test_chop_applies_both_rainforest_yields(env: Civ6EraEnv) -> None:
    _settle_capital(env)
    w = env.world
    cap = _cap(w)
    r, c = next((cap["r"] + dr, cap["c"] + dc) for dr, dc in DIRS if w.passable[w.terrain[cap["r"] + dr, cap["c"] + dc]])
    w.feature[r, c] = 2
    w.resource[r, c] = -1
    w.improvement[r, c] = 0
    w.p["tech_done"][env.rules.tech_by_key["BRONZE_WORKING"]] = True
    uid = w.spawn_unit(PLAYER, w.BUILDER, r, c, near=False)
    if uid < 0:
        pytest.skip("tile occupied")
    cap["prod"] = 1
    gains = w.chop_yields("RAINFOREST", r, c)
    food0, prog0 = cap["food"], cap["prog"][1]
    w.chop(w.units[uid])
    assert cap["food"] == pytest.approx(food0 + gains["food"])
    assert cap["prog"][1] == pytest.approx(prog0 + gains["production"])
    assert w.feature[r, c] == 0


# ---------------------------------------------------------------- 2. boosts
def test_eureka_and_inspiration_are_40_percent(env: Civ6EraEnv) -> None:
    env.reset(seed=1)
    w = env.world
    t = env.rules.tech_by_key["WRITING"]
    c = env.rules.civic_by_key["CRAFTSMANSHIP"]
    w._boost_tech(t)
    w._boost_civic(c)
    assert w.p["tech_prog"][t] == pytest.approx(0.4 * env.rules.tech_cost(t))
    assert w.p["civic_prog"][c] == pytest.approx(0.4 * env.rules.civic_cost(c))


# ---------------------------------------------------------------- 3. city combat
def test_city_combat_formula(env: Civ6EraEnv) -> None:
    _settle_capital(env)
    w = env.world
    cap = _cap(w)
    r, c = cap["r"], cap["c"]
    # move any player unit out of the capital tile
    for occ in (w.mil, w.civ):
        if occ[r, c] >= 0:
            w.remove_unit(int(occ[r, c]))
    w.hills[r, c] = 0
    assert w.players[PLAYER]["best_melee"] == 20  # starting Warrior
    assert w.city_strength(cap) == 10 + 3  # max(10, 20-10) + palace
    w.hills[r, c] = 1
    assert w.city_strength(cap) == 16  # + hills
    w.hills[r, c] = 0
    gid = w.spawn_unit(PLAYER, w.WARRIOR, r, c, near=False)
    assert w.city_strength(cap) == 20 + 3  # garrison base CS
    w.remove_unit(gid)
    w._add_walls(cap)
    cap["bld"] += ["CAMPUS", "HOLY_SITE"]
    assert w.city_strength(cap) == 13 + 3 + 2 * 2
    w.spawn_unit(PLAYER, env.rules.item_by_key["SPEARMAN"], r + 3, c, near=True, radius=3)
    assert w.players[PLAYER]["best_melee"] == 25
    assert w.city_strength(cap) == 15 + 3 + 3 + 4  # best melee 25-10
    # population no longer adds strength
    cap["pop"] = 9
    assert w.city_strength(cap) == 15 + 3 + 3 + 4


def test_ai_city_combat_includes_deity_bonus(env: Civ6EraEnv) -> None:
    env.reset(seed=7)
    w = env.world
    city = w.cities[w.players[1]["capital"]]
    if w.mil[city["r"], city["c"]] >= 0:
        w.remove_unit(int(w.mil[city["r"], city["c"]]))
    base = w.city_strength(city)
    city["owner"] = PLAYER
    w.players[PLAYER]["best_melee"] = w.players[1]["best_melee"]
    as_player = w.city_strength(city)
    city["owner"] = 1
    assert base == as_player + 4


# ---------------------------------------------------------------- 4. Deity war pressure
def _war_setup(env: Civ6EraEnv, turn: int) -> World:
    _settle_capital(env)
    w = env.world
    w.turn = turn
    pl = w.players[1]
    pl["met"] = True
    cap = _cap(w)
    ai_cap = w.cities[pl["capital"]]
    # bring the AI capital "within 18 tiles" by moving the player's capital record next to it
    w.cities[cap["id"]]["r"], w.cities[cap["id"]]["c"] = ai_cap["r"], ai_cap["c"] + 10
    return w


def test_no_ai_war_before_turn_8(env: Civ6EraEnv) -> None:
    w = _war_setup(env, 7)
    w.rng = _FixedRoll(w.rng, 0.0)
    w._ai_war_check(1, (w.cities[w.players[1]["capital"]]["r"], w.cities[w.players[1]["capital"]]["c"]))
    assert not w.players[1]["at_war"]


@pytest.mark.parametrize("player_mil_units,roll,expect_war", [
    (0, 0.05, True),    # AI >= 1.8x player -> 10% chance, roll 0.05 declares
    (12, 0.05, False),  # player strong -> base 2% chance, roll 0.05 does not
    (12, 0.01, True),
])
def test_ai_war_chance_conditional_on_superiority(env: Civ6EraEnv, player_mil_units: int, roll: float,
                                                  expect_war: bool) -> None:
    w = _war_setup(env, 8)
    for u in list(w.units.values()):
        if u["owner"] == PLAYER and w.it_military[u["type"]]:
            w.remove_unit(u["id"])
    cap = _cap(w)
    for _ in range(player_mil_units):
        w.spawn_unit(PLAYER, env.rules.item_by_key["SPEARMAN"], cap["r"], cap["c"], near=True, radius=4)
    ratio = w.owner_military_strength(1) / max(1e-9, w.military_strength())
    assert (ratio >= 1.8) == (player_mil_units == 0)
    w.rng = _FixedRoll(w.rng, roll)
    ai_cap = w.cities[w.players[1]["capital"]]
    w._ai_war_check(1, (ai_cap["r"], ai_cap["c"]))
    assert w.players[1]["at_war"] == expect_war
    if expect_war:
        raiders = [u for u in w.units.values() if u["owner"] == 1 and u["role"] == "war"]
        assert len(raiders) == min(5, sum(1 for u in w.units.values() if u["owner"] == 1
                                         and w.it_military[u["type"]] and w.it_ranged[u["type"]] == 0
                                         and w.city_at[u["r"], u["c"]] < 0))
        assert len(raiders) >= 4


def _siege(seed: int, defended: bool) -> bool:
    """5 Deity warriors start adjacent to the player's capital at war. Returns True if the capital falls."""
    env = Civ6EraEnv()
    _settle_capital(env, seed=seed)
    w = env.world
    cap = _cap(w)
    for u in list(w.units.values()):
        if u["owner"] == PLAYER:
            w.remove_unit(u["id"])
    w.players[1]["at_war"] = True
    w.players[1]["met"] = True
    placed = 0
    for dr, dc in DIRS + ((0, 2), (-2, 2), (-2, 0), (0, -2), (2, -2), (2, 0)):
        r, c = cap["r"] + dr, cap["c"] + dc
        if placed < 5 and w.passable[w.terrain[r, c]] and w.mil[r, c] < 0 and w.city_at[r, c] < 0:
            if w.spawn_unit(1, w.WARRIOR, r, c, near=False, role="war") >= 0:
                placed += 1
    if defended:
        gid = w.spawn_unit(PLAYER, env.rules.item_by_key["SPEARMAN"], cap["r"], cap["c"], near=False)
        w.units[gid]["fort"] = True
        w._add_walls(cap)
    for _ in range(8):
        w.end_turn()
        if w.p["capital_lost"]:
            return True
    return False


def test_undefended_capital_falls_defended_capital_holds() -> None:
    seeds = range(8)
    undefended = sum(_siege(s, defended=False) for s in seeds)
    defended = sum(_siege(s, defended=True) for s in seeds)
    assert undefended >= 6, undefended   # giving up on defence is punished
    assert defended <= 2, defended       # a garrison + Ancient Walls can hold
    assert defended < undefended


# ---------------------------------------------------------------- 5. historic moments
def test_historic_moment_values(env: Civ6EraEnv) -> None:
    env.reset(seed=1)
    w = env.world
    mo = env.rules.const["era"]["moments"]
    assert (mo["meet_civilization"], mo["meet_city_state"], mo["pantheon_founded"], mo["tribal_village"]) == (1, 1, 2, 1)
    assert (mo["barbarian_camp_cleared_near"], mo["barbarian_camp_cleared_far"]) == (3, 2)


def test_moments_meet_village_pantheon(env: Civ6EraEnv) -> None:
    _settle_capital(env)
    w = env.world
    e0 = w.p["era_score"]
    # meet one major + one city-state by exposing their capitals
    w.players[1]["met"] = False
    cs = w.n_major
    w.players[cs]["met"] = False
    before = w.p["era_score"]
    for pid in (1, cs):
        ct = w.cities[w.players[pid]["capital"]]
        uid = w.spawn_unit(PLAYER, w.SCOUT, ct["r"], ct["c"] + 2, near=True, radius=3)
        assert uid >= 0
    w.refresh_vision()
    assert w.players[1]["met"] and w.players[cs]["met"]
    assert w.p["era_score"] - before == 2
    # tribal village
    scout = next(u for u in w.units.values() if u["owner"] == PLAYER and u["type"] == w.SCOUT)
    w.village[scout["r"], scout["c"]] = 1
    before = w.p["era_score"]
    w._pop_village(scout)
    assert w.p["era_score"] - before == 1
    # pantheon
    w.p["faith"] = 100.0
    before = w.p["era_score"]
    w.choose_pantheon(0)
    assert w.p["era_score"] - before == 2
    assert w.p["era_score"] > e0


@pytest.mark.parametrize("dist_from_city,expected", [(4, 3), (9, 2)])
def test_moment_camp_cleared_near_vs_far(env: Civ6EraEnv, dist_from_city: int, expected: int) -> None:
    _settle_capital(env)
    w = env.world
    cap = _cap(w)
    cid = w.next_camp
    w.next_camp += 1
    r, c = cap["r"], cap["c"] + dist_from_city
    w.camps[cid] = {"id": cid, "r": r, "c": c, "alert_turn": -1, "target": -1, "last_spawn": 0}
    w.camp[r, c] = cid
    before = w.p["era_score"]
    w._clear_camp(cid, PLAYER)
    assert w.p["era_score"] - before == expected
    assert w.p["moments"]["barbarian_camp_cleared_near" if expected == 3 else "barbarian_camp_cleared_far"] == 1


# ---------------------------------------------------------------- contract shape guard
def test_contract_shapes_unchanged_and_reserved_slots_false(env: Civ6EraEnv) -> None:
    obs, _ = env.reset(seed=3)
    assert env.ACTION_SPACE_SIZE == 96
    assert obs["local_map"].shape == (17, 17, 14) and obs["action_mask"].shape == (96,)
    rng = np.random.default_rng(0)
    for _ in range(150):
        obs, _r, t, tr, _ = env.step(int(rng.choice(np.flatnonzero(obs["action_mask"]))))
        assert not obs["action_mask"][92:].any()
        if t or tr:
            break
