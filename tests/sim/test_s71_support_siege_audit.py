"""S71: what the simulator does today with BATTERING_RAM / SIEGE_TOWER and with the strike of a walled city.

Read-only audit (docs/submissions/S71.md): these tests pin the current rules, also where they differ from the public
Civilopedia. A later opt-in rule has to keep them green with its switch off.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sim.env import (
    A_FORTIFY,
    A_MOVE,
    A_PASS,
    A_PROMOTE,
    A_RANGED,
    PH_UNIT,
    Civ6EraEnv,
)
from sim.hexgrid import DIRS
from sim.world import MK_ATTACK_UNIT, MK_ILLEGAL, MK_MOVE, PLAYER, World
from tests.sim.test_s03_classical import _only_unit_decision
from tests.sim.test_s07_siege_escort_v032 import (
    _ai_city_cleared,
    _escort_setup,
    _put,
    _ring,
)

SUPPORT = ("BATTERING_RAM", "SIEGE_TOWER")
CLASS_COLUMNS = slice(2, 9)  # SETTLER BUILDER SCOUT MELEE RANGED CAVALRY OTHER
STRENGTH, CHARGES, PROMOTABLE = 13, 14, 15


@pytest.fixture
def menv() -> Civ6EraEnv:
    return Civ6EraEnv({"stage": "medieval"})


def _walled(env: Civ6EraEnv, medieval_walls: bool = False) -> tuple[World, dict]:
    """The AI capital at war with the player, empty grass around it, ancient (or medieval) walls."""
    w, ai = _ai_city_cleared(env)
    if not medieval_walls:
        ai["bld"].remove("MEDIEVAL_WALLS")
        ai.update(walls_hp=100, wall_hp=100)
    w._damage = lambda sa, sd: 40.0  # type: ignore[method-assign]
    return w, ai


def _row(env: Civ6EraEnv, key: str) -> np.ndarray:
    """Row 0 of ``obs["units"]`` when a fresh unit ``key`` of the player decides."""
    w, _, x, _ = _escort_setup(env)
    return _only_unit_decision(env, _put(w, PLAYER, key, *x)["id"])["units"][0].copy()


# ---------------------------------------------------------------- ① observation
@pytest.mark.parametrize("columns", [16, 18])
def test_support_rows_have_a_class_of_their_own(columns: int) -> None:
    env = Civ6EraEnv({"stage": "medieval", "obs_units_columns": columns})
    expected = {  # class column, base strength
        "SCOUT": (2, 10),
        "WARRIOR": (3, 20),
        "ARCHER": (4, 25),
        "CATAPULT": (4, 35),
        "TREBUCHET": (4, 45),
        "HEAVY_CHARIOT": (5, 28),
        "BATTERING_RAM": (6, 0),
        "SIEGE_TOWER": (6, 0),
    }
    for key, (cls, strength) in expected.items():
        row = _row(env, key)
        assert row.shape == (columns,) and row[0] == row[1] == 1.0
        assert row[CLASS_COLUMNS].tolist() == [float(i == cls) for i in range(7)], key
        assert row[STRENGTH] == pytest.approx(strength / 50.0), key
        assert row[CHARGES] == row[PROMOTABLE] == 0.0


def test_class_other_means_support_unit(menv: Civ6EraEnv) -> None:
    """The trader shares the class, but it never stands on the map."""
    menv.reset(seed=5)
    items = menv.world.r.items
    other = {i["key"]: i["kind"] for i in items if i.get("unit_class") == 6}
    assert other == {
        "TRADER": "trader",
        "BATTERING_RAM": "unit",
        "SIEGE_TOWER": "unit",
    }


def test_ram_and_tower_rows_are_identical() -> None:
    """They break different walls, but nothing in the row tells them apart."""
    ram, tower = (_row(Civ6EraEnv({"stage": "medieval"}), k) for k in SUPPORT)
    assert np.array_equal(ram, tower)


# ---------------------------------------------------------------- ② action mask
@pytest.mark.parametrize("key", SUPPORT)
def test_support_mask_is_move_pass_fortify(menv: Civ6EraEnv, key: str) -> None:
    w, _, x, y = _escort_setup(menv)
    unit = _put(w, PLAYER, key, *y)
    mask = _only_unit_decision(menv, unit["id"])["action_mask"]
    assert menv.phase == PH_UNIT and mask[A_PASS] and mask[A_FORTIFY]
    assert not mask[A_PROMOTE] and not mask[A_RANGED : A_RANGED + 18].any()
    legal = set(np.flatnonzero(mask).tolist())
    assert legal <= {A_PASS, A_FORTIFY, *range(A_MOVE, A_MOVE + 6)}
    assert mask[A_MOVE + DIRS.index((x[0] - y[0], x[1] - y[1]))]


@pytest.mark.parametrize("key", SUPPORT)
def test_support_may_join_one_combat_unit(menv: Civ6EraEnv, key: str) -> None:
    w, _, x, y = _escort_setup(menv)
    unit = _put(w, PLAYER, key, *y)
    step = A_MOVE + DIRS.index((x[0] - y[0], x[1] - y[1]))
    for escort, legal in (
        ("WARRIOR", True),
        ("ARCHER", True),
        ("CATAPULT", True),
        ("SCOUT", True),
        ("BUILDER", True),  # another layer
        ("BATTERING_RAM", False),
        ("SIEGE_TOWER", False),
    ):
        other = _put(w, PLAYER, escort, *x)
        assert _only_unit_decision(menv, unit["id"])["action_mask"][step] == legal
        w.remove_unit(other["id"])


def test_stacked_units_do_not_move_together(menv: Civ6EraEnv) -> None:
    """There is no linked formation: the escort leaves the ram behind."""
    w, _, x, y = _escort_setup(menv)
    escort, ram = _put(w, PLAYER, "WARRIOR", *x), _put(w, PLAYER, "BATTERING_RAM", *x)
    assert (w.mil[x], w.sup[x]) == (escort["id"], ram["id"])
    w.do_move(escort, *y, MK_MOVE)
    assert (ram["r"], ram["c"]) == x and w.mil[x] == ram["id"]


def test_support_cannot_attack(menv: Civ6EraEnv) -> None:
    w, ai = _walled(menv)
    ram = _put(w, PLAYER, "BATTERING_RAM", *_ring(ai, 0))
    assert w.move_kind(ram, ai["r"], ai["c"]) == MK_ILLEGAL
    foe = _put(w, 1, "WARRIOR", *_ring(ai, 0, 2))
    assert w.move_kind(ram, foe["r"], foe["c"]) == MK_ILLEGAL
    ai["hp"] = 0  # nor walk into a fallen city
    assert w.move_kind(ram, ai["r"], ai["c"]) == MK_ILLEGAL


def test_fortify_of_a_support_unit_is_a_pass_with_a_defence_bonus(
    menv: Civ6EraEnv,
) -> None:
    w, _, x, _ = _escort_setup(menv)
    ram = _put(w, PLAYER, "BATTERING_RAM", *x)
    before = w.unit_strength(ram, True, 1)
    fresh = dict(ram)
    results: dict[int, dict[str, Any]] = {}
    for action in (A_PASS, A_FORTIFY):
        ram.update(fresh)
        _only_unit_decision(menv, ram["id"])
        menv._apply(action)
        results[action] = dict(ram)
    a, b = results[A_PASS], results[A_FORTIFY]
    assert a["done"] and b["done"] and not a["acted"] and not b["acted"]  # both heal
    assert {k for k in a if a[k] != b[k]} == {"fort", "mp"}
    assert w.unit_strength(ram, True, 1) - before == w.combat["fortify_bonus"] == 4
    # and a melee attacker still overruns it
    w.players[1].update(at_war=True, met=True)
    foe = _put(w, 1, "WARRIOR", x[0] + DIRS[0][0], x[1] + DIRS[0][1])
    w.do_move(foe, *x, MK_ATTACK_UNIT)
    assert ram["id"] not in w.units


# ---------------------------------------------------------------- ③ where the wall support works
@pytest.mark.parametrize("key", SUPPORT)
def test_support_works_next_to_the_city_only(menv: Civ6EraEnv, key: str) -> None:
    w, ai = _walled(menv)
    unit = _put(w, PLAYER, key, *_ring(ai, 0, 2))
    assert not w.siege_breach(PLAYER, ai)
    w.do_move(unit, *_ring(ai, 0), MK_MOVE)
    assert w.siege_breach(PLAYER, ai)
    assert not w.siege_breach(1, ai)  # only for its owner


@pytest.mark.parametrize("side", [0, 3])
def test_every_melee_attacker_profits_wherever_it_stands(
    menv: Civ6EraEnv, side: int
) -> None:
    """Same tile as the ram (0) or the far side of the city (3); the wall takes 40 instead of 6."""
    w, ai = _walled(menv)
    att = _put(w, PLAYER, "WARRIOR", *_ring(ai, side))
    w._melee_city(att, ai)
    assert ai["wall_hp"] == 94  # x0.15
    ai["wall_hp"] = 100
    ram = _put(w, PLAYER, "BATTERING_RAM", *_ring(ai, 0))
    assert (w.sup[_ring(ai, 0)] == ram["id"]) == (side == 0)
    att["hp"] = 100
    w._melee_city(att, ai)
    assert (ai["wall_hp"], ai["hp"]) == (60, 200)  # x1.0


@pytest.mark.parametrize("attacker", ["SPEARMAN", "HEAVY_CHARIOT", "KNIGHT", "SCOUT"])
def test_current_rule_does_not_ask_for_the_attacker_class(
    menv: Civ6EraEnv, attacker: str
) -> None:
    """Civilopedia: only melee and anti-cavalry units profit. Here cavalry and scouts do as well."""
    w, ai = _walled(menv)
    _put(w, PLAYER, "BATTERING_RAM", *_ring(ai, 0))
    w._melee_city(_put(w, PLAYER, attacker, *_ring(ai, 1)), ai)
    assert ai["wall_hp"] == 60


def test_medieval_walls_need_the_tower(menv: Civ6EraEnv) -> None:
    w, ai = _walled(menv, medieval_walls=True)
    ram = _put(w, PLAYER, "BATTERING_RAM", *_ring(ai, 0))
    assert not w.siege_breach(PLAYER, ai)
    w.remove_unit(ram["id"])
    _put(w, PLAYER, "SIEGE_TOWER", *_ring(ai, 0))
    assert w.siege_breach(PLAYER, ai)


# ---------------------------------------------------------------- ④ what the shaping potential can see
def test_only_damage_moves_the_observed_city_hp(menv: Civ6EraEnv) -> None:
    """The shaping reward reads column 7 of the known capitals: a ram that arrives changes nothing there."""
    w, ai = _walled(menv)
    ram = _put(w, PLAYER, "BATTERING_RAM", *_ring(ai, 0, 2))
    att = _put(w, PLAYER, "WARRIOR", *_ring(ai, 1))
    w.refresh_vision()

    def hp() -> int:
        w.refresh_vision()
        return int(w.known_cities[ai["id"]]["hp"])

    assert hp() == 300
    w.do_move(ram, *_ring(ai, 0), MK_MOVE)
    assert hp() == 300
    w._melee_city(att, ai)
    assert hp() == 260


# ---------------------------------------------------------------- ⑤ strike of a walled city
def test_strike_power_is_the_city_strength(menv: Civ6EraEnv) -> None:
    """Civilopedia: the strongest ranged unit the civ has built. Here building one changes nothing."""
    w, ai = _walled(menv)
    target = _put(w, PLAYER, "WARRIOR", *_ring(ai, 0, 2))
    seen: list[float] = []
    w._damage = lambda sa, sd: seen.append(sa) or 1.0  # type: ignore[method-assign,func-returns-value]
    w._strike(ai, target)
    _put(w, 1, "CROSSBOWMAN", *_ring(ai, 3))
    w._strike(ai, target)
    assert seen == [w.city_strength(ai)] * 2
    _put(w, 1, "MAN_AT_ARMS", ai["r"], ai["c"])  # a melee garrison does
    w._strike(ai, target)
    assert seen[2] == w.city_strength(ai) > seen[0]


def test_strike_ignores_an_escorted_ram(menv: Civ6EraEnv) -> None:
    w, ai = _walled(menv)
    ram = _put(w, PLAYER, "BATTERING_RAM", *_ring(ai, 0))
    w._city_strikes()
    assert ram["hp"] == 60
    escort = _put(w, PLAYER, "WARRIOR", *_ring(ai, 0))
    w._city_strikes()
    assert (ram["hp"], escort["hp"]) == (60, 60)
