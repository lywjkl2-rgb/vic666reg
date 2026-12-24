"""L1: S07 / CONTRACT v0.3.2 Civ6 siege & support layer (stage="medieval" only).

- walls repair only after 3 turns without damage (``turn - last_damaged_turn >= 3``)
- Under Siege: every passable ring-1 tile held by an enemy combat unit or in enemy melee/cavalry ZoC
  -> city HP regen 0 (otherwise +20/turn)
- support escort stacking: 1 support unit + 1 friendly combat unit per tile, never 2 support / 2 combat;
  an escorted support unit cannot be attacked until its escort is destroyed
- T56 snapshot with ``last_damaged_turn`` and stacked units restores bit for bit
- ancient / classical stages unchanged, tensors unchanged (Discrete(96))
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from sim.env import A_MOVE, OBS_SPEC, Civ6EraEnv
from sim.hexgrid import DIRS
from sim.mapgen import T_GRASS, T_MOUNTAIN, T_OCEAN
from sim.random_agent import VICRandomPolicy
from sim.snapshot_pool import play_to_era_relay
from sim.world import MK_ATTACK_UNIT, MK_ILLEGAL, MK_MOVE, NEVER_DAMAGED, PLAYER, World
from tests.sim.conftest import random_rollout
from tests.sim.test_rules import _settle_capital
from tests.sim.test_s03_classical import _cap, _clear_tile, _only_unit_decision
from tests.sim.test_s06_siege_v031 import _hash_run, _hit, _siege


@pytest.fixture
def menv() -> Civ6EraEnv:
    return Civ6EraEnv({"stage": "medieval"})


def _item(w: World, key: str) -> int:
    return w.r.item_by_key[key]


def _ring(city: dict, k: int, dist: int = 1) -> tuple[int, int]:
    return city["r"] + dist * DIRS[k][0], city["c"] + dist * DIRS[k][1]


def _grass(w: World, r: int, c: int) -> None:
    _clear_tile(w, r, c)
    w.terrain[r, c] = T_GRASS
    w.hills[r, c] = 0


def _put(w: World, owner: int, key: str, r: int, c: int) -> dict:
    uid = w.spawn_unit(owner, _item(w, key), r, c, near=False)
    assert uid >= 0
    return w.units[uid]


def _ai_city_cleared(env: Civ6EraEnv) -> tuple[World, dict]:
    """AI capital at war with the player, ring 1 + ring 2 turned into empty flat grassland."""
    w, ai, maa = _siege(env, medieval_walls=True)
    w.remove_unit(maa["id"])
    for k in range(6):
        for d in (1, 2):
            _grass(w, *_ring(ai, k, d))
    for k in range(6):  # the ring-2 tiles between the straight ones
        r, c = _ring(ai, k)
        _grass(w, r + DIRS[(k + 1) % 6][0], c + DIRS[(k + 1) % 6][1])
    return w, ai


def _layers_consistent(w: World) -> None:
    """Each unit sits in exactly one layer; a ``sup`` tile is a support unit escorted by a friendly combat unit."""
    for u in w.units.values():
        r, c = u["r"], u["c"]
        assert [w.mil[r, c], w.civ[r, c], w.sup[r, c]].count(u["id"]) == 1
    for r, c in zip(*np.nonzero(w.sup >= 0)):
        s, m = w.units[int(w.sup[r, c])], w.units[int(w.mil[r, c])]
        assert w.it_support[s["type"]] and w.is_combat(m["type"]) and s["owner"] == m["owner"]


# ---------------------------------------------------------------- (1) wall repair cooldown
def test_walls_repair_only_after_three_undamaged_turns(menv: Civ6EraEnv) -> None:
    w, ai, maa = _siege(menv, medieval_walls=True)
    assert ai["last_damaged_turn"] == NEVER_DAMAGED and w.wall_repair_ready(ai)
    t0 = w.turn
    _hit(w, maa, ai)
    assert (ai["hp"], ai["wall_hp"], ai["last_damaged_turn"]) == (200, 194, t0)  # S16 🔄 v0.3.5: pool 200 (was 294)
    for dt in (0, 1, 2):
        w.turn = t0 + dt
        w._heal_city(ai)
        assert ai["wall_hp"] == 194, dt  # still inside the 3-turn cooldown
    w.turn = t0 + 3
    w._heal_city(ai)
    assert ai["wall_hp"] == 200  # S16 🔄 v0.3.5: repair capped at 200 (was 300)


def test_new_damage_restarts_the_cooldown(menv: Civ6EraEnv) -> None:
    w, ai, maa = _siege(menv, medieval_walls=True)
    t0 = w.turn
    _hit(w, maa, ai)
    w.turn = t0 + 2
    _hit(w, maa, ai)  # damaged again on t0+2
    assert (ai["wall_hp"], ai["last_damaged_turn"]) == (188, t0 + 2)  # S16 🔄 v0.3.5 (was 288)
    w.turn = t0 + 4
    w._heal_city(ai)
    assert ai["wall_hp"] == 188
    w.turn = t0 + 5
    w._heal_city(ai)
    assert ai["wall_hp"] == 200  # 188 + 20, capped at 200 (S16 🔄 v0.3.5, was 300)


def test_city_hp_heals_first_and_walls_take_the_rest(menv: Civ6EraEnv) -> None:
    w, ai, _ = _siege(menv, medieval_walls=True)
    ai.update(hp=190, wall_hp=100, last_damaged_turn=w.turn - 3)
    w._heal_city(ai)
    assert (ai["hp"], ai["wall_hp"]) == (200, 110)  # 10 to the city, the remaining 10 to the walls


@pytest.mark.parametrize("stage", ["ancient", "classical"])
def test_older_stages_repair_without_cooldown(stage: str) -> None:
    env = Civ6EraEnv({"stage": stage})
    _settle_capital(env, seed=5)
    w = env.world
    ai = w.cities[w.players[1]["capital"]]
    assert "last_damaged_turn" not in ai and not w.medieval
    if stage == "classical":
        w._add_walls(ai)
        ai.update(hp=200, wall_hp=40)
        w._damage_city(ai, 20.0, PLAYER, ranged=True)
        assert ai["wall_hp"] == 30 and "last_damaged_turn" not in ai
        w._heal_city(ai)
        assert ai["wall_hp"] == 50  # immediate repair (CONTRACT v0.2.1 unchanged)
    else:
        ai["hp"] = 150
        w._heal_city(ai)
        assert ai["hp"] == 170


# ---------------------------------------------------------------- (2) Under Siege
def test_three_melee_units_besiege_through_zoc(menv: Civ6EraEnv) -> None:
    w, ai = _ai_city_cleared(menv)
    units = [_put(w, PLAYER, "MAN_AT_ARMS", *_ring(ai, k)) for k in (0, 2, 4)]
    assert w.under_siege(ai)  # tiles 1, 3, 5 lie in the ZoC of their two occupied neighbours
    ai.update(hp=100, last_damaged_turn=w.turn)
    w._heal_city(ai)
    assert ai["hp"] == 100  # no regen while besieged
    w.remove_unit(units[2]["id"])
    assert not w.under_siege(ai)  # tile 4 is free and outside any ZoC
    w._heal_city(ai)
    assert ai["hp"] == 120


def test_ranged_units_exert_no_zoc_but_occupy(menv: Civ6EraEnv) -> None:
    w, ai = _ai_city_cleared(menv)
    for k in (0, 2, 4):
        _put(w, PLAYER, "CROSSBOWMAN", *_ring(ai, k))
    assert not w.under_siege(ai)  # crossbows have no ZoC
    for k in (1, 3, 5):
        _put(w, PLAYER, "CROSSBOWMAN", *_ring(ai, k))
    assert w.under_siege(ai)  # every ring-1 tile occupied by an enemy combat unit


def test_support_units_and_friends_do_not_besiege(menv: Civ6EraEnv) -> None:
    w, ai = _ai_city_cleared(menv)
    for k in range(6):
        _put(w, PLAYER, "SIEGE_TOWER", *_ring(ai, k))
    assert not w.under_siege(ai)  # support units are not combat units and exert no ZoC
    w2, ai2 = _ai_city_cleared(Civ6EraEnv({"stage": "medieval"}))
    w2.players[1]["at_war"] = False
    for k in (0, 2, 4):
        _put(w2, PLAYER, "MAN_AT_ARMS", *_ring(ai2, k))
    assert not w2.under_siege(ai2)  # not at war -> not an enemy


def test_impassable_ring_tiles_are_ignored(menv: Civ6EraEnv) -> None:
    w, ai = _ai_city_cleared(menv)
    for k in range(1, 6):
        w.terrain[_ring(ai, k)] = T_MOUNTAIN if k % 2 else T_OCEAN
    assert not w.under_siege(ai)
    _put(w, PLAYER, "CROSSBOWMAN", *_ring(ai, 0))
    assert w.under_siege(ai)  # the only passable ring-1 tile is held by an enemy combat unit
    for k in range(6):
        w.terrain[_ring(ai, k)] = T_MOUNTAIN
    _clear_tile(w, *_ring(ai, 0))
    assert not w.under_siege(ai)  # no passable ring-1 tile at all: never besieged


def test_siege_stops_player_city_regen_in_end_turn(menv: Civ6EraEnv) -> None:
    _settle_capital(menv, seed=5)
    w = menv.world
    cap = _cap(w)
    w.players[1]["at_war"] = True
    w.players[1]["met"] = True
    for k in range(6):
        _grass(w, *_ring(cap, k))
    for k in (0, 2, 4):
        u = _put(w, 1, "MAN_AT_ARMS", *_ring(cap, k))
        u["role"] = "garrison"
    w._ai_turn = lambda: None  # keep the besiegers in place
    w._barbarian_turn = lambda: None
    cap["hp"] = 120
    w.end_turn()
    assert w.under_siege(cap) and cap["hp"] == 120
    for k in (0, 2, 4):
        _clear_tile(w, *_ring(cap, k))
    w.end_turn()
    assert cap["hp"] == 140


# ---------------------------------------------------------------- (3) escort stacking
def _escort_setup(env: Civ6EraEnv) -> tuple[World, dict, tuple[int, int], tuple[int, int]]:
    _settle_capital(env, seed=5)
    w = env.world
    cap = _cap(w)
    x = _ring(cap, 0, 2)
    y = (x[0] + DIRS[3][0], x[1] + DIRS[3][1])  # == ring-1 tile 0
    for t in (x, y, (x[0] + DIRS[0][0], x[1] + DIRS[0][1]), (x[0] + DIRS[1][0], x[1] + DIRS[1][1])):
        _grass(w, *t)
    return w, cap, x, y


def test_support_stacks_with_one_combat_unit(menv: Civ6EraEnv) -> None:
    w, _, x, y = _escort_setup(menv)
    maa = _put(w, PLAYER, "MAN_AT_ARMS", *x)
    tower = _put(w, PLAYER, "SIEGE_TOWER", *y)
    assert w.move_kind(tower, *x) == MK_MOVE
    w.do_move(tower, *x, MK_MOVE)
    assert (w.mil[x], w.sup[x], tower["r"], tower["c"]) == (maa["id"], tower["id"], *x)
    _layers_consistent(w)
    ram = _put(w, PLAYER, "BATTERING_RAM", *y)
    assert w.move_kind(ram, *x) == MK_ILLEGAL  # never 2 support units
    w.remove_unit(ram["id"])
    knight = _put(w, PLAYER, "KNIGHT", *y)
    assert w.move_kind(knight, *x) == MK_ILLEGAL  # never 2 combat units
    # the escort walks away: the tower is alone again
    w.remove_unit(knight["id"])
    maa["mp"] = 2
    w.do_move(maa, *y, w.move_kind(maa, *y))
    assert (w.mil[x], w.sup[x], w.mil[y]) == (tower["id"], -1, maa["id"])
    # a combat unit may join a lone support unit
    maa["mp"] = 2
    assert w.move_kind(maa, *x) == MK_MOVE
    w.do_move(maa, *x, MK_MOVE)
    assert (w.mil[x], w.sup[x]) == (maa["id"], tower["id"])
    _layers_consistent(w)


def test_two_lone_support_units_never_share(menv: Civ6EraEnv) -> None:
    w, _, x, y = _escort_setup(menv)
    _put(w, PLAYER, "SIEGE_TOWER", *x)
    ram = _put(w, PLAYER, "BATTERING_RAM", *y)
    assert w.move_kind(ram, *x) == MK_ILLEGAL


def test_stacking_move_through_the_action_mask(menv: Civ6EraEnv) -> None:
    w, _, x, y = _escort_setup(menv)
    maa = _put(w, PLAYER, "MAN_AT_ARMS", *x)
    tower = _put(w, PLAYER, "SIEGE_TOWER", *y)
    k = DIRS.index((x[0] - y[0], x[1] - y[1]))
    obs = _only_unit_decision(menv, tower["id"])
    assert obs["action_mask"][A_MOVE + k]
    menv.step(A_MOVE + k)
    assert (w.mil[x], w.sup[x]) == (maa["id"], tower["id"])


def test_escorted_support_cannot_be_attacked(menv: Civ6EraEnv) -> None:
    w, _, x, _y = _escort_setup(menv)
    w.players[1]["at_war"] = True
    w.players[1]["met"] = True
    maa = _put(w, PLAYER, "MAN_AT_ARMS", *x)
    tower = _put(w, PLAYER, "SIEGE_TOWER", *x)
    assert (w.mil[x], w.sup[x]) == (maa["id"], tower["id"])
    e = (x[0] + DIRS[0][0], x[1] + DIRS[0][1])
    enemy = _put(w, 1, "KNIGHT", *e)
    w._damage = lambda sa, sd: 30.0
    # melee: the escort is the defender
    assert w.move_kind(enemy, *x) == MK_ATTACK_UNIT
    w.do_move(enemy, *x, MK_ATTACK_UNIT)
    assert (maa["hp"], tower["hp"]) == (70, 100)
    # ranged: the escort is the target
    xb = _put(w, 1, "CROSSBOWMAN", *(x[0] + DIRS[1][0], x[1] + DIRS[1][1]))
    assert any((r, c) == x for _, r, c in w.ranged_targets(xb))
    w.ranged_attack(xb, *x)
    assert (maa["hp"], tower["hp"]) == (40, 100)
    # the escort falls: the tower is alone (attacker does not advance) and can now be overrun
    maa["hp"] = 10
    enemy.update(hp=100, mp=4, attacked=False)
    w.do_move(enemy, *x, MK_ATTACK_UNIT)
    assert maa["id"] not in w.units and (w.mil[x], w.sup[x]) == (tower["id"], -1)
    assert (enemy["r"], enemy["c"]) == e
    enemy.update(hp=100, mp=4, attacked=False)
    del w._damage  # real combat roll: a support unit with no strength is overrun
    assert w.move_kind(enemy, *x) == MK_ATTACK_UNIT
    w.do_move(enemy, *x, MK_ATTACK_UNIT)
    assert tower["id"] not in w.units
    _layers_consistent(w)


def test_escorted_tower_still_breaches(menv: Civ6EraEnv) -> None:
    w, ai, maa = _siege(menv, medieval_walls=True)
    tower = _put(w, PLAYER, "SIEGE_TOWER", maa["r"], maa["c"])  # stacked on the attacking Man-at-Arms
    assert w.sup[maa["r"], maa["c"]] == tower["id"]
    _hit(w, maa, ai)
    assert (ai["hp"], ai["wall_hp"]) == (166, 194)  # 85 / 15 split (CONTRACT v0.3.1; S16 🔄 pool 200, was 294)


@pytest.mark.parametrize("stage", ["ancient", "classical"])
def test_no_stacking_before_medieval(stage: str) -> None:
    env = Civ6EraEnv({"stage": stage})
    w, _, x, y = _escort_setup(env)
    _put(w, PLAYER, "WARRIOR", *x)
    ram = _put(w, PLAYER, "BATTERING_RAM", *y)
    assert w.move_kind(ram, *x) == MK_ILLEGAL
    assert (w.sup >= 0).sum() == 0


def test_capture_kills_stacked_garrison_and_support(menv: Civ6EraEnv) -> None:
    w, ai, maa = _siege(menv, medieval_walls=False)
    g = _put(w, 1, "MAN_AT_ARMS", ai["r"], ai["c"])
    s = _put(w, 1, "BATTERING_RAM", ai["r"], ai["c"])
    assert (w.mil[ai["r"], ai["c"]], w.sup[ai["r"], ai["c"]]) == (g["id"], s["id"])
    ai.update(hp=0, wall_hp=0)
    w._take_city(maa, ai)
    assert g["id"] not in w.units and s["id"] not in w.units
    assert ai["owner"] == PLAYER and w.mil[ai["r"], ai["c"]] == maa["id"] and w.sup[ai["r"], ai["c"]] == -1


def test_random_medieval_rollout_keeps_layers_consistent(menv: Civ6EraEnv) -> None:
    def check(*_):  # type: ignore[no-untyped-def]
        _layers_consistent(menv.world)

    _, _info, obs = random_rollout(menv, seed=3, n_steps=600, on_step=check)
    assert menv.ACTION_SPACE_SIZE == 96
    for k, (shape, dtype) in OBS_SPEC.items():
        assert obs[k].shape == shape and obs[k].dtype == dtype, k


# ---------------------------------------------------------------- (4) T56 snapshot
@pytest.mark.parametrize("seed", [0, 3])
def test_t56_snapshot_with_stacks_and_cooldown(menv: Civ6EraEnv, seed: int) -> None:
    snap = play_to_era_relay(menv, VICRandomPolicy(seed).select_action, seed, target_era=2)
    assert snap is not None
    w = menv.world
    cap = _cap(w)
    x = None
    for k in range(6):
        r, c = _ring(cap, k)
        if w.passable[w.terrain[r, c]] and w.mil[r, c] < 0 and w.civ[r, c] < 0 and w.city_at[r, c] < 0:
            x = (r, c)
            break
    if x is None:
        x = _ring(cap, 0)
        _grass(w, *x)
    maa = _put(w, PLAYER, "MAN_AT_ARMS", *x)
    tower = _put(w, PLAYER, "SIEGE_TOWER", *x)
    cap["last_damaged_turn"] = w.turn - 1
    snap = json.loads(json.dumps(menv.export_snapshot()))
    assert "sup" in snap["arrays"]
    envs = [Civ6EraEnv({"stage": "medieval"}) for _ in range(2)]
    obs = [e.load_snapshot(snap)[0] for e in envs]
    assert envs[0].state_hash() == envs[1].state_hash() == menv.state_hash()
    w2 = envs[0].world
    assert (w2.mil[x], w2.sup[x]) == (maa["id"], tower["id"])
    assert w2.cities[cap["id"]]["last_damaged_turn"] == w.turn - 1
    assert _hash_run(envs[0], obs[0], 300, seed) == _hash_run(envs[1], obs[1], 300, seed)


def test_pre_v032_snapshot_loads_with_defaults(menv: Civ6EraEnv) -> None:
    _settle_capital(menv, seed=5)
    snap = json.loads(json.dumps(menv.export_snapshot()))
    del snap["arrays"]["sup"]
    for ct in snap["cities"]:
        del ct["last_damaged_turn"]
    env2 = Civ6EraEnv({"stage": "medieval"})
    env2.load_snapshot(snap)
    w2 = env2.world
    assert (w2.sup >= 0).sum() == 0
    assert all(ct["last_damaged_turn"] == NEVER_DAMAGED for ct in w2.cities.values())
    assert env2.state_hash() == menv.state_hash()


def test_older_stage_snapshots_carry_no_escort_layer() -> None:
    for stage in ("ancient", "classical"):
        env = Civ6EraEnv({"stage": stage})
        _settle_capital(env, seed=5)
        snap = env.export_snapshot()
        assert "sup" not in snap["arrays"]
        assert all("last_damaged_turn" not in ct for ct in snap["cities"])
