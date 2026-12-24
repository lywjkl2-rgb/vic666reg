"""L1: S06 / CONTRACT v0.3.1 medieval siege balance (stage="medieval" only).

- SIEGE_TOWER adjacent: melee damage 85% to the city HP, 15% to the walls; capture at 0 HP with walls standing
- slot 2: SLINGER -> CATAPULT (ENGINEERING) -> TREBUCHET (MACHINERY); Catapult->Trebuchet 85 gold
- bombard units: x1.0 to walls and city HP, no counter-attack, -17 strength vs units
- Deity AI: capital Medieval Walls from T62, free upgrades at most 1 unit every 2 turns
- T55 judgement dark_delta 3 / golden_delta 8
- T56 relay snapshot with catapults / trebuchets restores bit for bit
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from sim.env import A_PRODUCE, A_RANGED, A_UPGRADE, Civ6EraEnv
from sim.hexgrid import DIRS
from sim.random_agent import VICRandomPolicy
from sim.snapshot_pool import play_to_era_relay
from sim.world import MK_CAPTURE_CITY, PLAYER, World
from tests.sim.test_rules import _settle_capital
from tests.sim.test_s03_classical import (
    _cap,
    _city_decision,
    _clear_tile,
    _only_unit_decision,
    _own_neighbor,
    _tech,
)

GOLDEN, NORMAL, DARK = 1, 0, -1


@pytest.fixture
def menv() -> Civ6EraEnv:
    return Civ6EraEnv({"stage": "medieval"})


def _item(w: World, key: str) -> int:
    return w.r.item_by_key[key]


def _siege(env: Civ6EraEnv, medieval_walls: bool = True, seed: int = 5) -> tuple[World, dict, dict]:
    _settle_capital(env, seed=seed)
    w = env.world
    ai = w.cities[w.players[1]["capital"]]
    w.players[1]["at_war"] = True
    w.players[1]["met"] = True
    _clear_tile(w, ai["r"], ai["c"])
    w._add_walls(ai)
    if medieval_walls:
        w._add_medieval_walls(ai, 100)  # S16 🔄 v0.3.5: +100 (pool 200)
    r, c = ai["r"] + DIRS[3][0], ai["c"] + DIRS[3][1]
    _clear_tile(w, r, c)
    uid = w.spawn_unit(PLAYER, w.MAN_AT_ARMS, r, c, near=False)
    w._damage = lambda sa, sd: 40.0  # fixed combat roll
    return w, ai, w.units[uid]


def _support(w: World, city: dict, k: int, ut: int) -> dict:
    r, c = city["r"] + DIRS[k][0], city["c"] + DIRS[k][1]
    _clear_tile(w, r, c)
    uid = w.spawn_unit(PLAYER, ut, r, c, near=False)
    assert uid >= 0
    return w.units[uid]


def _hit(w: World, att: dict, city: dict) -> None:
    att.update(hp=100, attacked=False, mp=2)
    w._melee_city(att, city)


def _bombard_unit(w: World, city: dict, key: str) -> dict:
    r, c = city["r"] + 2 * DIRS[2][0], city["c"] + 2 * DIRS[2][1]
    _clear_tile(w, r, c)
    return w.units[w.spawn_unit(PLAYER, _item(w, key), r, c, near=False)]


# ---------------------------------------------------------------- (1) siege tower breach
@pytest.mark.parametrize("medieval_walls,wall0", [(True, 200), (False, 100)])  # S16 🔄 v0.3.5: 200 (was 300)
def test_siege_tower_sends_85_percent_to_the_city(menv: Civ6EraEnv, medieval_walls: bool, wall0: int) -> None:
    w, ai, maa = _siege(menv, medieval_walls)
    assert (ai["hp"], ai["wall_hp"]) == (200, wall0)
    _hit(w, maa, ai)
    assert (ai["hp"], ai["wall_hp"]) == (200, wall0 - 6)  # no tower: walls x0.15
    _support(w, ai, 5, w.TOWER)
    _hit(w, maa, ai)
    assert (ai["hp"], ai["wall_hp"]) == (166, wall0 - 12)  # 0.85 * 40 = 34 city, 0.15 * 40 = 6 walls


def test_rams_still_only_work_on_ancient_walls(menv: Civ6EraEnv) -> None:
    w, ai, maa = _siege(menv, medieval_walls=True)
    _support(w, ai, 0, w.RAM)
    _hit(w, maa, ai)
    assert (ai["hp"], ai["wall_hp"]) == (200, 194)  # S16 🔄 v0.3.5 (was 294)
    w2, ai2, maa2 = _siege(Civ6EraEnv({"stage": "medieval"}), medieval_walls=False)
    _support(w2, ai2, 0, w2.RAM)
    _hit(w2, maa2, ai2)
    assert (ai2["hp"], ai2["wall_hp"]) == (200, 60)  # ram vs ancient walls: x1.0 to the walls (v0.2.1)


def test_tower_assault_captures_with_walls_standing(menv: Civ6EraEnv) -> None:
    w, ai, maa = _siege(menv, medieval_walls=True)
    _support(w, ai, 5, w.TOWER)
    ai["hp"] = 30
    assert ai["wall_hp"] == 200  # S16 🔄 v0.3.5 (was 300)
    _hit(w, maa, ai)
    # 0.85 * 40 = 34 > 30: the city falls with 194 wall HP left (capture resets HP to 50, walls to 0)
    assert ai["owner"] == PLAYER and (maa["r"], maa["c"]) == (ai["r"], ai["c"])
    assert (ai["hp"], ai["wall_hp"]) == (50, 0)
    assert w.p["captured_ai_capitals"] == 1


def test_zero_hp_walled_city_can_be_entered(menv: Civ6EraEnv) -> None:
    w, ai, maa = _siege(menv, medieval_walls=True)
    ai["hp"] = 0
    assert ai["wall_hp"] > 0
    maa.update(hp=100, attacked=False, mp=2)
    assert w.move_kind(maa, ai["r"], ai["c"]) == MK_CAPTURE_CITY


def test_classical_stage_walls_unchanged() -> None:
    cenv = Civ6EraEnv({"stage": "classical"})
    _settle_capital(cenv, seed=5)
    w = cenv.world
    assert w.TOWER < 0 and not any(w.it_bombard)
    assert "siege_tower_city_share" in w.wall_dmg  # data present, but no tower can exist in this stage


# ---------------------------------------------------------------- (2) catapult / trebuchet
def test_slot2_catapult_then_trebuchet(menv: Civ6EraEnv) -> None:
    _settle_capital(menv)
    w = menv.world
    cap = _cap(w)
    assert w.slot_item(PLAYER, 2) == w.SLINGER
    _tech(w, "ENGINEERING")
    cat, tre = _item(w, "CATAPULT"), _item(w, "TREBUCHET")
    assert w.slot_item(PLAYER, 2) == cat and w.item_cost_for(PLAYER, 2) == pytest.approx(60.0)
    assert (w.it_combat[cat], w.it_ranged[cat], w.it_range[cat], w.it_bombard[cat]) == (23, 35, 2, True)
    obs = _city_decision(menv, cap["id"])
    assert obs["action_mask"][A_PRODUCE + 2]
    _tech(w, "MACHINERY")
    assert w.slot_item(PLAYER, 2) == tre and w.item_cost_for(PLAYER, 2) == pytest.approx(100.0)
    assert (w.it_combat[tre], w.it_ranged[tre], w.it_range[tre], w.it_bombard[tre]) == (35, 45, 2, True)
    assert w._complete_item(cap, 2)
    assert max(w.units.values(), key=lambda u: u["id"])["type"] == tre
    cenv = Civ6EraEnv({"stage": "classical"})
    _settle_capital(cenv)
    _tech(cenv.world, "ENGINEERING")
    assert cenv.world.slot_item(PLAYER, 2) == cenv.world.SLINGER


def test_catapult_upgrades_to_trebuchet_for_85_gold(menv: Civ6EraEnv) -> None:
    _settle_capital(menv)
    w = menv.world
    cat, tre = _item(w, "CATAPULT"), _item(w, "TREBUCHET")
    assert w.upgrade_cost(cat, tre) == pytest.approx(85.0)
    cap = _cap(w)
    r, c = _own_neighbor(w, cap, 2)
    uid = w.spawn_unit(PLAYER, cat, r, c, near=False)
    w.p["gold"] = 100.0
    assert w.upgrade_target(w.units[uid]) == -1  # needs MACHINERY
    _tech(w, "MACHINERY")
    w.p["gold"] = 84.0
    assert w.upgrade_target(w.units[uid]) == -1
    w.p["gold"] = 85.0
    obs = _only_unit_decision(menv, uid)
    assert obs["action_mask"][A_UPGRADE]
    menv._apply(A_UPGRADE)
    assert w.units[uid]["type"] == tre and w.p["gold"] == pytest.approx(0.0)


def test_bombard_hits_walls_at_full_strength_without_counter(menv: Civ6EraEnv) -> None:
    w, ai, _ = _siege(menv, medieval_walls=True)
    tre = _bombard_unit(w, ai, "TREBUCHET")
    w.ranged_attack(tre, ai["r"], ai["c"])
    assert (ai["hp"], ai["wall_hp"], tre["hp"]) == (200, 160, 100)  # x1.0 to walls, no counter-attack (S16: was 260)
    ai["wall_hp"] = 0
    tre.update(attacked=False, mp=2)
    w.ranged_attack(tre, ai["r"], ai["c"])
    assert ai["hp"] == 160  # walls down: x1.0 to the city HP (normal ranged x0.5)
    xb = _bombard_unit(w, ai, "CROSSBOWMAN")
    ai["wall_hp"] = 200  # S16 🔄 v0.3.5: pool 200 (was 300 -> 280)
    w.ranged_attack(xb, ai["r"], ai["c"])
    assert ai["wall_hp"] == 180  # normal ranged stays x0.5


def test_bombard_is_weak_against_units(menv: Civ6EraEnv) -> None:
    _settle_capital(menv)
    w = menv.world
    cap = _cap(w)
    r, c = _own_neighbor(w, cap, 0)
    cat = w.units[w.spawn_unit(PLAYER, _item(w, "CATAPULT"), r, c, near=False)]
    r2, c2 = r + 2 * DIRS[0][0], c + 2 * DIRS[0][1]
    _clear_tile(w, r2, c2)
    w.city_at[r2, c2] = -1
    bid = w.spawn_unit(w.BARB, w.WARRIOR, r2, c2, near=False)
    seen = []
    w._damage = lambda sa, sd: seen.append((sa, sd)) or 10.0
    w.ranged_attack(cat, r2, c2)
    sa_expected = w.unit_strength(cat, False, w.BARB, ranged=True) - 17
    assert seen[0][0] == pytest.approx(sa_expected)
    assert w.units[bid]["hp"] == 90


def test_bombard_through_the_action_mask(menv: Civ6EraEnv) -> None:
    w, ai, _ = _siege(menv, medieval_walls=True)
    tre = _bombard_unit(w, ai, "TREBUCHET")
    w.refresh_vision()
    obs = _only_unit_decision(menv, tre["id"])
    tgt = [i for i, rr, cc in w.ranged_targets(tre) if (rr, cc) == (ai["r"], ai["c"])]
    assert tgt and obs["action_mask"][A_RANGED + tgt[0]]
    menv._apply(A_RANGED + tgt[0])
    assert ai["wall_hp"] == 160  # S16 🔄 v0.3.5 (was 260)


# ---------------------------------------------------------------- (3) Deity AI pacing
def test_ai_capital_medieval_walls_from_t62(menv: Civ6EraEnv) -> None:
    _settle_capital(menv)
    w = menv.world
    assert int(w.ai_med["capital_walls_turn"]) == 62
    ai_cap = w.cities[w.players[1]["capital"]]
    w._add_walls(ai_cap)
    for turn in (56, 61):
        w.turn = turn
        ai_cap["prod"] = -1
        w._ai_turn()
        assert ai_cap["prod"] != w.WALLS and "MEDIEVAL_WALLS" not in ai_cap["bld"]
    w.turn = 62
    ai_cap["prod"] = -1
    ai_cap["prog"][13] = 1000.0
    w._ai_turn()
    assert "MEDIEVAL_WALLS" in ai_cap["bld"]


def test_ai_free_upgrades_one_unit_every_two_turns(menv: Civ6EraEnv) -> None:
    _settle_capital(menv)
    w = menv.world
    old_types = {w.WARRIOR, w.SLINGER, _item(w, "SPEARMAN"), w.ARCHER}
    for pid in range(1, w.n_major):  # give every AI several old units
        cap = w.cities[w.players[pid]["capital"]]
        for _ in range(4):
            w.spawn_unit(pid, w.WARRIOR, cap["r"], cap["c"], near=True, radius=3)

    def upgraded(turn: int) -> int:
        w.turn = turn
        before = {uid: u["type"] for uid, u in w.units.items() if 1 <= u["owner"] < w.n_major}
        w._ai_turn()
        return sum(1 for uid, t in before.items() if uid in w.units and t in old_types
                   and w.units[uid]["type"] in (w.MAN_AT_ARMS, w.CROSSBOWMAN))

    alive = sum(1 for pid in range(1, w.n_major) if w.players[pid]["alive"])
    assert upgraded(55) == 0
    assert upgraded(57) == 0  # odd turn
    assert upgraded(58) == alive  # one unit per AI major
    assert upgraded(59) == 0


# ---------------------------------------------------------------- (4) T55 thresholds
@pytest.mark.parametrize("delta,age", [(2, DARK), (3, NORMAL), (7, NORMAL), (8, GOLDEN)])
def test_t55_thresholds_3_and_8(menv: Civ6EraEnv, delta: int, age: int) -> None:
    _settle_capital(menv)
    w = menv.world
    tr = w.C["era"]["medieval_transition"]
    assert (tr["dark_delta"], tr["golden_delta"]) == (3, 8)
    w.turn = 55
    w.p["era"] = 1
    w.p["era_score"] = delta
    w.end_turn()
    assert (w.p["era"], w.p["age"], w.p["classical_era_score"]) == (2, age, delta)


# ---------------------------------------------------------------- T56 snapshot with bombard units
def _hash_run(env: Civ6EraEnv, obs: dict, n: int, seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        if env.done:
            break
        a = int(rng.choice(np.flatnonzero(obs["action_mask"])))
        obs, *_ = env.step(a)
        out.append(env.state_hash())
    return out


@pytest.mark.parametrize("seed", [3, 4])  # S07: seed 2 -> 3 (seed 2 no longer reaches T56 under v0.3.2)
def test_t56_snapshot_with_catapults_is_deterministic(menv: Civ6EraEnv, seed: int) -> None:
    snap = play_to_era_relay(menv, VICRandomPolicy(seed).select_action, seed, target_era=2)
    assert snap is not None
    w = menv.world
    for t in ("ENGINEERING", "MACHINERY", "CONSTRUCTION"):
        w.p["tech_done"][w.r.tech_by_key[t]] = True
    cap = _cap(w) if w.players[PLAYER]["capital"] >= 0 else None
    assert cap is not None
    ids = [w.spawn_unit(PLAYER, _item(w, k), cap["r"], cap["c"], near=True, radius=3)
           for k in ("CATAPULT", "TREBUCHET", "SIEGE_TOWER")]
    assert all(i >= 0 for i in ids)
    snap = json.loads(json.dumps(menv.export_snapshot()))
    envs = [Civ6EraEnv({"stage": "medieval"}) for _ in range(2)]
    obs = [e.load_snapshot(snap)[0] for e in envs]
    assert envs[0].state_hash() == envs[1].state_hash() == menv.state_hash()
    w2 = envs[0].world
    assert [w2.r.items[w2.units[i]["type"]]["key"] for i in ids] == ["CATAPULT", "TREBUCHET", "SIEGE_TOWER"]
    assert w2.slot_item(PLAYER, 2) == _item(w2, "TREBUCHET")
    assert _hash_run(envs[0], obs[0], 300, seed) == _hash_run(envs[1], obs[1], 300, seed)
