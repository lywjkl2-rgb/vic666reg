"""L1: S05 / CONTRACT v0.3 -- stage="medieval" (T1~T80) and the T56 era-relay snapshot.

- tensors / Discrete(96) unchanged; ancient and classical isolated (see also the S03/S04 suites)
- tier-2 tech slots 11/12/14/15 (STIRRUPS, APPRENTICESHIP, MACHINERY, CASTLES) and tech_civic[26..30] 0/.25/.5/.75/1
- APPRENTICESHIP: +1 production on mines
- production tier: MAN_AT_ARMS, CROSSBOWMAN, KNIGHT, SIEGE_TOWER, MEDIEVAL_WALLS (+ strategic fallbacks)
- upgrades Legion->Man-at-Arms 55G, Archer->Crossbowman 125G, Heavy Chariot->Knight 160G
- medieval walls: rams useless, siege tower adjacent -> full melee damage
- T55 -> T56 era judgement on the classical delta, global[26] = 2.0, Deity AI medieval tier-up
- play_to_era_relay(..., target_era=2) snapshot: lossless, 300-step deterministic
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from eval.contract_checker import verify_env_contract
from sim.env import A_PRODUCE, A_TECH, A_UPGRADE, PH_TECH, Civ6EraEnv
from sim.hexgrid import DIRS
from sim.random_agent import VICRandomPolicy
from sim.rules import load_rules
from sim.snapshot_pool import (
    SnapshotPool,
    play_to_era_relay,
    read_snapshot,
    save_snapshot,
)
from sim.world import IMP_MINE, PLAYER, World
from tests.sim.conftest import refresh_decision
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


# ---------------------------------------------------------------- config / tensors / tables
def test_medieval_config_tensors_and_tables(menv: Civ6EraEnv) -> None:
    assert menv.max_turns == 80 and menv.medieval and menv.classical
    assert Civ6EraEnv({"stage": "medieval", "max_turns": 60}).max_turns == 60
    a, c = Civ6EraEnv(), Civ6EraEnv({"stage": "classical"})
    oa, _ = a.reset(seed=1)
    oc, _ = c.reset(seed=1)
    om, _ = menv.reset(seed=1)
    for k in oa:
        assert om[k].shape == oa[k].shape == oc[k].shape and om[k].dtype == oa[k].dtype, k
    assert om["action_mask"].shape == (96,)
    rm, rc = load_rules(stage="medieval"), load_rules(stage="classical")
    assert len(rc.techs) == 16 and len(rm.techs) == 20
    assert [t["key"] for t in rm.techs[:16]] == [t["key"] for t in rc.techs]
    assert [(t["key"], t["slot"]) for t in rm.techs[16:]] == [
        ("STIRRUPS", 11), ("APPRENTICESHIP", 12), ("MACHINERY", 14), ("CASTLES", 15)]
    assert [it["key"] for it in rm.items[:18]] == [it["key"] for it in rc.items]
    online = {it["key"]: it["cost_standard"] * rm.speed for it in rm.items[18:]}
    assert online == {"MAN_AT_ARMS": 80, "CROSSBOWMAN": 90, "KNIGHT": 110, "SIEGE_TOWER": 50, "MEDIEVAL_WALLS": 110,
                      "CATAPULT": 60, "TREBUCHET": 100}  # v0.3.1 adds the bombard units
    w = menv.world
    assert (w.it_combat[w.MAN_AT_ARMS], w.it_combat[w.KNIGHT], w.it_moves[w.KNIGHT]) == (45, 50, 4)
    assert (w.it_ranged[w.CROSSBOWMAN], w.it_combat[w.CROSSBOWMAN], w.it_range[w.CROSSBOWMAN]) == (40, 30, 2)
    targets = rm.const["calibration_targets"]
    for k in ("era.medieval_transition", "ai_behaviour.medieval", "city.medieval_walls_hp"):
        assert k in targets


# ---------------------------------------------------------------- tier-2 tech slots
def test_tier2_tech_slot_promotion_and_encoding(menv: Civ6EraEnv) -> None:
    _settle_capital(menv)
    w = menv.world
    stir = w.r.tech_by_key["STIRRUPS"]
    hr = w.r.tech_by_key["HORSEBACK_RIDING"]
    w.p["tech_done"][w.r.tech_by_key["ANIMAL_HUSBANDRY"]] = True
    assert w.tech_for_slot(11) == hr
    enc = lambda: refresh_decision(menv)["tech_civic"][26]
    assert enc() == 0.0
    w.p["tech_boost"][hr] = True
    assert enc() == 0.25
    w.p["tech_done"][hr] = True
    assert w.tech_for_slot(11) == stir and enc() == 0.5
    w.p["tech_boost"][stir] = True
    assert enc() == 0.75
    # the agent picks STIRRUPS through action 52 + 11
    w.p["cur_tech"] = -1
    w.p["cur_civic"] = 0
    obs = refresh_decision(menv)
    assert menv.phase == PH_TECH and obs["action_mask"][A_TECH + 11]
    menv._apply(A_TECH + 11)
    assert w.p["cur_tech"] == stir
    w._complete_tech(stir)
    assert enc() == 1.0
    assert not refresh_decision(menv)["action_mask"][A_TECH + 11] or menv.phase != PH_TECH
    # slot 13 (CURRENCY) has no tier 2 and keeps the v0.2 encoding
    cur = w.r.tech_by_key["CURRENCY"]
    w.p["tech_boost"][cur] = True
    assert refresh_decision(menv)["tech_civic"][28] == 0.5


def test_tier2_prerequisites(menv: Civ6EraEnv) -> None:
    _settle_capital(menv)
    w = menv.world
    mach = w.r.tech_by_key["MACHINERY"]
    _tech(w, "ENGINEERING")
    assert w.tech_for_slot(14) == mach and not w.tech_available(mach)  # also needs ARCHERY + IRON_WORKING
    _tech(w, "ARCHERY")
    _tech(w, "IRON_WORKING")
    assert w.tech_available(mach)
    castles = w.r.tech_by_key["CASTLES"]
    assert w.tech_for_slot(15) == 15
    _tech(w, "CONSTRUCTION")
    assert w.tech_for_slot(15) == castles and w.tech_available(castles)


def test_classical_stage_has_no_tier2(env: Civ6EraEnv) -> None:
    cenv = Civ6EraEnv({"stage": "classical"})
    _settle_capital(cenv)
    w = cenv.world
    _tech(w, "HORSEBACK_RIDING")
    _tech(w, "CONSTRUCTION")
    assert w.tech_for_slot(11) == 11 and w.tech_for_slot(15) == 15
    assert w.slot_item(PLAYER, 9) == w.RAM  # no siege tower before stage='medieval'


def test_apprenticeship_adds_one_production_to_mines(menv: Civ6EraEnv) -> None:
    _settle_capital(menv)
    w = menv.world
    cap = _cap(w)
    r, c = _own_neighbor(w, cap, 0)
    w.hills[r, c] = 1
    w.improvement[r, c] = IMP_MINE
    w._recompute_tile_yields()
    cap["pop"] = 6  # works the mine either way
    p0 = w.city_yields(cap)["prod"]
    _tech(w, "APPRENTICESHIP")
    assert w.city_yields(cap)["prod"] == pytest.approx(p0 + 1.0)
    cenv = Civ6EraEnv({"stage": "classical"})  # no APPRENTICESHIP outside the medieval stage
    assert "APPRENTICESHIP" not in cenv.rules.tech_by_key


def test_build_mine_and_archer_eurekas(menv: Civ6EraEnv) -> None:
    _settle_capital(menv)
    w = menv.world
    cap = _cap(w)
    for k in range(3):
        w._event("build_mine")
    assert w.p["tech_boost"][w.r.tech_by_key["APPRENTICESHIP"]]
    for k in range(3):
        r, c = _own_neighbor(w, cap, k)
        uid = w.spawn_unit(PLAYER, w.ARCHER, r, c, near=False)
        w._unit_firsts(w.units[uid]["type"])
    assert w.p["tech_boost"][w.r.tech_by_key["MACHINERY"]]


# ---------------------------------------------------------------- production tier
def test_medieval_production_slots_and_fallbacks(menv: Civ6EraEnv) -> None:
    _settle_capital(menv)
    w = menv.world
    cap = _cap(w)
    for t in ("IRON_WORKING", "APPRENTICESHIP", "ARCHERY", "MACHINERY", "THE_WHEEL", "STIRRUPS", "CONSTRUCTION"):
        _tech(w, t)
    w.p["iron"] = 9.0
    assert w.slot_item(PLAYER, 1) == w.WARRIOR  # Man-at-Arms and Legion both need 10 iron
    assert w.slot_item(PLAYER, 8) == _item(w, "HEAVY_CHARIOT")
    w.p["iron"] = 10.0
    assert w.slot_item(PLAYER, 1) == w.MAN_AT_ARMS and w.item_cost_for(PLAYER, 1) == pytest.approx(80.0)
    assert w.slot_item(PLAYER, 8) == w.KNIGHT and w.item_cost_for(PLAYER, 8) == pytest.approx(110.0)
    assert w.slot_item(PLAYER, 6) == w.CROSSBOWMAN and w.item_cost_for(PLAYER, 6) == pytest.approx(90.0)
    assert w.slot_item(PLAYER, 9) == w.TOWER and w.item_cost_for(PLAYER, 9) == pytest.approx(50.0)
    assert w.slot_item(1, 1) == w.WARRIOR  # AI majors only tier up from T56
    obs = _city_decision(menv, cap["id"])
    assert all(obs["action_mask"][A_PRODUCE + s] for s in (1, 6, 8, 9))
    assert w._complete_item(cap, 1)
    assert max(w.units.values(), key=lambda u: u["id"])["type"] == w.MAN_AT_ARMS
    assert w.p["iron"] == pytest.approx(0.0)
    assert w.slot_item(PLAYER, 1) == w.WARRIOR


def test_medieval_walls_need_ancient_walls_and_castles(menv: Civ6EraEnv) -> None:
    _settle_capital(menv)
    w = menv.world
    cap = _cap(w)
    _tech(w, "MASONRY")
    _tech(w, "CONSTRUCTION")
    _tech(w, "CASTLES")
    mw = _item(w, "MEDIEVAL_WALLS")
    assert w.slot_item(PLAYER, 13, cap) == w.WALLS and w.can_produce(cap, 13)
    s0 = w.city_strength(cap)
    w._complete_item(cap, 13)
    assert (cap["walls"], cap["wall_hp"], cap["walls_hp"]) == (True, 100, 100)
    assert w.slot_item(PLAYER, 13, cap) == mw and w.can_produce(cap, 13)
    assert w.item_cost_for(PLAYER, 13, cap) == pytest.approx(110.0)  # S16 🔄 v0.3.5: GS 220 (online 110), was 112.5
    cap["wall_hp"] = 70
    w._complete_item(cap, 13)
    assert "MEDIEVAL_WALLS" in cap["bld"] and w.wall_level(cap) == 2
    assert (cap["wall_hp"], cap["walls_hp"]) == (170, 200)  # S16 🔄 v0.3.5: +100 (pool 200), was (270, 300)
    assert w.city_strength(cap) == pytest.approx(s0 + 6.0)  # +3 ancient, +3 medieval
    assert not w.can_produce(cap, 13)
    cap["hp"], cap["wall_hp"] = 200, 190
    w._city_turn(cap, w.city_yields(cap))
    assert cap["wall_hp"] == 200  # S16 🔄 v0.3.5: repair capped at 200 (was 290 -> 300)


def test_medieval_upgrade_gold(menv: Civ6EraEnv) -> None:
    _settle_capital(menv)
    w = menv.world
    assert w.upgrade_cost(w.LEGION, w.MAN_AT_ARMS) == pytest.approx(55.0)
    assert w.upgrade_cost(w.ARCHER, w.CROSSBOWMAN) == pytest.approx(125.0)
    assert w.upgrade_cost(_item(w, "HEAVY_CHARIOT"), w.KNIGHT) == pytest.approx(160.0)
    assert w.upgrade_cost(w.WARRIOR, w.LEGION) == pytest.approx(75.0)  # v0.2.1 path kept
    cap = _cap(w)
    r, c = _own_neighbor(w, cap, 2)
    hid = w.spawn_unit(PLAYER, _item(w, "HEAVY_CHARIOT"), r, c, near=False)
    _tech(w, "STIRRUPS")
    w.p["gold"] = 200.0
    assert w.upgrade_target(w.units[hid]) == -1  # no iron
    w.p["iron"] = 10.0
    assert w.upgrade_target(w.units[hid]) == w.KNIGHT
    obs = _only_unit_decision(menv, hid)
    assert obs["action_mask"][A_UPGRADE]
    menv._apply(A_UPGRADE)
    assert w.units[hid]["type"] == w.KNIGHT and w.p["gold"] == pytest.approx(40.0) and w.p["iron"] == 0.0
    assert w.players[PLAYER]["best_melee"] == 50


# ---------------------------------------------------------------- medieval walls vs rams / towers
def _siege(env: Civ6EraEnv, medieval_walls: bool, seed: int = 5) -> tuple[World, dict, dict]:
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


def _support(w: World, city: dict, k: int, ut: int) -> None:
    r, c = city["r"] + DIRS[k][0], city["c"] + DIRS[k][1]
    _clear_tile(w, r, c)
    assert w.spawn_unit(PLAYER, ut, r, c, near=False) >= 0


def _hit(w: World, att: dict, city: dict) -> None:
    att.update(hp=100, attacked=False, mp=2)
    w._melee_city(att, city)


def test_rams_do_not_breach_medieval_walls(menv: Civ6EraEnv) -> None:
    w, ai, maa = _siege(menv, medieval_walls=True)
    assert (ai["hp"], ai["wall_hp"], w.wall_level(ai)) == (200, 200, 2)  # S16 🔄 v0.3.5 (was 300)
    _support(w, ai, 0, w.RAM)
    _hit(w, maa, ai)
    assert ai["wall_hp"] == 194  # 40 * 0.15, the ram is ignored (S16 🔄 v0.3.5: pool 200, was 294)
    _support(w, ai, 5, w.TOWER)
    _hit(w, maa, ai)
    assert (ai["hp"], ai["wall_hp"]) == (166, 188)  # v0.3.1 siege tower: 85% city HP / 15% walls (S16: was 288)


def test_siege_tower_also_breaches_ancient_walls(menv: Civ6EraEnv) -> None:
    w, ai, maa = _siege(menv, medieval_walls=False)
    _hit(w, maa, ai)
    assert ai["wall_hp"] == 94
    _support(w, ai, 5, w.TOWER)
    _hit(w, maa, ai)
    assert (ai["hp"], ai["wall_hp"]) == (166, 88)  # v0.3.1: 85% city HP / 15% walls


def test_ranged_vs_medieval_walls(menv: Civ6EraEnv) -> None:
    w, ai, _ = _siege(menv, medieval_walls=True)
    r, c = ai["r"] + 2 * DIRS[2][0], ai["c"] + 2 * DIRS[2][1]
    _clear_tile(w, r, c)
    xb = w.units[w.spawn_unit(PLAYER, w.CROSSBOWMAN, r, c, near=False)]
    _support(w, ai, 5, w.TOWER)
    w.ranged_attack(xb, ai["r"], ai["c"])
    assert (ai["hp"], ai["wall_hp"]) == (200, 180)  # S16 🔄 v0.3.5 (was 280)


# ---------------------------------------------------------------- T55 -> T56 transition
# CONTRACT v0.3.1: dark_delta 3 / golden_delta 8 (was 6 / 14 in v0.3)
@pytest.mark.parametrize("delta,age", [(2, DARK), (3, NORMAL), (7, NORMAL), (8, GOLDEN)])
def test_t55_medieval_era_judgement(menv: Civ6EraEnv, delta: int, age: int) -> None:
    _settle_capital(menv)
    w = menv.world
    w.turn = 30
    w.p["era_score"] = 9
    w.end_turn()
    assert (w.p["era"], w.p["ancient_era_score"]) == (1, 9)
    w.turn = 55
    w.p["era_score"] = delta
    w.end_turn()
    assert (w.turn, w.p["era"], w.p["age"], w.p["classical_era_score"], w.p["era_score"]) == (56, 2, age, delta, 0)
    g = refresh_decision(menv)["global"]
    assert (g[26], g[27]) == (2.0, float(age))
    assert g[1] == pytest.approx(1 / 25)
    w.p["era_score"] = 3
    m = menv.episode_metrics()
    assert (m["ancient_era_score"], m["classical_era_score"], m["medieval_era_score"], m["era_score"]) == (
        9, delta, 3, 9 + delta + 3)
    assert m["age_type"] == age


def test_classical_era_progress_in_medieval_stage(menv: Civ6EraEnv) -> None:
    _settle_capital(menv)
    w = menv.world
    w.turn = 30
    w.end_turn()
    g = refresh_decision(menv)["global"]
    assert g[26] == 1.0 and g[1] == pytest.approx(1 / 25)  # T31 of T31~T55


# ---------------------------------------------------------------- Deity AI medieval tier-up
def test_ai_medieval_tier_up(menv: Civ6EraEnv) -> None:
    _settle_capital(menv)
    w = menv.world
    ai_cap = w.cities[w.players[1]["capital"]]
    w.turn = 55
    assert w.slot_item(1, 1) == w.WARRIOR and w.slot_item(1, 6) == w.ARCHER
    w.turn = 56
    assert w.slot_item(1, 1) == w.MAN_AT_ARMS and w.slot_item(1, 6) == w.CROSSBOWMAN
    assert w.slot_item(8, 1) == w.WARRIOR  # city-states do not tier up
    assert w.slot_item(1, 13, ai_cap) == w.WALLS  # medieval walls need ancient walls first
    w._add_walls(ai_cap)
    assert w.slot_item(1, 13, ai_cap) == _item(w, "MEDIEVAL_WALLS")
    olds = [uid for uid in w.owner_units(1) if w.units[uid]["type"] in (w.WARRIOR, w.SLINGER)]
    w._ai_medieval_upgrades(1)
    up = [uid for uid in olds if w.units[uid]["type"] in (w.MAN_AT_ARMS, w.CROSSBOWMAN)]
    assert len(up) == min(1, len(olds))  # v0.3.1: at most 1 unit per upgrade round
    # a walled AI capital queues and completes Medieval Walls
    ai_cap["prod"] = -1
    ai_cap["prog"][13] = 1000.0
    w.turn = 62  # v0.3.1: capital Medieval Walls from T62
    w._ai_turn()
    assert "MEDIEVAL_WALLS" in ai_cap["bld"] and ai_cap["walls_hp"] == 200  # S16 🔄 v0.3.5 (was 300)


# ---------------------------------------------------------------- T56 relay snapshot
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


@pytest.mark.parametrize("seed", [0, 3])
def test_t56_relay_snapshot_restores_bit_for_bit(menv: Civ6EraEnv, seed: int, tmp_path: Path) -> None:
    snap = play_to_era_relay(menv, VICRandomPolicy(seed).select_action, seed, target_era=2)
    assert snap is not None
    w = menv.world
    assert (w.turn, w.p["era"]) == (56, 2) and w.p["age"] in (DARK, NORMAL, GOLDEN)
    h0 = menv.state_hash()
    path = tmp_path / "relay56.json"
    save_snapshot(snap, path)
    env2 = Civ6EraEnv({"stage": "medieval"})
    obs2, _ = env2.load_snapshot(read_snapshot(path))
    assert env2.state_hash() == h0
    obs1 = menv._build_obs()
    for k in obs1:
        assert np.array_equal(obs1[k], obs2[k]), k
    assert obs2["global"][26] == 2.0
    assert _hash_run(menv, obs1, 300, seed) == _hash_run(env2, obs2, 300, seed)


def test_t56_snapshot_keeps_medieval_state(menv: Civ6EraEnv) -> None:
    snap = play_to_era_relay(menv, VICRandomPolicy(0).select_action, 0, target_era=2)
    # S07: seed 1 -> 0 (CONTRACT v0.3.2 changed the random medieval trajectory; seed 1 no longer reaches T56)
    assert snap is not None
    w = menv.world
    w.p["tech_done"][w.r.tech_by_key["CASTLES"]] = True
    w.p["tech_boost"][w.r.tech_by_key["STIRRUPS"]] = True
    w.p.update(iron=20.0, classical_era_score=11)
    cap = _cap(w)
    w._add_walls(cap)
    w._add_medieval_walls(cap, 100)
    cap["wall_hp"] = 122  # S16 🔄 v0.3.5: pool 200 (was +200 / 222)
    tower = w.spawn_unit(PLAYER, w.TOWER, cap["r"], cap["c"], near=True)
    snap = json.loads(json.dumps(menv.export_snapshot()))
    envs = [Civ6EraEnv({"stage": "medieval"}) for _ in range(2)]
    obs = [e.load_snapshot(snap)[0] for e in envs]
    w2 = envs[0].world
    assert envs[0].state_hash() == envs[1].state_hash()
    assert w2.p["tech_done"][w2.r.tech_by_key["CASTLES"]] and w2.p["tech_boost"][w2.r.tech_by_key["STIRRUPS"]]
    assert (w2.p["iron"], w2.p["classical_era_score"], w2.p["era"]) == (20.0, 11, 2)
    cap2 = w2.cities[cap["id"]]
    assert (w2.wall_level(cap2), cap2["wall_hp"], cap2["walls_hp"]) == (2, 122, 200)  # S16 🔄 v0.3.5
    assert tower < 0 or w2.units[tower]["type"] == w2.TOWER
    assert _hash_run(envs[0], obs[0], 300, 2) == _hash_run(envs[1], obs[1], 300, 2)


def test_relay_target_era_validation(menv: Civ6EraEnv, tmp_path: Path) -> None:
    pol = VICRandomPolicy(0).select_action
    with pytest.raises(ValueError):
        play_to_era_relay(Civ6EraEnv({"stage": "classical"}), pol, 0, target_era=2)
    with pytest.raises(ValueError):
        play_to_era_relay(menv, pol, 0, target_era=3)
    with pytest.raises(ValueError):  # a medieval snapshot cannot be loaded into a classical env
        snap = play_to_era_relay(menv, pol, 0, target_era=1)
        assert snap is not None and menv.world.turn == 31
        Civ6EraEnv({"stage": "classical"}).load_snapshot(snap)
    pool = SnapshotPool.collect(menv, pol, [5], target_era=2)
    pool.save(tmp_path / "p.jsonl")
    assert len(SnapshotPool.load(tmp_path / "p.jsonl")) == len(pool)


# ---------------------------------------------------------------- contract
def test_contract_v03_checker() -> None:
    rep = verify_env_contract(lambda: Civ6EraEnv({"stage": "medieval"}), contract_version="0.3", max_steps=2500)
    assert all(c.status.startswith("✅") for c in rep.checks), [(c.name, c.status, c.detail) for c in rep.checks]
