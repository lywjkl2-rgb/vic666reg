"""L1: S04 / CONTRACT v0.2.1 classical rule fixes and the Stage 4 era-relay snapshot.

- ENGINEERING prerequisite = THE_WHEEL (classical override of tech slot 14)
- upgrade gold = (2 * (new_cost_std - old_cost_std) + 10) * speed  (online: Slinger->Archer 30, Warrior->Legion 75)
- Rome's slot 1 falls back to the Warrior while iron < 10 (Legion with iron >= 10)
- Ancient Walls: separate HP pool; melee x0.15 (x1.0 with an adjacent friendly battering ram), ranged x0.5
- classical MVP era thresholds dark < 6 / golden >= 14 (public 12 / 24 kept as reference data)
- export_snapshot() / load_snapshot() right after the T30 transition is lossless and deterministic
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from sim.env import A_PRODUCE, Civ6EraEnv
from sim.hexgrid import DIRS, hex_dist
from sim.random_agent import VICRandomPolicy
from sim.rules import load_rules
from sim.snapshot_pool import (
    SnapshotPool,
    play_to_era_relay,
    read_snapshot,
    save_snapshot,
)
from sim.world import PLAYER, World
from tests.sim.conftest import refresh_decision
from tests.sim.test_rules import _settle_capital
from tests.sim.test_s03_classical import (
    _cap,
    _city_decision,
    _clear_tile,
    _own_neighbor,
    _tech,
)

GOLDEN, NORMAL, DARK = 1, 0, -1


@pytest.fixture
def cenv() -> Civ6EraEnv:
    return Civ6EraEnv({"stage": "classical"})


# ---------------------------------------------------------------- (1) Engineering prerequisite
def test_engineering_requires_the_wheel_in_classical() -> None:
    rules = load_rules(stage="classical")
    eng = rules.techs[rules.tech_by_key["ENGINEERING"]]
    assert eng["prereqs"] == ["THE_WHEEL"]
    w = World(rules, 55)
    w.new_game(3)
    i = rules.tech_by_key["ENGINEERING"]
    for k in ("MASONRY", "THE_WHEEL"):
        w.p["tech_done"][rules.tech_by_key[k]] = False
    w.p["tech_done"][rules.tech_by_key["MASONRY"]] = True
    assert not w.tech_available(i)  # Masonry alone no longer unlocks it
    w.p["tech_done"][rules.tech_by_key["MASONRY"]] = False
    w.p["tech_done"][rules.tech_by_key["THE_WHEEL"]] = True
    assert w.tech_available(i)
    # the ancient stage keeps its own slot 14 (no Engineering at all)
    assert "ENGINEERING" not in load_rules(stage="ancient").tech_by_key


# ---------------------------------------------------------------- (2) upgrade gold
def test_upgrade_gold_follows_the_gs_formula(cenv: Civ6EraEnv) -> None:
    _settle_capital(cenv)
    w = cenv.world
    assert w.upgrade_cost(w.SLINGER, w.ARCHER) == pytest.approx(30.0)
    assert w.upgrade_cost(w.WARRIOR, w.LEGION) == pytest.approx(75.0)
    up = w.r.upgrades
    assert (up["cost_delta_multiplier"], up["base_std"]) == (2.0, 10.0)
    cap = _cap(w)
    r, c = _own_neighbor(w, cap, 2)
    wid = w.spawn_unit(PLAYER, w.WARRIOR, r, c, near=False)
    _tech(w, "IRON_WORKING")
    w.p["iron"] = 10.0
    w.p["gold"] = 74.0
    assert w.upgrade_target(w.units[wid]) == -1
    w.p["gold"] = 75.0
    assert w.upgrade_target(w.units[wid]) == w.LEGION
    w.upgrade_unit(w.units[wid])
    assert w.p["gold"] == pytest.approx(0.0) and w.p["iron"] == pytest.approx(0.0)


# ---------------------------------------------------------------- (3) iron-shortage fallback
def test_slot1_falls_back_to_warrior_without_iron(cenv: Civ6EraEnv) -> None:
    _settle_capital(cenv)
    w = cenv.world
    cap = _cap(w)
    _tech(w, "IRON_WORKING")
    w.p["iron"] = 9.0
    assert w.slot_item(PLAYER, 1) == w.WARRIOR and w.can_produce(cap, 1)
    assert w.item_cost_for(PLAYER, 1) == pytest.approx(20.0)  # Warrior, online
    obs = _city_decision(cenv, cap["id"])
    assert obs["action_mask"][A_PRODUCE + 1]  # never blocked for lack of iron
    n0 = len(w.units)
    assert w._complete_item(cap, 1)
    new = max(w.units.values(), key=lambda u: u["id"])
    assert len(w.units) == n0 + 1 and new["type"] == w.WARRIOR
    assert w.p["iron"] == pytest.approx(9.0) and w.p["legions_trained"] == 0
    w.p["iron"] = 10.0
    assert w.slot_item(PLAYER, 1) == w.LEGION and w.item_cost_for(PLAYER, 1) == pytest.approx(55.0)
    assert w._complete_item(cap, 1)
    new = max(w.units.values(), key=lambda u: u["id"])
    assert new["type"] == w.LEGION and w.p["iron"] == pytest.approx(0.0)


def test_running_production_switches_to_warrior_when_iron_runs_out(cenv: Civ6EraEnv) -> None:
    _settle_capital(cenv)
    w = cenv.world
    cap = _cap(w)
    _tech(w, "IRON_WORKING")
    cap["prod"] = 1
    cap["prog"][1] = 19.9
    w.p["iron"] = 0.0
    y = w.city_yields(cap)
    assert y["prod"] > 0
    n0 = len(w.units)
    w._city_turn(cap, y)
    assert cap["prod"] == -1 and len(w.units) == n0 + 1  # finished as a Warrior instead of stalling
    assert max(w.units.values(), key=lambda u: u["id"])["type"] == w.WARRIOR


# ---------------------------------------------------------------- (4) walls vs melee / ranged / rams
def _siege(cenv: Civ6EraEnv, seed: int = 5) -> tuple[World, dict, dict]:
    _settle_capital(cenv, seed=seed)
    w = cenv.world
    ai = w.cities[w.players[1]["capital"]]
    w.players[1]["at_war"] = True
    w.players[1]["met"] = True
    _clear_tile(w, ai["r"], ai["c"])
    w._add_walls(ai)
    r, c = ai["r"] + DIRS[3][0], ai["c"] + DIRS[3][1]
    _clear_tile(w, r, c)
    uid = w.spawn_unit(PLAYER, w.LEGION, r, c, near=False)
    w._damage = lambda sa, sd: 40.0  # fixed combat roll for exact arithmetic
    return w, ai, w.units[uid]


def _place_ram(w: World, city: dict, k: int, owner: int = PLAYER) -> dict:
    r, c = city["r"] + DIRS[k][0], city["c"] + DIRS[k][1]
    _clear_tile(w, r, c)
    return w.units[w.spawn_unit(owner, w.r.item_by_key["BATTERING_RAM"], r, c, near=False)]


def test_walls_are_a_separate_pool_and_cut_melee_damage(cenv: Civ6EraEnv) -> None:
    w, ai, legion = _siege(cenv)
    assert (ai["hp"], ai["wall_hp"], w.city_max_hp(ai), w.city_total_hp(ai)) == (200, 100, 200, 300)
    w._melee_city(legion, ai)
    assert (ai["hp"], ai["wall_hp"]) == (200, 94)  # 40 * 0.15 = 6, nothing spills into the city
    legion.update(hp=100, attacked=False, mp=2)
    ai["wall_hp"] = 3
    w._melee_city(legion, ai)
    assert (ai["hp"], ai["wall_hp"]) == (200, 0)  # no spill-over even when the walls fall
    legion.update(hp=100, attacked=False, mp=2)
    w._melee_city(legion, ai)
    assert (ai["hp"], ai["wall_hp"]) == (160, 0)  # walls down: full melee damage to the city


def test_battering_ram_adjacent_gives_full_melee_damage_to_walls(cenv: Civ6EraEnv) -> None:
    w, ai, legion = _siege(cenv)
    far = _place_ram(w, ai, 0)
    far_r, far_c = far["r"] + DIRS[0][0], far["c"] + DIRS[0][1]  # move it to distance 2
    _clear_tile(w, far_r, far_c)
    w.civ[far["r"], far["c"]] = w.mil[far["r"], far["c"]] = -1
    far["r"], far["c"] = far_r, far_c
    assert hex_dist(far_r - ai["r"], far_c - ai["c"]) == 2
    assert not w.ram_adjacent(PLAYER, ai)
    _place_ram(w, ai, 1, owner=2)  # someone else's ram does not help
    assert not w.ram_adjacent(PLAYER, ai)
    w._melee_city(legion, ai)
    assert ai["wall_hp"] == 94
    _place_ram(w, ai, 5)
    assert w.ram_adjacent(PLAYER, ai)
    legion.update(hp=100, attacked=False, mp=2)
    w._melee_city(legion, ai)
    assert (ai["hp"], ai["wall_hp"]) == (200, 54)  # 100% melee damage to the walls


def test_ranged_attacks_do_half_damage_to_walls(cenv: Civ6EraEnv) -> None:
    w, ai, _ = _siege(cenv)
    r, c = ai["r"] + 2 * DIRS[2][0], ai["c"] + DIRS[2][1] * 2
    _clear_tile(w, r, c)
    archer = w.units[w.spawn_unit(PLAYER, w.ARCHER, r, c, near=False)]
    _place_ram(w, ai, 5)  # rams do not change ranged damage
    w.ranged_attack(archer, ai["r"], ai["c"])
    assert (ai["hp"], ai["wall_hp"]) == (200, 80)


def test_city_heals_first_then_repairs_walls(cenv: Civ6EraEnv) -> None:
    w, ai, _ = _siege(cenv)
    ai["hp"], ai["wall_hp"] = 190, 50
    w._city_turn(ai, w.city_yields(ai))
    assert (ai["hp"], ai["wall_hp"]) == (200, 60)  # heal 20: 10 to the city, 10 to the walls


def test_ancient_stage_walls_still_add_city_hp(env: Civ6EraEnv) -> None:
    _settle_capital(env)
    w = env.world
    cap = _cap(w)
    w._add_walls(cap)
    assert cap["hp"] == 300 and "wall_hp" not in cap and w.city_max_hp(cap) == 300


# ---------------------------------------------------------------- (5) era thresholds
@pytest.mark.parametrize("score,age", [(5, DARK), (6, NORMAL), (13, NORMAL), (14, GOLDEN)])
def test_classical_mvp_era_thresholds(cenv: Civ6EraEnv, score: int, age: int) -> None:
    _settle_capital(cenv)
    w = cenv.world
    assert (w.golden_threshold, w.dark_threshold) == (14, 6)
    era = w.C["era"]
    assert (era["golden_threshold"], era["dark_threshold"]) == (24, 12)  # public reference kept
    assert w.C["era"]["stage_thresholds"]["classical"] == {"golden_threshold": 14, "dark_threshold": 6}
    w.turn = 30
    w.p["era_score"] = score
    w.end_turn()
    assert (w.p["era"], w.p["age"]) == (1, age)
    g = refresh_decision(cenv)["global"]
    assert (g[9], g[10]) == pytest.approx((14 / 40, 6 / 40))


def test_ancient_stage_keeps_reference_thresholds(env: Civ6EraEnv) -> None:
    env.reset(seed=0)
    assert (env.world.golden_threshold, env.world.dark_threshold) == (24, 12)


def test_calibration_targets_list_the_v021_rules() -> None:
    targets = load_rules(stage="classical").const["calibration_targets"]
    assert "era.stage_thresholds" in targets and "city.wall_damage" in targets


# ---------------------------------------------------------------- Stage 4 era-relay snapshot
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


@pytest.mark.parametrize("seed", [0, 7])
def test_era_relay_snapshot_restores_bit_for_bit(cenv: Civ6EraEnv, seed: int, tmp_path: Path) -> None:
    pol = VICRandomPolicy(seed)
    snap = play_to_era_relay(cenv, pol.select_action, seed)
    assert snap is not None
    w = cenv.world
    assert (w.turn, w.p["era"]) == (31, 1) and w.p["age"] in (DARK, NORMAL, GOLDEN)
    h0 = cenv.state_hash()
    path = tmp_path / "relay.json"
    save_snapshot(snap, path)
    env2 = Civ6EraEnv({"stage": "classical"})
    obs2, _ = env2.load_snapshot(read_snapshot(path))
    assert env2.state_hash() == h0
    obs1 = cenv._build_obs()
    for k in obs1:
        assert np.array_equal(obs1[k], obs2[k]), k
    assert _hash_run(cenv, obs1, 300, seed) == _hash_run(env2, obs2, 300, seed)


def test_relay_snapshot_keeps_classical_state(cenv: Civ6EraEnv) -> None:
    snap = play_to_era_relay(cenv, VICRandomPolicy(3).select_action, 3)
    assert snap is not None
    w = cenv.world
    # put every v0.2.1 piece of state into the snapshot
    w.p.update(iron=12.0, horses=6.0, gov_tier=1, age=GOLDEN, ancient_era_score=15)
    cap = _cap(w)
    w._add_walls(cap)
    cap["wall_hp"] = 55
    ram = _place_ram(w, cap, 0)
    snap = json.loads(json.dumps(cenv.export_snapshot()))  # JSON round trip
    envs = [Civ6EraEnv({"stage": "classical"}) for _ in range(2)]
    obs = [e.load_snapshot(snap)[0] for e in envs]
    w2 = envs[0].world
    assert envs[0].state_hash() == envs[1].state_hash()
    assert (w2.p["iron"], w2.p["horses"], w2.p["gov_tier"], w2.p["age"], w2.p["ancient_era_score"]) == (
        12.0, 6.0, 1, GOLDEN, 15)
    cap2 = w2.cities[cap["id"]]
    assert (cap2["walls"], cap2["wall_hp"], cap2["walls_hp"]) == (True, 55, 100)
    assert w2.units[ram["id"]]["type"] == w2.r.item_by_key["BATTERING_RAM"]
    assert _hash_run(envs[0], obs[0], 300, 1) == _hash_run(envs[1], obs[1], 300, 1)


def test_load_snapshot_accepts_json_text_and_rejects_stage_mismatch(cenv: Civ6EraEnv) -> None:
    snap = play_to_era_relay(cenv, VICRandomPolicy(1).select_action, 1)
    assert snap is not None
    h = cenv.state_hash()
    env2 = Civ6EraEnv({"stage": "classical"})
    env2.load_snapshot(json.dumps(snap))
    assert env2.state_hash() == h
    with pytest.raises(ValueError):
        Civ6EraEnv().load_snapshot(snap)
    with pytest.raises(ValueError):
        play_to_era_relay(Civ6EraEnv(), VICRandomPolicy(1).select_action, 1)


def test_snapshot_pool_jsonl_round_trip(cenv: Civ6EraEnv, tmp_path: Path) -> None:
    pool = SnapshotPool.collect(cenv, VICRandomPolicy(2).select_action, [2, 4])
    assert len(pool) >= 1
    pool.save(tmp_path / "pool.jsonl")
    back = SnapshotPool.load(tmp_path / "pool.jsonl")
    assert len(back) == len(pool)
    hashes = []
    for snap in back:
        e = Civ6EraEnv({"stage": "classical"})
        e.load_snapshot(snap)
        hashes.append(e.state_hash())
    ref = []
    for snap in pool:
        e = Civ6EraEnv({"stage": "classical"})
        e.load_snapshot(snap)
        ref.append(e.state_hash())
    assert hashes == ref
    assert back.sample(np.random.default_rng(0)) in back.snaps
