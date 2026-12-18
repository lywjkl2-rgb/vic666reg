"""L1: S03 / CONTRACT v0.2 classical stage (T1~T55).

Rome's Legion (production, chop, upgrade), Bath, strategic stockpiles, Oligarchy, slots 92..95,
the T30 -> T31 era transition, the conquest win (+1.0) / defeat (-1.0) / T55 truncation (0.0),
and the v0.2 contract checker. The ancient stage must stay exactly CONTRACT v0.1.1.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from eval.contract_checker import verify_env_contract
from sim.env import (
    A_CHOP,
    A_CITY_STRIKE,
    A_DECLARE_WAR,
    A_FARM_HILLS,
    A_IMPROVE,
    A_MOVE,
    A_PASS,
    A_PRODUCE,
    A_UPGRADE,
    PH_CITY,
    PH_UNIT,
    Civ6EraEnv,
)
from sim.hexgrid import DIRS, hex_dist
from sim.mapgen import F_NONE, F_WOODS, T_GRASS, T_MOUNTAIN
from sim.rules import load_rules
from sim.world import IMP_FARM, IMP_MINE, IMP_NONE, PLAYER, World
from tests.sim.conftest import random_rollout, refresh_decision
from tests.sim.test_rules import _settle_capital

GOLDEN, NORMAL, DARK = 1, 0, -1


@pytest.fixture
def cenv() -> Civ6EraEnv:
    return Civ6EraEnv({"stage": "classical"})


def _cap(w: World) -> dict:
    return w.cities[w.players[PLAYER]["capital"]]


def _clear_tile(w: World, r: int, c: int) -> None:
    for occ in (w.sup, w.mil, w.civ):  # S07: medieval escort layer first
        while occ[r, c] >= 0:
            w.remove_unit(int(occ[r, c]))


def _own_neighbor(w: World, city: dict, k: int = 0) -> tuple[int, int]:
    """k-th neighbour of a city, turned into an empty, owned, flat grassland tile."""
    dr, dc = DIRS[k]
    r, c = city["r"] + dr, city["c"] + dc
    _clear_tile(w, r, c)
    w.terrain[r, c] = T_GRASS
    w.hills[r, c] = 0
    w.feature[r, c] = F_NONE
    w.resource[r, c] = -1
    w.improvement[r, c] = IMP_NONE
    w.village[r, c] = 0
    w.camp[r, c] = -1
    w.tile_owner[r, c] = city["owner"]
    w.tile_city[r, c] = city["id"]
    w._recompute_tile_yields()
    return r, c


def _tech(w: World, key: str) -> None:
    w.p["tech_done"][w.r.tech_by_key[key]] = True
    w._recompute_tile_yields()


def _only_unit_decision(env: Civ6EraEnv, uid: int) -> dict[str, np.ndarray]:
    """Make ``uid`` the next decision: research/civic/policy queues busy, cities visited, other units done."""
    w = env.world
    w.p["cur_tech"] = w.p["cur_tech"] if w.p["cur_tech"] >= 0 else 0
    w.p["cur_civic"] = w.p["cur_civic"] if w.p["cur_civic"] >= 0 else 0
    w.p["policy_window"] = False
    for ct in w.cities.values():
        if ct["owner"] == PLAYER:
            ct["visited"] = True
    for u in w.units.values():
        if u["owner"] == PLAYER and u["id"] != uid:
            u["done"] = True
    obs = refresh_decision(env)
    assert env.phase == PH_UNIT and env.active_unit == uid
    return obs


def _city_decision(env: Civ6EraEnv, cid: int) -> dict[str, np.ndarray]:
    w = env.world
    w.p["cur_tech"] = w.p["cur_tech"] if w.p["cur_tech"] >= 0 else 0
    w.p["cur_civic"] = w.p["cur_civic"] if w.p["cur_civic"] >= 0 else 0
    w.p["policy_window"] = False
    for ct in w.cities.values():
        ct["visited"] = ct["id"] != cid
    obs = refresh_decision(env)
    assert env.phase == PH_CITY and env.active_city == cid
    return obs


# ---------------------------------------------------------------- config / tables / compatibility
def test_stage_config_and_tables() -> None:
    a, c = Civ6EraEnv(), Civ6EraEnv({"stage": "classical"})
    assert (a.max_turns, c.max_turns) == (30, 55)
    assert Civ6EraEnv({"stage": "classical", "max_turns": 40}).max_turns == 40
    with pytest.raises(ValueError):
        Civ6EraEnv({"stage": "renaissance"})  # "medieval" exists since S05 / CONTRACT v0.3
    Civ6EraEnv({"stage": "classical", "reward_mode": "stage3_conquest_anneal"})
    ra, rc = load_rules(stage="ancient"), load_rules(stage="classical")
    # ancient keeps the v0.1.1 tables; classical applies CONTRACT v0.2 §2.2
    assert [t["key"] for t in ra.techs[14:]] == ["CELESTIAL_NAVIGATION", "SHIPBUILDING"]
    assert [t["key"] for t in rc.techs[11:]] == ["HORSEBACK_RIDING", "IRON_WORKING", "CURRENCY", "ENGINEERING",
                                                 "CONSTRUCTION"]
    assert "LEGION" not in ra.item_by_key and "BATH" not in ra.item_by_key
    assert [it["slot"] for it in rc.items[:16]] == list(range(16))
    assert rc.item_cost(rc.item_by_key["LEGION"]) == pytest.approx(55.0)
    assert rc.item_cost(rc.item_by_key["BATH"]) == pytest.approx(13.5)


def test_ancient_stage_never_activates_v02_slots(env: Civ6EraEnv) -> None:
    def chk(obs, *_):
        assert not obs["action_mask"][92:].any()
        assert not obs["global"][26:].any() and not obs["tech_civic"][26:].any()

    for seed in (0, 1):
        _, info, _ = random_rollout(env, seed=seed, on_step=chk)
        assert info["episode_metrics"]["captured_ai_capitals"] >= 0  # v0.2 keys are always reported


# ---------------------------------------------------------------- Legion / strategic resources
def test_legion_replaces_warrior_and_consumes_iron(cenv: Civ6EraEnv) -> None:
    _settle_capital(cenv)
    w = cenv.world
    cap = _cap(w)
    assert w.slot_item(PLAYER, 1) == w.WARRIOR
    _tech(w, "IRON_WORKING")
    # CONTRACT v0.2.1 (S04): without 10 iron the slot falls back to the Warrior
    assert w.slot_item(PLAYER, 1) == w.WARRIOR and w.can_produce(cap, 1)
    w.p["iron"] = 12.0
    assert w.slot_item(PLAYER, 1) == w.LEGION and w.slot_item(1, 1) == w.WARRIOR  # Rome only
    assert w.can_produce(cap, 1)
    assert w.item_cost_for(PLAYER, 1) == pytest.approx(55.0)
    obs = _city_decision(cenv, cap["id"])
    assert obs["action_mask"][A_PRODUCE + 1]
    era0 = w.p["era_score"]
    assert w._complete_item(cap, 1)
    legion = max((u for u in w.units.values() if u["owner"] == PLAYER), key=lambda u: u["id"])
    assert legion["type"] == w.LEGION and w.it_combat[w.LEGION] == 40 and legion["charges"] == 1
    assert w.p["iron"] == pytest.approx(2.0)
    assert w.p["legions_trained"] == 1
    assert w.p["era_score"] - era0 == 4  # unique unit, first time
    assert w.slot_item(PLAYER, 1) == w.WARRIOR  # 2 iron left: the next Legion needs 10 again
    w.p["iron"] = 10.0
    assert w._complete_item(cap, 1)
    assert w.p["legions_trained"] == 2 and w.p["era_score"] - era0 == 4  # the moment is a one-off


def test_strategic_stockpile_accumulates_and_is_observed(cenv: Civ6EraEnv) -> None:
    _settle_capital(cenv)
    w = cenv.world
    cap = _cap(w)
    iron = w.res_by_key["IRON"]
    r, c = _own_neighbor(w, cap, 0)
    w.resource[r, c] = iron
    w.improvement[r, c] = IMP_MINE
    w._recompute_tile_yields()
    w.end_turn()
    assert w.p["iron"] == 0.0  # not revealed before Bronze Working
    _tech(w, "BRONZE_WORKING")
    for _ in range(25):
        w.end_turn()
    assert w.p["iron"] == 40.0  # +2/turn, capped at 40
    obs = refresh_decision(cenv)
    assert obs["global"][29] == pytest.approx(1.0) and obs["global"][30] == 0.0


def test_legion_chops_with_its_build_charge(cenv: Civ6EraEnv) -> None:
    _settle_capital(cenv)
    w = cenv.world
    cap = _cap(w)
    r, c = _own_neighbor(w, cap, 1)
    w.feature[r, c] = F_WOODS
    _tech(w, "MINING")
    uid = w.spawn_unit(PLAYER, w.LEGION, r, c, near=False)
    obs = _only_unit_decision(cenv, uid)
    assert obs["action_mask"][A_CHOP] and not obs["action_mask"][A_IMPROVE]
    gain = w.chop_yields("WOODS", r, c)["production"]
    prog0 = cap["prog"][cap["prod"]] if cap["prod"] >= 0 else cap["overflow"]
    cenv._apply(A_CHOP)
    w = cenv.world
    assert w.feature[r, c] == F_NONE and w.p["chops"] == 1
    assert uid in w.units and w.units[uid]["charges"] == 0  # the Legion survives
    prog1 = cap["prog"][cap["prod"]] if cap["prod"] >= 0 else cap["overflow"]
    assert prog1 >= prog0 + gain - 1e-6
    w.feature[r, c] = F_WOODS
    w.units[uid]["mp"] = 2
    assert not w.legion_can_chop(w.units[uid])


# ---------------------------------------------------------------- 95 upgrade
def test_unit_upgrade_warrior_to_legion_and_slinger_to_archer(cenv: Civ6EraEnv) -> None:
    _settle_capital(cenv)
    w = cenv.world
    cap = _cap(w)
    r, c = _own_neighbor(w, cap, 2)
    wid = w.spawn_unit(PLAYER, w.WARRIOR, r, c, near=False)
    warrior = w.units[wid]
    w.p["gold"] = 100.0
    assert w.upgrade_target(warrior) == -1  # no Iron Working
    _tech(w, "IRON_WORKING")
    assert w.upgrade_target(warrior) == -1  # no iron
    w.p["iron"] = 10.0
    assert w.upgrade_target(warrior) == w.LEGION
    obs = _only_unit_decision(cenv, wid)
    assert obs["action_mask"][A_UPGRADE]
    cost = w.upgrade_cost(w.WARRIOR, w.LEGION)
    assert cost == pytest.approx(75.0)  # CONTRACT v0.2.1: (2 * (110 - 40) + 10) * 0.5
    cenv._apply(A_UPGRADE)
    w = cenv.world
    assert w.units[wid]["type"] == w.LEGION and w.units[wid]["charges"] == 1
    assert w.p["gold"] == pytest.approx(100.0 - cost) and w.p["iron"] == 0.0
    assert w.p["legions_trained"] == 1 and w.players[PLAYER]["best_melee"] == 40
    # Slinger -> Archer needs Archery; outside own territory is illegal
    r2, c2 = _own_neighbor(w, cap, 3)
    sid = w.spawn_unit(PLAYER, w.SLINGER, r2, c2, near=False)
    assert w.upgrade_target(w.units[sid]) == -1
    _tech(w, "ARCHERY")
    w.p["gold"] = 29.0
    assert w.upgrade_target(w.units[sid]) == -1  # (2 * (60 - 35) + 10) * 0.5 = 30 gold
    w.p["gold"] = 30.0
    assert w.upgrade_target(w.units[sid]) == w.ARCHER
    w.tile_owner[r2, c2] = -1
    assert w.upgrade_target(w.units[sid]) == -1


# ---------------------------------------------------------------- 92 farm on hills
def test_farm_on_hills_is_a_separate_legal_choice(cenv: Civ6EraEnv) -> None:
    _settle_capital(cenv)
    w = cenv.world
    cap = _cap(w)
    r, c = _own_neighbor(w, cap, 4)
    w.hills[r, c] = 1
    _tech(w, "MINING")
    bid = w.spawn_unit(PLAYER, w.BUILDER, r, c, near=False)
    obs = _only_unit_decision(cenv, bid)
    assert obs["action_mask"][A_FARM_HILLS] and obs["action_mask"][A_IMPROVE]  # Mine (26) and Farm (92)
    assert w.improvement_for(r, c) == IMP_MINE
    # an unrevealed resource must not leak through the mask
    w.resource[r, c] = w.res_by_key["IRON"]
    w._recompute_tile_yields()
    assert w.res_vis_class[r, c] == 0 and w.can_farm_hills(w.units[bid])
    w.resource[r, c] = -1
    w._recompute_tile_yields()
    cenv._apply(A_FARM_HILLS)
    w = cenv.world
    assert w.improvement[r, c] == IMP_FARM and w.units[bid]["charges"] == 2
    # flat tiles / woods never offer 92
    w.units[bid]["mp"] = 2
    w._place(w.units[bid], *_own_neighbor(w, cap, 5))
    assert not w.can_farm_hills(w.units[bid])


# ---------------------------------------------------------------- Bath
def test_bath_unlocks_with_engineering_and_needs_fresh_water_or_mountain(cenv: Civ6EraEnv) -> None:
    _settle_capital(cenv)
    w = cenv.world
    cap = _cap(w)
    r, c = cap["r"], cap["c"]
    w.river[r, c] = 0
    for dr, dc in DIRS:
        if w.terrain[r + dr, c + dc] == T_MOUNTAIN:
            w.terrain[r + dr, c + dc] = T_GRASS
    assert w.slot_item(PLAYER, 10) == w.r.item_by_key["MONUMENT"] and not w.can_produce(cap, 10)
    _tech(w, "MASONRY")
    _tech(w, "ENGINEERING")
    assert w.slot_item(PLAYER, 10) == w.BATH
    assert not w.can_produce(cap, 10)
    w.terrain[r + DIRS[0][0], c + DIRS[0][1]] = T_MOUNTAIN
    assert w.can_produce(cap, 10)
    h0, era0 = w.housing(cap), w.p["era_score"]
    assert w._complete_item(cap, 10)
    assert "BATH" in cap["bld"] and w.housing(cap) == pytest.approx(h0 + 2)
    assert w.p["era_score"] - era0 == 4 and not w.can_produce(cap, 10)
    # not a specialty district: no city-combat +2 and no district-limit slot used
    assert w.can_produce(cap, 15) == w.p["tech_done"][w.r.tech_by_key["WRITING"]]
    cap["bld"].remove("BATH")
    cs0 = w.city_strength(cap)
    cap["bld"].append("BATH")
    assert w.city_strength(cap) == cs0


# ---------------------------------------------------------------- Oligarchy
def test_political_philosophy_adopts_oligarchy(cenv: Civ6EraEnv, env: Civ6EraEnv) -> None:
    for e, expect in ((cenv, 1), (env, 0)):
        _settle_capital(e)
        w = e.world
        w._complete_civic(w.r.civic_by_key["CODE_OF_LAWS"])
        w._complete_civic(w.r.civic_by_key["POLITICAL_PHILOSOPHY"])
        assert w.p["gov_tier"] == expect
    w = cenv.world
    r, c = _own_neighbor(w, _cap(w), 0)
    wid = w.spawn_unit(PLAYER, w.WARRIOR, r, c, near=False)
    assert w.unit_strength(w.units[wid], False, 1) == 20 + 4
    w._complete_civic(w.r.civic_by_key["CRAFTSMANSHIP"])
    w.p["policies"] = [False] * 8
    w.p["policies"][0] = True  # Discipline (military slot)
    assert w.policy_toggle_legal(1)  # Survey fits the wildcard slot
    w.p["policies"][1] = True
    assert not w.policy_toggle_legal(4)  # Agoge: military slot and wildcard both used
    assert w.policy_toggle_legal(2)  # the economic slot is still free
    w.p["policies"][2] = True
    assert not w.policy_toggle_legal(3)
    obs = refresh_decision(cenv)
    assert obs["global"][28] == 1.0 and obs["tech_civic"][31] == 1.0


# ---------------------------------------------------------------- 93 declare war / 94 city strike
def test_declare_war_on_nearest_met_ai_once_per_turn(cenv: Civ6EraEnv) -> None:
    _settle_capital(cenv)
    w = cenv.world
    cap = _cap(w)
    obs = _city_decision(cenv, cap["id"])
    assert not obs["action_mask"][A_DECLARE_WAR]  # nobody met yet
    for pid in (2, 3):
        w.players[pid]["met"] = True
        ct = w.cities[w.players[pid]["capital"]]
        w.known_cities[ct["id"]] = {"owner": pid, "r": ct["r"], "c": ct["c"], "pop": 1, "hp": 200,
                                    "walls": False, "def": 13.0, "capital": True}
    obs = _city_decision(cenv, cap["id"])
    assert obs["action_mask"][A_DECLARE_WAR] and obs["action_mask"][A_PASS] == (cap["prod"] >= 0)
    # expected target: nearest by last-seen (public) city positions
    exp = min(w.declare_war_candidates(),
              key=lambda pid: (min(hex_dist(kc["r"] - cap["r"], kc["c"] - cap["c"])
                                   for kc in w.known_cities.values() if kc["owner"] == pid), pid))
    cenv._apply(A_DECLARE_WAR)
    obs = cenv._build_obs()
    w = cenv.world
    assert w.players[exp]["at_war"] and w.p["wars_declared"] == 1
    assert sum(w.players[pid]["at_war"] for pid in (2, 3)) == 1
    assert not w.can_declare_war()  # once per turn
    assert obs["global"][24] == pytest.approx(1 / 7)


def test_manual_city_strike_replaces_auto_strike(cenv: Civ6EraEnv) -> None:
    _settle_capital(cenv)
    w = cenv.world
    cap = _cap(w)
    w._add_walls(cap)
    r, c = cap["r"] + 2 * DIRS[0][0], cap["c"] + 2 * DIRS[0][1]
    _clear_tile(w, r, c)
    w.terrain[r, c] = T_GRASS
    w.city_at[r, c] = -1
    w.camp[r, c] = -1
    bid = w.spawn_unit(w.BARB, w.WARRIOR, r, c, near=False)
    w.refresh_vision()
    obs = _city_decision(cenv, cap["id"])
    assert obs["action_mask"][A_CITY_STRIKE]
    w._city_strikes()
    assert w.units[bid]["hp"] == 100  # the player's city never auto-fires in stage='classical'
    cenv._apply(A_CITY_STRIKE)
    w = cenv.world
    assert bid not in w.units or w.units[bid]["hp"] < 100
    assert cap["struck"] and w.strike_target(cap) is None


# ---------------------------------------------------------------- era transition
# classical MVP thresholds dark < 6, golden >= 14 (CONTRACT v0.2.1; the 12 / 24 reference values stay in data)
@pytest.mark.parametrize("score,age", [(5, DARK), (6, NORMAL), (13, NORMAL), (14, GOLDEN)])
def test_t30_era_judgement(cenv: Civ6EraEnv, score: int, age: int) -> None:
    _settle_capital(cenv)
    w = cenv.world
    w.turn = 30
    w.p["era_score"] = score
    w.end_turn()
    assert (w.turn, w.p["era"], w.p["age"], w.p["ancient_era_score"], w.p["era_score"]) == (31, 1, age, score, 0)
    obs = refresh_decision(cenv)
    g = obs["global"]
    assert (g[26], g[27]) == (1.0, float(age))
    assert g[0] == pytest.approx(31 / 55) and g[1] == pytest.approx(1 / 25)
    m = cenv.episode_metrics()
    assert m["golden_age_achieved"] == (age == GOLDEN) and m["dark_age_triggered"] == (age == DARK)


def test_golden_and_dark_age_effects(cenv: Civ6EraEnv) -> None:
    _settle_capital(cenv)
    w = cenv.world
    cap = _cap(w)
    base = w.city_yields(cap)
    w.p["era"], w.p["age"] = 1, GOLDEN
    gold = w.city_yields(cap)
    assert gold["prod"] == pytest.approx(base["prod"] * 1.1) and gold["sci"] == pytest.approx(base["sci"] * 1.1)
    w.p["age"] = DARK
    dark = w.city_yields(cap)
    assert dark["cul"] == pytest.approx(base["cul"] * 0.9) and dark["prod"] == pytest.approx(base["prod"])


def test_classical_moments(cenv: Civ6EraEnv) -> None:
    _settle_capital(cenv)
    w = cenv.world
    cap = _cap(w)
    e0 = w.p["era_score"]
    _tech(w, "MASONRY")
    cap["walls"] = False
    w._complete_item(cap, w.WALLS)
    _tech(w, "ARCHERY")
    w._complete_item(cap, w.ARCHER)
    w._complete_item(cap, w.ARCHER)  # second archer: no moment
    assert w.p["era_score"] - e0 == 1 + 1
    r, c = _own_neighbor(w, cap, 0)
    w.resource[r, c] = w.res_by_key["WHEAT"]
    w._recompute_tile_yields()
    bid = w.spawn_unit(PLAYER, w.BUILDER, r, c, near=False)
    w.build_improvement(w.units[bid])
    assert w.p["era_score"] - e0 == 3


# ---------------------------------------------------------------- outcome: win / loss / truncation
def _capital_assault(env: Civ6EraEnv, seed: int) -> tuple[dict, float, bool, bool, dict]:
    _settle_capital(env, seed=seed)
    w = env.world
    ai = w.cities[w.players[1]["capital"]]
    r, c = ai["r"] + DIRS[3][0], ai["c"] + DIRS[3][1]
    _clear_tile(w, r, c)
    w.terrain[r, c] = T_GRASS
    w.city_at[r, c] = -1
    w.camp[r, c] = -1
    _clear_tile(w, ai["r"], ai["c"])
    w.players[1]["at_war"] = True
    w.players[1]["met"] = True
    uid = w.spawn_unit(PLAYER, w.LEGION, r, c, near=False)
    ai["hp"] = 0
    w.refresh_vision()
    obs = _only_unit_decision(env, uid)
    a = A_MOVE + 0  # E: back onto the city
    assert obs["action_mask"][a]
    return env.step(a)


def test_capturing_an_ai_original_capital_wins(cenv: Civ6EraEnv) -> None:
    obs, reward, term, trunc, info = _capital_assault(cenv, seed=42)
    assert term and not trunc and reward == 1.0
    m = info["episode_metrics"]
    assert m["captured_ai_capitals"] == 1 and m["survived"] and m["won"]
    assert info["turn"] == m["ended_turn"] == cenv.world.turn
    assert obs["action_mask"].tolist() == [True] + [False] * 95
    assert obs["global"][31] == pytest.approx(1 / 3)


def test_ancient_stage_capture_does_not_end_the_episode(env: Civ6EraEnv) -> None:
    _settle_capital(env)
    w = env.world
    ai = w.cities[w.players[1]["capital"]]
    w.players[1]["at_war"] = True
    _clear_tile(w, ai["r"], ai["c"])
    ai["hp"] = 0
    r, c = ai["r"] + DIRS[3][0], ai["c"] + DIRS[3][1]
    _clear_tile(w, r, c)
    w.terrain[r, c] = T_GRASS
    w.city_at[r, c] = -1
    w.camp[r, c] = -1
    uid = w.spawn_unit(PLAYER, w.WARRIOR, r, c, near=False)
    _only_unit_decision(env, uid)
    obs, reward, term, trunc, info = env.step(A_MOVE)
    assert not term and reward == 0.0 and env.world.p["captured_ai_capitals"] == 1


def test_capital_loss_is_minus_one(cenv: Civ6EraEnv) -> None:
    _settle_capital(cenv)
    w = cenv.world
    w._capture_city(1, _cap(w))
    cenv._check_defeat(after_end_turn=False)
    assert cenv.done and cenv.terminated and not cenv.won and cenv._reward() == -1.0
    assert not cenv.episode_metrics()["survived"]


def test_t55_truncation_reward_zero_and_v02_metrics(cenv: Civ6EraEnv) -> None:
    for seed in range(6):
        rewards: list[float] = []
        _, info, obs = random_rollout(cenv, seed=seed, on_step=lambda o, r, *a: rewards.append(r))
        if cenv.truncated:
            break
    else:  # pragma: no cover
        pytest.fail("no truncated episode in 6 seeds")
    m = info["episode_metrics"]
    assert info["turn"] == m["ended_turn"] == 55 and rewards[-1] == 0.0 and set(rewards[:-1]) == {0.0}
    for k in ("captured_ai_capitals", "wars_declared_by_player", "legions_trained"):
        assert isinstance(m[k], int)
    assert len(info["behavior_descriptor"]) == 4 and all(0.0 <= x <= 1.0 for x in info["behavior_descriptor"])
    assert m["era_score"] == m["ancient_era_score"] + m["classical_era_score"]
    json.dumps(m)


def test_classical_tech_civic_obs(cenv: Civ6EraEnv) -> None:
    _settle_capital(cenv)
    w = cenv.world
    _tech(w, "IRON_WORKING")
    w._boost_tech(w.r.tech_by_key["ENGINEERING"])
    obs = refresh_decision(cenv)
    assert obs["tech_civic"][26:31].tolist() == [0.0, 1.0, 0.0, 0.5, 0.0]


def test_classical_ai_tier_up_and_capital_walls(cenv: Civ6EraEnv) -> None:
    _settle_capital(cenv)
    w = cenv.world
    ai = w.cities[w.players[1]["capital"]]
    w.turn = 35
    ai["prod"] = -1
    ai["walls"] = False
    w._ai_turn()
    assert ai["prod"] == w.WALLS or ai["walls"]


# ---------------------------------------------------------------- contract checker / determinism
@pytest.mark.parametrize("seed", [0, 7])
def test_contract_checker_v02(seed: int) -> None:
    rep = verify_env_contract(lambda: Civ6EraEnv({"stage": "classical"}), seed=seed, max_steps=1500,
                              contract_version="0.2")
    assert rep.overall_status == "✅ 통과", rep.to_markdown()
    rep = verify_env_contract(lambda: Civ6EraEnv(), seed=seed, max_steps=1500, contract_version="0.1")
    assert rep.overall_status == "✅ 통과", rep.to_markdown()


def test_classical_snapshot_after_era_transition_is_bit_exact(cenv: Civ6EraEnv) -> None:
    rng = np.random.default_rng(3)
    obs, _ = cenv.reset(seed=11)
    while cenv.world.turn <= 32 and not cenv.done:
        obs, *_ = cenv.step(int(rng.choice(np.flatnonzero(obs["action_mask"]))))
    if cenv.done:
        pytest.skip("episode ended before T32")
    snap = cenv.export_snapshot()
    h = cenv.state_hash()
    other = Civ6EraEnv({"stage": "classical"})
    obs2, _ = other.reset(options={"snapshot": json.loads(json.dumps(snap))})
    assert other.state_hash() == h and other.world.p["era"] == 1
    for _ in range(150):
        a = int(rng.choice(np.flatnonzero(obs["action_mask"])))
        obs, r1, t1, tr1, _ = cenv.step(a)
        obs2, r2, t2, tr2, _ = other.step(a)
        assert (r1, t1, tr1) == (r2, t2, tr2)
        assert all(np.array_equal(obs[k], obs2[k]) for k in obs)
        if t1 or tr1:
            break
    assert cenv.state_hash() == other.state_hash()
    with pytest.raises(ValueError):
        Civ6EraEnv().reset(options={"snapshot": snap})  # stage mismatch
