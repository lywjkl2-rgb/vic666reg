"""L1: game-rule tests (Rome/Trajan, Deity AI, anti-bias freedoms, economy invariants)."""

from __future__ import annotations

from collections import deque

import numpy as np
import pytest

from sim.env import (
    A_BUY,
    A_CHOP,
    A_IMPROVE,
    A_MOVE,
    A_PANTHEON,
    A_PASS,
    A_POLICY,
    A_SETTLE,
    Civ6EraEnv,
)
from sim.hexgrid import DIRS, dist
from sim.world import PLAYER
from tests.sim.conftest import advance_to_unit_phase, random_rollout, refresh_decision


def _settle_capital(env: Civ6EraEnv, seed: int = 42) -> dict:
    obs, _ = env.reset(seed=seed)
    obs = advance_to_unit_phase(env, obs, env.world.SETTLER)
    assert obs["action_mask"][A_SETTLE]
    obs, *_ = env.step(A_SETTLE)
    return obs


def test_turn1_settler_can_settle_or_move(env: Civ6EraEnv) -> None:
    obs, _ = env.reset(seed=42)
    obs = advance_to_unit_phase(env, obs, env.world.SETTLER)
    assert env.world.turn == 1
    assert obs["action_mask"][A_SETTLE]
    assert obs["action_mask"][A_MOVE:A_MOVE + 6].any(), "moving the settler on T1 must stay legal (anti-bias)"
    assert obs["action_mask"][A_PASS]


def test_rome_free_monument_and_culture(env: Civ6EraEnv) -> None:
    _settle_capital(env)
    w = env.world
    cid = w.owner_alive_cities(PLAYER)[0]
    city = w.cities[cid]
    assert "MONUMENT" in city["bld"] and "PALACE" in city["bld"] and "TRADING_POST" in city["bld"]
    y = w.city_yields(city)
    # palace +1, free monument +2, 1 citizen x 0.3
    assert y["cul"] == pytest.approx(1.0 + 2.0 + 0.3)
    assert not w.can_produce(city, env.rules.item_by_key["MONUMENT"])


def test_rome_road_and_trading_post_within_capital_range(env: Civ6EraEnv) -> None:
    _settle_capital(env)
    w = env.world
    cap = w.cities[w.players[PLAYER]["capital"]]
    rows, cols = w.grid.disk(cap["r"], cap["c"], 8)
    site = None
    for r, c in zip(rows.tolist(), cols.tolist()):
        if dist(r, c, cap["r"], cap["c"]) >= 5 and w.can_settle(PLAYER, r, c):
            site = (r, c)
            break
    assert site is not None
    cid = w.found_city(PLAYER, *site)
    city = w.cities[cid]
    assert "MONUMENT" in city["bld"] and "TRADING_POST" in city["bld"]
    assert not city["capital"]
    # road tiles connect the new city to the capital
    seen = {(cap["r"], cap["c"])}
    dq = deque(seen)
    while dq:
        r, c = dq.popleft()
        for dr, dc in DIRS:
            n = (r + dr, c + dc)
            if n not in seen and w.road[n]:
                seen.add(n)
                dq.append(n)
    assert site in seen


def test_deity_ai_start_and_bonuses(env: Civ6EraEnv) -> None:
    env.reset(seed=7)
    w = env.world
    d = env.rules.diff
    for pid in range(1, w.n_major):
        units = [w.units[u] for u in w.owner_units(pid)]
        assert sum(u["type"] == w.WARRIOR for u in units) == d["ai_start_warriors"]
        assert sum(u["type"] == w.BUILDER for u in units) == d["ai_start_builders"]
        # capital founded with initial settler; +1 bonus settler granted on first city
        assert len(w.owner_alive_cities(pid)) == 1
        assert sum(u["type"] == w.SETTLER for u in units) == 1
    for pid in range(w.n_major, w.BARB):
        cities = w.owner_alive_cities(pid)
        assert len(cities) == 1 and w.cities[cities[0]]["walls"]
    # combat +4 for AI majors
    ai_w = next(w.units[u] for u in w.owner_units(1) if w.units[u]["type"] == w.WARRIOR)
    me = {"type": w.WARRIOR, "lvl": 0, "owner": PLAYER, "hp": 100}
    assert w.unit_strength(ai_w, False, PLAYER) == w.unit_strength(me, False, 1) + 4
    # production/gold +100%, science/culture/faith +40%
    city = w.cities[w.owner_alive_cities(1)[0]]
    y_ai = w.city_yields(city)
    city["owner"] = PLAYER
    y_pl = w.city_yields(city)
    city["owner"] = 1
    assert y_ai["prod"] == pytest.approx(2.0 * y_pl["prod"])
    assert y_ai["gold"] == pytest.approx(2.0 * y_pl["gold"])
    assert y_ai["sci"] == pytest.approx(1.4 * y_pl["sci"])
    assert y_ai["cul"] == pytest.approx(1.4 * y_pl["cul"])


def test_ai_bonus_settler_on_second_city(env: Civ6EraEnv) -> None:
    env.reset(seed=7)
    w = env.world
    before = sum(1 for u in w.owner_units(1) if w.units[u]["type"] == w.SETTLER)
    st = next(w.units[u] for u in w.owner_units(1) if w.units[u]["type"] == w.SETTLER)
    cap = w.cities[w.players[1]["capital"]]
    rows, cols = w.grid.disk(cap["r"], cap["c"], 7)
    site = next((r, c) for r, c in zip(rows.tolist(), cols.tolist()) if w.can_settle(1, r, c))
    w.remove_unit(st["id"])
    w.found_city(1, *site)
    after = sum(1 for u in w.owner_units(1) if w.units[u]["type"] == w.SETTLER)
    assert after == before  # consumed one, received bonus #2 -> total settlers = 3 over the game
    w.found_city(1, *next((r, c) for r, c in zip(rows.tolist(), cols.tolist()) if w.can_settle(1, r, c)))
    assert sum(1 for u in w.owner_units(1) if w.units[u]["type"] == w.SETTLER) == after  # no 3rd bonus


def _builder_on(env: Civ6EraEnv, resource_key: str | None, feature: int) -> dict:
    _settle_capital(env)
    w = env.world
    cap = w.cities[w.players[PLAYER]["capital"]]
    r, c = next((cap["r"] + dr, cap["c"] + dc) for dr, dc in DIRS
                if w.passable[w.terrain[cap["r"] + dr, cap["c"] + dc]] and w.mil[cap["r"] + dr, cap["c"] + dc] < 0
                and w.civ[cap["r"] + dr, cap["c"] + dc] < 0)
    w.terrain[r, c] = 2
    w.hills[r, c] = 0
    w.feature[r, c] = feature
    w.improvement[r, c] = 0
    w.resource[r, c] = -1 if resource_key is None else next(
        x["id"] for x in env.rules.resources if x["key"] == resource_key)
    w.village[r, c] = 0
    for i in range(len(w.p["tech_done"])):
        w.p["tech_done"][i] = True
    w._recompute_tile_yields()
    for u in list(w.units.values()):
        if u["owner"] == PLAYER:
            u["done"] = True
    uid = w.spawn_unit(PLAYER, w.BUILDER, r, c, near=False)
    for ct in w.cities.values():
        ct["visited"] = True
    w.p["cur_tech"], w.p["cur_civic"] = 0, 0
    obs = refresh_decision(env)
    assert env.phase == 5 and env.active_unit == uid
    return obs


def test_builder_improve_and_chop_are_both_free_choices(env: Civ6EraEnv) -> None:
    obs = _builder_on(env, "WHEAT", 0)
    assert obs["action_mask"][A_IMPROVE] and obs["action_mask"][A_CHOP]
    w = env.world
    u = w.units[env.active_unit]
    city = w.cities[int(w.tile_city[u["r"], u["c"]])]
    food0, prog0, ovf0 = city["food"], list(city["prog"]), city["overflow"]
    w.chop(u)  # harvest WHEAT -> food burst into the owning city
    assert w.p["chops"] == 1
    expected = 25.0 * (1.0 + 9.0 * w.chop_progress()) * 0.5  # GS harvest formula, ONLINE speed
    assert city["food"] == pytest.approx(food0 + expected)
    assert city["prog"] == prog0 and city["overflow"] == ovf0
    assert w.resource[u["r"], u["c"]] == -1


def test_builder_improvement_via_step(env: Civ6EraEnv) -> None:
    _builder_on(env, "WHEAT", 0)
    w = env.world
    u = w.units[env.active_unit]
    r, c = u["r"], u["c"]
    env.step(A_IMPROVE)
    assert w.improvement[r, c] == 1  # FARM
    assert w.p["events"].get("farm_resource") == 1
    assert w.p["tech_boost"][env.rules.tech_by_key["IRRIGATION"]] or w.p["tech_done"][env.rules.tech_by_key["IRRIGATION"]]


def test_woods_chop_legal_improvement_not(env: Civ6EraEnv) -> None:
    obs = _builder_on(env, None, 1)
    assert obs["action_mask"][A_CHOP] and not obs["action_mask"][A_IMPROVE]
    w = env.world
    u = w.units[env.active_unit]
    r, c = u["r"], u["c"]
    env.step(A_CHOP)
    assert w.feature[r, c] == 0
    assert w.units[u["id"]]["charges"] == 2


def test_gold_purchase_and_nonnegative(env: Civ6EraEnv) -> None:
    _settle_capital(env)
    w = env.world
    cid = w.owner_alive_cities(PLAYER)[0]
    w.p["gold"] = 1000.0
    w.cities[cid]["visited"] = False
    w.cities[cid]["prod"] = 1
    w.p["cur_tech"], w.p["cur_civic"] = 0, 0
    obs = refresh_decision(env)
    assert env.phase == 4
    m = obs["action_mask"][A_BUY:A_BUY + 6]
    assert m[0] and m[1] and m[2] and m[3] and m[5]
    assert not m[4]  # settler needs pop >= 2
    cost = w.buy_cost(PLAYER, w.WARRIOR)
    env.step(A_BUY + 1)
    assert w.p["gold"] == pytest.approx(1000.0 - cost)
    assert w.cities[cid]["bought"]


def test_policy_slots_and_toggle(env: Civ6EraEnv) -> None:
    _settle_capital(env)
    w = env.world
    w._complete_civic(env.rules.civic_by_key["CODE_OF_LAWS"])
    w.p["cur_tech"], w.p["cur_civic"] = 0, 1
    obs = refresh_decision(env)
    assert env.phase == 2
    m = obs["action_mask"]
    assert m[A_PASS] and m[A_POLICY + 0] and m[A_POLICY + 1] and m[A_POLICY + 2] and m[A_POLICY + 3]
    assert not m[A_POLICY + 4:A_POLICY + 8].any()
    obs, *_ = env.step(A_POLICY + 0)  # Discipline (military)
    assert env.phase == 2
    assert obs["action_mask"][A_POLICY + 0] and not obs["action_mask"][A_POLICY + 1]  # military slot full
    assert obs["tech_civic"][18] == 1.0
    env.step(A_PASS)
    assert not w.p["policy_window"]


def test_pantheon_threshold_and_choice(env: Civ6EraEnv) -> None:
    _settle_capital(env)
    w = env.world
    w.p["faith"] = env.rules.const["pantheon_faith_threshold_online"] - 0.5
    w.p["cur_tech"], w.p["cur_civic"] = 0, 0
    assert not any(w.pantheon_available(i) for i in range(6))
    w.p["faith"] += 0.5
    w.p["pantheons_taken"][2] = True
    obs = refresh_decision(env)
    assert env.phase == 3
    assert obs["action_mask"][A_PANTHEON + 0] and not obs["action_mask"][A_PANTHEON + 2]
    obs, *_ = env.step(A_PANTHEON + 1)
    assert w.p["pantheon"] == 1 and w.p["faith"] == pytest.approx(0.0)
    assert obs["global"][23] == 1.0


def test_melee_vs_barbarian_and_kill_metrics(env: Civ6EraEnv) -> None:
    _settle_capital(env)
    w = env.world
    warrior = next(w.units[u] for u in w.owner_units(PLAYER) if w.units[u]["type"] == w.WARRIOR)
    r, c = warrior["r"], warrior["c"]
    d, (dr, dc) = next((i, o) for i, o in enumerate(DIRS)
                       if w.passable[w.terrain[r + o[0], c + o[1]]] and w.mil[r + o[0], c + o[1]] < 0
                       and w.city_at[r + o[0], c + o[1]] < 0)
    bid = w.spawn_unit(w.BARB, w.WARRIOR, r + dr, c + dc, near=False, role="raider")
    w.units[bid]["hp"] = 5
    for u in w.units.values():
        if u["owner"] == PLAYER and u["id"] != warrior["id"]:
            u["done"] = True
    for ct in w.cities.values():
        ct["visited"] = True
    w.p["cur_tech"], w.p["cur_civic"] = 0, 0
    warrior["mp"] = 2
    warrior["done"] = False
    w.refresh_vision()
    obs = refresh_decision(env)
    assert env.active_unit == warrior["id"]
    assert obs["action_mask"][A_MOVE + d]
    assert (obs["units"][obs["units_mask"]][:, 1] == -1.0).any()  # visible barbarian in obs
    env.step(A_MOVE + d)
    assert bid not in w.units
    assert w.p["enemies_killed"] == 1 and w.p["events"].get("kill_barbarian") == 1
    assert w.units[warrior["id"]]["xp"] > 0


def test_capital_loss_terminates_with_minus_one(env: Civ6EraEnv) -> None:
    _settle_capital(env)
    w = env.world
    cap = w.cities[w.players[PLAYER]["capital"]]
    cap["hp"] = 0
    for dr, dc in DIRS:
        r, c = cap["r"] + dr, cap["c"] + dc
        if w.passable[w.terrain[r, c]] and w.mil[r, c] < 0 and w.civ[r, c] < 0:
            break
    bid = w.spawn_unit(w.BARB, w.WARRIOR, r, c, near=False, role="raider")
    w.units[bid]["lvl"] = 3
    obs = env._build_obs()
    reward, term, trunc, info = 0.0, False, False, {}
    for _ in range(100):
        legal = np.flatnonzero(obs["action_mask"])
        obs, reward, term, trunc, info = env.step(0 if obs["action_mask"][0] else int(legal[0]))
        if term or trunc:
            break
    assert term and not trunc and reward == -1.0
    assert info["episode_metrics"]["survived"] is False
    assert info["episode_metrics"]["ended_turn"] == 1 and info["turn"] == 1  # capital fell during T1 processing


def test_survival_reward_sparse_zero(env: Civ6EraEnv) -> None:
    rewards: list[float] = []
    _, info, _ = random_rollout(env, seed=12, on_step=lambda o, r, t, tr, i: rewards.append(r))
    assert info["episode_metrics"]["survived"] and info["episode_metrics"]["ended_turn"] == 30
    assert all(r == 0.0 for r in rewards)


def test_resources_never_negative_and_bounds() -> None:
    for seed in range(4):
        env = Civ6EraEnv()

        def on_step(obs, r, term, trunc, info, env=env):  # type: ignore[no-untyped-def]
            w = env.world
            assert w.p["gold"] >= 0.0 and w.p["faith"] >= 0.0 and w.p["era_score"] >= 0
            for ct in w.cities.values():
                assert ct["pop"] >= 1 and ct["food"] >= 0.0
                assert 0 <= ct["hp"] <= w.city_max_hp(ct)
                assert all(x >= 0.0 for x in ct["prog"]) and ct["overflow"] >= 0.0
            for u in w.units.values():
                assert 0 < u["hp"] <= 100 and u["mp"] >= 0 and u["charges"] >= 0
                assert u["id"] in (w.mil[u["r"], u["c"]], w.civ[u["r"], u["c"]], w.sup[u["r"], u["c"]])
            s = info["l2_turn_summary"]
            if s is not None:
                for k, v in s.items():
                    if k != "gold_pt":
                        assert v >= 0, (k, v)
            g = obs["global"]
            assert g[2] >= 0 and g[6] >= 0

        random_rollout(env, seed=200 + seed, policy_seed=seed, on_step=on_step)
