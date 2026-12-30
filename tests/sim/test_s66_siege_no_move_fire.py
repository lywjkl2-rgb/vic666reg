"""S66: opt-in ``siege_no_move_and_fire`` (CONTRACT v0.7 §7): bombard units cannot shoot in a turn they moved."""

from __future__ import annotations

import json
from typing import Any

import pytest

from bridge.classic_policy import VICClassicConquestPolicy
from sim import t1_anatomy as t1
from sim.env import (
    _NOT_STATE_CONFIG,
    A_MOVE,
    A_PASS,
    A_RANGED,
    CONTRACT_VERSION_V06,
    PH_UNIT,
    V06_DEFAULTS,
    Civ6EraEnv,
)
from sim.hexgrid import DIRS, dist
from sim.world import MK_MOVE, PLAYER, World
from tests.sim.deity_fp import DeityFingerprints
from tests.sim.test_s03_classical import _only_unit_decision
from tests.sim.test_s06_siege_v031 import _clear_tile
from tests.sim.test_s16_medieval_walls_v035 import DEITY_FINGERPRINTS
from tests.sim.test_s33_v04_default_bundle import DEFAULT_FINGERPRINTS
from tests.sim.test_s44_v06a_optin import _capital, _start
from tests.sim.test_s47_v06b_b1 import EDGE, ROME, V06A, _digest
from tests.sim.test_s48_v06b_b2 import B1_DIGESTS
from tests.sim.test_s51_v06b_b5_war_weariness import B4, WEARY
from tests.sim.test_s52_weariness_cap_and_countdown import B5_DIGESTS
from tests.sim.test_s62_capital_walls_and_siege_anatomy import MAIN_HASHES

RULE = "siege_no_move_and_fire"
OFF, ON = {RULE: False}, {RULE: True}
CONFIG: dict[str, Any] = {"stage": "medieval", "max_turns": 120, "difficulty": "prince"}
SIEGE = ("CATAPULT", "TREBUCHET")
OTHERS = ("SLINGER", "ARCHER", "CROSSBOWMAN")


def _scene(
    key: str, owner: int = PLAYER, road: bool = True, **cfg: Any
) -> tuple[Civ6EraEnv, dict[str, Any], int]:
    """One ``key`` of ``owner`` two hexes from a warrior it is at war with, and a direction that keeps the distance."""
    env = _start(seed=5, **cfg)
    w = env.world
    foe = 1 if owner == PLAYER else PLAYER
    for p in w.players[1:]:
        p["at_war"] = p["met"] = True
    for u in list(w.units.values()):
        w.remove_unit(u["id"])
    cap = _capital(w, PLAYER)
    for r, c in _open_tiles(w, cap):
        near = [(r + dr, c + dc) for dr, dc in DIRS]
        far = [(r + 2 * dr, c + 2 * dc) for dr, dc in DIRS]
        for tr, tc in far:
            for d, (nr, nc) in enumerate(near):
                # stay in the player's sight and at distance 1..2 of the target
                if dist(nr, nc, tr, tc) == 2 and _free(w, nr, nc) and _free(w, tr, tc):
                    for x, y in ((r, c), (nr, nc), (tr, tc)):
                        _clear_tile(w, x, y)
                        w.road[x, y] = road
                    u = w.units[
                        w.spawn_unit(owner, w.r.item_by_key[key], r, c, near=False)
                    ]
                    w.spawn_unit(foe, w.WARRIOR, tr, tc, near=False)
                    w.refresh_vision()
                    return env, u, d
    raise AssertionError("no room for the scene")


def _free(w: World, r: int, c: int) -> bool:
    return bool(w.grid.onmap[r, c]) and w.city_at[r, c] < 0 and w.camp[r, c] < 0


def _open_tiles(w: World, cap: dict[str, Any]) -> list[tuple[int, int]]:
    return [
        (r, c)
        for r in range(cap["r"] - 3, cap["r"] + 4)
        for c in range(cap["c"] - 3, cap["c"] + 4)
        if w.grid.onmap[r, c]
        and 1 <= dist(r, c, cap["r"], cap["c"]) <= 2
        and _free(w, r, c)
    ]


def _shots(obs: dict[str, Any]) -> int:
    return int(obs["action_mask"][A_RANGED : A_RANGED + 18].sum())


# ---------------------------------------------------------------- ① off = main
@pytest.mark.parametrize("difficulty", list(MAIN_HASHES))
def test_off_is_the_game_of_main(difficulty: str) -> None:
    env = Civ6EraEnv({**CONFIG, **t1.PRESETS["b1"], "difficulty": difficulty, **OFF})
    obs, _ = env.reset(seed=200001)
    policy = VICClassicConquestPolicy()
    while not env.done:
        obs = env.step(policy.select_action(obs))[0]
    assert env.state_hash() == MAIN_HASHES[difficulty]


@pytest.mark.parametrize("base", [{}, t1.PRESETS["b1"], t1.PRESETS["b5"]])
def test_off_leaves_no_trace(base: dict[str, Any]) -> None:
    assert V06_DEFAULTS[RULE] is False and RULE not in _NOT_STATE_CONFIG
    envs = [Civ6EraEnv({**CONFIG, **base, **extra}) for extra in ({}, OFF)]
    for env in envs:
        env.reset(seed=1)
        assert RULE not in env.config and RULE not in env.v06
        assert env.world.siege_no_move_and_fire is False
    a, b = (json.dumps(e.export_snapshot()) for e in envs)
    assert a == b
    assert envs[0].state_hash() == envs[1].state_hash()


@pytest.mark.slow
@pytest.mark.parametrize("stage", ["ancient", "classical", "medieval"])
def test_deity_fingerprints_unchanged(stage: str, deity_fp: DeityFingerprints) -> None:
    assert deity_fp.legacy(stage)[0] == DEITY_FINGERPRINTS[stage][1]
    assert deity_fp.bundle(stage) == DEFAULT_FINGERPRINTS[stage]


@pytest.mark.slow
@pytest.mark.parametrize("difficulty", ["prince", "deity"])
@pytest.mark.parametrize(("preset", "want"), [("b1", B1_DIGESTS), ("b5", B5_DIGESTS)])
def test_v06_digests_unchanged(
    preset: str, want: dict[str, str], difficulty: str
) -> None:
    rules = {**V06A, **EDGE, **ROME} if preset == "b1" else {**B4, **WEARY}
    assert _digest({**rules, "difficulty": difficulty, **OFF}) == want[difficulty]


def test_invalid_values_are_refused() -> None:
    with pytest.raises(ValueError, match="must be a bool"):
        Civ6EraEnv({"stage": "medieval", RULE: 1})
    with pytest.raises(ValueError, match="needs stage"):
        Civ6EraEnv({"stage": "ancient", **ON})


# ---------------------------------------------------------------- ② the action mask of the player
@pytest.mark.parametrize("key", [*SIEGE, *OTHERS])
@pytest.mark.parametrize("on", [False, True])
def test_shooting_after_a_move(key: str, on: bool) -> None:
    env, u, d = _scene(key, **{RULE: on})
    w = env.world
    assert w.it_range[u["type"]] >= 1 and w.it_moves[u["type"]] == 2
    if w.it_range[u["type"]] < 2:  # the slinger shoots one hex far
        foe = next(x for x in w.units.values() if x["owner"] == 1)
        r, c = u["r"], u["c"]
        nr, nc = r + DIRS[d][0], c + DIRS[d][1]
        near = next(
            (r + dr, c + dc)
            for dr, dc in DIRS
            if dist(r + dr, c + dc, nr, nc) == 1 and _free(w, r + dr, c + dc)
        )
        _clear_tile(w, *near)
        w._place(foe, *near)
        w.refresh_vision()
    blocked = on and key in SIEGE

    assert _shots(_only_unit_decision(env, u["id"])) >= 1  # has not moved
    obs = env.step(A_MOVE + d)[0]
    assert u["mp"] == 1 and (env.phase, env.active_unit) == (PH_UNIT, u["id"])
    assert (_shots(obs) == 0) == blocked
    assert obs["action_mask"][A_PASS]
    assert obs["action_mask"][A_MOVE : A_MOVE + 6].any()  # a second step stays legal

    w._units_heal_reset(PLAYER)  # the turn reset gives the shot back
    obs = _only_unit_decision(env, u["id"])
    assert _shots(obs) >= 1
    shot = A_RANGED + w.ranged_targets(u)[0][0]
    env._apply(shot)  # not step(): the last action of the turn would reset the flag
    assert u["attacked"]


def test_the_next_turn_of_a_real_game_allows_the_shot() -> None:
    env, u, d = _scene("CATAPULT", **ON)
    w, turn = env.world, env.world.turn
    _only_unit_decision(env, u["id"])
    obs = env.step(A_MOVE + d)[0]
    assert _shots(obs) == 0
    foe = next(x for x in w.units.values() if x["owner"] == 1)
    at = foe["r"], foe["c"]
    while w.turn == turn:
        obs = env.step(int(obs["action_mask"].argmax()))[0]  # PASS where it is legal
    assert u["id"] in w.units and u["mp"] == w.it_moves[u["type"]]
    if foe["id"] in w.units:  # the AI may have moved its warrior
        if w.mil[at] >= 0 and w.mil[at] != foe["id"]:
            w.remove_unit(int(w.mil[at]))
        w._place(foe, *at)
    else:
        w.spawn_unit(1, w.WARRIOR, *at, near=False)
    w.refresh_vision()
    assert _shots(_only_unit_decision(env, u["id"])) >= 1


@pytest.mark.parametrize("key", SIEGE)
def test_every_step_costs_movement(key: str) -> None:
    """``mp < moves`` is exact: no step is free, not even on a road, and rough ground takes the rest."""
    for road in (True, False):
        env, u, d = _scene(key, road=road, **ON)
        w = env.world
        assert int(min(w.feat_move)) >= 0
        nr, nc = u["r"] + DIRS[d][0], u["c"] + DIRS[d][1]
        assert w.move_kind(u, nr, nc) == MK_MOVE and w.ranged_targets(u)
        w.do_move(u, nr, nc, MK_MOVE)
        assert u["mp"] < w.it_moves[u["type"]]
        assert w.ranged_targets(u) == []


def test_a_new_unit_may_shoot_at_once() -> None:
    env, u, _ = _scene("TREBUCHET", **ON)
    assert u["mp"] == env.world.it_moves[u["type"]] and env.world.ranged_targets(u)


# ---------------------------------------------------------------- ③ everybody plays by it
@pytest.mark.parametrize("who", ["major", "city_state", "barbarian"])
@pytest.mark.parametrize("on", [False, True])
def test_same_rule_for_every_owner(who: str, on: bool) -> None:
    w = _start(seed=5).world
    owner = {"major": 1, "city_state": w.n_major, "barbarian": w.BARB}[who]
    env, u, d = _scene("CATAPULT", owner=owner, **{RULE: on})
    w = env.world
    assert u["owner"] == owner and w.ranged_targets(u)
    w.do_move(u, u["r"] + DIRS[d][0], u["c"] + DIRS[d][1], MK_MOVE)
    assert bool(w.ranged_targets(u)) != on
    assert w._adjacent_attack(u) != on  # the only way an AI unit shoots
    assert u["attacked"] != on


# ---------------------------------------------------------------- ④ snapshots
@pytest.mark.parametrize("moved", [False, True])
def test_a_snapshot_keeps_whether_the_unit_moved(moved: bool) -> None:
    env, u, d = _scene("CATAPULT", **ON)
    _only_unit_decision(env, u["id"])
    if moved:
        env.step(A_MOVE + d)
    snap = json.loads(json.dumps(env.export_snapshot()))
    assert snap["config"][RULE] is True
    assert snap["contract_version"] == CONTRACT_VERSION_V06

    twin = Civ6EraEnv({"stage": "medieval", "continue_after_capital": True, **ON})
    obs, _ = twin.reset(options={"snapshot": snap})
    assert twin.world.siege_no_move_and_fire is True
    assert twin.state_hash() == env.state_hash()
    assert twin.active_unit == u["id"]
    assert (_shots(obs) == 0) == moved
    assert (obs["action_mask"] == env._mask).all()

    plain = Civ6EraEnv({"stage": "medieval", "continue_after_capital": True})
    with pytest.raises(ValueError, match=RULE):
        plain.reset(options={"snapshot": snap})


# ---------------------------------------------------------------- ⑤ the tool
def test_rule_switch_of_t1_anatomy() -> None:
    assert RULE in t1.ABLATION_RULES
    assert not any(RULE in p for p in t1.PRESETS.values())
    rules = ["ai_capital_walls", RULE]
    rep = t1.run_anatomy(rules_on=rules, seed_start=200000, episodes=1)
    assert rep["v06_options"] == {**t1.PRESETS["b1"], **dict.fromkeys(rules, True)}
    assert f"b1 +ai_capital_walls +{RULE}" in t1.render([rep])
