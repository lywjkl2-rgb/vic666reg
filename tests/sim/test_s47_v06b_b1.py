"""S47: opt-in ``b1`` rules of S45 §5.1 -- ``conquest_edge_fixes`` and ``rome_capture_effects``.

Both are off by default and then leave no trace: the deity 90/90 fingerprints, the config / snapshot / tag and the
v0.6a games (digests pinned from ``main`` 06e42db, before S47) are unchanged.
"""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any

import numpy as np
import pytest

from bridge.classic_policy import VICClassicConquestPolicy
from sim.env import CONTRACT_VERSION_V06, PH_CITY, V06_DEFAULTS, Civ6EraEnv
from sim.hexgrid import dist
from sim.snapshot_pool import SnapshotPool
from sim.world import PLAYER, World
from tests.sim.deity_fp import DeityFingerprints
from tests.sim.test_s16_medieval_walls_v035 import DEITY_FINGERPRINTS
from tests.sim.test_s33_v04_default_bundle import DEFAULT_FINGERPRINTS
from tests.sim.test_s44_v06a_optin import _add_city, _capital, _start

EDGE: dict[str, Any] = {"conquest_edge_fixes": True}
ROME: dict[str, Any] = {"rome_capture_effects": True}
OFF: dict[str, Any] = dict.fromkeys((*EDGE, *ROME), False)
V06A: dict[str, Any] = {
    "stage": "medieval",
    "max_turns": 120,
    "ai_noncapital_walls": True,
    "continue_after_capital": True,
    "timeout_reward_mode": "yield_gap",
}
MOMENT = "enemy_city_captured"
# 8 VIC-Classic-Conquest games per difficulty (seeds 0..7), see _digest
V06A_DIGESTS = {
    "prince": "d542dc7494d94d698dd247602c3e04e13e2e4701b82636fe5695c546c0f25a0e",
    "deity": "90ed84253ae08a17a0c180a8ab9a257bd7346b191b5c4e5627840e8a44d85f44",
}


def _game(cfg: dict[str, Any], seed: int) -> tuple[Civ6EraEnv, float]:
    env = Civ6EraEnv(cfg)
    obs, _ = env.reset(seed=seed)
    pol, reward = VICClassicConquestPolicy(), 0.0
    while not env.done:
        obs, reward, *_ = env.step(pol.select_action(obs))
    return env, reward


def _digest(cfg: dict[str, Any]) -> str:
    h = hashlib.sha256()
    for seed in range(8):
        env, reward = _game(cfg, seed)
        h.update(f"{env.state_hash()}{reward!r}".encode())
    return h.hexdigest()


def _view(env: Civ6EraEnv) -> dict[str, np.ndarray]:
    """Everything the agent sees at the first city's decision, where action 93 lives."""
    w = env.world
    env.phase, env.active_unit = PH_CITY, -1
    env.active_city = w.owner_alive_cities(PLAYER)[0]
    w.refresh_vision()
    env._mask = env._compute_mask()
    return env._build_obs()


def _same(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> bool:
    return a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)


def _raze_all(w: World, pid: int, *, visible: bool = False) -> None:
    for cid in w.owner_alive_cities(pid):
        ct = w.cities[cid]
        w.visible[ct["r"], ct["c"]] = int(visible)
        w._capture_city(w.BARB, ct)


# ---------------------------------------------------------------- ① off = main
@pytest.mark.slow
@pytest.mark.parametrize("stage", ["ancient", "classical", "medieval"])
def test_deity_fingerprints_unchanged(stage: str, deity_fp: DeityFingerprints) -> None:
    assert deity_fp.legacy(stage)[0] == DEITY_FINGERPRINTS[stage][1]
    assert deity_fp.bundle(stage) == DEFAULT_FINGERPRINTS[stage]


@pytest.mark.slow
@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("difficulty", ["prince", "deity"])
def test_v06a_games_unchanged(difficulty: str, explicit: bool) -> None:
    cfg = {**V06A, "difficulty": difficulty, **(OFF if explicit else {})}
    assert _digest(cfg) == V06A_DIGESTS[difficulty]


@pytest.mark.parametrize("base", [{"stage": "medieval"}, V06A])
def test_off_leaves_no_trace(base: dict[str, Any]) -> None:
    snaps = []
    for cfg in (base, {**base, **OFF}):
        env = Civ6EraEnv(cfg)
        env.reset(seed=1)
        assert not set(OFF) & (set(env.config) | set(env.v06))
        snaps.append(env.export_snapshot())
    assert json.dumps(snaps[0]) == json.dumps(snaps[1])
    assert "capture_moment_cities" not in snaps[0]["p"]
    assert not any("defeat_known" in pl for pl in snaps[0]["players"])


@pytest.mark.parametrize("opt", [EDGE, ROME, {**EDGE, **ROME}])
def test_on_enters_config_and_tag(opt: dict[str, Any]) -> None:
    env = Civ6EraEnv({"stage": "medieval", **opt})
    env.reset(seed=0)
    snap = env.export_snapshot()
    assert {k: v for k, v in snap["config"].items() if k in V06_DEFAULTS} == opt
    assert snap["contract_version"] == CONTRACT_VERSION_V06 == "0.6"


@pytest.mark.parametrize("key", list(OFF))
def test_invalid_values_are_refused(key: str) -> None:
    with pytest.raises(ValueError, match="must be a bool"):
        Civ6EraEnv({"stage": "medieval", key: 1})
    with pytest.raises(ValueError, match="needs stage"):
        Civ6EraEnv({"stage": "ancient", key: True})


# ---------------------------------------------------------------- ② conquest_edge_fixes
@pytest.mark.parametrize("on", [True, False])
def test_capture_score_is_paid_once_per_city(on: bool) -> None:
    env = _start(conquest_edge_fixes=on)
    w = env.world
    a, b, own = _add_city(w, 1), _add_city(w, 1), _add_city(w, PLAYER)
    score0 = w.p["era_score"]
    paid = []
    for ct, owner in ((a, PLAYER), (a, 1), (a, PLAYER), (own, 1), (own, PLAYER)):
        w._capture_city(owner, ct)
        paid.append(w.p["moments"].get(MOMENT, 0))
    w._capture_city(PLAYER, b)  # another city still pays
    paid.append(w.p["moments"][MOMENT])
    assert paid == ([1, 1, 1, 1, 1, 2] if on else [1, 1, 2, 2, 3, 4])
    assert w.p["era_score"] - score0 == 3 * paid[-1]
    assert w.p["captured_cities"] == 4  # the capture metric itself is not touched
    if on:
        assert w.p["capture_moment_cities"] == [a["id"], b["id"]]


@pytest.mark.parametrize("on", [True, False])
def test_war_ends_when_the_player_takes_the_last_city(on: bool) -> None:
    env = _start(conquest_edge_fixes=on)
    w = env.world
    last = _add_city(w, 1)
    for pid in (1, 2):
        w.players[pid].update(met=True, at_war=True)
    w._capture_city(PLAYER, _capital(w, 1))
    assert w.players[1]["alive"] and w.players[1]["at_war"]
    w._capture_city(PLAYER, last)
    assert not w.players[1]["alive"] and not w.owner_units(1)
    assert _view(env)["global"][24] == pytest.approx((1 if on else 2) / 7)
    assert 1 not in w.declare_war_candidates()
    assert w.players[1].get("defeat_known") is (True if on else None)


@pytest.mark.parametrize("cont", [True, False])
@pytest.mark.parametrize("at_war", [True, False])
def test_elimination_in_the_fog_is_not_revealed(cont: bool, at_war: bool) -> None:
    env = _start(conquest_edge_fixes=True, continue_after_capital=cont)
    w = env.world
    w.players[1].update(met=True, at_war=at_war)
    w._update_known_cities(w.owner_alive_cities(1))  # seen earlier, in the fog now
    assert not any(w.visible[u["r"], u["c"]] for u in w.units_of(1).values())
    before = _view(env)
    assert before["action_mask"][93] == (not at_war)
    killed = w.p["enemies_killed"]
    _raze_all(w, 1)
    pl = w.players[1]
    assert not pl["alive"] and not w.owner_units(1) and pl["defeat_known"] is False
    assert _same(before, _view(env)) and w.p["enemies_killed"] == killed
    if not at_war:  # the declaration is still legal and looks like any other one
        assert w.declare_war_candidates() == [1]
        assert w.declare_war_nearest(*w.players[PLAYER]["start"]) == 1
        assert _view(env)["global"][24] == pytest.approx(1 / 7)


@pytest.mark.parametrize("cont", [True, False])
def test_elimination_in_sight_is_public(cont: bool) -> None:
    env = _start(conquest_edge_fixes=True, continue_after_capital=cont)
    w = env.world
    w.players[1].update(met=True, at_war=True)
    _raze_all(w, 1, visible=True)
    assert w.players[1]["defeat_known"] and not w.players[1]["at_war"]
    obs = _view(env)
    assert obs["global"][24] == 0.0 and not obs["action_mask"][93]


@pytest.mark.parametrize("on", [True, False])
@pytest.mark.parametrize("kind", ["major", "cs"])
def test_civ_razed_by_barbarians_is_eliminated(kind: str, on: bool) -> None:
    w = _start(conquest_edge_fixes=on).world
    pid = 1 if kind == "major" else w.n_major
    w.spawn_unit(pid, w.SETTLER, *w.players[pid]["start"], near=True, radius=3)
    n_other = len(w.units) - len(w.owner_units(pid))
    if kind == "major":  # one city left: nothing happens yet
        extra = _add_city(w, pid)
        n_other = len(w.units) - len(w.owner_units(pid))
        w._capture_city(w.BARB, extra)
        assert w.players[pid]["alive"] and w.owner_units(pid)
    killed = w.p["enemies_killed"]
    _raze_all(w, pid)
    assert w.players[pid]["alive"] is (not on)
    assert bool(w.owner_units(pid)) is (not on)
    if on:
        assert len(w.units) == n_other and w.p["enemies_killed"] == killed
        for layer in (w.mil, w.civ, w.sup):  # no dangling occupancy
            assert set(layer[layer >= 0].tolist()) <= set(w.units)
        w.end_turn()
        assert not w.owner_alive_cities(pid) and not w.owner_units(pid)


@pytest.mark.parametrize("seed", [3, 6])
def test_edge_invariants_hold_in_real_games(seed: int) -> None:
    env = Civ6EraEnv({**V06A, **EDGE, **ROME, "difficulty": "prince"})
    obs, _ = env.reset(seed=seed)
    pol, w = VICClassicConquestPolicy(), env.world
    while not env.done:
        obs, *_ = env.step(pol.select_action(obs))
        for pid in range(1, w.BARB):
            pl = w.players[pid]
            assert pl["alive"] is bool(w.owner_alive_cities(pid))
            assert pl["alive"] or not w.owner_units(pid)
            assert not pl["defeat_known"] or not (pl["alive"] or pl["at_war"])
    ids = w.p["capture_moment_cities"]
    assert ids and len(ids) == len(set(ids)) == w.p["moments"][MOMENT]


# ---------------------------------------------------------------- ③ rome_capture_effects
def _city_at_distance(w: World, d: int) -> dict[str, Any]:
    """A new city of civ 1 at exactly ``d`` tiles from the player's capital."""
    cap = _capital(w, PLAYER)
    for r, c in np.argwhere((w.settle_block == 0) & w.grid.onmap).tolist():
        if (
            dist(r, c, cap["r"], cap["c"]) == d
            and w.can_settle(1, r, c)
            and w.mil[r, c] < 0
            and w.civ[r, c] < 0
        ):
            return w.cities[w.found_city(1, r, c)]
    raise AssertionError("no free tile")


def _road_connects(w: World, a: dict[str, Any], b: dict[str, Any]) -> bool:
    todo, seen = [(a["r"], a["c"])], set()
    while todo:
        r, c = todo.pop()
        if (r, c) in seen or not w.road[r, c]:
            continue
        seen.add((r, c))
        todo += [
            (r + i, c + j)
            for i, j in ((0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1), (1, 0))
        ]
    return (b["r"], b["c"]) in seen


@pytest.mark.parametrize(("d", "road"), [(8, True), (15, True), (16, False)])
def test_captured_city_gets_trading_post_and_road(d: int, road: bool) -> None:
    for on in (True, False):
        w = _start(rome_capture_effects=on).world
        ct = _city_at_distance(w, d)
        assert not w.road.any()
        w._capture_city(PLAYER, ct)
        assert ("TRADING_POST" in ct["bld"]) is on
        assert _road_connects(w, _capital(w, PLAYER), ct) is (on and road)
        assert w.road.any() == (on and road)
        assert "MONUMENT" not in ct["bld"]  # founded cities only


def test_existing_buildings_are_kept_and_never_doubled() -> None:
    w = _start(rome_capture_effects=True).world
    ct = _city_at_distance(w, 8)
    ct["bld"].append("MONUMENT")
    own = _add_city(w, PLAYER)
    for city in (ct, own):
        for owner in (PLAYER, 1, PLAYER):
            w._capture_city(owner, city)
        assert city["bld"].count("TRADING_POST") == city["bld"].count("MONUMENT") == 1


def test_only_the_player_gets_the_capture_effects() -> None:
    w = _start(rome_capture_effects=True).world
    ct = _city_at_distance(w, 8)
    w._capture_city(2, ct)
    assert "TRADING_POST" not in ct["bld"] and not w.road.any()


# ---------------------------------------------------------------- ④ determinism, snapshots, pools
def test_both_on_is_deterministic_and_restores_exactly() -> None:
    cfg = {**V06A, **EDGE, **ROME, "difficulty": "prince"}
    env = Civ6EraEnv(cfg)
    obs, _ = env.reset(seed=6)
    pol = VICClassicConquestPolicy()
    while not env.world.p["capture_moment_cities"]:  # non-empty S47 state
        obs, *_ = env.step(pol.select_action(obs))
    snap = json.loads(json.dumps(env.export_snapshot()))
    h0, ends = env.state_hash(), []
    for e in (env, Civ6EraEnv(cfg), Civ6EraEnv(cfg)):
        obs, _ = e.load_snapshot(copy.deepcopy(snap), require_version=True)
        assert e.state_hash() == h0
        assert e.world.p["capture_moment_cities"] == snap["p"]["capture_moment_cities"]
        pol = VICClassicConquestPolicy()
        while not e.done:
            obs, *_ = e.step(pol.select_action(obs))
        ends.append(e.state_hash())
    assert ends[0] == ends[1] == ends[2] != h0


def test_pools_with_other_options_are_refused() -> None:
    opts: tuple[dict[str, Any], ...] = ({}, EDGE, ROME, {**EDGE, **ROME})
    envs = [Civ6EraEnv({**V06A, **o}) for o in opts]
    snaps = []
    for e in envs:
        e.reset(seed=0)
        snaps.append(e.export_snapshot())
    for i, snap in enumerate(snaps):
        for j, e in enumerate(envs):
            if i == j:
                SnapshotPool([snap]).check_env(e)
                e.load_snapshot(snap, require_version=True)
                continue
            with pytest.raises(ValueError, match="snapshot pool"):
                SnapshotPool([snap]).check_env(e)
            with pytest.raises(ValueError, match="mismatch"):
                e.load_snapshot(snap)
