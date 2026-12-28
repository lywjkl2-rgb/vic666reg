"""S62: opt-in ``ai_capital_walls`` (CONTRACT v0.7 §6) and the siege / war-start numbers of ``sim.t1_anatomy``."""

from __future__ import annotations

import copy
import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from bridge.classic_policy import VICClassicConquestPolicy
from sim import t1_anatomy as t1
from sim.env import (
    A_DECLARE_WAR,
    A_MOVE,
    A_RANGED,
    CONTRACT_VERSION_V06,
    PH_CITY,
    PH_UNIT,
    V06_DEFAULTS,
    Civ6EraEnv,
)
from sim.hexgrid import DIRS, RANGED_OFFSETS, dist
from sim.l2_runner import check_public
from sim.world import PLAYER, World
from tests.sim.deity_fp import DeityFingerprints
from tests.sim.test_s16_medieval_walls_v035 import DEITY_FINGERPRINTS
from tests.sim.test_s33_v04_default_bundle import DEFAULT_FINGERPRINTS
from tests.sim.test_s44_v06a_optin import _add_city, _capital
from tests.sim.test_s47_v06b_b1 import EDGE, ROME, V06A, _digest
from tests.sim.test_s48_v06b_b2 import B1_DIGESTS
from tests.sim.test_s51_v06b_b5_war_weariness import B4, WEARY
from tests.sim.test_s52_weariness_cap_and_countdown import B5_DIGESTS

OFF, ON = {"ai_capital_walls": False}, {"ai_capital_walls": True}
CONFIG: dict[str, Any] = {"stage": "medieval", "max_turns": 120, "difficulty": "prince"}
WALL_TURN = 35
SEEDS = 4
# state_hash() at the end of one b1 game (seed 200001, conquest policy), taken on main a4c0a95
MAIN_HASHES = {
    "prince": "a88cbc793730237d00a715ab79fc2d768dde30aafc51969480c1d80d66fb3e60",
    "king": "1be663092e2a7995f302755fc2d3f7d7bd895bd780ab38511bfa46f82537e66c",
    "deity": "97de91a8951e99f82348fbe0dc38fa475405bd4511a9add93c9682945791997e",
}
SIEGE_ROWS = (
    "| 플레이어 선포 순간",
    "| AI 선포 순간",
    "| — 유닛별 횟수와 1타",
    "| 수도 성벽을 때린 판",
    "| 판당 생산",
    "| 판당 구매",
)


def _play(
    env: Civ6EraEnv, obs: Any, until: Callable[[World], bool] = lambda w: False
) -> Any:
    policy = VICClassicConquestPolicy()
    while not env.done and not until(env.world):
        obs = env.step(policy.select_action(obs))[0]
    return obs


def _walled(w: World, capital: bool) -> list[dict[str, Any]]:
    return [
        c
        for c in w.cities.values()
        if 1 <= c["owner"] < w.n_major and c["capital"] == capital and c["walls"]
    ]


# ---------------------------------------------------------------- ① off = main
@pytest.mark.parametrize("difficulty", list(MAIN_HASHES))
def test_off_is_the_game_of_main(difficulty: str) -> None:
    env = Civ6EraEnv(
        {**CONFIG, **t1.PRESETS["b1"], "difficulty": difficulty, **OFF},
    )
    _play(env, env.reset(seed=200001)[0])
    assert env.state_hash() == MAIN_HASHES[difficulty]


@pytest.mark.parametrize("base", [{}, t1.PRESETS["b1"], t1.PRESETS["b5"]])
def test_off_leaves_no_trace(base: dict[str, Any]) -> None:
    assert V06_DEFAULTS["ai_capital_walls"] is False
    envs = [Civ6EraEnv({**CONFIG, **base, **extra}) for extra in ({}, OFF)]
    for env in envs:
        env.reset(seed=1)
        assert (
            "ai_capital_walls" not in env.config and "ai_capital_walls" not in env.v06
        )
    a, b = (json.dumps(e.export_snapshot()) for e in envs)
    assert a == b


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
        Civ6EraEnv({"stage": "medieval", "ai_capital_walls": 1})
    with pytest.raises(ValueError, match="needs stage"):
        Civ6EraEnv({"stage": "ancient", **ON})


# ---------------------------------------------------------------- ② on
@pytest.mark.parametrize("preset", ["b1", "b5"])
def test_prince_capitals_get_walls_and_snapshots_agree(preset: str) -> None:
    cfg = {**CONFIG, **t1.PRESETS[preset], **ON}
    env = Civ6EraEnv(cfg)
    obs = _play(env, env.reset(seed=200000)[0], lambda w: w.turn >= WALL_TURN)
    w = env.world
    assert w.turn == WALL_TURN and not _walled(w, True)
    obs = _play(env, obs, lambda w: w.turn >= WALL_TURN + 10)
    built = _walled(w, True)
    assert built and all(c["walls_hp"] == 100 for c in built)
    assert not _walled(w, False)  # PRINCE never walls other cities, also with b5

    snap = json.loads(json.dumps(env.export_snapshot()))
    assert snap["config"]["ai_capital_walls"] is True
    assert snap["contract_version"] == CONTRACT_VERSION_V06
    twin = Civ6EraEnv(cfg)
    obs2, _ = twin.reset(options={"snapshot": copy.deepcopy(snap)})
    assert twin.state_hash() == env.state_hash()
    assert twin.world._ai_cls_walls is True
    _play(env, obs)
    _play(twin, obs2)
    assert twin.state_hash() == env.state_hash()
    assert not any("MEDIEVAL_WALLS" in c["bld"] for c in _walled(w, True))  # as KING

    plain = Civ6EraEnv({**CONFIG, **t1.PRESETS[preset]})
    with pytest.raises(ValueError, match="ai_capital_walls"):
        plain.reset(options={"snapshot": snap})


@pytest.mark.parametrize("noncapital", [False, True])
def test_the_wall_starts_exactly_when_king_starts_it(noncapital: bool) -> None:
    """An idle AI capital queues the wall in the AI turn of T35, with either of the two code paths."""
    for difficulty, rule, want in (
        ("king", {}, True),
        ("prince", ON, True),
        ("prince", {}, False),
    ):
        for turn in (WALL_TURN - 1, WALL_TURN):
            env = Civ6EraEnv(
                {
                    **CONFIG,
                    "difficulty": difficulty,
                    "ai_noncapital_walls": noncapital,
                    **rule,
                }
            )
            env.reset(seed=0)
            w = env.world
            other = _add_city(w, 1)
            w.turn = turn
            for c in (_capital(w, 1), other):
                c["prod"] = -1
            queued: list[tuple[int, int]] = []
            step = w._city_turn
            w._city_turn = lambda c, y, q=queued, s=step: (
                q.append((c["id"], c["prod"])),
                s(c, y),
            )
            w.end_turn()
            got = dict(queued)
            assert (got[_capital(w, 1)["id"]] == w.WALLS) == (
                want and turn == WALL_TURN
            )
            assert got[other["id"]] != w.WALLS


def test_king_and_up_play_the_same_game() -> None:
    snaps = []
    for extra in (OFF, ON):
        env = Civ6EraEnv(
            {**CONFIG, **t1.PRESETS["b1"], "difficulty": "king", **extra},
        )
        _play(env, env.reset(seed=200002)[0], lambda w: w.turn >= 60)
        snap = env.export_snapshot()
        snap["config"].pop("ai_capital_walls", None)
        snaps.append(json.dumps(snap))
    assert snaps[0] == snaps[1]


def test_nothing_else_of_king_is_switched_on() -> None:
    a, b = (Civ6EraEnv({**CONFIG, **x}) for x in (OFF, ON))
    a.reset(seed=0)
    b.reset(seed=0)
    va, vb = vars(a.world), vars(b.world)
    simple = (bool, int, float, str, dict, type(None))
    diff = {
        k
        for k, v in va.items()
        if isinstance(v, simple) and k != "yield_gap" and v != vb[k]
    }
    assert diff == {"ai_capital_walls", "_ai_cls_walls"}


# ---------------------------------------------------------------- ③ the numbers of the tool
@pytest.fixture(scope="module")
def report() -> dict[str, Any]:
    return t1.run_anatomy(
        rules_on=["ai_capital_walls"], seed_start=200000, episodes=SEEDS, jobs=2
    )


def test_rule_switch(report: dict[str, Any]) -> None:
    assert "ai_capital_walls" in t1.ABLATION_RULES
    assert not any("ai_capital_walls" in p for p in t1.PRESETS.values())
    assert report["v06_options"] == {**t1.PRESETS["b1"], **ON}
    assert "b1 +ai_capital_walls" in t1.render([report])
    check_public(report)


def test_counts_match_a_recount_and_nothing_is_changed(report: dict[str, Any]) -> None:
    """The same games without the collector, measured from outside of every ``step``."""
    cfg = {**CONFIG, **t1.PRESETS["b1"], **ON}
    attacks = 0
    for game in report["games"]:
        env, watched = Civ6EraEnv(cfg), Civ6EraEnv(cfg)
        assert t1.play_episode(
            watched, VICClassicConquestPolicy().select_action, game["seed"]
        ) == json.loads(json.dumps(game))
        policy = VICClassicConquestPolicy()
        obs, _ = env.reset(seed=game["seed"])
        w = env.world
        lost: Counter[str] = Counter()
        hit: Counter[str] = Counter()
        made: Counter[str] = Counter()
        broken = 0
        spawn = w.spawn_unit

        def spawned(
            owner: int, ut: int, *a: Any, s: Any = spawn, m: Any = made, **k: Any
        ) -> int:
            uid = s(owner, ut, *a, **k)  # a unit may die in the step it was made in
            m[s.__self__.r.items[ut]["key"]] += owner == PLAYER and uid >= 0
            return uid

        w.spawn_unit = spawned
        while not env.done:
            action = policy.select_action(obs)
            # only the city the player's unit attacks: barbarians hit walls too, in the step that ends the turn
            unit, tile = "", None
            if env.phase == PH_UNIT:
                u = w.units[env.active_unit]
                unit = w.r.items[u["type"]]["key"]
                if A_MOVE <= action < A_MOVE + 6:
                    tile = DIRS[action - A_MOVE]
                elif A_RANGED <= action < A_RANGED + 18:
                    tile = RANGED_OFFSETS[action - A_RANGED]
                tile = tile and (u["r"] + tile[0], u["c"] + tile[1])
            walls = {
                c["id"]: c["wall_hp"]
                for c in _walled(w, True)
                if c["wall_hp"] and (c["r"], c["c"]) == tile
            }
            obs = env.step(action)[0]
            for cid, hp in walls.items():
                now = w.cities[cid]["wall_hp"]
                if now < hp:
                    hit[unit] += 1
                    lost[unit] += hp - now
                    broken += now == 0
        assert env.state_hash() == watched.state_hash()
        siege = game["siege"]
        hits = siege["walled_capital_hits"]
        assert {
            u: h["wall_damage"] for u, h in hits.items() if h["wall_damage"]
        } == lost
        assert all(hits[u]["attacks"] >= n for u, n in hit.items())
        assert siege["walls_broken"] == broken
        attacks += sum(h["attacks"] for h in hits.values())
        assert sum(h["attacks"] for h in hits.values()) == game["counts"].get(
            "walled_capital_attacks", 0
        )
        for u in t1.SIEGE_UNITS:
            assert siege["produced"].get(u, 0) + siege["bought"].get(u, 0) == made[u]
    s = report["summary"]
    assert attacks == s["friction"]["walled_capital_attacks"] > 0
    assert sum(g["siege"]["walls_broken"] for g in report["games"]) > 0


def _war(distances: list[int], kind: str = "WARRIOR") -> t1.T1Collector:
    """Peace, and player units exactly so far from the only city of major 1."""
    env = Civ6EraEnv({**CONFIG, **t1.PRESETS["b1"], **ON})
    env.reset(seed=200000)
    w = env.world
    for uid in list(w.units_of(PLAYER)):
        w.remove_unit(uid)
    city = _capital(w, 1)
    rows, cols = w.mil.shape
    for d in distances:
        w.spawn_unit(
            PLAYER,
            w.r.item_by_key[kind],
            *next(
                (i, j)
                for i in range(rows)
                for j in range(cols)
                if dist(i, j, city["r"], city["c"]) == d
                and w.grid.onmap[i, j]
                and w.mil[i, j] < 0
            ),
            near=False,
        )
    return t1.T1Collector(env)


@pytest.mark.parametrize(
    ("distances", "kind", "want"),
    [([2, 3, 3, 4, 5], "WARRIOR", 3), ([4], "WARRIOR", 0), ([2, 3], "SCOUT", 0)],
)
def test_troops_at_the_moment_of_the_declaration(
    distances: list[int], kind: str, want: int
) -> None:
    col = _war(distances, kind)
    col.w._start_war(1)  # what the AI turn calls
    assert col.w.players[1]["at_war"]
    assert col.war_start == {"player": [], "ai": [want]}
    col = _war(distances, kind)
    col._target = 1  # set by ``before`` for action 93
    col.w._start_war(1)
    assert col.war_start == {"player": [want], "ai": []}


def test_a_declaration_is_measured_through_step() -> None:
    env = Civ6EraEnv({**CONFIG, **t1.PRESETS["b1"]})
    obs, info = env.reset(seed=200000)
    col = t1.T1Collector(env)
    policy = VICClassicConquestPolicy()
    while not env.done and not col.wars:
        action = policy.select_action(obs)
        col.observe(obs)
        col.before(action)
        if env.phase == PH_CITY and action == A_DECLARE_WAR:
            units, cities = col._combat_units(), env.world.cities.values()
            want = max(
                sum(dist(u["r"], u["c"], c["r"], c["c"]) <= 3 for u in units)
                for c in cities
                if c["owner"] == col._target
            )
        obs, _, _, _, info = env.step(action)
        col.after(info)
    assert col.wars["player"] == 1 and col.war_start["player"] == [want]


def _hit(kind: str, ram: bool = False, wall: int = 100) -> dict[str, Any]:
    """One attack of the player on a walled capital, through ``World._damage_city``."""
    col = _war([1] + [1] * ram)
    w = col.w
    city = _capital(w, 1)
    w._add_walls(city)
    city["wall_hp"] = wall
    if ram:
        list(w.units_of(PLAYER).values())[1]["type"] = w.RAM
    w.players[1]["at_war"] = True
    bombard = kind == "CATAPULT"
    w._damage_city(city, 20.0, PLAYER, bombard, bombard)  # no attack of a unit: ignored
    city["wall_hp"] = wall
    col._attacker = kind
    w._damage_city(city, 20.0, 2, bombard, bombard)  # another civ: ignored
    city["wall_hp"] = wall
    w._damage_city(city, 20.0, PLAYER, bombard, bombard)
    return {**col.hits[kind], "broken": col.walls_broken}


def test_wall_damage_by_unit_and_support() -> None:
    assert _hit("WARRIOR") == {
        "attacks": 1,
        "wall_damage": 3,
        "supported_attacks": 0,
        "supported_wall_damage": 0,
        "broken": 0,
    }
    ram = _hit("WARRIOR", ram=True)
    assert ram["supported_attacks"] == 1
    assert ram["supported_wall_damage"] == ram["wall_damage"] == 20
    assert _hit("CATAPULT")["wall_damage"] == 20
    last = _hit("CATAPULT", wall=7)  # not more than the wall had
    assert (last["wall_damage"], last["broken"]) == (7, 1)


def test_summary_arithmetic(report: dict[str, Any]) -> None:
    games = copy.deepcopy(report["games"][:3])
    rows = [("win", [2, 8], 2), ("timeout", [1], 0), ("timeout", [], 1)]
    for g, (outcome, units, broken) in zip(games, rows, strict=True):
        g["outcome"] = outcome
        g["war_start_units"] = {"player": [], "ai": units}
        g["siege"] = {
            "produced": {"CATAPULT": 3},
            "bought": {},
            "walls_broken": broken,
            "walled_capital_hits": {
                "WARRIOR": {
                    "attacks": 2,
                    "wall_damage": 23,
                    "supported_attacks": 1,
                    "supported_wall_damage": 20,
                }
            }
            if broken
            else {},
        }
    s = t1.summarize(games)
    ai = s["war_start"]["declared_by_ai"]
    assert (ai["all"]["n"], ai["win"]["median"], ai["not_win"]["median"]) == (2, 8, 1)
    assert s["war_start"]["declared_by_player"]["all"]["n"] == 0
    x = s["siege"]
    assert x["produced_per_game"]["CATAPULT"] == 3
    assert set(t1.SIEGE_UNITS) <= set(x["produced_per_game"])
    assert x["walled_capital_hits"]["WARRIOR"] == {
        "attacks": 4,
        "wall_damage_mean": 11.5,
        "supported_attacks": 2,
        "supported_wall_damage_mean": 20.0,
        "unsupported_wall_damage_mean": 3.0,
    }
    assert x["wall_damage_mean"] == 11.5
    assert (x["walls_broken_games"], x["walls_broken_wins"]) == (2, 1)
    assert x["walled_capital_games"] == 2


# ---------------------------------------------------------------- ④ output and older reports
def test_reports_written_before_s62(
    report: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    old = copy.deepcopy(report)
    del old["summary"]["siege"], old["summary"]["war_start"]
    for g in old["games"]:
        del g["siege"], g["war_start_units"]
    paths = []
    for name, rep in (("new", report), ("old", old)):
        paths.append(str(tmp_path / f"{name}.json"))
        Path(paths[-1]).write_text(json.dumps(rep), encoding="utf-8")
    for order in (paths, paths[::-1]):
        assert t1.main(["--render-from", *order]) == 0
        text = capsys.readouterr().out
        assert f"완전히 같은 판 {SEEDS}" in text
        for name in SIEGE_ROWS:
            line = next(x for x in text.splitlines() if x.startswith(name))
            cells = [x.strip() for x in line.strip("|").split("|")][1:]
            assert cells[order.index(paths[1])] == "—"
            assert cells[order.index(paths[0])] != "—"
