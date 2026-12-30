"""S68: ``summary.march.siege_diag`` and ``summary.ai_capital_walls`` of ``sim.t1_anatomy``."""

from __future__ import annotations

import copy
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from bridge.classic_policy import VICClassicConquestPolicy
from sim import t1_anatomy as t1
from sim.env import (
    A_FORTIFY,
    A_MOVE,
    A_PASS,
    A_PROMOTE,
    A_RANGED,
    PH_UNIT,
    Civ6EraEnv,
)
from sim.hexgrid import DIRS, dist
from sim.l2_runner import check_public
from sim.world import MK_ILLEGAL, PLAYER
from tests.sim.test_s44_v06a_optin import _capital
from tests.sim.test_s65_march_anatomy import CONFIG, _scene

SEEDS = 2
WAYS = ("open", "own_blocked", "low_mp", "closed")
MOVES = ["MOVE_TOWARD", "MOVE_SAME", "MOVE_AWAY"]
ACTIONS = [*MOVES, "ATTACK", "FORTIFY", "PASS", "OTHER"]


@pytest.fixture(scope="module")
def report() -> dict[str, Any]:
    return t1.run_anatomy(
        difficulty="king", seed_start=200000, episodes=SEEDS, jobs=SEEDS
    )


# ---------------------------------------------------------------- ① read-only, recount from outside
def _band(d: int) -> str:
    return next(b for b, low in t1.DIAG_BANDS if d >= low)


def test_recount_from_outside_and_state_hash(report: dict[str, Any]) -> None:
    """Counted from the action mask and by really taking own units off the board, without the collector."""
    decisions = 0
    for game in report["games"]:
        watched = Civ6EraEnv(CONFIG)
        policy = VICClassicConquestPolicy()
        t1.play_episode(watched, policy.select_action, game["seed"])
        env, policy = Civ6EraEnv(CONFIG), VICClassicConquestPolicy()
        obs, _ = env.reset(seed=game["seed"])
        w = env.world
        want: dict[str, Counter[str]] = {}
        walls: dict[int, int] = {}
        while not env.done:
            war = {p for p in range(1, w.n_major) if w.players[p]["at_war"]}
            action = int(policy.select_action(obs))
            u = w.units[env.active_unit] if env.phase == PH_UNIT else None
            key = w.r.items[u["type"]]["key"] if u else ""
            if u and war and key in t1.DIAG_UNITS:
                capitals = [
                    (k["r"], k["c"])
                    for k in w.known_cities.values()
                    if k["capital"] and k["owner"] in war
                ]
                name = _name(env, u, action, capitals)
                want.setdefault(key, Counter())[name] += 1
                decisions += 1
            obs = env.step(action)[0]
            for cid, ct in w.cities.items():
                major = 1 <= ct["owner"] < w.n_major
                if major and ct["orig_capital"] and ct["capital"] and ct["walls"]:
                    walls.setdefault(cid, 0)
        assert env.state_hash() == watched.state_hash()
        got = {k: x["decisions"] for k, x in game["siege_diag"].items() if k in want}
        assert got == want
        assert len(walls) == len(game["ai_walls"]["done_turns"])
    assert decisions > 20
    check_public(report)


def _name(env: Civ6EraEnv, u: dict[str, Any], action: int, capitals: list[Any]) -> str:
    w, r, c = env.world, u["r"], u["c"]
    step = DIRS[action - A_MOVE] if A_MOVE <= action < A_MOVE + 6 else None
    what = {A_FORTIFY: "FORTIFY", A_PASS: "PASS"}.get(action, "OTHER")
    if A_RANGED <= action < A_RANGED + 18:
        what = "ATTACK"
    if not capitals:
        return f"no_target|no_target|{'MOVE' if step else what}"

    def far(r: int, c: int) -> int:
        return min(dist(r, c, *p) for p in capitals)

    if step:
        x = far(r + step[0], c + step[1]) - far(r, c)
        what = "MOVE_" + ("SAME", "AWAY", "TOWARD")[(x > 0) - (x < 0)]
    closer = [(r + dr, c + dc) for dr, dc in DIRS if far(r + dr, c + dc) < far(r, c)]
    mask = env._compute_mask()
    way = "closed"
    if any(mask[A_MOVE + DIRS.index((a - r, b - c))] for a, b in closer):
        way = "open"
    else:
        fresh = {**u, "mp": w.it_moves[u["type"]]}
        for mover, name in ((u, "own_blocked"), (u, "low_mp"), (fresh, "low_mp")):
            if way == "closed" and any(
                _legal_without_own(w, mover, *t) != MK_ILLEGAL
                and (name == "low_mp" or w.mil[t] >= 0)
                for t in closer
            ):
                way = name
    return f"{_band(far(r, c))}|{way}|{what}"


def _legal_without_own(w: Any, u: dict[str, Any], r: int, c: int) -> int:
    saved = int(w.mil[r, c]), int(w.sup[r, c])
    if saved[0] >= 0 and w.units[saved[0]]["owner"] == PLAYER:
        w.mil[r, c] = w.sup[r, c] = -1
    try:
        return int(w.move_kind(u, r, c))
    finally:
        w.mil[r, c], w.sup[r, c] = saved


# ---------------------------------------------------------------- ② single decisions
def _closer(col: t1.T1Collector, u: dict[str, Any]) -> list[tuple[int, int]]:
    city = _capital(col.w, 1)
    to = (city["r"], city["c"])
    near = [(u["r"] + dr, u["c"] + dc) for dr, dc in DIRS]
    return [t for t in near if dist(*t, *to) < dist(u["r"], u["c"], *to)]


def _block(col: t1.T1Collector, u: dict[str, Any], unit: str = "WARRIOR") -> int:
    """An own unit on every closer tile that ``u`` could enter."""
    w, n = col.w, 0
    for r, c in _closer(col, u):
        if w.move_kind(u, r, c) != MK_ILLEGAL:
            w.spawn_unit(PLAYER, w.r.item_by_key[unit], r, c, near=False)
            n += 1
    assert n
    return n


def _only(col: t1.T1Collector, unit: str = "CATAPULT") -> str:
    ((key, n),) = col.diag[unit]["decisions"].items()
    assert n == 1
    return key


@pytest.mark.parametrize(
    ("d", "band"), [(2, "0..2"), (3, "3..4"), (8, "5..8"), (9, "9..15")]
)
def test_bands_and_waiting(d: int, band: str) -> None:
    for action, name in (
        (A_FORTIFY, "FORTIFY"),
        (A_PASS, "PASS"),
        (A_PROMOTE, "OTHER"),
    ):
        col, _ = _scene(d, "CATAPULT")
        col.before(action)
        assert _only(col) == f"{band}|open|{name}"


def test_moves_by_direction() -> None:
    seen = set()
    for i, (dr, dc) in enumerate(DIRS):
        col, u = _scene(6, "CATAPULT")
        if col.w.move_kind(u, u["r"] + dr, u["c"] + dc) == MK_ILLEGAL:
            continue
        near = (u["r"] + dr, u["c"] + dc) in _closer(col, u)
        col.before(A_MOVE + i)
        name = _only(col).split("|")[2]
        assert (name == "MOVE_TOWARD") == near
        seen.add(name)
    assert "MOVE_TOWARD" in seen and len(seen) > 1


def test_own_units_in_the_way() -> None:
    col, u = _scene(6, "CATAPULT")
    n = _block(col, u)
    col.before(A_FORTIFY)
    assert _only(col) == "5..8|own_blocked|FORTIFY"
    assert col.diag["CATAPULT"]["blockers"] == {"WARRIOR": n}
    # one free tile is enough to come closer
    r, c = next(t for t in _closer(col, u) if col.w.mil[t] >= 0)
    col.w.remove_unit(int(col.w.mil[r, c]))
    col.diag.clear()
    col.before(A_FORTIFY)
    assert _only(col) == "5..8|open|FORTIFY"


def test_a_ram_joins_a_warrior_but_not_a_ram() -> None:
    for blocker, way in (("WARRIOR", "open"), ("BATTERING_RAM", "own_blocked")):
        col, u = _scene(6, "BATTERING_RAM")
        _block(col, u, blocker)
        col.before(A_PASS)
        assert _only(col, "BATTERING_RAM") == f"5..8|{way}|PASS"


def test_no_movement_left_is_not_a_traffic_jam() -> None:
    col, u = _scene(6, "CATAPULT")
    _block(col, u)
    u["mp"] = 0
    col.before(A_PASS)
    assert _only(col) == "5..8|low_mp|PASS"


def test_no_known_capital_and_no_war() -> None:
    col, _ = _scene(6, "CATAPULT", known=False)
    col.before(A_FORTIFY)
    assert _only(col) == "no_target|no_target|FORTIFY"
    for unit, war in (("CATAPULT", False), ("WARRIOR", True)):
        col, _ = _scene(6, unit, war=war)
        col.before(A_FORTIFY)
        assert not col.diag


def test_what_the_observation_shows() -> None:
    col, _ = _scene(6, "CATAPULT")
    obs = col.env.get_observation()
    col.observe(obs)
    assert set(col.diag["CATAPULT"]["obs"].values()) == {1}
    hidden = {k: np.array(v) for k, v in obs.items()}
    hidden["cities_mask"][:] = False
    hidden["units"][0, 0] = 0.0
    col.observe(hidden)
    assert col.diag["CATAPULT"]["obs"] == {
        "decisions": 2,
        "capital_known": 2,
        "active_row": 1,
        "capital_shown": 1,
        "city_shown": 1,
    }


@pytest.mark.parametrize(
    ("d", "front", "at"),
    [(4, "after", "3..4"), (5, "before", "5..8"), (9, "before", "9+")],
)
def test_where_units_are_lost(d: int, front: str, at: str) -> None:
    col, u = _scene(d, "CATAPULT")
    col._capitals = col._enemy_capitals()
    col._see_troop(u, u["r"], u["c"])
    col.before(A_FORTIFY)
    col.w.remove_unit(u["id"])
    col._siege_units()
    c = col.diag["CATAPULT"]["fate"]
    assert c["war_units"] == c[f"lost_{front}_front"] == c[f"lost_at_{at}"] == 1
    assert c["never_moved_could_approach"] == 1
    assert c["reached_front"] == (front == "after")


def test_why_a_unit_never_moved() -> None:
    for why in ("own_blocked", "no_target", "no_decision"):
        col, u = _scene(6, "CATAPULT", known=why != "no_target")
        col._capitals = col._enemy_capitals()
        col._see_troop(u, u["r"], u["c"])
        if why == "own_blocked":
            _block(col, u)
        if why != "no_decision":
            col.before(A_FORTIFY)
        col._siege_units()
        assert col.diag["CATAPULT"]["fate"][f"never_moved_{why}"] == 1


# ---------------------------------------------------------------- ③ summary
def test_summary_arithmetic(report: dict[str, Any]) -> None:
    games = copy.deepcopy(report["games"])
    for g in games:
        g["siege_diag"] = {}
    games[0]["siege_diag"]["CATAPULT"] = {
        "decisions": {
            "9..15|open|FORTIFY": 6,
            "9..15|open|MOVE_TOWARD": 2,
            "5..8|own_blocked|PASS": 1,
            "3..4|low_mp|PASS": 1,
            "0..2|open|ATTACK": 5,
            "no_target|no_target|MOVE": 3,
        },
        "blockers": {"WARRIOR": 2},
        "obs": {"decisions": 18, "capital_known": 15, "capital_shown": 15},
        "fate": {"war_units": 4, "lost_before_front": 1, "lost_at_9+": 1},
    }
    games[1]["siege_diag"]["TREBUCHET"] = {"decisions": {"9..15|open|PASS": 2}}
    x = t1.summarize(games)["march"]["siege_diag"]
    assert list(x) == ["ALL", *t1.DIAG_UNITS, t1.SIEGE_RANGED]
    m = x["CATAPULT"]["march"]
    assert m["decisions"] == 10 and m["open_decisions"] == 8
    assert m["toward_blocked_rate"] == 0.1
    assert m["way"] == dict(zip(WAYS, (0.8, 0.1, 0.1, 0.0), strict=True))
    assert list(m["actions"]) == ACTIONS
    assert m["actions"]["FORTIFY"] == 0.6 and m["actions"]["PASS"] == 0.2
    assert m["open_actions"]["FORTIFY"] == 0.75
    assert x["CATAPULT"]["bands"]["0..2"]["actions"]["ATTACK"] == 1.0
    assert x["CATAPULT"]["no_target"] == {"decisions": 3, "actions": {"MOVE": 3}}
    assert x["CATAPULT"]["obs"]["known_capital_in_obs_rate"] == 1.0
    assert x["CATAPULT"]["fate"]["lost"] == 1
    assert x[t1.SIEGE_RANGED]["march"]["decisions"] == 12
    assert x["ALL"] == x[t1.SIEGE_RANGED]
    assert x["SIEGE_TOWER"]["march"]["toward_blocked_rate"] is None


def test_the_older_wait_numbers_agree(report: dict[str, Any]) -> None:
    """S65 ``wait`` and the diagnosis count the same decisions of catapults."""
    s = report["summary"]["march"]
    for unit in ("CATAPULT", "TREBUCHET", t1.SIEGE_RANGED):
        for band, old in s["wait"][unit].items():
            new = s["siege_diag"][unit]["bands"][band]
            assert new["open_decisions"] == old["can_approach_decisions"]


# ---------------------------------------------------------------- ④ walls of the AI capitals
def test_walls_of_ai_capitals(report: dict[str, Any]) -> None:
    for g in report["games"]:
        x = g["ai_walls"]
        n = len(x["done_turns"])
        assert n + x["unwalled_standing"] + x["unwalled_lost"] == x["capitals"]
        assert all(35 <= t <= g["ended_turn"] for t in x["start_turns"])
        assert n == len(x["build_turns"]) == len(x["city_strength"])
        assert min(x["build_turns"], default=1) >= 1
    s = report["summary"]["ai_capital_walls"]
    assert s["completed"] == s["done_turns"]["n"] > 0
    assert s["done_turns"]["min"] <= s["done_turns"]["p90"] <= s["done_turns"]["max"]
    off = t1.run_anatomy(seed_start=200000, episodes=1)["summary"]["ai_capital_walls"]
    assert off["completed"] == 0 and off["done_turns"]["p90"] is None


# ---------------------------------------------------------------- ⑤ reports written before S68
def test_older_reports(
    report: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    old = copy.deepcopy(report)
    del old["summary"]["march"]["siege_diag"], old["summary"]["ai_capital_walls"]
    assert set(old["summary"]["march"]) == {
        *("far_toward", "far_away", "near_toward", "near_away"),
        *("wait", "reach"),
    }
    for g in old["games"]:
        del g["siege_diag"], g["ai_walls"]
        assert set(g["march"]) == {"wait", "reach"}
    paths = [str(tmp_path / "new.json"), str(tmp_path / "old.json")]
    for path, rep in zip(paths, (report, old), strict=True):
        Path(path).write_text(json.dumps(rep, sort_keys=True), encoding="utf-8")
    assert t1.main(["--render-from", *paths]) == 0
    text = capsys.readouterr().out
    assert f"완전히 같은 판 {SEEDS}" in text
    rows = [x.strip("|").split("|") for x in text.splitlines() if "접근로" in x]
    rows += [
        x.strip("|").split("|") for x in text.splitlines() if "고대 성벽 완성" in x
    ]
    assert len(rows) == 5
    assert all(x[2].strip() == "—" for x in rows)
    assert any(x[1].strip() != "—" for x in rows)
