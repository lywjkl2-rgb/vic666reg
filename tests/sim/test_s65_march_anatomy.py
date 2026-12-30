"""S65: ``summary.march.wait`` / ``summary.march.reach`` of ``sim.t1_anatomy`` (S64 §3.1 / §3.3 as a tool)."""

from __future__ import annotations

import copy
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from bridge.classic_policy import VICClassicConquestPolicy
from sim import t1_anatomy as t1
from sim.env import A_FORTIFY, A_MOVE, A_PASS, A_PROMOTE, PH_UNIT, Civ6EraEnv
from sim.hexgrid import DIRS, dist
from sim.l2_runner import check_public
from sim.rules import UNIT_CLASS_SCOUT
from sim.world import MK_MOVE, PLAYER, World
from tests.sim.test_s44_v06a_optin import _capital

CONFIG: dict[str, Any] = {
    "stage": "medieval",
    "max_turns": 120,
    "difficulty": "king",
    **t1.PRESETS["b1"],
}
SEEDS = 2
OLD_KEYS = {"far_toward", "far_away", "near_toward", "near_away"}
NEW_ROWS = ("| 접근 가능한데 대기", "| 적 수도까지 최소 거리")
WAIT_NAMES = ["3..4", "5..8", "9..15", "16+"]
REACH_NAMES = ["0..2", "3..4", "5..8", "9+", "unknown"]


@pytest.fixture(scope="module")
def report() -> dict[str, Any]:
    return t1.run_anatomy(
        difficulty="king", seed_start=200000, episodes=SEEDS, jobs=SEEDS
    )


# ---------------------------------------------------------------- ① read-only, same numbers from outside
def _wait_band(d: int) -> str | None:
    if d < 3:
        return None
    return "3..4" if d <= 4 else "5..8" if d <= 8 else "9..15" if d <= 15 else "16+"


def _reach_band(d: int | None) -> str:
    if d is None:
        return "unknown"
    return "0..2" if d <= 2 else "3..4" if d <= 4 else "5..8" if d <= 8 else "9+"


def _nearest(r: int, c: int, to: list[tuple[int, int]]) -> int | None:
    return min((dist(r, c, *p) for p in to), default=None)


def _see(near: dict[int, int | None], uid: int, d: int | None) -> None:
    old = near.get(uid)
    near[uid] = d if old is None else old if d is None else min(old, d)


def test_recount_from_outside_and_state_hash(report: dict[str, Any]) -> None:
    """The definitions of S64 counted from the action mask, in games played without the collector."""
    decisions = 0
    for game in report["games"]:
        env, watched = Civ6EraEnv(CONFIG), Civ6EraEnv(CONFIG)
        again = t1.play_episode(
            watched, VICClassicConquestPolicy().select_action, game["seed"]
        )
        assert json.loads(json.dumps(again)) == json.loads(json.dumps(game))
        policy = VICClassicConquestPolicy()
        obs, _ = env.reset(seed=game["seed"])
        w = env.world
        wait: dict[str, Counter[str]] = {}
        near: dict[int, int | None] = {}
        kind: dict[int, str] = {}
        while not env.done:
            war = {p for p in range(1, w.n_major) if w.players[p]["at_war"]}
            capitals = [
                (k["r"], k["c"])
                for k in w.known_cities.values()
                if k["capital"] and k["owner"] in war
            ]
            for uid, u in w.units_of(PLAYER).items():
                kind.setdefault(uid, w.r.items[u["type"]]["key"])
                if war:
                    _see(near, uid, _nearest(u["r"], u["c"], capitals))
            action = int(policy.select_action(obs))
            if env.phase == PH_UNIT and capitals:
                u = w.units[env.active_unit]
                key, d = w.r.items[u["type"]]["key"], _nearest(u["r"], u["c"], capitals)
                closer = [
                    (u["r"] + dr, u["c"] + dc)
                    for i, (dr, dc) in enumerate(DIRS)
                    if obs["action_mask"][A_MOVE + i]
                    and _nearest(u["r"] + dr, u["c"] + dc, capitals) < d
                ]
                band = _wait_band(d)
                if (
                    band
                    and closer
                    and w.is_combat(u["type"])
                    and w.it_class[u["type"]] != UNIT_CLASS_SCOUT
                ):
                    for name in {"ALL", key} & set(t1.WAIT_UNITS):
                        c = wait.setdefault(name, Counter())
                        c[f"{band}_can_approach"] += 1
                        c[f"{band}_waited"] += action in (A_FORTIFY, A_PASS)
                if A_MOVE <= action < A_MOVE + 6:
                    dr, dc = DIRS[action - A_MOVE]
                    r, c2 = u["r"] + dr, u["c"] + dc
                    if w.city_at[r, c2] < 0 and w.move_kind(u, r, c2) == MK_MOVE:
                        _see(near, u["id"], _nearest(r, c2, capitals))
            obs = env.step(action)[0]
        assert env.state_hash() == watched.state_hash()
        assert game["march"]["wait"] == wait
        decisions += sum(
            v for k, v in wait.get("ALL", {}).items() if k.endswith("_can_approach")
        )
        want: dict[str, Counter[str]] = {}
        for uid, d in near.items():
            if kind[uid] in t1.REACH_UNITS:
                want.setdefault(kind[uid], Counter())[_reach_band(d)] += 1
        got = {
            u: {k: v for k, v in c.items() if k in REACH_NAMES}
            for u, c in game["march"]["reach"].items()
        }
        assert got == want
        for unit, c in game["march"]["reach"].items():
            assert c["war_units"] == sum(want[unit].values()) >= c["never_moved"]
    assert decisions > 100
    check_public(report)


def test_only_counts_are_stored(report: dict[str, Any]) -> None:
    for game in report["games"]:
        assert set(game["march"]) == {"wait", "reach"}
        for unit, c in game["march"]["wait"].items():
            assert unit in t1.WAIT_UNITS
            assert {k.rsplit("_can", 1)[0].rsplit("_waited", 1)[0] for k in c} <= set(
                WAIT_NAMES
            )
        for unit, c in game["march"]["reach"].items():
            assert unit in t1.REACH_UNITS
            assert set(c) <= {*REACH_NAMES, "war_units", "never_moved"}
        for part in game["march"].values():
            assert all(type(v) is int for c in part.values() for v in c.values())


# ---------------------------------------------------------------- ② single decisions
def _tiles(w: World, d: int) -> list[tuple[int, int]]:
    """Free land exactly ``d`` from the capital of major 1, with a legal step toward it."""
    city = _capital(w, 1)
    rows, cols = w.mil.shape

    def free(r: int, c: int) -> bool:
        return bool(
            0 <= r < rows
            and 0 <= c < cols
            and w.grid.onmap[r, c]
            and w.passable[w.terrain[r, c]]
            and w.mil[r, c] < 0
            and w.civ[r, c] < 0
            and w.city_at[r, c] < 0
            and w.tile_owner[r, c] in (-1, 1)
        )

    return [
        (r, c)
        for r in range(rows)
        for c in range(cols)
        if dist(r, c, city["r"], city["c"]) == d
        and free(r, c)
        and any(
            free(r + dr, c + dc) and dist(r + dr, c + dc, city["r"], city["c"]) == d - 1
            for dr, dc in DIRS
        )
    ]


def _scene(
    d: int, unit: str = "WARRIOR", war: bool = True, known: bool = True
) -> tuple[t1.T1Collector, dict[str, Any]]:
    """One player unit ``d`` hexes from the capital of major 1; its decision is next."""
    env = Civ6EraEnv(CONFIG)
    env.reset(seed=200000)
    w = env.world
    for uid in list(w.units_of(PLAYER)):
        w.remove_unit(uid)
    r, c = _tiles(w, d)[0]
    uid = w.spawn_unit(PLAYER, w.r.item_by_key[unit], r, c, near=False)
    w.players[1]["at_war"] = war
    w.known_cities.clear()
    if known:
        w._update_known_cities([_capital(w, 1)["id"]])
    env.phase, env.active_unit = PH_UNIT, uid
    return t1.T1Collector(env), w.units[uid]


@pytest.mark.parametrize(
    ("d", "band"),
    [(2, None), (3, "3..4"), (4, "3..4"), (5, "5..8"), (8, "5..8"), (9, "9..15")],
)
def test_wait_bands(d: int, band: str | None) -> None:
    for action, waited in ((A_FORTIFY, 1), (A_PASS, 1), (A_PROMOTE, 0)):
        col, _ = _scene(d)
        col.before(action)
        want = {f"{band}_can_approach": 1, f"{band}_waited": waited} if band else {}
        assert col.wait["WARRIOR"] == col.wait["ALL"] == want


def test_far_bands_and_units() -> None:
    assert [t1._band(d, t1.WAIT_BANDS) for d in (2, 15, 16, 40)] == [
        None,
        "9..15",
        "16+",
        "16+",
    ]
    assert [t1._band(d, t1.REACH_BANDS) for d in (0, 2, 3, 8, 9)] == [
        "0..2",
        "0..2",
        "3..4",
        "5..8",
        "9+",
    ]
    for unit, names in (
        ("CATAPULT", {"ALL", "CATAPULT"}),
        ("ARCHER", {"ALL"}),
        ("SCOUT", set()),
        ("BATTERING_RAM", set()),  # a support unit
    ):
        col, _ = _scene(6, unit)
        col.before(A_FORTIFY)
        assert {k for k, c in col.wait.items() if c} == names


@pytest.mark.parametrize("why", ["peace", "unknown capital", "no way closer"])
def test_not_a_chance_to_approach(why: str) -> None:
    col, u = _scene(6, war=why != "peace", known=why != "unknown capital")
    if why == "no way closer":
        u["mp"] = 0
    col.before(A_FORTIFY)
    assert not any(col.wait.values())


def test_reach_and_never_moved() -> None:
    col, u = _scene(5)
    w, city = col.w, _capital(col.w, 1)
    col._capitals = col._enemy_capitals()
    col._see_troop(u, u["r"], u["c"])
    assert col._march_result()["reach"] == {
        "WARRIOR": {"5..8": 1, "never_moved": 1, "war_units": 1}
    }
    step = next(
        i
        for i, (dr, dc) in enumerate(DIRS)
        if dist(u["r"] + dr, u["c"] + dc, city["r"], city["c"]) == 4
        and w.move_kind(u, u["r"] + dr, u["c"] + dc) == MK_MOVE
    )
    col.before(A_MOVE + step)
    w.remove_unit(u["id"])  # it dies in the step of its move: the move counts
    assert col._march_result()["reach"] == {
        "WARRIOR": {"3..4": 1, "never_moved": 0, "war_units": 1}
    }


def test_reach_without_a_war_or_a_known_capital() -> None:
    for war, want in (
        (False, {}),
        (True, {"CATAPULT": {"never_moved": 1, "unknown": 1, "war_units": 1}}),
    ):
        col, u = _scene(2, "CATAPULT", war=war, known=False)
        col._capitals = col._enemy_capitals()
        col._see_troop(u, u["r"], u["c"])
        assert col._march_result()["reach"] == want


# ---------------------------------------------------------------- ③ summary, S64 numbers, older reports
def test_summary_arithmetic(report: dict[str, Any]) -> None:
    """The counts of ``b15b_k20`` (king b1, 64 seeds) must be shown as the rates of S64 §3.1 / §3.3."""
    warrior = ((1400, 553), (2463, 874), (4323, 2324), (3607, 2126))
    catapult = ((14, 9), (131, 101), (336, 307), (356, 324))
    games = copy.deepcopy(report["games"])
    for g in games:
        g["march"] = {"wait": {}, "reach": {}}
    for unit, rows in (("WARRIOR", warrior), ("CATAPULT", catapult)):
        games[0]["march"]["wait"][unit] = {
            f"{band}_{k}": v
            for band, row in zip(WAIT_NAMES, rows, strict=True)
            for k, v in zip(("can_approach", "waited"), row, strict=True)
        }
    games[0]["march"]["reach"]["CATAPULT"] = {
        "war_units": 102,
        "never_moved": 79,
        "3..4": 3,
        "5..8": 5,
        "9+": 61,
        "unknown": 33,
    }
    games[1]["march"]["reach"]["TREBUCHET"] = {
        "war_units": 2,
        "never_moved": 0,
        "0..2": 2,
    }
    m = t1.summarize(games)["march"]
    assert list(m["wait"]["WARRIOR"]) == WAIT_NAMES
    rates = [x["wait_rate"] for x in m["wait"]["WARRIOR"].values()]
    assert rates == pytest.approx([0.39, 0.36, 0.54, 0.59], abs=0.006)
    both = m["wait"][t1.SIEGE_RANGED].values()
    share = sum(x["waited"] for x in both) / sum(
        x["can_approach_decisions"] for x in both
    )
    assert round(share, 3) == 0.885
    assert m["wait"]["TREBUCHET"]["3..4"] == {
        "can_approach_decisions": 0,
        "waited": 0,
        "wait_rate": None,
    }
    assert m["reach"]["CATAPULT"]["never_moved_rate"] == 0.7745
    assert m["reach"][t1.SIEGE_RANGED] == {
        "war_units": 104,
        "min_distance": dict(zip(REACH_NAMES, (2, 3, 5, 61, 33), strict=True)),
        "never_moved": 79,
        "never_moved_rate": 0.7596,
    }
    assert m["reach"]["SIEGE_TOWER"]["never_moved_rate"] is None


def test_a_saved_report_shows_the_same_table(report: dict[str, Any]) -> None:
    """``--json-out`` sorts the keys, so "16+" comes before "3..4" in a saved report."""
    saved = json.loads(json.dumps(report, sort_keys=True))
    assert list(saved["summary"]["march"]["wait"]["ALL"]) != WAIT_NAMES
    text = t1.render([report])
    assert t1.render([saved]) == text
    line = next(x for x in text.splitlines() if "전체 전투 유닛" in x)
    bands = report["summary"]["march"]["wait"]["ALL"]
    counts = [f"({bands[b]['can_approach_decisions']})" for b in WAIT_NAMES]
    assert [x for x in line.split("|")[2].split() if x[0] == "("] == counts


def test_reports_written_before_s65(
    report: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    old = copy.deepcopy(report)
    assert set(old["summary"]["march"]) == OLD_KEYS | {
        "wait",
        "reach",
        "siege_diag",  # S68
    }
    del old["summary"]["march"]["wait"], old["summary"]["march"]["reach"]
    for g in old["games"]:
        del g["march"]
    paths = []
    for name, rep in (("new", report), ("old", old)):
        paths.append(str(tmp_path / f"{name}.json"))
        Path(paths[-1]).write_text(json.dumps(rep), encoding="utf-8")
    assert t1.main(["--render-from", paths[1]]) == 0
    capsys.readouterr()
    for order in (paths, paths[::-1]):
        assert t1.main(["--render-from", *order]) == 0
        text = capsys.readouterr().out
        assert f"완전히 같은 판 {SEEDS}" in text
        lines = [x for x in text.splitlines() if x.startswith(NEW_ROWS)]
        assert len(lines) == 7
        shown = 0
        for line in lines:
            cells = [x.strip() for x in line.strip("|").split("|")][1:]
            assert cells[order.index(paths[1])] == "—"
            shown += cells[order.index(paths[0])] != "—"
        assert shown >= 5
