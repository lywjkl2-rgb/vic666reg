"""S70: ``sim.t1_anatomy --pool-file`` -- the T1 anatomy from the starts of a snapshot pool."""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from bridge.classic_policy import VICClassicConquestPolicy
from sim import t1_anatomy as t1
from sim.env import Civ6EraEnv
from sim.l2_runner import check_public
from sim.snapshot_pool import SnapshotPool

ROOT = Path(__file__).resolve().parents[2]
CONFIG: dict[str, Any] = {
    "stage": "medieval",
    "max_turns": 120,
    "difficulty": "prince",
    **t1.PRESETS["b1"],
    "ai_capital_walls": True,
}
SEEDS = (200000, 200001, 200002)
TURNS = 12
T1_DIGEST = "d8cd0701d3007dbfb9bd81ea7bd62c23b460987c16aeefda57301c6b329fbdb9"


def _snap(seed: int, turn: int = 50, **config: Any) -> dict[str, Any]:
    env, policy = Civ6EraEnv({**CONFIG, **config}), VICClassicConquestPolicy()
    obs, _ = env.reset(seed=seed)
    while env.world.turn < turn:
        obs = env.step(int(policy.select_action(obs)))[0]
    assert not env.done
    snap = env.export_snapshot()
    snap["relay_mode"] = "siege_contact"
    return snap


@pytest.fixture(scope="module")
def pool(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("s70") / "starts.jsonl"
    SnapshotPool(_snap(s) for s in SEEDS).save(path)
    return path


@pytest.fixture(scope="module")
def report(pool: Path) -> dict[str, Any]:
    return t1.run_pool_anatomy(str(pool), pool_max_turns=TURNS)


# ---------------------------------------------------------------- ① what is played, and read-only
def test_every_snapshot_is_one_public_game(report: dict[str, Any], pool: Path) -> None:
    s = report["summary"]
    assert [g["seed"] for g in report["games"]] == list(SEEDS)
    assert [g["start"] for g in report["games"]] == [0, 1, 2]
    assert s["wins"] + s["timeouts"] + s["losses"] == s["episodes"] == 3
    assert report["pool"] == {
        "file": "starts.jsonl",
        "sha256": hashlib.sha256(pool.read_bytes()).hexdigest(),
        "snapshots": 3,
        "relay_mode": "siege_contact",
        "max_turns": TURNS,
    }
    # rules, difficulty and horizon are those of the snapshots
    assert report["v06_options"] == {**t1.PRESETS["b1"], "ai_capital_walls": True}
    assert (report["difficulty"], report["horizon"]) == ("prince", 120)
    assert s["pool"]["start_turn"]["min"] == s["pool"]["start_turn"]["max"] == 50
    check_public(report)
    assert str(pool.parent) not in json.dumps(report)


@pytest.mark.parametrize("limit", [1, TURNS])
def test_stops_at_the_limit_and_leaves_the_game_untouched(limit: int) -> None:
    snap = _snap(SEEDS[0])
    before = copy.deepcopy(snap)
    watched = Civ6EraEnv(CONFIG)
    game = t1.play_snapshot(
        watched, VICClassicConquestPolicy().select_action, snap, limit
    )
    assert snap == before
    plain, policy = Civ6EraEnv(CONFIG), VICClassicConquestPolicy()
    obs, _ = plain.load_snapshot(snap)
    while not plain.done and plain.world.turn < 50 + limit:
        obs = plain.step(int(policy.select_action(obs)))[0]
    assert plain.state_hash() == watched.state_hash()
    if not plain.done:
        assert watched.world.turn == game["ended_turn"] == 50 + limit
        assert (game["outcome"], game["turns_played"]) == ("timeout", limit)


def test_the_limit_never_passes_the_horizon() -> None:
    snap = _snap(SEEDS[0], turn=57, max_turns=60)
    env = Civ6EraEnv({**CONFIG, "max_turns": 60})
    policy = VICClassicConquestPolicy()
    game = t1.play_snapshot(env, policy.select_action, snap, 500)
    assert env.done and game["ended_turn"] <= 60 and game["turns_played"] <= 4


def test_same_report_for_any_jobs_and_a_prefix(
    report: dict[str, Any], pool: Path
) -> None:
    again = t1.run_pool_anatomy(str(pool), pool_max_turns=TURNS, episodes=2, jobs=2)
    assert again["games"] == report["games"][:2]
    assert (again["episodes"], again["pool"]["snapshots"]) == (2, 3)


# ---------------------------------------------------------------- ② numbers count from the snapshot
def test_siege_diag_is_the_sum_of_the_games(report: dict[str, Any]) -> None:
    diag = report["summary"]["march"]["siege_diag"]
    total = 0
    for unit in t1.DIAG_UNITS:
        parts = [g["siege_diag"].get(unit, {}) for g in report["games"]]
        n = sum(sum(p.get("decisions", {}).values()) for p in parts)
        assert diag[unit]["war_decisions"] == n
        assert diag[unit]["fate"]["war_units"] == sum(
            p.get("fate", {}).get("war_units", 0) for p in parts
        )
        total += n
    assert total > 0
    assert set(diag["BATTERING_RAM"]["march"]["open_actions"]) == set(t1.DIAG_ACTIONS)


def test_wars_and_totals_from_before_the_start_are_not_counted() -> None:
    """A war that is on in the snapshot, with a captured city and a declaration in the totals."""
    snap = _snap(SEEDS[0])
    env = Civ6EraEnv(CONFIG)
    env.load_snapshot(snap)
    w = env.world
    at_war = {p for p in range(1, w.n_major) if w.players[p]["at_war"]}
    if not at_war:
        w._start_war(1)
        at_war = {1}
    w.p["captured_cities"] += 2
    w.p["wars_declared"] += 1
    col = t1.T1Collector(env)
    game = col.result(1, {"episode_metrics": env.episode_metrics()})
    assert set(col.war_by) == at_war
    assert set(col.war_by.values()) == {t1.BEFORE_START}
    assert (game["captured_cities"], game["war_declared"]) == (0, False)
    assert (game["wars_by_player"], game["wars_by_ai"]) == (0, 0)
    assert game["timeout_stage"] != "no_war" and "any_war" in game["first_turn"]


def test_wall_damage_share_and_old_war_wins(report: dict[str, Any]) -> None:
    hits = {
        "SLINGER": {"attacks": 2, "wall_damage": 30},
        "CATAPULT": {"attacks": 1, "wall_damage": 10},
    }
    game = copy.deepcopy(report["games"][0])
    game["siege"]["walled_capital_hits"] = hits
    game["win_war_declared_by"] = t1.BEFORE_START
    pool = t1._pool_summary([game, game])
    assert pool["wall_damage"] == 80 and pool["wins_war_before_start"] == 2
    assert pool["wall_damage_share"] == {
        "CATAPULT": {"wall_damage": 20, "share": 0.25},
        "SLINGER": {"wall_damage": 60, "share": 0.75},
    }


# ---------------------------------------------------------------- ③ what is refused
def test_bad_pools_and_limits(pool: Path, tmp_path: Path) -> None:
    def refused(text: str, path: Path = pool, **kw: Any) -> None:
        with pytest.raises(ValueError, match=text):
            t1.run_pool_anatomy(str(path), **kw)

    refused("pool-max-turns", pool_max_turns=0)
    refused("3 snapshots", episodes=4)
    refused("3 snapshots", episodes=0)
    refused("cannot read", tmp_path / "missing.jsonl")
    for name, text, why in (
        ("empty", "", "empty"),
        ("text", "no json\n", "cannot read"),
        ("keys", "{}\n", "cannot read"),
    ):
        path = tmp_path / f"{name}.jsonl"
        path.write_text(text, encoding="ascii")
        refused(why, path)
    mixed = json.loads(pool.read_text(encoding="ascii").splitlines()[0])
    other = copy.deepcopy(mixed)
    other["config"]["ai_capital_wall_overflow_cap"] = True
    path = tmp_path / "mixed.jsonl"
    SnapshotPool([mixed, other]).save(path)
    refused("different rules", path)


@pytest.mark.parametrize(
    "extra",
    [
        ["--difficulty", "prince"],
        ["--v06-preset", "b1"],
        ["--seed-start", "1"],
        ["--rules-on", "loyalty"],
        ["--rules-off", "loyalty"],
        ["--render-from", "x.json"],
        ["--pool-max-turns", "0"],
    ],
)
def test_cli_refuses_what_the_snapshots_decide(
    extra: list[str], pool: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        t1.main(["--pool-file", str(pool), *extra])
    assert "--pool-" in capsys.readouterr().err


def test_cli_limit_needs_a_pool(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        t1.main(["--pool-max-turns", "8"])
    assert "goes with --pool-file" in capsys.readouterr().err


# ---------------------------------------------------------------- ④ output, and T1 runs as before
def test_cli_writes_the_report_without_torch(
    report: dict[str, Any], pool: Path, tmp_path: Path
) -> None:
    out = tmp_path / "pool.json"
    code = (
        "import sys; from sim import t1_anatomy as t; t.main(sys.argv[1:]); "
        "assert 'torch' not in sys.modules and 'rl' not in sys.modules"
    )
    argv = ["--pool-file", str(pool), "--pool-max-turns", str(TURNS)]
    res = subprocess.run(
        [sys.executable, "-c", code, *argv, "--json-out", str(out)],
        cwd=ROOT,
        capture_output=True,
        check=True,
    )
    text = res.stdout.decode("utf-8")
    assert t1.load_report(str(out)) == json.loads(json.dumps(report))
    assert text == t1.render([report])
    assert "스냅샷 풀 `starts.jsonl` 3/3개 (시작 T50~T50, 최대 12턴)" in text
    assert "| 공성탑, 접근로가 열렸을 때" in text


def test_pairs_only_the_same_pool(report: dict[str, Any]) -> None:
    pair = t1.paired(report, report)
    assert pair is not None and pair["identical_games"] == 3
    other = {**report, "pool": {**report["pool"], "sha256": "0"}}
    assert t1.paired(report, other) is None


def test_t1_run_keeps_its_bytes(tmp_path: Path, capfd: Any) -> None:
    """JSON file and table of a T1 run, SHA-256 taken on ``main`` before S70 (562a4ff)."""
    out = tmp_path / "t1.json"
    argv = ["--difficulty", "king", "--seed-start", "210000", "--episodes", "2"]
    t1.main([*argv, "--json-out", str(out)])
    both = out.read_text(encoding="utf-8") + capfd.readouterr().out
    assert hashlib.sha256(both.encode()).hexdigest() == T1_DIGEST


def test_t1_run_has_nothing_of_the_pool_mode(report: dict[str, Any]) -> None:
    t1_rep = t1.run_anatomy(episodes=1)
    assert "pool" not in t1_rep and "pool" not in t1_rep["summary"]
    assert not {"start", "start_turn", "turns_played"} & set(t1_rep["games"][0])
    assert t1_rep["summary"]["ai_capital_walls"] is not None
    alone = t1.render([t1_rep])
    assert "스냅샷" not in alone and "공성탑, " not in alone
    both = t1.render([t1_rep, report])
    assert "스냅샷 이전에 시작된 전쟁에서 승리 | — |" in both
