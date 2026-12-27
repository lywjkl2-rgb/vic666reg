"""S58: ``sim.t1_anatomy`` -- read-only T1 -> T120 anatomy (schema, privacy, determinism, war starters, rendering)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from bridge.classic_policy import VICClassicConquestPolicy
from sim import t1_anatomy as t1
from sim.env import A_DECLARE_WAR, PH_CITY, V06_DEFAULTS, Civ6EraEnv
from sim.replay_inspector import forbidden_keys_in
from sim.world import PLAYER
from tests.sim.test_s47_v06b_b1 import EDGE, ROME, V06A, _digest
from tests.sim.test_s48_v06b_b2 import B1_DIGESTS
from tests.sim.test_s51_v06b_b5_war_weariness import B4, WEARY
from tests.sim.test_s52_weariness_cap_and_countdown import B5_DIGESTS

ROOT = Path(__file__).resolve().parents[2]
SEEDS = {"seed_start": 200000, "episodes": 2}
CONFIG: dict[str, Any] = {"stage": "medieval", "max_turns": 120, "difficulty": "prince"}


@pytest.fixture(scope="module")
def reports() -> dict[str, dict[str, Any]]:
    return {
        "b1": t1.run_anatomy(preset="b1", units_columns=16, cities_columns=16, **SEEDS),
        "b5": t1.run_anatomy(preset="b5", units_columns=18, cities_columns=20, **SEEDS),
    }


def _new(preset: str = "b1", seed: int = 200000) -> tuple[Civ6EraEnv, t1.T1Collector]:
    env = Civ6EraEnv({**CONFIG, **t1.PRESETS[preset]})
    env.reset(seed=seed)
    return env, t1.T1Collector(env)


def _keys(obj: Any) -> set[str]:
    if isinstance(obj, dict):
        return set(obj).union(*map(_keys, obj.values()))
    return set().union(*map(_keys, obj)) if isinstance(obj, list) else set()


# ---------------------------------------------------------------- ① schema, privacy, determinism
def test_report_schema_and_counts(reports: dict[str, dict[str, Any]]) -> None:
    for preset, columns in (("b1", (16, 16)), ("b5", (18, 20))):
        rep = reports[preset]
        s = rep["summary"]
        assert rep["schema"] == t1.SCHEMA
        assert (rep["obs_units_columns"], rep["obs_cities_columns"]) == columns
        assert rep["v06_options"] == t1.PRESETS[preset]
        assert [g["seed"] for g in rep["games"]] == [200000, 200001]
        assert s["wins"] + s["timeouts"] + s["losses"] == s["episodes"] == 2
        assert (
            s["wins_player_declared_war"] + s["wins_ai_declared_war"] + s["wins_no_war"]
            == s["wins"]
        )
        assert sum(s["timeout_stage"].values()) == s["timeouts"]
        assert s["opening"]["first_three_builds"].count(" > ") == 2
        assert s["friend_or_foe"]["wrong_labels"] == 0


def test_no_private_keys(reports: dict[str, dict[str, Any]]) -> None:
    private = {"rng", "seed_state", "players", "ai_units", "ai_cities", "terrain"}
    for rep in reports.values():
        assert forbidden_keys_in(rep) == []
        assert not _keys(json.loads(json.dumps(rep))) & private


def test_rule_metrics_exist_only_with_their_rule(
    reports: dict[str, dict[str, Any]],
) -> None:
    keys = (
        "loyalty_cities_lost",
        "peace_count",
        "amenity_deficit_turn_rate",
        "weariness_turn_rate",
    )
    assert all(reports["b1"]["summary"]["friction"][k] is None for k in keys)
    assert all(reports["b5"]["summary"]["friction"][k] is not None for k in keys)


def test_same_seeds_same_report_for_any_jobs(
    reports: dict[str, dict[str, Any]],
) -> None:
    again = t1.run_anatomy(
        preset="b5", units_columns=18, cities_columns=20, jobs=2, **SEEDS
    )
    assert json.dumps(again) == json.dumps(reports["b5"])


def test_columns_change_only_what_can_be_resolved(
    reports: dict[str, dict[str, Any]],
) -> None:
    """The conquest policy reads columns 0..15, so both widths play the same games."""
    wide = t1.run_anatomy(preset="b1", units_columns=18, cities_columns=20, **SEEDS)
    a, b = reports["b1"]["summary"], wide["summary"]
    assert {k for k in a if a[k] != b[k]} == {"friend_or_foe"}
    narrow_ff, wide_ff = a["friend_or_foe"], b["friend_or_foe"]
    unresolved = ("unresolved_units", "unresolved_cities")
    assert {k: v for k, v in narrow_ff.items() if k not in unresolved} == {
        k: v for k, v in wide_ff.items() if k not in unresolved
    }
    assert narrow_ff["unresolved_units"] == narrow_ff["war_only_neutral_units"] > 0
    assert [wide_ff[k] for k in unresolved] == [0, 0]


@pytest.mark.parametrize("preset", ["b1", "b5"])
def test_collector_leaves_the_game_untouched(preset: str) -> None:
    env = Civ6EraEnv({**CONFIG, **t1.PRESETS[preset]})
    t1.play_episode(env, VICClassicConquestPolicy().select_action, 200001)
    plain = Civ6EraEnv({**CONFIG, **t1.PRESETS[preset]})
    policy, done = VICClassicConquestPolicy(), False
    obs, _ = plain.reset(seed=200001)
    while not done:
        obs, _, term, trunc, _ = plain.step(policy.select_action(obs))
        done = term or trunc
    assert env.state_hash() == plain.state_hash()


# ---------------------------------------------------------------- ② rendering, CLI
def test_cli_round_trip_and_render_from(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "new" / "a.json"
    args = ["--episodes", "1", "--v06-preset", "b5", "--rules-off", "loyalty"]
    assert t1.main([*args, "--json-out", str(out)]) == 0
    played = capsys.readouterr().out
    assert "conquest · b5 -loyalty · 16u+16c" in played
    assert t1.main(["--render-from", str(out)]) == 0
    assert capsys.readouterr().out == played
    assert t1.main(["--render-from", str(out), str(out)]) == 0
    assert "-0 / +0, p=1, 완전히 같은 판 1" in capsys.readouterr().out


@pytest.mark.parametrize("text", ["{", "[]", '{"schema": "other/1"}'])
def test_render_from_refuses_other_files(tmp_path: Path, text: str) -> None:
    path = tmp_path / "bad.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(SystemExit):
        t1.main(["--render-from", str(path)])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"policy": "checkpoint"},
        {"checkpoint": "x.pt"},
        {"policy": "checkpoint", "checkpoint": "missing.pt"},
        {"episodes": 0},
        {"jobs": 17},
        {"rules_on": ["conquest_edge_fixes"]},
        {"preset": "b5", "rules_off": ["amenities"]},  # war_weariness needs it
    ],
)
def test_bad_options(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        t1.run_anatomy(**kwargs)


def test_presets_are_the_kaggle_tracks() -> None:
    from eval.kaggle_runner import B5_COMMON, B5B_COMMON

    for preset, flags in (("b1", B5_COMMON), ("b5", B5B_COMMON)):
        words = flags.split()
        for key in V06_DEFAULTS:
            flag = f"--{key.replace('_', '-')}"
            assert (flag in words) == (key in t1.PRESETS[preset]), key


def test_prince_never_builds_walls(reports: dict[str, dict[str, Any]]) -> None:
    """Every wall turn of PRINCE is null: ``ai_noncapital_walls`` cannot change a prince game."""
    walls = t1.run_anatomy(preset="b1", rules_on=["ai_noncapital_walls"], **SEEDS)
    assert walls["v06_options"]["ai_noncapital_walls"] is True
    assert t1.paired(reports["b1"], walls) == {
        "lost": 0,
        "gained": 0,
        "p": 1.0,
        "identical_games": 2,
    }


def test_paired_exact_test() -> None:
    def rep(wins: str) -> dict[str, Any]:
        return {
            "games": [
                {"seed": i, "outcome": "win" if x == "1" else "loss"}
                for i, x in enumerate(wins)
            ]
        }

    got = t1.paired(rep("1111110"), rep("0000001"))
    assert got == {"lost": 6, "gained": 1, "p": 0.125, "identical_games": 0}
    assert t1.paired(rep("10"), rep("100")) is None


# ---------------------------------------------------------------- ③ final frame, war starters
def test_capital_lost_in_the_last_step_is_no_enemy_city() -> None:
    """The final observation shows the lost capital as an enemy city; the collector must not count it."""
    env = Civ6EraEnv({**CONFIG, **t1.PRESETS["b1"]})

    def policy(obs: dict[str, np.ndarray]) -> int:
        w = env.world
        assert w is not None
        cap = w.players[PLAYER]["capital"]
        if cap >= 0 and w.turn >= 3:  # an unseen major takes the capital now
            w._capture_city(1, w.cities[cap])
        legal = np.flatnonzero(obs["action_mask"])
        return 25 if 25 in legal else int(legal[0])

    seen: list[dict[str, np.ndarray]] = []
    step = env.step

    def record(action: int) -> Any:
        got = step(action)
        seen.append(got[0])
        return got

    env.step = record  # type: ignore[method-assign]
    game = t1.play_episode(env, policy, 200000)
    last = seen[-1]["cities"][seen[-1]["cities_mask"]]
    assert ((last[:, 1] < 0.5) & (last[:, 2] < 0.5)).any()
    assert game["outcome"] == "loss"
    assert "enemy_city_sighted" not in game["first_turn"]


@pytest.mark.parametrize("by", ["player", "ai"])
def test_war_starter_and_won_war(by: str) -> None:
    env, col = _new()
    w = env.world
    assert w is not None
    w.players[2]["met"] = True
    cap = w.players[2]["capital"]
    if by == "player":
        cid = w.owner_alive_cities(PLAYER)
        if not cid:
            u = next(u for u in w.units_of(PLAYER).values() if u["type"] == w.SETTLER)
            w.found_city(PLAYER, u["r"], u["c"])
            cid = w.owner_alive_cities(PLAYER)
        env.phase, env.active_city = PH_CITY, cid[0]
        col.before(A_DECLARE_WAR)
        ct = w.cities[cid[0]]
        w.declare_war_nearest(ct["r"], ct["c"])
    else:
        col.before(0)
        w._start_war(2)
    w._start_war(3)  # an AI joins in the same step
    col.after({"l2_turn_summaries": []})
    assert col.war_by == {2: by, 3: "ai"}
    assert col.first_war_by == by
    if cap < 0:  # the AI has not settled yet
        u = next(u for u in w.units_of(2).values() if u["type"] == w.SETTLER)
        cap = w.found_city(2, u["r"], u["c"])
    col.before(0)
    w._capture_city(PLAYER, w.cities[cap])
    col.after({"l2_turn_summaries": []})
    assert col.win_war == by


def test_summary_splits_the_wins(reports: dict[str, dict[str, Any]]) -> None:
    game = reports["b1"]["games"][0]
    won = [
        {**game, "outcome": "win", "win_war_declared_by": x, "timeout_stage": None}
        for x in ("player", "ai", "ai", "none")
    ]
    s = t1.summarize(won)
    keys = ("wins_player_declared_war", "wins_ai_declared_war", "wins_no_war")
    assert [s[k] for k in keys] == [1, 2, 1]


@pytest.mark.parametrize(
    ("capital", "wall_hp", "want"),
    [
        (False, 50, {"city_attacks": 1, "walled_noncapital_attacks": 1}),
        (True, 50, {"city_attacks": 1, "walled_capital_attacks": 1}),
        (False, 0, {"city_attacks": 1}),
    ],
)
def test_walled_city_attacks(capital: bool, wall_hp: int, want: dict[str, int]) -> None:
    _, col = _new()
    col._city_attack({"owner": 1, "capital": capital, "wall_hp": wall_hp})
    col._city_attack({"owner": 9, "capital": True, "wall_hp": 50})  # a city-state
    assert dict(col.c) == want


# ---------------------------------------------------------------- ④ imports, ⑤ no rule change
def test_no_torch_without_a_checkpoint() -> None:
    code = (
        "import sys; from sim import t1_anatomy as t; t.run_anatomy(episodes=1); "
        "assert not {m.split('.')[0] for m in sys.modules} & {'torch', 'rl'}"
    )
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True, timeout=120)


def test_checkpoint_widths_are_adopted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Without torch: a stand-in agent with 18 + 20 columns."""
    agent = SimpleNamespace(
        obs_units_columns=18,
        obs_cities_columns=20,
        obs_units_layout="legacy",
        obs_cities_layout="legacy",
    )
    monkeypatch.setattr(t1, "_checkpoint_agent", lambda path: agent)
    monkeypatch.setattr(
        t1, "_greedy", lambda a: lambda obs: int(np.flatnonzero(obs["action_mask"])[-1])
    )
    path = tmp_path / "x.pt"
    path.write_bytes(b"")
    args = {"policy": "checkpoint", "checkpoint": str(path), "episodes": 1}
    rep = t1.run_anatomy(**args)
    assert (rep["obs_units_columns"], rep["obs_cities_columns"]) == (18, 20)
    assert rep["obs_units_layout"] == "legacy"
    assert rep["checkpoint"] == "x.pt"  # the name, not the local path
    with pytest.raises(ValueError, match="checkpoint has 18"):
        t1.run_anatomy(units_columns=16, **args)


@pytest.mark.parametrize("rules", ["b1", "b5"])
def test_rules_are_the_pinned_ones(rules: str) -> None:
    """``sim/env.py``, ``sim/world.py`` and ``data/`` still play the games pinned before S58 (S48 / S52 digests)."""
    opts, want = {
        "b1": ({**V06A, **EDGE, **ROME}, B1_DIGESTS),
        "b5": ({**B4, **WEARY}, B5_DIGESTS),
    }[rules]
    assert _digest({**opts, "difficulty": "prince"}) == want["prince"]
