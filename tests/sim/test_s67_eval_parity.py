"""S67: ``sim.t1_anatomy`` plays the teacher's games of ``rl.eval_compare`` when both use the same observation layouts."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from bridge.classic_policy import VICClassicConquestPolicy
from sim import t1_anatomy as t1
from sim.env import LEGACY_OBS_LAYOUTS, Civ6EraEnv
from sim.replay_inspector import builtin_policy, record_episode_trace

WALLS = "ai_capital_walls"
LEGACY = {"units_layout": "legacy", "cities_layout": "legacy"}
V04 = {"units_layout": "nearest_14_10", "cities_layout": "cap_reserve_1"}
# written out, not taken from the tool: the environment of ``rl.eval_compare --stage medieval --max-turns 120
# --difficulty prince`` with the b1 rules and capital walls
CONFIG: dict[str, Any] = {
    "stage": "medieval",
    "max_turns": 120,
    "difficulty": "prince",
    "reward_mode": "sparse",
    "continue_after_capital": True,
    "victory_capitals": 1,
    "timeout_reward_mode": "yield_gap",
    "conquest_edge_fixes": True,
    "rome_capture_effects": True,
    WALLS: True,
    **LEGACY_OBS_LAYOUTS,
}
Result = dict[int, tuple[str, int]]  # seed -> outcome, last turn


def _anatomy(start: int, episodes: int, jobs: int = 1, **layouts: Any) -> Result:
    rep = t1.run_anatomy(
        rules_on=[WALLS], seed_start=start, episodes=episodes, jobs=jobs, **layouts
    )
    return {g["seed"]: (g["outcome"], g["ended_turn"]) for g in rep["games"]}


def _outcome(won: bool, survived: bool) -> str:
    return "win" if won else "timeout" if survived else "loss"


def _direct(seed: int) -> tuple[str, int]:
    """The loop of ``rl.eval_compare.baseline``."""
    env = Civ6EraEnv(CONFIG)
    policy = VICClassicConquestPolicy()
    obs, info = env.reset(seed=seed)
    done = False
    while not done:
        obs, _, term, trunc, info = env.step(policy.select_action(obs))
        done = term or trunc
    m = info["episode_metrics"]
    return _outcome(m["won"], m["survived"]), m["ended_turn"]


def _inspector(seed: int) -> tuple[str, int]:
    trace = record_episode_trace(
        Civ6EraEnv(CONFIG), builtin_policy("conquest", seed), seed
    )
    m = trace["outcome"]
    return _outcome(m["won"], m["survived"]), m["ended_turn"]


# ---------------------------------------------------------------- ① same conditions, same games
def test_eight_games_are_the_same_on_every_path() -> None:
    seeds = range(200000, 200008)
    got = _anatomy(200000, 8, **LEGACY)
    assert got == {s: _direct(s) for s in seeds}
    assert got == {s: _inspector(s) for s in seeds}
    # the comparison can fail: the other layouts give other games on these seeds
    assert got != _anatomy(200000, 8, **V04)


@pytest.mark.slow
def test_64_games_are_those_of_eval_compare() -> None:
    """H75 P0-1: 15 / 37 / 12 with ``legacy``, 14 / 38 / 12 with the v0.4 layouts."""
    pytest.importorskip("torch")
    from rl.eval_compare import baseline
    from rl.relay import env_config

    rules = {**t1.PRESETS["b1"], WALLS: True}
    config = env_config(Civ6EraEnv, "medieval", "prince", v06=rules, max_turns=120)
    assert Civ6EraEnv(config).config == Civ6EraEnv(CONFIG).config
    want: Result = {}
    for seed in range(200000, 200064):
        m = baseline(seed, "VIC-Classic-Conquest", config, Civ6EraEnv)[
            "episode_metrics"
        ]
        want[seed] = _outcome(m["won"], m["survived"]), m["ended_turn"]

    def count(games: Result) -> list[int]:
        results = [outcome for outcome, _ in games.values()]
        return [results.count(k) for k in ("win", "timeout", "loss")]

    legacy = _anatomy(200000, 64, jobs=2, **LEGACY)
    assert legacy == want
    assert count(legacy) == [15, 37, 12]
    v04 = _anatomy(200000, 64, jobs=2)
    assert count(v04) == [14, 38, 12]
    assert sum(legacy[s][0] != v04[s][0] for s in want) == 8


# ---------------------------------------------------------------- ② the options
def test_default_layouts_are_unchanged() -> None:
    args: dict[str, Any] = {"seed_start": 200000, "episodes": 1}
    plain = t1.run_anatomy(**args)
    assert plain["obs_units_layout"] == "nearest_14_10"
    assert plain["obs_cities_layout"] == "cap_reserve_1"
    assert json.dumps(plain) == json.dumps(t1.run_anatomy(**args, **V04))


def test_cli_writes_the_layouts_and_the_rules(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "r.json"
    argv = ["--episodes", "1", "--rules-on", WALLS, "--json-out", str(out)]
    assert t1.main([*argv, "--obs-units-layout", "LEGACY"]) == 0  # one of the two
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rep["obs_units_layout"] == "legacy"
    assert rep["obs_cities_layout"] == "cap_reserve_1"
    assert rep["v06_options"] == {**t1.PRESETS["b1"], WALLS: True}
    text = capsys.readouterr().out
    bullet = text.splitlines()[0]
    for word in ("legacy + cap_reserve_1", *rep["v06_options"]):
        assert word in bullet
    head = next(x for x in text.splitlines() if x.startswith("| 항목 |"))
    assert "legacy + cap_reserve_1" in head


@pytest.mark.parametrize("name", ["units_layout", "cities_layout"])
@pytest.mark.parametrize("value", ["", "nearest"])
def test_unknown_layout(name: str, value: str) -> None:
    with pytest.raises(ValueError, match=f"obs_{name}"):
        t1.run_anatomy(episodes=1, **{name: value})


# ---------------------------------------------------------------- ③ checkpoints keep their own
@pytest.mark.parametrize(
    ("own", "other"), [(V04, LEGACY), (LEGACY, V04)], ids=["v04", "legacy"]
)
def test_checkpoint_refuses_another_layout(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    own: dict[str, str],
    other: dict[str, str],
) -> None:
    """Without torch: a stand-in agent."""
    agent = SimpleNamespace(
        obs_units_columns=16,
        obs_cities_columns=16,
        obs_units_layout=own["units_layout"],
        obs_cities_layout=own["cities_layout"],
    )
    monkeypatch.setattr(t1, "_checkpoint_agent", lambda path: agent)
    monkeypatch.setattr(
        t1, "_greedy", lambda a: lambda obs: int(np.flatnonzero(obs["action_mask"])[-1])
    )
    path = tmp_path / "x.pt"
    path.write_bytes(b"")
    args: dict[str, Any] = {
        "policy": "checkpoint",
        "checkpoint": str(path),
        "episodes": 1,
    }
    rep = t1.run_anatomy(**args)
    assert {k: rep[f"obs_{k}"] for k in own} == own
    assert t1.run_anatomy(**args, **own) == rep  # its own layouts may be named
    for name, value in other.items():
        with pytest.raises(ValueError, match=f"checkpoint has {own[name]}"):
            t1.run_anatomy(**args, **{name: value})
    flag = ["--obs-units-layout", other["units_layout"]]
    with pytest.raises(SystemExit):
        t1.main(["--policy", "checkpoint", "--checkpoint", str(path), *flag])
    assert "--obs-units-layout" in capsys.readouterr().err
