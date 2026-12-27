"""S60: ``summary.pre_war`` of ``sim.t1_anatomy`` -- chances to declare war in peace and the probability of 93."""

from __future__ import annotations

import copy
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
from sim.env import A_DECLARE_WAR, PH_CITY, PH_UNIT, Civ6EraEnv
from sim.hexgrid import dist
from sim.l2_runner import check_public
from sim.world import PLAYER

ROOT = Path(__file__).resolve().parents[2]
CONFIG: dict[str, Any] = {
    "stage": "medieval",
    "max_turns": 120,
    "difficulty": "prince",
    **t1.PRESETS["b1"],
}
READY_ROW = "| 평화 준비 기회 (판/결정) |"
PROB_ROW = "| 준비 시 93 선택 / 평균 확률 |"


@pytest.fixture(scope="module")
def report() -> dict[str, Any]:
    return t1.run_anatomy(seed_start=200000, episodes=2)


def _row(text: str, name: str) -> list[str]:
    line = next(x for x in text.splitlines() if x.startswith(name))
    return [x.strip() for x in line.strip("|").split("|")][1:]


# ---------------------------------------------------------------- ① what counts as ready
def _staged(units: int, distance: int, kind: str = "WARRIOR") -> t1.T1Collector:
    """Peace, one known city of major 1 and ``units`` player units of a kind exactly ``distance`` hexes from it."""
    env = Civ6EraEnv(CONFIG)
    env.reset(seed=200000)
    w = env.world
    assert w is not None
    for uid in list(w.units_of(PLAYER)):
        w.remove_unit(uid)
    rows, cols = w.mil.shape
    r, c = rows // 2, cols // 2
    w.known_cities.clear()
    w.known_cities[99] = {"r": r, "c": c, "owner": 1}
    free = (
        (i, j)
        for i in range(rows)
        for j in range(cols)
        if dist(i, j, r, c) == distance and w.mil[i, j] < 0 and w.civ[i, j] < 0
    )
    for _ in range(units):
        w.spawn_unit(PLAYER, getattr(w, kind), *next(free))
    env.phase = PH_CITY
    return t1.T1Collector(env)


def _decide(col: t1.T1Collector, action: int = 0, p: float | None = None) -> None:
    mask = np.zeros(96, dtype=bool)
    mask[[0, A_DECLARE_WAR]] = True
    col.declare_war_option(
        {"action_mask": mask}, action, None if p is None else lambda a: p
    )


@pytest.mark.parametrize(
    ("units", "distance", "kind", "ready"),
    [
        (t1.READY_UNITS, t1.READY_RADIUS, "WARRIOR", True),
        (t1.READY_UNITS - 1, t1.READY_RADIUS, "WARRIOR", False),
        (t1.READY_UNITS, t1.READY_RADIUS + 1, "WARRIOR", False),
        (t1.READY_UNITS, t1.READY_RADIUS, "SCOUT", False),
    ],
)
def test_ready_boundary(units: int, distance: int, kind: str, ready: bool) -> None:
    col = _staged(units, distance, kind)
    _decide(col)
    assert dict(col.pre_war) == {
        "legal": 1,
        "legal_chosen": 0,
        **({"ready": 1, "ready_chosen": 0} if ready else {}),
    }


def test_not_ready_in_a_war_or_at_a_city_state() -> None:
    col = _staged(4, 3)
    col.at_war = {2}  # 93 stays legal against major 1
    _decide(col)
    assert (col.pre_war["legal"], col.pre_war["ready"]) == (1, 0)
    col.at_war = set()
    col.w.known_cities[99]["owner"] = col.w.n_major
    _decide(col)
    assert (col.pre_war["legal"], col.pre_war["ready"]) == (2, 0)


def test_illegal_decisions_are_not_counted() -> None:
    col = _staged(4, 3)
    col.declare_war_option({"action_mask": np.zeros(96, dtype=bool)}, 0)
    col.env.phase = PH_UNIT
    _decide(col)
    assert not col.pre_war


def test_choices_and_probabilities_add_up() -> None:
    col = _staged(4, 3)
    _decide(col, 0, 0.001)
    _decide(col, A_DECLARE_WAR, 0.6)
    col.at_war = {2}
    _decide(col, 0, 0.2)
    info = {"episode_metrics": dict.fromkeys(_METRICS, 0)}
    game = col.result(200000, info)
    pre = t1.summarize([game])["pre_war"]
    assert pre["declare_war_legal_decisions"] == 3
    assert pre["declare_war_chosen"] == pre["declare_war_chosen_when_ready"] == 1
    assert (pre["peace_ready_episodes"], pre["peace_ready_decisions"]) == (1, 2)
    assert pre["peace_ready_episodes_not_declared"] == 0
    assert pre["declare_war_prob_when_legal_mean"] == pytest.approx(0.267)
    assert pre["declare_war_prob_when_ready_mean"] == pytest.approx(0.3005)
    assert pre["declare_war_prob_when_ready_max"] == 0.6


_METRICS = (
    "won",
    "ended_turn",
    "captured_enemy_cities",
    "wars_declared_by_player",
    "cities_count",
)


def test_greedy_policy_probability() -> None:
    logits = np.full(96, np.finfo(np.float32).min, dtype=np.float32)
    logits[[0, A_DECLARE_WAR]] = [3.0, 3.0 + np.log(1e-3)]
    policy = t1.GreedyPolicy(lambda obs: logits)
    assert policy({}) == 0
    assert policy.probability(A_DECLARE_WAR) == pytest.approx(1e-3 / 1.001, rel=1e-5)
    assert policy.probability(5) == 0.0
    logits[A_DECLARE_WAR] = 9.0
    assert policy({}) == A_DECLARE_WAR


# ---------------------------------------------------------------- whole games
def test_counts_match_a_recount(report: dict[str, Any]) -> None:
    env = Civ6EraEnv(CONFIG)
    legal = chosen = 0
    for seed in (200000, 200001):
        policy, done = VICClassicConquestPolicy(), False
        obs, _ = env.reset(seed=seed)
        while not done:
            action = int(policy.select_action(obs))
            legal += bool(obs["action_mask"][A_DECLARE_WAR])
            chosen += action == A_DECLARE_WAR
            obs, _, term, trunc, _ = env.step(action)
            done = term or trunc
    pre = report["summary"]["pre_war"]
    assert (pre["declare_war_legal_decisions"], pre["declare_war_chosen"]) == (
        legal,
        chosen,
    )
    assert legal > 0
    assert all(v is None for k, v in pre.items() if "_prob_" in k)  # built-in policy
    check_public(report)


def test_a_policy_with_probabilities(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A stand-in checkpoint without torch: 93 is legal but always a little less likely than another action."""
    agent = SimpleNamespace(
        obs_units_columns=16,
        obs_cities_columns=16,
        obs_units_layout="legacy",
        obs_cities_layout="legacy",
    )

    def logits(obs: Any) -> np.ndarray:
        x = np.where(obs["action_mask"], np.arange(96.0) / 10, -np.inf)
        x[A_DECLARE_WAR] = 0.0 if obs["action_mask"][A_DECLARE_WAR] else -np.inf
        return x

    monkeypatch.setattr(t1, "_checkpoint_agent", lambda path: agent)
    monkeypatch.setattr(t1, "_greedy", lambda a: t1.GreedyPolicy(logits))
    ckpt, out = tmp_path / "x.pt", tmp_path / "x.json"
    ckpt.write_bytes(b"")
    args = ["--policy", "checkpoint", "--checkpoint", str(ckpt), "--episodes", "2"]
    assert t1.main([*args, "--json-out", str(out)]) == 0
    pre = json.loads(out.read_text(encoding="utf-8"))["summary"]["pre_war"]
    assert pre["declare_war_legal_decisions"] > 0
    assert pre["declare_war_chosen"] == 0
    mean, top = (pre[f"declare_war_prob_when_legal_{x}"] for x in ("mean", "max"))
    assert 0 < mean <= top < 0.5
    played = capsys.readouterr().out
    assert t1.main(["--render-from", str(out)]) == 0
    assert capsys.readouterr().out == played


def test_watching_changes_nothing() -> None:
    env, plain = Civ6EraEnv(CONFIG), Civ6EraEnv(CONFIG)
    game = t1.play_episode(env, VICClassicConquestPolicy().select_action, 200001)
    assert game["pre_war"]["declare_war_legal_decisions"] > 0
    policy, done = VICClassicConquestPolicy(), False
    obs, _ = plain.reset(seed=200001)
    while not done:
        obs, _, term, trunc, _ = plain.step(policy.select_action(obs))
        done = term or trunc
    assert env.state_hash() == plain.state_hash()


# ---------------------------------------------------------------- ② output, older reports, imports
def test_rows_and_reports_written_before_s60(
    report: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    s59 = copy.deepcopy(report)
    del s59["summary"]["pre_war"]
    for g in s59["games"]:
        del g["pre_war"]
    s58 = copy.deepcopy(s59)
    del s58["label"]
    for g in s58["games"]:
        del g["loyalty_losses"]
    fr = s58["summary"]["friction"]
    for k in [k for k in fr if k.startswith("loyalty_lost_")]:
        del fr[k]
    paths = []
    for name, rep in (("new", report), ("s59", s59), ("s58", s58)):
        paths.append(str(tmp_path / f"{name}.json"))
        Path(paths[-1]).write_text(json.dumps(rep), encoding="utf-8")
    for order in (paths, paths[::-1]):  # an old report may also be the first column
        assert t1.main(["--render-from", *order]) == 0
        text = capsys.readouterr().out
        pre = report["summary"]["pre_war"]
        ready = f"{pre['peace_ready_episodes']} / {pre['peace_ready_decisions']}"
        chosen = f"{pre['declare_war_chosen_when_ready']} / —"
        step = 1 if order is paths else -1
        assert _row(text, READY_ROW) == [ready, "—", "—"][::step]
        assert _row(text, PROB_ROW) == [chosen, "—", "—"][::step]
        assert "완전히 같은 판 2" in text


def test_import_without_torch() -> None:
    code = (
        "import sys, sim.t1_anatomy; "
        "assert not {m.split('.')[0] for m in sys.modules} & {'torch', 'rl'}"
    )
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True, timeout=60)
