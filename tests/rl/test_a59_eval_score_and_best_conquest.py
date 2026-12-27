"""A59 selection scores and independent conquest checkpoints."""

import json

import pytest
import torch

from rl import eval_compare, ppo, run_gate
from rl.mock_env import MockEnv

MODE = "conquest_draw_penalty"


def outcomes(wins, losses):
    env = MockEnv({"stage": "classical"})
    env.reset(seed=100000)
    games = []
    for index in range(100):
        info = env.info(True, index >= losses)
        info["won"] = index >= 100 - wins
        info["episode_metrics"]["ended_turn"] = 1
        info["terminal_reward"] = 0.123
        games.append(info)
    return games


def iteration(path):
    return torch.load(path, map_location="cpu", weights_only=True)["iteration"]


def logged(out):
    return list(map(json.loads, (out / "train.jsonl").read_text().splitlines()))


def test_selection(tmp_path, monkeypatch):
    panels = [(16, 16), (5, 5), (0, 0), (10, 6), (20, 6), (30, 45), (30, 46), (30, 45)]

    def episodes(self, *args, **kwargs):
        return outcomes(*panels[self.iteration - 1])

    opts = {
        "stage": "classical",
        "mode": MODE,
        "steps": 4,
        "workers": 1,
        "eval_seeds": 100,
        "out": tmp_path,
        "eval_score_mode": "draw_penalty",
        "save_best_conquest": True,
    }
    best = tmp_path / "best_ppo.pt"
    conquest = tmp_path / "best_conquest.pt"
    with monkeypatch.context() as patch:
        patch.setattr(ppo.PPO, "episodes", episodes)
        ppo.train(**opts, updates=3)
        assert iteration(best) == iteration(conquest) == 1
        with pytest.raises(ValueError, match="eval_score_mode"):
            ppo.train(**(opts | {"eval_score_mode": "sparse"}), resume=True, updates=1)
        ppo.train(**opts, resume=True, updates=3)
        assert iteration(best) == 5 and iteration(conquest) == 6
        ppo.train(**opts, resume=True, updates=2)
    rows = logged(tmp_path)
    assert [r["fitness"] for r in rows[:5]] == pytest.approx(
        [-0.17, -0.225, -0.25, -0.17, -0.045]
    )
    assert [r["eval_sparse_fitness"] for r in rows[:5]] == pytest.approx(
        [0, 0, 0, 0.04, 0.14]
    )
    assert [r["best_iteration"] for r in rows] == [1, 1, 1, 1, 5, 5, 5, 5]
    assert [r["best_conquest_iteration"] for r in rows] == [1, 1, 1, 1, 5, 6, 6, 8]
    assert iteration(conquest) == 8
    assert rows[-1]["best_conquest_rate"] == 0.3
    for r in rows:
        assert r["eval_score_mode"] == "draw_penalty"
        assert r["eval_reward"] == pytest.approx(0.123)
        assert r["worker_torch"] == [False]
        assert r["rss_bytes"] < 4e9 and (r["cuda_peak_reserved"] or 0) < 2.5e9
    print(
        "A59 memory",
        max(r["rss_bytes"] for r in rows),
        max(r["cuda_peak_reserved"] or 0 for r in rows),
    )
    output = tmp_path / "comparison.json"
    eval_compare.main(
        [
            str(tmp_path),
            "--env",
            "mock",
            "--stage",
            "classical",
            "--episodes",
            "1",
            "--ppo-checkpoint",
            "best_conquest.pt",
            "--output",
            str(output),
        ]
    )
    assert json.loads(output.read_text())["ppo_checkpoint"] == "best_conquest.pt"


def test_defaults_and_custom_penalty(tmp_path, monkeypatch):
    monkeypatch.setattr(ppo.PPO, "episodes", lambda *args, **kwargs: outcomes(0, 0))
    opts = {
        "out": tmp_path,
        "stage": "classical",
        "mode": MODE,
        "updates": 1,
        "steps": 2,
        "workers": 1,
        "eval_seeds": 100,
    }
    ppo.train(**opts)
    row = logged(tmp_path)[0]
    assert row["fitness"] == 0
    assert not {
        "eval_score_mode",
        "eval_sparse_fitness",
        "best_conquest_rate",
        "best_conquest_iteration",
        "best_conquest_survival_rate",
    }.intersection(row)
    assert not (tmp_path / "best_conquest.pt").exists()
    with pytest.raises(ValueError, match="eval_score_mode"):
        ppo.train(**opts, resume=True, eval_score_mode="draw_penalty")
    agent = ppo.PPO()
    assert agent.evaluate(
        MockEnv,
        {"stage": "classical"},
        100,
        eval_score_mode="draw_penalty",
        draw_penalty=-0.4,
    )[0] == pytest.approx(-0.4)


def test_gate_and_invalid_mode(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="conquest_draw_penalty"):
        ppo.train(stage="medieval", mode="sparse", eval_score_mode="draw_penalty")
    args = [
        "--preset",
        "gate_g",
        "--dry-run",
        "--eval-score-mode",
        "draw_penalty",
        "--save-best-conquest",
    ]
    with pytest.raises(ValueError, match="conquest_draw_penalty"):
        run_gate.main(args)
    capsys.readouterr()
    run_gate.main([*args, "--mode", MODE, "--draw-penalty", "-0.4"])
    lines = capsys.readouterr().out.splitlines()
    commands = [line.split() for line in lines if "-m rl.ppo " in line]
    assert commands
    for cmd in commands:
        assert run_gate.option(cmd, "--mode") == MODE
        assert run_gate.option(cmd, "--draw-penalty") == "-0.4"
        assert run_gate.option(cmd, "--eval-score-mode") == "draw_penalty"
        assert cmd.count("--save-best-conquest") == 1
    assert all(
        "--save-best-conquest" not in line for line in lines if "-m rl.relay " in line
    )


def test_sparse_conquest_from_initial_eval(tmp_path, monkeypatch):
    def episodes(self, *args, **kwargs):
        return outcomes(30, 45) if self.iteration == 0 else outcomes(20, 6)

    monkeypatch.setattr(ppo.PPO, "episodes", episodes)
    ppo.main(
        [
            "--env",
            "mock",
            "--stage",
            "classical",
            "--mode",
            "sparse",
            "--eval-at-start",
            "--save-best-conquest",
            "--eval-interval",
            "2",
            "--steps",
            "2",
            "--workers",
            "1",
            "--updates",
            "2",
            "--eval-seeds",
            "100",
            "--out",
            str(tmp_path),
        ]
    )
    first, last = logged(tmp_path)
    assert not first["evaluated"] and first["best_conquest_iteration"] == 0
    assert last["best_iteration"] == 2 and last["best_conquest_iteration"] == 0
    assert iteration(tmp_path / "best_conquest.pt") == 0
    assert "eval_score_mode" not in last and "eval_sparse_fitness" not in last
