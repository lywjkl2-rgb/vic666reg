"""Mixed-architecture paired evaluation and public decision counters."""

import json
import subprocess
import sys

import pytest
import torch

from eval.discovery_report import analyze_eval_compare, render_discovery_markdown
from rl.eval_compare import compare, parse_checkpoints
from rl.log_summary import read_log, summarize
from rl.map_elites import Archive
from rl.mock_env import MockEnv
from rl.ppo import PPO, train
from rl.vec_env import SyncVecEnv


def test_extra_checkpoint_cli_to_discovery(tmp_path):
    legacy = tmp_path / "legacy=1.pt"
    modern = tmp_path / "attention model.pt"
    torch.save({"model": PPO().model.state_dict()}, legacy)
    PPO(arch="v2").save(modern)
    output = tmp_path / "paired.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "rl.eval_compare",
            "--extra-checkpoints",
            f"old={legacy},new={modern}",
            "--env",
            "mock",
            "--stage",
            "medieval",
            "--seed-start",
            "275000",
            "--output",
            str(output),
        ],
        check=True,
    )
    data = json.loads(output.read_text())
    assert not data["official"]
    assert data["summary"]["old"]["arch"] == "v1"
    assert data["summary"]["new"]["arch"] == "v2"
    for rows in data["outcomes"].values():
        assert [row["seed"] for row in rows] == list(range(275000, 275030))
        assert {row["score"] for row in rows} <= {-1, 0, 1}
    pairs = {(r["candidate_name"], r["baseline_name"]): r for r in data["comparisons"]}
    assert pairs["old", "new"]["n_paired_seeds"] == 30
    assert all((name, "VIC-Classic") in pairs for name in ("old", "new"))
    verdicts = analyze_eval_compare(data)
    assert {v.name for v in verdicts} == {"old", "new"}
    md = render_discovery_markdown(data, verdicts)
    assert "`old`" in md and "`new`" in md


def test_both_with_existing_run(tmp_path):
    checkpoint = tmp_path / "latest.pt"
    PPO().save(checkpoint)
    archive = Archive()
    archive.insert([0] * 4, 0, checkpoint)
    archive.save(tmp_path / "archive.json")
    result = compare(
        [tmp_path],
        factory=MockEnv,
        eval_policy="both",
        extra_checkpoints=f"same={checkpoint}",
    )
    for mode in ("greedy", "stochastic"):
        name = f"same/{mode}"
        for group in ("VIC-Zero", "VIC-Diversity"):
            label = f"{group}/{tmp_path.name}/{mode}"
            assert result["summary"][label]["arch"] == "v1"
            assert result["outcomes"][label] == result["outcomes"][name]
    for row in result["comparisons"]:
        if row["baseline_name"].startswith("same/"):
            assert row["candidate_name"].endswith(row["baseline_name"][4:])


def test_invalid_checkpoint_specs(tmp_path):
    p = tmp_path / "x"
    p.touch()
    for spec in (
        "",
        "bad",
        f"={p}",
        "a=",
        f"VIC-Classic={p}",
        f"x={p},x={p}",
        f"x={tmp_path}",
    ):
        with pytest.raises(ValueError):
            parse_checkpoints(spec)


def test_episode_steps_cross_rollout_and_reset():
    torch.set_num_threads(1)
    agent = PPO()
    env = SyncVecEnv(MockEnv, {"max_turns": 3}, n=1, envs_per_worker=2)
    env.envs[1] = MockEnv({"max_turns": 5})
    obs = env.reset()
    for steps, expected in [(2, None), (1, 3), (3, 4), (1, None)]:
        obs, *_ = agent.collect(env, obs, steps)
        assert agent.rollout_mean_ep_steps == expected
    agent.collect(env, env.reset(), 2)
    assert agent.rollout_mean_ep_steps is None


def test_training_density_and_legacy_summary(tmp_path):
    train(
        out=tmp_path,
        workers=1,
        envs_per_worker=2,
        updates=2,
        steps=16,
        eval_seeds=1,
        eval_interval=2,
    )
    rows = list(read_log(tmp_path / "train.jsonl"))
    assert [r["completed_episodes"] for r in rows] == [0, 2]
    assert [r["rollout_mean_ep_steps"] for r in rows] == [None, 30]
    assert all(r["worker_torch"] == [False] for r in rows)
    assert "30 / 30" in summarize(rows)
    legacy = {"fitness": 0.2, "completed_episodes": 30}
    assert "rollout_mean_ep_steps" not in summarize([legacy])
    early = {
        "evaluated": False,
        "completed_episodes": 3,
        "rollout_mean_ep_steps": 10,
        "rollout_unit_phase_ratio": 0.5,
        "rollout_transitions": 30,
    }
    last = {
        "fitness": 0.4,
        "completed_episodes": 1,
        "rollout_mean_ep_steps": 50,
        "rollout_unit_phase_ratio": 0.75,
        "rollout_transitions": 10,
    }
    assert "10 / 10" in summarize([early])
    text = summarize([legacy, early, last])
    assert "50 / 20" in text and "0.75 / 0.5625" in text
