"""Progress UI, curriculum plumbing and separation of training and scoring."""

import json
import subprocess
import sys

import pytest

from rl import watch
from rl.eval_compare import compare, outcome
from rl.mock_env import MockEnv
from rl.ppo import PPO, train
from rl.relay import env_config, generate, load_pool
from rl.rewards import terminal
from rl.vec_env import SyncVecEnv

MODE = "conquest_draw_penalty"


@pytest.mark.parametrize("progress", [0, 0.5, 1])
def test_draw_boundaries(progress):
    assert terminal(None, MODE, progress) == 0
    for captured, survived, expected in [
        (1, True, 1),
        (0, False, -1),
        (0, True, -0.25),
    ]:
        metrics = {"captured_ai_capitals": captured, "survived": survived}
        assert terminal(metrics, MODE, progress) == expected
        info = {"episode_metrics": metrics, "behavior_descriptor": [0] * 4}
        assert outcome(250000, info, True).score == (
            0 if survived and not captured else expected
        )


class Timeout(MockEnv):
    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self.s["threat"] = 0
        return obs, info


def test_scored_draw_training_only():
    agent = PPO()
    cfg = {"stage": "classical", "max_turns": 1}
    with SyncVecEnv(Timeout, cfg, n=1) as env:
        *_, scores = agent.collect(env, env.reset(), steps=1, mode=MODE)
    assert scores == [-0.25]
    assert agent.evaluate(Timeout, cfg, 2)[0] == 0


def test_progress_and_resume(tmp_path, capsys):
    args = {
        "out": tmp_path,
        "stage": "classical",
        "mode": MODE,
        "steps": 8,
        "workers": 1,
        "eval_seeds": 1,
        "updates": 1,
        "difficulty": "prince",
    }
    train(**args)
    path = tmp_path / "train.jsonl"
    assert capsys.readouterr().out == path.read_text()
    with pytest.raises(ValueError, match="difficulty"):
        train(**(args | {"difficulty": "emperor"}), resume=True)
    train(**(args | {"updates": 2}), resume=True, compact_log=True, eval_interval=5)
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("iter 2/3 (66.7%) | eval=1")
    assert lines[1].startswith("iter 3/3 (100.0%) | eval=3")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["evaluated"] for r in rows] == [True, False, True]
    for row in rows:
        assert next(iter(row)) == "iteration"
        assert row["difficulty"] == "prince"
        assert not row["bootstrap_on_truncation"]
        assert {
            "loss",
            "buffer_bytes",
            "kl_stop_rate",
            "fitness",
            "rollout_metrics",
        } <= row.keys()


def test_watch_once(tmp_path):
    path = tmp_path / "train.jsonl"
    rows = [
        {"iteration": 1, "fitness": 1},
        {
            "iteration": 5,
            "evaluated": True,
            "fitness": 0,
            "survival_rate": 0.75,
            "conquest_rate": 0.25,
        },
        {
            "iteration": 6,
            "evaluated": False,
            "fitness": None,
            "kl_stop_rate": 0.16,
            "rss_bytes": 1940000000,
            "cuda_peak_reserved": 54 * 2**20,
        },
    ]
    path.write_text(
        "".join(json.dumps(r) + "\n" for r in rows) + '{"iteration":', encoding="utf-8"
    )
    expected = watch.snapshot(path, 10)
    for part in [
        "iter 6/10 (60.0%)",
        "eval=5",
        "fit=0.000",
        "best=1.000",
        "surv=0.75",
        "conq=0.25",
        "kl_stop=16%",
        "RAM=1.94GB",
        "VRAM=54MiB",
    ]:
        assert part in expected
    for source in [tmp_path, path]:
        text = subprocess.check_output(
            [
                sys.executable,
                "-m",
                "rl.watch",
                str(source),
                "--total",
                "10",
                "--interval",
                "10",
                "--once",
            ],
            text=True,
            timeout=5,
        )
        assert len(text.splitlines()) == 1 and text.strip().endswith(expected)


def test_difficulties(tmp_path):
    for level in ("prince", "emperor", "deity"):
        config = env_config(MockEnv, "classical", level)
        assert MockEnv(config).config["difficulty"] == level
    report = compare([], factory=MockEnv, difficulty="emperor")
    assert report["difficulty"] == "emperor" and not report["official"]
    pool = tmp_path / "relay.jsonl"
    generate(pool, size=1)
    assert len(load_pool(pool, "classical", "deity")) == 1
    with pytest.raises(ValueError, match="difficulty"):
        load_pool(pool, "classical", "prince")
