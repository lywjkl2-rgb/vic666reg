import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from eval.ab_verifier import EpisodeOutcome
from rl.eval_compare import behavior_summary, compare
from rl.ppo import PPO, adaptive_lr, train
from rl.relay import generate, load_pool


@pytest.mark.parametrize(
    ("lr", "kl", "fraction", "expected"),
    [
        (1e-4, 0.021, 0.5, 7e-5),
        (1e-4, 0.021, 0.1, 5e-5),
        (1e-4, 0.02, 1, 1e-4),
        (1e-4, 0.01, 1, 1e-4),
        (1e-4, 0.009, 1, 1.1e-4),
        (1.1e-5, 0.1, 0, 1e-5),
        (2.99e-4, 0, 1, 3e-4),
    ],
)
def test_adaptive_bounds(lr, kl, fraction, expected):
    assert adaptive_lr(lr, kl, 0.02, fraction) == pytest.approx(expected)


@pytest.mark.parametrize(("schedule", "factor"), [("adaptive", 1.1), ("linear", 0.99)])
def test_resume_schedule_and_seed_cursor(tmp_path, schedule, factor):
    args = {
        "out": tmp_path,
        "workers": 1,
        "steps": 8,
        "updates": 1,
        "eval_seeds": 1,
        "target_kl": 10.0,
    }
    train(**args, lr=1e-4, lr_schedule=schedule, seed=44, env_seed_start=1400000)
    state = torch.load(tmp_path / "latest.pt", map_location="cpu", weights_only=True)
    assert state["optimizer"]["param_groups"][0]["lr"] == pytest.approx(1e-4 * factor)
    train(**args, resume=True)
    first, second = map(json.loads, (tmp_path / "train.jsonl").read_text().splitlines())
    assert second["lr_schedule"] == schedule and second["seed"] == 44
    assert second["lr"] == first["next_lr"] == pytest.approx(first["lr"] * factor)
    assert second["next_env_seed"] == first["next_env_seed"] + 9 == 1400018
    with pytest.raises(ValueError, match="matching seeds"):
        train(**args, resume=True, seed=45)


def test_relay_cli(tmp_path):
    checkpoint = tmp_path / "policy.pt"
    PPO().save(checkpoint)
    for name, flags in [
        ("conquest", ["--policies", "conquest"]),
        ("zero", ["--checkpoint", str(checkpoint)]),
    ]:
        path = tmp_path / f"{name}.jsonl"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "rl.relay",
                "--size",
                "1",
                "--output",
                str(path),
                *flags,
            ],
            check=True,
        )
        (snap,) = load_pool(path, "classical")
        assert snap["turn"] == 31 and snap["seed"] >= 1100000


def test_isolation_and_invalid_sources(tmp_path):
    with pytest.raises(ValueError):
        generate(tmp_path / "x", seed_start=250000)
    with pytest.raises(ValueError):
        generate(tmp_path / "x", policies="random,unknown")
    with pytest.raises(ValueError):
        train(env_seed_start=250000)
    with pytest.raises(ValueError):
        compare([], seed_start=299971)


def test_paired_behavior_and_centroid():
    def game(seed, x):
        return EpisodeOutcome(seed, False, 0, behavior_descriptor=(x, 0, 0, 0))

    rows = [game(1, 0), game(2, 1)]
    classic = [game(1, 1), game(2, 0)]
    summary = behavior_summary(rows, classic)
    np.testing.assert_allclose(summary["bd_mean"], [0.5, 0, 0, 0])
    np.testing.assert_allclose(summary["bd_std"], [0.5, 0, 0, 0])
    assert summary["bd_l2_vs_classic"] == 0
    assert summary["bd_paired_l2_vs_classic"] == 1
    with pytest.raises(ValueError):
        behavior_summary(rows, classic[::-1])
