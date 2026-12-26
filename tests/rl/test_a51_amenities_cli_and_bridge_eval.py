"""A51 amenities forwarding and fresh validation of mixed B-3 training."""

import hashlib
import json
import sys
from unittest.mock import patch

import numpy as np
import pytest

from rl import eval_compare, ppo, relay, run_gate
from rl.vec_env import RelayEnv, SubprocVecEnv
from sim.env import Civ6EraEnv

B3 = [
    "--stage",
    "medieval",
    "--max-turns",
    "120",
    "--difficulty",
    "prince",
    "--continue-after-capital",
    "--victory-capitals",
    "1",
    "--timeout-reward-mode",
    "yield_gap",
    "--conquest-edge-fixes",
    "--rome-capture-effects",
]


@pytest.mark.parametrize("enabled", [False, True])
def test_amenities(enabled, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    flags = ["--amenities", "--obs-cities-columns", "20"] if enabled else []
    args = ["--stage", "medieval", *flags]
    with (
        patch.object(relay, "generate") as generate,
        patch.object(ppo, "train") as train,
        patch.object(eval_compare, "compare", return_value={}) as compare,
    ):
        relay.main(args)
        ppo.main(args)
        eval_compare.main(["run", *args])
    for call in (generate, train, compare):
        opts = call.call_args.kwargs
        assert opts["v06"]["amenities"] is enabled
        assert relay.v06_overrides(opts["v06"]) == (
            {"amenities": True} if enabled else {}
        )
        cfg = relay.env_config(
            Civ6EraEnv,
            "medieval",
            "prince",
            v06=opts["v06"],
            obs_cities_columns=opts["obs_cities_columns"],
        )
        assert ("amenities" in cfg) is enabled
        assert ("obs_cities_columns" in cfg) is enabled
    with SubprocVecEnv(Civ6EraEnv, cfg, n=1) as env:
        assert env.reset(seed=1100000)["cities"].shape == (1, 8, 20 if enabled else 16)
        assert env.worker_torch == [False]
    run_gate.main(
        ["--preset", "gate_g", "--arch", "v8", "--post-eval", "--dry-run", *flags]
    )
    lines = capsys.readouterr().out.splitlines()
    for module in ("relay", "ppo", "eval_compare"):
        commands = [line.split() for line in lines if f"-m rl.{module} " in line]
        assert commands and all(
            cmd.count("--amenities") == int(enabled) for cmd in commands
        )


def test_ancient(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = ["--stage", "ancient", "--amenities"]
    with pytest.raises(SystemExit):
        relay.main(args)
    with pytest.raises(ValueError, match="classical"):
        ppo.main(args)
    with pytest.raises(ValueError, match="classical"):
        eval_compare.main(["run", *args])
    path = tmp_path / "gate.json"
    step = {
        "name": "ancient",
        "module": "ppo",
        "args": ["--out", "run", "--updates", "1"],
    }
    path.write_text(json.dumps({"steps": [step]}))
    with pytest.raises(ValueError, match="classical"):
        run_gate.main(["--config", str(path), "--amenities", "--dry-run"])


def test_bridge(tmp_path, monkeypatch):
    relay.main(
        [
            *B3,
            "--target",
            "capture_countdown",
            "--policies",
            "conquest",
            "--size",
            "1",
            "--seed-start",
            "4500000",
            "--turns-before-capture",
            "8",
            "--max-seeds",
            "7",
            "--output-prefix",
            str(tmp_path / "train"),
        ]
    )
    pool = tmp_path / "train_k8.jsonl"
    with pytest.raises(ValueError, match="configuration"):
        relay.load_pool(pool, "medieval", "prince")
    snapshots = relay.load_pool(pool, "medieval", "prince", max_turns=120)
    mixed = RelayEnv(Civ6EraEnv(snapshots.snaps[0]["config"]), snapshots, 0.5, 24)
    starts = [mixed.reset(seed=seed)[1]["turn"] for seed in range(71000000, 71000012)]
    assert starts.count(1) == 7 and starts.count(snapshots.snaps[0]["turn"]) == 5
    args = [
        *B3,
        "--relay-pool",
        str(pool),
        "--out",
        str(tmp_path),
        "--relay-ratio",
        "0.5",
        "--relay-max-turns",
        "24",
        "--workers",
        "1",
        "--steps",
        "1024",
        "--mode",
        "sparse",
        "--arch",
        "v8",
        "--gamma-mode",
        "turn",
        "--gamma",
        "0.995",
        "--gae-lambda-mode",
        "turn",
        "--gae-lambda",
        "0.97",
        "--no-bootstrap-on-truncation",
        "--shaping-coef",
        "0.05",
        "--eval-seeds",
        "2",
        "--updates",
        "1",
        "--seed",
        "42",
        "--env-seed-start",
        "71000002",
    ]
    # Only validation runs in the parent. Inspect resets and raw simulator R_T.
    resets, ends, infos = [], [], []
    reset, step = Civ6EraEnv.reset, Civ6EraEnv.step

    def observe_reset(self, **kwargs):
        obs, info = reset(self, **kwargs)
        resets.append((kwargs.get("seed"), info["turn"], self.max_turns))
        return obs, info

    def observe_step(self, action):
        obs, reward, term, trunc, info = step(self, action)
        if term or trunc:
            infos.append(dict(info, terminal_reward=reward))
            ends.append(
                (
                    reward,
                    info["turn"],
                    ppo.terminal(ppo.episode_metrics(info), "sparse"),
                )
            )
        return obs, reward, term, trunc, info

    monkeypatch.setattr(Civ6EraEnv, "reset", observe_reset)
    monkeypatch.setattr(Civ6EraEnv, "step", observe_step)
    ppo.main(args)
    row = json.loads((tmp_path / "train.jsonl").read_text())
    assert resets == [(ppo.VALIDATION_START + i, 1, 120) for i in range(2)]
    assert len(ends) == 2 and any(turn == 120 for _, turn, _ in ends)
    assert row["eval_relay_pool"] is row["eval_relay_sha256"] is None
    assert row["worker_torch"] == [False]
    assert row["relay_ratio"] == 0.5
    assert -1 <= row["eval_reward"] <= 1
    assert row["eval_reward"] == pytest.approx(np.mean([r for r, _, _ in ends]))
    assert row["fitness"] == row["best_ppo_fitness"] == np.mean([s for _, _, s in ends])
    assert row["best_tie"] == 0
    with pytest.raises(ValueError, match="relay ratio"):
        ppo.main([*args, "--resume", "--relay-ratio", "1"])
    with pytest.raises(ValueError, match="v06"):
        ppo.main([*args, "--resume", "--amenities"])
    # Reuse the verified terminal rows for the short checkpoint restore check.
    with patch.object(ppo.PPO, "episodes", return_value=infos):
        ppo.main([*args, "--resume", "--steps", "8"])
    assert len((tmp_path / "train.jsonl").read_text().splitlines()) == 2


def test_default_hashes(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "executable", "python")
    for preset, digest in {
        "gate_f": "c9c968c5bddc5f1aeed44528647bbcf4fa7b355b0046c658782f8098910710e7",
        "gate_g": "9879befcffb9dbaf811ff31db37a21a2b096e935b2d68a4f829794d95bf022f1",
        "gate_h": "ab229fd229ffaea201666e417203681faefe4a857d171d89d92276bca97d839b",
        "gate_i": "414458fb12d931cb8f09db4f5681ce252773be35cdb60ad042f0c8781f615ad8",
    }.items():
        run_gate.main(["--preset", preset, "--dry-run"])
        assert hashlib.sha256(capsys.readouterr().out.encode()).hexdigest() == digest
