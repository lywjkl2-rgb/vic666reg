"""T120 gate plans, isolated legacy stdout and an actual PPO checkpoint chain."""

import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from rl import ppo, relay, run_gate
from rl.run_gate import option

BASE = ["--preset", "gate_t120", "--arch", "v8"]
B1 = [
    "--continue-after-capital",
    "--victory-capitals",
    "1",
    "--timeout-reward-mode",
    "yield_gap",
    "--conquest-edge-fixes",
    "--rome-capture-effects",
]
B5 = [
    "--obs-cities-columns",
    "20",
    "--peace-treaty",
    "--loyalty",
    "--amenities",
    "--war-weariness",
    "--ai-noncapital-walls",
]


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


@pytest.mark.parametrize("extra", [[], B5])
def test_plan(tmp_path, monkeypatch, capsys, extra):
    monkeypatch.chdir(tmp_path)
    run_gate.main(
        [
            *BASE,
            *B1,
            *extra,
            "--dry-run",
            "--relay-jobs",
            "4",
            "--post-eval",
            "--stop-on-gate-pass",
        ]
    )
    commands = [
        line.split()
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("RUN ")
    ]
    assert [option(cmd, "-m") for cmd in commands] == ["rl.relay"] * 2 + [
        "rl.ppo"
    ] * 4 + ["rl.eval_compare"]
    for cmd in commands:
        assert option(cmd, "--max-turns") == "120"
        assert option(cmd, "--difficulty") == "prince"
        assert option(cmd, "--stage") == "medieval"
        assert option(cmd, "--victory-capitals") == "1"
        assert option(cmd, "--timeout-reward-mode") == "yield_gap"
        for flag in B1 + extra:
            if flag.startswith("--"):
                assert cmd.count(flag) == 1
        if extra:
            assert option(cmd, "--obs-cities-columns") == "20"
        else:
            assert "--obs-cities-columns" not in cmd and "--war-weariness" not in cmd
        if "rl.relay" in cmd:
            assert option(cmd, "--jobs") == "4"
            assert option(cmd, "--turns-before-capture") == "8,16,24,36"
        else:
            assert "--jobs" not in cmd
    for cmd, split in zip(commands[:2], ["tr", "va"], strict=True):
        assert option(cmd, "--output-prefix") == f"runs/t120_{split}_cd"
    prior = None
    for cmd, k, gate in zip(
        commands[2:6], [8, 16, 24, 36], [0.5, 0.45, 0.35, 0.25], strict=True
    ):
        assert float(option(cmd, "--stop-best-fitness")) == gate
        assert option(cmd, "--relay-max-turns") == str(2 * k)
        assert option(cmd, "--relay-ratio") == "1.0"
        assert option(cmd, "--eval-relay-pool") == f"runs/t120_va_cd_k{k}.jsonl"
        pools = [f"runs/t120_tr_cd_k{k}.jsonl"]
        if prior:
            pools.append(f"runs/t120_tr_cd_k{prior}.jsonl")
            assert option(cmd, "--relay-pool-weights") == "0.80,0.20"
            assert option(cmd, "--init-weights") == f"runs/t120_k{prior}/best_ppo.pt"
            assert "--stop-min-pool0-conquests" not in cmd
        else:
            assert option(cmd, "--stop-min-pool0-conquests") == "25"
            assert "--relay-pool-weights" not in cmd
        assert option(cmd, "--relay-pool").split(",") == pools
        prior = k


def test_explicit_and_reject(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    run_gate.main(
        ["--preset", "gate_g", "--dry-run", "--post-eval", "--max-turns", "120"]
    )
    commands = [
        line.split()
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("RUN ")
    ]
    assert len(commands) == 13 and all(
        option(c, "--max-turns") == "120" for c in commands
    )
    with pytest.raises(SystemExit):
        run_gate.main([*BASE, "--max-turns", "80", "--dry-run"])
    with pytest.raises(ValueError, match="previous checkpoint"):
        run_gate.main([*BASE, "--start-from-step", "t120_k16", "--dry-run"])
    for module in ["relay", "ppo"]:
        for args in [
            [],
            ["--stage", "ancient"],
            ["--stage", "classical"],
            ["--stage", "medieval", "--max-turns", "120"],
        ]:
            Path("config.json").write_text(
                json.dumps({"steps": [{"module": module, "args": args}]})
            )
            with pytest.raises(ValueError, match="medieval|max-turns"):
                run_gate.main(
                    ["--config", "config.json", "--dry-run", "--max-turns", "120"]
                )


def test_handover(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ppo.PPO(device="cpu", arch="v8").save("k8.pt")
    args = [
        *BASE,
        *B1,
        *B5,
        "--train-size",
        "1",
        "--val-size",
        "1",
        "--workers",
        "1",
        "--envs-per-worker",
        "1",
        "--steps",
        "8",
        "--eval-jobs",
        "1",
        "--eval-interval",
        "1",
        "--sil-coef",
        "0",
        "--no-amp",
        "--no-keep-awake",
    ]
    calls = []

    def child(cmd, emit):
        if cmd[2] == "rl.relay":
            relay.main(cmd[3:])
        else:
            calls.append(cmd)
            ppo.main(cmd[3:])

    # Control promotion only. Generate real pools and save, initialize and resume PPO.
    with (
        patch.object(run_gate, "run_child", child),
        patch.object(
            ppo.PPO,
            "evaluate",
            side_effect=[(score, np.zeros(4)) for score in (0.45, 0.0, 0.0)],
        ),
    ):
        run_gate.main(
            [
                *args,
                "--start-from-step",
                "t120_k16",
                "--init-weights",
                "k8.pt",
                "--updates",
                "1",
            ]
        )
        run_gate.main([*args, "--start-from-step", "t120_k24", "--updates", "2"])
    first, second, resume = calls
    assert option(first, "--init-weights") == "k8.pt"
    assert option(second, "--init-weights") == "runs/t120_s1_v1_k16/best_ppo.pt"
    assert "--resume" in resume and "--init-weights" not in resume
    assert option(resume, "--updates") == "1"
    for k, prior in [(16, 8), (24, 16)]:
        log = Path(f"runs/t120_s1_v1_k{k}/train.jsonl")
        rows = list(run_gate.read_log(log))
        assert [r["iteration"] for r in rows] == ([1] if k == 16 else [1, 2])
        for row in rows:
            assert row["max_turns"] == 120 and row["relay_max_turns"] == 2 * k
            assert row["relay_pool_countdowns"] == [[k], [prior]]
            assert row["relay_pool_weights"] == [0.8, 0.2] and row["relay_ratio"] == 1.0
            assert row["worker_torch"] == [False] and row["obs_cities_columns"] == 20
            assert row["handover_weights"] == "best" and row["v06"]["war_weariness"]
            assert row["eval_relay_seed_overlap"] == 0
            for key in ("relay_sha256", "eval_relay_sha256"):
                assert row[key] == rows[0][key]
    rows[-1].pop("max_turns")
    log.write_text(json.dumps(rows[-1]) + "\n")
    with pytest.raises(ValueError, match="max_turns"):
        run_gate.main(
            [*args, "--start-from-step", "t120_k24", "--updates", "2", "--dry-run"]
        )
