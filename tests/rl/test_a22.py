"""Pool sizing, checkpoint handoff and S22 promotion thresholds."""

import json
from pathlib import Path

import pytest

from rl import run_gate as gate


@pytest.mark.parametrize(
    "builder", [gate.gate_f, gate.gate_g, gate.gate_h, gate.gate_i]
)
def test_sizes_and_assets(builder):
    legacy = builder()
    assert legacy == builder(train_size=32, val_size=16)
    assert "_s32_v16" not in str(legacy)
    scaled = builder(train_size=64, val_size=32)
    outputs = set()
    prior = None
    for step in scaled:
        args = step["args"]
        assert "_s64_v32_" in step["name"]
        if step["module"] == "relay":
            size = 64 if "_tr_" in step["name"] else 32
            assert gate.option(args, "--size") == str(size)
            assert int(gate.option(args, "--max-seeds")) >= size
            outputs.update(gate.relay_outputs(args.copy(), True))
            continue
        assert gate.option(args, "--eval-seeds") == "32"
        out = Path(gate.option(args, "--out"))
        assert "_s64_v32_" in out.name
        assert Path(gate.option(args, "--eval-relay-pool")) in outputs
        pools = gate.option(args, "--relay-pool").split(",")
        assert all(Path(p) in outputs for p in pools)
        if prior:
            assert Path(gate.option(args, "--init-weights")) == prior / "best_ppo.pt"
        prior = out
    assert all("_s64_v32_" in p.name for p in outputs)
    assert "_s32_v32_" in builder(val_size=32)[0]["name"]
    assert "_s64_v16_" in builder(train_size=64)[0]["name"]


def test_size_cli(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    gate.main(
        ["--preset", "gate_g", "--train-size", "64", "--val-size", "32", "--dry-run"]
    )
    plan = capsys.readouterr().out
    assert plan.count("--size 64 ") == plan.count("--size 32 ") == 3
    assert plan.count("--eval-seeds 32 ") == 6
    assert plan.count("--max-seeds 400 ") == 2
    assert "runs/c15_" not in plan and "runs/g20_tr_" not in plan
    for flag in ("--train-size", "--val-size"):
        with pytest.raises(ValueError):
            gate.main(["--preset", "gate_g", flag, "0", "--dry-run"])
    assert not Path("runs").exists()


def test_start_skips_failed_k1_and_checks_size(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    args = ["--preset", "gate_g", "--start-from-step", "g20_k2"]
    with pytest.raises(ValueError, match="g20_k1.*best_ppo.pt"):
        gate.main(args)
    assert not Path("runs").exists()
    checkpoint = Path("runs/g20_k1/best_ppo.pt")
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"prior")
    (checkpoint.parent / "train.jsonl").write_text(
        '{"iteration":50,"best_ppo_fitness":0.4375}'
    )
    with pytest.raises(ValueError, match="g20_s64_v32_k1"):
        gate.main([*args, "--train-size", "64", "--val-size", "32", "--dry-run"])
    with pytest.raises(ValueError, match="Unknown"):
        gate.main(["--preset", "gate_g", "--start-from-step", "missing"])
    commands = []

    def run(cmd, emit):
        commands.append(cmd)
        out = Path(gate.option(cmd, "--out"))
        out.mkdir()
        (out / "train.jsonl").write_text('{"iteration":35,"best_ppo_fitness":0.125}')

    monkeypatch.setattr(gate, "run_child", run)
    gate.main(args)
    (cmd,) = commands
    assert Path(gate.option(cmd, "--init-weights")) == checkpoint
    assert gate.option(cmd, "--out") == "runs/g20_k2"
    assert "STOP g20_k2" in capsys.readouterr().out


def test_king_correction():
    train = [s for s in gate.gate_h() if s["module"] == "ppo"]
    assert [s["min_best_fitness"] for s in train] == [
        0.50,
        0.50,
        0.48,
        0.47,
        0.20,
        0.14,
        0.08,
    ]
    assert [int(gate.option(s["args"], "--relay-max-turns")) for s in train] == [
        4,
        6,
        10,
        16,
        18,
        22,
        30,
    ]


def test_emperor_plan(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    gate.main(
        [
            "--preset",
            "gate_i",
            "--dry-run",
            "--init-weights",
            "king.pt",
            "--stop-on-gate-pass",
            "--sil-balance-pools",
            "--shaping-coef",
            "0.05",
        ]
    )
    plan = capsys.readouterr().out
    assert plan.count("--difficulty emperor") == 11
    assert "--seed-start 6100000" in plan and "--seed-start 6200000" in plan
    assert plan.count("--max-seeds 4200") == 2 and plan.count("--max-seeds 1000") == 4
    assert plan.count("--max-known-hp 150") == 2
    assert "i22_va_contact.jsonl" in plan and "i22_va_assembly.jsonl" in plan
    assert "i22_tr_contact" not in plan and "i22_tr_assembly" not in plan
    assert (
        plan.count("--sil-balance-pools --shaping-coef 0.05 --stop-best-fitness") == 5
    )
    assert plan.count("--init-weights king.pt") == 1
    assert plan.count("--stop-min-pool0-conquests 25") == 1
    assert plan.count("--relay-pool-weights 0.80,0.20") == 4
    steps = gate.gate_i(train_size=64, val_size=32)
    assert [gate.option(step["args"], "--max-seeds") for step in steps[:4]] == [
        "8320",
        "1920",
        "4200",
        "1000",
    ]
    assert all("assembly" not in str(s) and "contact" not in str(s) for s in steps[6:])


@pytest.mark.parametrize("failure", [None, "wins", 0, 1, 2, 3, 4])
def test_emperor_promotion(tmp_path, monkeypatch, capsys, failure):
    monkeypatch.chdir(tmp_path)
    thresholds = [0.5, 0.5, 0.5, 0.37, 0.17]
    calls = []

    def child(cmd, emit):
        if "rl.relay" in cmd:
            for p in gate.relay_outputs(cmd, False):
                p.parent.mkdir(exist_ok=True)
                p.write_text("{}")
            return
        i = len(calls)
        calls.append(Path(gate.option(cmd, "--out")))
        assert gate.option(cmd, "--relay-max-turns") == str([4, 6, 10, 16, 18][i])
        assert float(gate.option(cmd, "--stop-best-fitness")) == thresholds[i]
        row = {
            "iteration": 35,
            "best_ppo_fitness": thresholds[i] - (0.001 if failure == i else 0),
            "rollout_pool_conquests": {
                "0": 24 if failure == "wins" else (25 if i == 0 else 0),
                "1": 90,
            },
        }
        calls[-1].mkdir()
        (calls[-1] / "train.jsonl").write_text(json.dumps(row))

    monkeypatch.setattr(gate, "run_child", child)
    gate.main(["--preset", "gate_i", "--stop-on-gate-pass"])
    plan = capsys.readouterr().out
    if failure is None:
        assert len(calls) == 5 and "STOP" not in plan
    else:
        assert len(calls) == (1 if failure == "wins" else failure + 1)
        assert f"STOP {calls[-1].name}" in plan
