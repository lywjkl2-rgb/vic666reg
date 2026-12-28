"""A55 cross-platform preview, saved-pool execution and fresh T1 bridge."""

import hashlib
import sys
import threading
from contextlib import nullcontext
from pathlib import Path, PurePosixPath, PureWindowsPath
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from rl import run_gate, tactical_eval
from rl.run_gate import option

T1 = "--preset gate_t120 --include-k48 --include-t1"


@pytest.fixture
def dry(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "executable", "python")

    def run(flags):
        run_gate.main([*flags.split(), "--dry-run"])
        return capsys.readouterr().out

    return run


@pytest.mark.parametrize("path", [PureWindowsPath, PurePosixPath])
def test_preview_paths(monkeypatch, dry, path):
    original = run_gate.post_eval

    def preview(step, opts, emit):
        opts.log_dir = path(opts.log_dir)
        with monkeypatch.context() as m:
            m.setattr(run_gate, "Path", path)
            original(step, opts, emit)

    monkeypatch.setattr(run_gate, "post_eval", preview)
    out = dry(
        "--preset gate_t120 --arch v8 --continue-after-capital --victory-capitals 1 "
        "--timeout-reward-mode yield_gap --conquest-edge-fixes --rome-capture-effects "
        "--relay-jobs 4 --post-eval --stop-on-gate-pass"
    )
    assert str(path("runs/gate_logs/t120_k36_eval_compare.json")) in out
    plan, marker, tail = out.partition("POST-EVAL preview")
    canonical = plan + marker + tail.replace("/", "\\")
    assert hashlib.sha256(canonical.encode()).hexdigest() == (
        "0037199bae9591aee18eb248cb84343966627f940c2233ac337b0e03ddcc353a"
    )


@pytest.mark.parametrize("jobs", [0, 1, 2])
@pytest.mark.parametrize("units", [16, 18])
def test_saved_pool(monkeypatch, jobs, tmp_path, units):
    snaps = [{"turns_before_capture": 36, "id": i, "config": {}} for i in (9, 5, 3, 7)]
    monkeypatch.setattr(
        tactical_eval, "load_pool", Mock(return_value=SimpleNamespace(snaps=snaps))
    )
    monkeypatch.setattr(
        tactical_eval,
        "countdown_target",
        lambda snap, columns, units_columns: snap["id"] + columns + units_columns,
    )

    def executor(count, *, mp_context):
        assert jobs == count == 2
        assert threading.current_thread() is threading.main_thread()
        assert mp_context.get_start_method() == "spawn"

        return nullcontext(SimpleNamespace(map=map))

    factory = Mock(side_effect=executor)
    monkeypatch.setattr(tactical_eval, "ProcessPoolExecutor", factory)
    if jobs == 0:
        pool = tactical_eval.saved_pool(
            "va", "prince", "k36", jobs=jobs, obs_units_columns=units
        )
    else:
        model = tmp_path / "x.pt"
        model.touch()
        evaluate = Mock()
        monkeypatch.setattr(tactical_eval, "evaluate", evaluate)
        monkeypatch.setattr(tactical_eval, "markdown", lambda result: "")
        tactical_eval.main(
            [
                "--pool-file",
                "va",
                "--stage",
                "k36",
                "--checkpoints",
                f"model={model}",
                "--jobs",
                str(jobs),
                "--obs-units-columns",
                str(units),
                "--device",
                "cpu",
            ]
        )
        pool = evaluate.call_args.args[0]
    expected = {"snaps": snaps, "cids": [x + units for x in (25, 21, 19, 23)]}
    if units != 16:
        expected["obs_units_columns"] = units
    assert pool == expected
    assert factory.call_count == int(jobs > 1)


def commands(out):
    return [line.split() for line in out.splitlines() if line.startswith("RUN ")]


def test_t1_sil(dry):
    flags = "--sil-eviction episode_uniform --sil-balance-pools --sil-max-per-episode 32 --sil-max-per-seed 4"
    tr, va, *stages = commands(dry(f"{T1} --stop-on-gate-pass --sil-coef 0.10 {flags}"))
    assert len(stages) == 6
    for cmd in (tr, va):
        assert not any(arg.startswith("--sil-") for arg in cmd)
        assert option(cmd, "--turns-before-capture") == "8,16,24,36,48"
    for cmd in stages:
        assert option(cmd, "--sil-eviction") == "episode_uniform"
        assert option(cmd, "--sil-max-per-episode") == "32"
        assert option(cmd, "--sil-max-per-seed") == "4"
        assert option(cmd, "--sil-coef") == "0.1"
        assert cmd.count("--sil-balance-pools") == 1
    k48, t1 = stages[-2:]
    assert option(k48, "--eval-relay-pool") == "runs/t120_va_cd_k48.jsonl"
    assert option(t1, "--out") == "runs/t120_t1"
    assert option(t1, "--init-weights") == "runs/t120_k48/best_ppo.pt"
    assert (
        option(t1, "--relay-pool")
        == "runs/t120_tr_cd_k48.jsonl,runs/t120_tr_cd_k36.jsonl"
    )
    assert option(t1, "--relay-pool-weights") == "0.80,0.20"
    assert option(t1, "--relay-ratio") == "0.50"
    assert option(t1, "--relay-max-turns") == option(t1, "--max-turns") == "120"
    assert "--eval-relay-pool" not in t1
    assert option(t1, "--stop-best-fitness") == "0.05"
    assert len({option(c, "--env-seed-start") for c in stages}) == 6


def test_t1_start(dry):
    flags = f"{T1} --train-size 128 --val-size 32 --start-from-step t120_t1 --init-weights b6_k48.pt"
    with pytest.raises(ValueError, match="previous checkpoint"):
        dry(flags)
    Path("b6_k48.pt").touch()
    tr, t1 = commands(dry(flags))
    assert option(tr, "--turns-before-capture") == "36,48"
    assert option(tr, "--output-prefix") == "runs/t120_s128_v32_tr_cd"
    assert option(t1, "--init-weights") == "b6_k48.pt"
    assert option(t1, "--out") == "runs/t120_s128_v32_t1"
    assert option(t1, "--eval-seeds") == "32"
    assert "--eval-relay-pool" not in t1


@pytest.mark.parametrize(
    "source",
    ["--preset gate_t120", "--preset gate_g --include-k48", "--config missing.json"],
)
def test_reject_t1(dry, source, capsys):
    with pytest.raises(SystemExit) as exc:
        dry(source + " --include-t1")
    assert exc.value.code == 2 and "--include-t1 requires" in capsys.readouterr().err
