"""King curriculum, checkpoint-safe promotion and public T1 exports."""

import json
from pathlib import Path

import pytest

from eval.discovery_report import build_strategy_diff_markdown
from rl import export_summary, ppo, run_gate
from rl.log_summary import read_log
from sim import replay_inspector as inspector

STAGES = [
    ("k1", 4, 0.50),
    ("k2", 6, 0.50),
    ("k4", 10, 0.48),
    ("k8", 16, 0.47),
    ("hp150", 18, 0.20),
    ("assembly", 22, 0.14),
    ("contact", 30, 0.08),
]


def test_gate_h_dry_run(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    opts = ["--preset", "gate_h", "--dry-run"]
    run_gate.main(opts)
    plain = capsys.readouterr().out
    assert (
        "--stop-best-fitness" not in plain and "--stop-min-pool0-conquests" not in plain
    )
    assert plain.count("--init-weights") == 6
    run_gate.main(
        opts
        + [
            "--init-weights",
            "g20.pt",
            "--stop-on-gate-pass",
            "--sil-balance-pools",
            "--shaping-coef",
            "0.05",
        ]
    )
    text = capsys.readouterr().out
    assert not Path("runs").exists()
    assert text.count("--difficulty king") == 15
    assert text.count("--max-known-hp 150") == 2
    assert text.count("--min-units 4 --max-dist 2") == 2
    assert text.count("--min-units 2 --max-dist 3") == 2
    for step in run_gate.gate_h()[:8]:
        args = step["args"]
        n = int(run_gate.option(args, "--size"))
        first = int(run_gate.option(args, "--seed-start"))
        limit = int(run_gate.option(args, "--max-seeds"))
        start = {32: 5100000, 16: 5200000}[n]
        assert limit >= 10 * n and start <= first < first + limit <= start + 100000
    lines = [line for line in text.splitlines() if " -m rl.ppo " in line]
    previous = None
    for i, ((label, limit, threshold), line) in enumerate(
        zip(STAGES, lines, strict=True)
    ):
        assert (
            f"--out runs/h21_{label} " in line and f"--relay-max-turns {limit} " in line
        )
        assert f"--stop-best-fitness {threshold}" in line
        assert "--sil-balance-pools --shaping-coef 0.05" in line
        if not i:
            assert (
                "--init-weights g20.pt" in line
                and "--stop-min-pool0-conquests 25" in line
            )
        else:
            assert "--stop-min-pool0-conquests" not in line
            assert f"--init-weights runs/h21_{STAGES[i - 1][0]}/best_ppo.pt" in line
            assert "--relay-pool-weights 0.80,0.20" in line
            assert line.split("--relay-pool ")[1].split()[0].split(",")[1] == previous
        previous = line.split("--relay-pool ")[1].split()[0].split(",")[0]


@pytest.mark.parametrize("fail_at", [None, *range(7)])
def test_gate_h_promotes_and_skips(tmp_path, monkeypatch, capsys, fail_at):
    monkeypatch.chdir(tmp_path)
    calls = []

    def simulate(cmd, emit):
        if "rl.relay" in cmd:
            for target in run_gate.relay_outputs(cmd, False):
                target.parent.mkdir(exist_ok=True)
                target.write_text("{}")
            return
        i = len(calls)
        name, _, threshold = STAGES[i]
        out = Path(run_gate.option(cmd, "--out"))
        assert out.name == "h21_" + name
        calls.append(name)
        out.mkdir()
        passed = fail_at != i
        row = {
            "iteration": 5 if passed else 35,
            "best_ppo_fitness": threshold if passed else threshold - 0.001,
            "rollout_pool_conquests": {"0": 25 if i == 0 else 0},
            "stopped_on_gate_pass": passed,
        }
        (out / "train.jsonl").write_text(json.dumps(row))

    monkeypatch.setattr(run_gate, "run_child", simulate)
    for _ in range(2):
        run_gate.main(["--preset", "gate_h", "--stop-on-gate-pass"])
        text = capsys.readouterr().out
        if fail_at is None:
            assert text.count(run_gate.PASS) == 15
        else:
            assert f"STOP h21_{STAGES[fail_at][0]}" in text
        assert len(calls) == (7 if fail_at is None else fail_at + 1)


def test_ppo_resume_counts_all_rollouts_preserves_best(tmp_path, monkeypatch):
    collect = ppo.PPO.collect
    evaluate = ppo.PPO.evaluate

    def roll(self, *args, **kwargs):
        result = collect(self, *args, **kwargs)
        self.rollout_pool_conquests = {"0": 1, "1": 100}
        return result

    def score(self, *args, **kwargs):
        _, bd = evaluate(self, *args, **kwargs)
        return (0.5 if self.iteration == 2 else 0.0), bd

    monkeypatch.setattr(ppo.PPO, "collect", roll)
    monkeypatch.setattr(ppo.PPO, "evaluate", score)
    opts = {
        "out": tmp_path,
        "workers": 1,
        "steps": 8,
        "eval_interval": 2,
        "eval_seeds": 1,
    }
    ppo.train(**opts, updates=2)
    log = tmp_path / "train.jsonl"
    assert all("stopped_on_gate_pass" not in r for r in read_log(log))
    best = (tmp_path / "best_ppo.pt").read_bytes()
    ppo.train(
        **opts,
        updates=5,
        resume=True,
        stop_best_fitness=0.5,
        stop_min_pool0_conquests=3,
    )
    rows = list(read_log(log))
    assert len(rows) == 4 and not rows[2]["stopped_on_gate_pass"]
    assert rows[-1]["stopped_on_gate_pass"] and rows[-1]["fitness"] == 0
    assert (
        rows[-1]["best_iteration"] == 2
        and (tmp_path / "best_ppo.pt").read_bytes() == best
    )


@pytest.mark.slow
def test_gate_real_ppo_child(tmp_path, capsys):
    out = tmp_path / "run"
    config = tmp_path / "gate.json"
    config.write_text(
        json.dumps(
            {
                "steps": [
                    {
                        "name": "test",
                        "module": "ppo",
                        "min_best_fitness": -1,
                        "args": [
                            "--env",
                            "mock",
                            "--workers",
                            "1",
                            "--steps",
                            "8",
                            "--eval-seeds",
                            "1",
                            "--updates",
                            "4",
                            "--eval-interval",
                            "2",
                            "--out",
                            str(out),
                        ],
                    }
                ]
            }
        )
    )
    args = [
        "--config",
        str(config),
        "--log-dir",
        str(tmp_path / "logs"),
        "--stop-on-gate-pass",
    ]
    run_gate.main(args)
    rows = list(read_log(out / "train.jsonl"))
    assert len(rows) == 2 and rows[-1]["stopped_on_gate_pass"]
    capsys.readouterr()
    run_gate.main(args)
    assert "SKIP" in capsys.readouterr().out


def test_t1_export_to_both_comparators(tmp_path):
    checkpoint = tmp_path / "best_ppo.pt"
    ppo.PPO().save(checkpoint)
    before = checkpoint.read_bytes()
    path = tmp_path / "cards" / "ppo.json"
    export_summary.main(
        [
            str(checkpoint),
            "--stage",
            "medieval",
            "--difficulty",
            "king",
            "--seeds",
            "0:2",
            "--policy-name",
            "VIC-Zero-H",
            "--eval-policy",
            "greedy",
            "--out",
            str(path),
        ]
    )
    assert checkpoint.read_bytes() == before
    summary = json.loads(path.read_text(encoding="utf-8"))
    assert summary["schema"] == "vic666reg.strategy_summary/1"
    assert summary["policies"] == ["VIC-Zero-H"] and summary["seeds"] == [0, 1]
    assert summary["complete_rate"] == 1 and summary["episodes"] == 2
    assert summary["forbidden_keys"] == 0 and not inspector.forbidden_keys_in(summary)
    baseline = tmp_path / "classic.json"
    assert (
        inspector.main(
            [
                "--stage",
                "medieval",
                "--difficulty",
                "king",
                "--seeds",
                "0:2",
                "--policy",
                "classic",
                "--json",
                str(baseline),
            ]
        )
        == 0
    )
    classic = json.loads(baseline.read_text(encoding="utf-8"))
    diff = inspector.compare_summary_cards(classic, summary)
    assert (
        diff["same_seeds"]
        and diff["same_setting"]
        and not inspector.forbidden_keys_in(diff)
    )
    assert "VIC-Zero-H" in build_strategy_diff_markdown(
        classic, summary, candidate_name="VIC-Zero-H"
    )
