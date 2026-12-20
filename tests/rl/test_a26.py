"""Gate total budgets and checkpoint-bound observation projections."""

import json
import subprocess
import sys

import pytest
import torch

from rl import contact_eval, eval_compare, export_summary, ppo, run_gate
from rl.log_summary import read_log
from rl.mock_env import MockEnv
from rl.obs_layout import with_layout
from rl.ppo import PPO, train

NEAREST = "nearest_14_10"


@pytest.mark.parametrize(
    ("preset", "count"), [("gate_f", 3), ("gate_g", 6), ("gate_h", 7), ("gate_i", 5)]
)
def test_gate_budget_preview(tmp_path, monkeypatch, capsys, preset, count):
    monkeypatch.chdir(tmp_path)
    args = ["--preset", preset, "--dry-run"]
    run_gate.main(args)
    old = capsys.readouterr().out
    assert old.count("--updates 35") == count
    assert "--obs-units-layout" not in old
    run_gate.main([*args, "--updates", "70", "--obs-units-layout", NEAREST])
    plan = capsys.readouterr().out
    assert plan.count("--updates 70") == count
    assert plan.count("--obs-units-layout nearest_14_10") == count
    assert [s for s in plan.splitlines() if " -m rl.relay " in s] == [
        s for s in old.splitlines() if " -m rl.relay " in s
    ]
    assert not (tmp_path / "runs").exists()


def test_gate_extends_once_then_skips(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    step = {
        "name": "k1",
        "module": "ppo",
        "args": ["--updates", "35", "--out", "k1", "--init-weights", "parent.pt"],
    }
    (tmp_path / "cfg.json").write_text(json.dumps({"steps": [step]}))
    log = tmp_path / "k1" / "train.jsonl"
    log.parent.mkdir()

    def write(iteration, stopped=False):
        log.write_text(
            json.dumps(
                {
                    "iteration": iteration,
                    "obs_units_layout": NEAREST,
                    "stopped_on_gate_pass": stopped,
                }
            )
        )

    calls = []

    def child(cmd, emit):
        calls.append(cmd)
        write(70)

    monkeypatch.setattr(run_gate, "run_child", child)
    args = ["--config", "cfg.json"]
    write(35)
    run_gate.main(args)
    assert not calls
    extended = [*args, "--updates", "70"]
    run_gate.main(extended)
    (cmd,) = calls
    assert "--resume" in cmd and "--init-weights" not in cmd
    assert run_gate.option(cmd, "--updates") == "35"
    assert run_gate.option(cmd, "--obs-units-layout") == NEAREST
    run_gate.main(extended)
    write(9, True)
    run_gate.main(extended)
    assert len(calls) == 1
    with pytest.raises(ValueError, match="obs_units_layout"):
        run_gate.main([*extended, "--obs-units-layout", "legacy"])
    with pytest.raises(SystemExit):
        run_gate.main([*args, "--updates", "0"])


def test_cli_metadata_resume_and_warm_start(tmp_path, monkeypatch):
    out = tmp_path / "nearest"
    cmd = [
        sys.executable,
        "-m",
        "rl.ppo",
        "--env",
        "mock",
        "--workers",
        "1",
        "--steps",
        "8",
        "--eval-seeds",
        "1",
        "--updates",
        "1",
        "--out",
        str(out),
    ]
    subprocess.run([*cmd, "--arch", "v2", "--obs-units-layout", NEAREST], check=True)
    subprocess.run([*cmd, "--resume"], check=True)
    rows = list(read_log(out / "train.jsonl"))
    assert [r["iteration"] for r in rows] == [1, 2]
    assert all(
        r["obs_units_layout"] == NEAREST and r["worker_torch"] == [False] for r in rows
    )
    for path in out.glob("*.pt"):
        assert (
            torch.load(path, map_location="cpu", weights_only=True)["obs_units_layout"]
            == NEAREST
        )
    opts = {
        "workers": 1,
        "steps": 8,
        "eval_seeds": 1,
        "updates": 1,
        "eval_policy": "stochastic",
    }
    with pytest.raises(ValueError, match="obs_units_layout"):
        train(out=out, **opts, resume=True, obs_units_layout="legacy")
    configs = []
    vector = ppo.SubprocVecEnv

    def capture(factory, config, *args, **kwargs):
        configs.append(config.copy())
        return vector(factory, config, *args, **kwargs)

    monkeypatch.setattr(ppo, "SubprocVecEnv", capture)
    for name, layout in [("inherit", None), ("switch", "legacy")]:
        train(
            out=tmp_path / name,
            **opts,
            init_weights=out / "best_ppo.pt",
            obs_units_layout=layout,
        )
        assert next(read_log(tmp_path / name / "train.jsonl"))["obs_units_layout"] == (
            layout or NEAREST
        )
    assert configs[0]["obs_units_layout"] == NEAREST
    assert configs[1]["obs_units_layout"] == "legacy"


def test_mixed_panel_and_contact_configs(tmp_path, monkeypatch):
    legacy = tmp_path / "old.pt"
    modern = tmp_path / "new.pt"
    torch.save({"model": PPO().model.state_dict()}, legacy)
    PPO(obs_units_layout=NEAREST).save(modern)
    base = {"stage": "medieval"}
    assert with_layout(base, "legacy") == dict(base, obs_units_layout="legacy")
    with pytest.raises(ValueError, match="obs_units_layout"):
        with_layout(base, "invalid")
    seen = []

    def episodes(self, factory, config, seeds, **kwargs):
        seen.append(config.copy())
        return [{"episode_metrics": {"captured_ai_capitals": 0}} for _ in seeds]

    monkeypatch.setattr(PPO, "episodes", episodes)
    for path in [modern, legacy]:
        (info,) = eval_compare.evaluate_group(
            ("policy", path, "greedy"),
            factory=MockEnv,
            config=base,
            seeds=[200000],
            temperature=1,
        )
        assert info["obs_units_layout"] == seen[-1].get("obs_units_layout", "legacy")
    assert seen == [
        dict(base, obs_units_layout=NEAREST, obs_cities_layout="legacy"),
        dict(base, obs_units_layout="legacy", obs_cities_layout="legacy"),
    ]
    assert base == {"stage": "medieval"}
    monkeypatch.setattr(contact_eval, "load_pool", lambda *a, **kw: [{"seed": 1200000}])
    report = contact_eval.diagnose("pool", [modern, legacy])
    assert [r["obs_units_layout"] for r in report["results"]] == [
        NEAREST,
        NEAREST,
        "legacy",
    ]
    assert all(c["obs_units_layout"] == NEAREST for c in seen[-3:-1])
    assert seen[-1]["obs_units_layout"] == "legacy"


def test_export_uses_checkpoint_for_play_and_replay(tmp_path, monkeypatch):
    path = tmp_path / "new.pt"
    PPO(obs_units_layout=NEAREST).save(path)
    seen = []
    original = eval_compare.Civ6EraEnv.__init__

    def capture(self, config=None):
        seen.append(dict(config))
        original(self, config)

    monkeypatch.setattr(eval_compare.Civ6EraEnv, "__init__", capture)
    out = tmp_path / "summary.json"
    export_summary.main(
        [str(path), "--seeds", "0:1", "--stage", "ancient", "--out", str(out)]
    )
    assert len(seen) >= 2 and all(c.get("obs_units_layout") == NEAREST for c in seen)
    assert json.loads(out.read_text(encoding="utf-8"))["forbidden_keys"] == 0
