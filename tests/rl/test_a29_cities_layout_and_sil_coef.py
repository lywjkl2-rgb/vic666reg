"""A29 projection plumbing is testable before the S30 simulator lands."""

import hashlib
import json
import subprocess
import sys

import pytest
import torch

from rl import contact_eval, eval_compare, evolve, export_summary, ppo, run_gate
from rl.log_summary import read_log
from rl.mock_env import MockEnv
from rl.obs_layout import (
    OBS_CITIES_LAYOUTS,
    validate_cities_layout,
    with_layout,
    with_layouts,
)
from rl.ppo import PPO

CAP = "cap_reserve_1"
NEAR = "nearest_14_10"
KEY = "obs_cities_layout"


def test_layout_defaults():
    assert OBS_CITIES_LAYOUTS == ("legacy", CAP)
    both = {"obs_units_layout": NEAR, KEY: CAP}
    assert with_layouts(both) == {}
    assert with_layout(both, "legacy") == {KEY: CAP}
    assert with_layouts({}, NEAR, CAP) == both
    with pytest.raises(ValueError, match=KEY):
        validate_cities_layout("unknown")


# Full stdout at df110c2, normalizing only the Python executable.
@pytest.mark.parametrize(
    ("preset", "digest"),
    [
        ("gate_f", "c9c968c5bddc5f1aeed44528647bbcf4fa7b355b0046c658782f8098910710e7"),
        ("gate_g", "9879befcffb9dbaf811ff31db37a21a2b096e935b2d68a4f829794d95bf022f1"),
        ("gate_h", "ab229fd229ffaea201666e417203681faefe4a857d171d89d92276bca97d839b"),
        ("gate_i", "cc99ac31d9fe0d973a3811ab25a68e835e238e469293f2bc5338e2c8696d618b"),
    ],
)
def test_default_and_override(tmp_path, monkeypatch, capsys, preset, digest):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "executable", "python")
    args = ["--preset", preset, "--dry-run"]
    run_gate.main(args)
    old = capsys.readouterr().out
    assert hashlib.sha256(old.encode()).hexdigest() == digest
    for coef in ("0.05", "0.0"):
        run_gate.main([*args, "--obs-cities-layout", CAP, "--sil-coef", coef])
        plan = capsys.readouterr().out
        for before, after in zip(old.splitlines(), plan.splitlines(), strict=True):
            if " -m rl.ppo " in before:
                assert before.count("--sil-coef 0.1") == 1
                assert (
                    after
                    == before.replace("--sil-coef 0.1", f"--sil-coef {coef}")
                    + f" --obs-cities-layout {CAP}"
                )
            else:
                assert before == after


@pytest.mark.parametrize("value", ["nan", "inf", "-0.01"])
def test_invalid_sil(value):
    with pytest.raises(SystemExit):
        run_gate.main(["--preset", "gate_g", "--dry-run", "--sil-coef", value])


def test_gate_log(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    step = {"name": "k1", "module": "ppo", "args": ["--updates", "2", "--out", "k1"]}
    (tmp_path / "cfg.json").write_text(json.dumps({"steps": [step]}))
    log = tmp_path / "k1" / "train.jsonl"
    log.parent.mkdir()
    args = ["--config", "cfg.json", "--dry-run"]
    log.write_text(json.dumps({"iteration": 2}))
    with pytest.raises(ValueError, match=KEY):
        run_gate.main([*args, "--obs-cities-layout", CAP])
    log.write_text(json.dumps({"iteration": 1, KEY: CAP}))
    run_gate.main(args)
    assert f"--resume --obs-cities-layout {CAP}" in capsys.readouterr().out


def test_ppo_cli_and_warm_start(tmp_path, monkeypatch):
    out = tmp_path / "cap"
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
    subprocess.run([*cmd, "--obs-cities-layout", CAP], check=True)
    bad = subprocess.run(
        [*cmd, "--resume", "--obs-cities-layout", "legacy"],
        capture_output=True,
        check=False,
    )
    assert (
        bad.returncode and b"Resume requires matching obs_cities_layout" in bad.stderr
    )
    opts = {"workers": 1, "steps": 8, "eval_seeds": 1, "updates": 1}
    ppo.train(out=out, resume=True, **opts)
    log = out / "train.jsonl"
    rows = list(read_log(log))
    assert [r[KEY] for r in rows] == [CAP, CAP]
    assert all(r["worker_torch"] == [False] for r in rows)
    assert all(
        r["rss_bytes"] < 4e9 and (r["cuda_peak_reserved"] or 0) < 2.5e9 for r in rows
    )
    for path in out.glob("*.pt"):
        assert torch.load(path, map_location="cpu", weights_only=True)[KEY] == CAP
    rows[-1].pop(KEY)
    log.write_text("\n".join(map(json.dumps, rows)) + "\n")
    with pytest.raises(ValueError, match=KEY):
        ppo.train(out=out, resume=True, **opts)
    seen = []
    vector = ppo.SubprocVecEnv

    def capture(factory, config, *args, **kwargs):
        seen.append(config.copy())
        return vector(factory, config, *args, **kwargs)

    monkeypatch.setattr(ppo, "SubprocVecEnv", capture)
    for label, layout in [("inherit", None), ("switch", "legacy")]:
        target = tmp_path / label
        ppo.train(
            out=target,
            init_weights=out / "best_ppo.pt",
            obs_cities_layout=layout,
            **opts,
        )
        assert next(read_log(target / "train.jsonl"))[KEY] == (layout or CAP)
    assert seen[0][KEY] == CAP and KEY not in seen[1]

    # Simulate a pre-A29 legacy run, with neither metadata key available.
    legacy = tmp_path / "switch"
    log = legacy / "train.jsonl"
    row = next(read_log(log))
    del row[KEY]
    log.write_text(json.dumps(row) + "\n")
    latest = legacy / "latest.pt"
    state = torch.load(latest, map_location="cpu", weights_only=True)
    del state[KEY]
    torch.save(state, latest)
    ppo.train(out=legacy, resume=True, **opts)
    assert KEY not in seen[-1]
    assert list(read_log(log))[-1][KEY] == "legacy"


@pytest.fixture
def panel(tmp_path):
    modern, old = tmp_path / "cap.pt", tmp_path / "old.pt"
    PPO(obs_units_layout=NEAR, obs_cities_layout=CAP).save(modern)
    PPO().save(old)
    state = torch.load(old, weights_only=True)
    del state[KEY]
    torch.save(state, old)
    return modern, old


def test_mixed_eval_and_contact(panel, monkeypatch):
    modern, old = panel
    seen = []
    episodes = PPO.episodes

    def capture(self, factory, config, seeds, **kwargs):
        seen.append(config.copy())
        if factory is MockEnv:
            return episodes(self, factory, config, seeds, **kwargs)
        return [{"episode_metrics": {"captured_ai_capitals": 0}} for _ in seeds]

    monkeypatch.setattr(PPO, "episodes", capture)
    report = eval_compare.compare(
        [], factory=MockEnv, extra_checkpoints=f"new={modern},old={old}"
    )
    assert [report["summary"][k][KEY] for k in ("new", "old")] == [CAP, "legacy"]
    monkeypatch.setattr(contact_eval, "load_pool", lambda *a, **kw: [{"seed": 1200000}])
    report = contact_eval.diagnose("pool", panel)
    assert [r[KEY] for r in report["results"]] == [CAP, CAP, "legacy"]
    assert [c.get(KEY) for c in seen] == [CAP, None, CAP, CAP, None]


def test_export_play_and_replay(panel, tmp_path, monkeypatch):
    original = eval_compare.Civ6EraEnv.__init__

    def capture(self, config=None):
        seen.append(config.get(KEY))
        # S29 does not yet understand the new projection.
        original(self, with_layouts(config, config.get("obs_units_layout", "legacy")))

    monkeypatch.setattr(eval_compare.Civ6EraEnv, "__init__", capture)
    for path, expected in zip(panel, [CAP, None], strict=True):
        seen = []
        export_summary.main(
            [
                str(path),
                "--stage",
                "ancient",
                "--seeds",
                "0:1",
                "--out",
                str(tmp_path / "summary.json"),
            ]
        )
        assert len(seen) >= 2 and set(seen) == {expected}


def test_evolve_switches_parent_projection(panel, tmp_path, monkeypatch):
    archive = evolve.Archive()
    for i, path in enumerate(panel):
        archive.insert([i] * 4, 1.0, str(path))
    archive.save(tmp_path / "archive.json")
    settings = {
        "environment": "Civ6EraEnv",
        "workers": 1,
        "steps": 8,
        "eval_seeds": 1,
        "progress": 1.0,
        "mode": "sparse",
    }
    (tmp_path / "train.jsonl").write_text(json.dumps(settings))
    parents = iter(panel)

    def choose(self, rng, mutate, refine, evaluate):
        evaluate(refine(mutate(next(parents))))
        return [{}]

    monkeypatch.setattr(evolve.Archive, "evolve", choose)
    monkeypatch.setattr(evolve, "Civ6EraEnv", MockEnv)
    configs = []
    evaluations = []
    evaluate = PPO.evaluate

    def capture(self, factory, config, *args, **kwargs):
        evaluations.append(config.get(KEY))
        return evaluate(self, factory, config, *args, **kwargs)

    monkeypatch.setattr(PPO, "evaluate", capture)

    def vector(factory, config, *args, **kwargs):
        configs.append(config.get(KEY))
        return original(factory, config, *args, **kwargs)

    original = evolve.SubprocVecEnv
    monkeypatch.setattr(evolve, "SubprocVecEnv", vector)
    evolve.evolve(tmp_path, rounds=2)
    assert configs == [CAP, None]
    assert evaluations[-2:] == configs
