"""A49 peace treaty and CPU sweep command contracts."""

import hashlib
import json
import sys
from unittest.mock import patch

import pytest

from rl import eval_compare, ppo, relay, run_gate
from rl.mock_env import MockEnv
from rl.vec_env import SubprocVecEnv
from sim.env import Civ6EraEnv


@pytest.mark.parametrize("enabled", [False, True])
def test_peace_entry_points(enabled, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    flags = ["--peace-treaty"] if enabled else []
    args = ["--stage", "medieval", *flags]
    with (
        patch.object(relay, "generate") as generate,
        patch.object(ppo, "train") as train,
        patch.object(eval_compare, "compare", return_value={}) as compare,
    ):
        relay.main(args)
        ppo.main(args)
        eval_compare.main(["run", *args])
    expected = {"peace_treaty": True} if enabled else {}
    for call in (generate, train, compare):
        options = call.call_args.kwargs["v06"]
        assert options["peace_treaty"] is enabled
        assert relay.v06_overrides(options) == expected
        cfg = relay.env_config(Civ6EraEnv, "medieval", "prince", v06=options)
        assert ("peace_treaty" in cfg) is enabled
        env = Civ6EraEnv(cfg)
        assert env.v06.get("peace_treaty") is expected.get("peace_treaty")
        env.reset(seed=49)
        assert ("peace_treaty" in env.export_snapshot()["config"]) is enabled
        assert env.contract_version == ("0.6" if enabled else "0.3.5")

    run_gate.main(["--preset", "gate_g", "--dry-run", "--post-eval", *flags])
    lines = capsys.readouterr().out.splitlines()
    for module in ("relay", "ppo", "eval_compare"):
        commands = [line.split() for line in lines if f"-m rl.{module} " in line]
        assert commands
        assert all(cmd.count("--peace-treaty") == int(enabled) for cmd in commands)


def test_ancient_rejected(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = ["--stage", "ancient", "--peace-treaty"]
    with pytest.raises(SystemExit):
        relay.main(args)
    with pytest.raises(ValueError, match="classical"):
        ppo.main(args)
    with pytest.raises(ValueError, match="classical"):
        eval_compare.main(["run", *args])
    step = {
        "name": "ancient",
        "module": "ppo",
        "args": ["--stage", "ancient", "--out", "run", "--updates", "1"],
    }
    config = tmp_path / "gate.json"
    config.write_text(json.dumps({"steps": [step]}))
    with pytest.raises(ValueError, match="classical"):
        run_gate.main(["--config", str(config), "--dry-run", "--peace-treaty"])


def test_worker_and_mock_slot():
    opts = {"peace_treaty": True}
    cfg = relay.env_config(Civ6EraEnv, "medieval", "prince", v06=opts)
    with SubprocVecEnv(Civ6EraEnv, cfg, n=1) as workers:
        workers.reset(seed=1100000)
        assert workers.worker_torch == [False]
    with pytest.raises(ValueError, match="--env sim"):
        relay.env_config(MockEnv, "medieval", "prince", v06=opts)
    env = MockEnv(stage="medieval")
    obs, _ = env.reset(seed=49)
    assert env.phase() == 4 and not obs["action_mask"][92]
    with pytest.raises(ValueError):
        env.step(92)
    obs = env.step(0)[0]
    assert env.phase() == 5 and obs["action_mask"][92]
    env.step(92)
    assert env.s["improvement"] == 92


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


@pytest.mark.parametrize("seed", [101, 0])
def test_cloud_overrides(seed, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    base = ["--preset", "gate_g", "--dry-run", "--post-eval"]
    run_gate.main(base)
    original = capsys.readouterr().out.splitlines()
    run_gate.main([*base, "--eval-interval", "10", "--seed", str(seed)])
    lines = capsys.readouterr().out.splitlines()
    assert sum("-m rl.ppo " in line for line in lines) == 6
    for before, after in zip(original, lines, strict=True):
        if "-m rl.ppo " not in before:
            assert before == after
            continue
        cmd = after.split()
        assert run_gate.option(cmd, "--eval-interval") == "10"
        assert run_gate.option(cmd, "--seed") == str(seed)
        assert run_gate.option(cmd, "--env-seed-start") == run_gate.option(
            before.split(), "--env-seed-start"
        )


def test_interval_and_seed_guard(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    base = ["--preset", "gate_g", "--dry-run"]
    with pytest.raises(SystemExit):
        run_gate.main([*base, "--eval-interval", "0"])
    log = tmp_path / "runs/g20_k1/train.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text(json.dumps({"iteration": 35, "seed": 101}))
    with pytest.raises(ValueError, match="matching seed"):
        run_gate.main([*base, "--seed", "102"])
