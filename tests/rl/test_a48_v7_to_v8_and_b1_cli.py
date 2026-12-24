"""A48 warm starts and end-to-end simulator option routing."""

import hashlib
import json
import sys
from unittest.mock import patch

import pytest
import torch

from rl import eval_compare, ppo, relay, run_gate
from rl.vec_env import SubprocVecEnv
from sim.env import Civ6EraEnv
from sim.random_agent import VICRandomPolicy

B1 = ["--conquest-edge-fixes", "--rome-capture-effects"]
ALL = [
    *B1,
    "--ai-noncapital-walls",
    "--continue-after-capital",
    "--victory-capitals",
    "2",
    "--timeout-reward-mode",
    "yield_gap",
]


def check_upgrade(path):
    old = ppo.PPO(arch="v7")
    old.restore(path)
    new = ppo.PPO(arch="v8")
    new.restore(path, weights_only=True, requested_arch="v8")
    assert new.arch == "v8" and new.iteration == 0 and not new.opt.state
    cfg = relay.env_config(Civ6EraEnv, "medieval", "prince")
    cfg.update(
        obs_units_layout=new.obs_units_layout, obs_cities_layout=new.obs_cities_layout
    )
    env = Civ6EraEnv(cfg)
    policy = VICRandomPolicy(48)
    obs, _ = env.reset(seed=48)
    with torch.no_grad():
        for _ in range(40):
            x = ppo.tensors({k: v[None] for k, v in obs.items()}, "cpu")
            logits, value = old.model(x)
            actual, critic = new.model(x)
            assert torch.equal(logits, actual) and torch.equal(value, critic)
            # Probe every head, even when this observation has no legal ranged action.
            # Only the original public mask is used to step the simulator.
            x["action_mask"] = torch.ones_like(x["action_mask"])
            assert torch.equal(old.model(x)[0], new.model(x)[0])
            obs, _, term, trunc, _ = env.step(policy.select_action(obs))
            assert not (term or trunc)

    move = new.model.context[0].weight
    ranged = new.model.ranged_context[0].weight
    assert move.data_ptr() != ranged.data_ptr()
    before = move.detach().clone()
    assert torch.equal(before, ranged)
    logits, _ = new.model(x)
    (logits[0, 1] + logits[0, 7]).backward()
    new.opt.step()
    assert not torch.equal(move, before)
    assert not torch.equal(ranged, before)
    assert not torch.equal(move, ranged)


def test_upgrade_and_resume(tmp_path):
    opts = {"out": tmp_path, "workers": 1, "steps": 8, "updates": 1, "eval_seeds": 1}
    ppo.train(**opts, arch="v7")
    path = tmp_path / "latest.pt"
    check_upgrade(path)
    with pytest.raises(ValueError, match="conflicts with checkpoint v7"):
        ppo.train(**opts, resume=True, arch="v8")
    opts["out"] = tmp_path / "new"
    ppo.train(**opts, init_weights=path, arch="v8")
    saved = torch.load(opts["out"] / "latest.pt", map_location="cpu", weights_only=True)
    assert saved["arch"] == "v8" and saved["iteration"] == 1


@pytest.mark.parametrize("source,target", [("v6", "v8"), ("v8", "v7"), ("v5", "v7")])
def test_invalid_init(tmp_path, source, target):
    path = tmp_path / "source.pt"
    ppo.PPO(arch=source).save(path)
    with pytest.raises(ValueError, match="conflicts with checkpoint"):
        ppo.train(out=tmp_path, init_weights=path, arch=target)


@pytest.mark.parametrize("flags", [[], B1[:1], B1[1:], B1])
def test_entry_points(flags, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    expected = {flag[2:].replace("-", "_"): True for flag in flags}
    with (
        patch.object(relay, "generate") as generate,
        patch.object(ppo, "train") as train,
        patch.object(eval_compare, "compare", return_value={}) as compare,
    ):
        relay.main(flags)
        ppo.main(flags)
        eval_compare.main(["run", *flags])
    for call in (generate, train, compare):
        options = call.call_args.kwargs["v06"]
        assert relay.v06_overrides(options) == expected
        cfg = relay.env_config(Civ6EraEnv, "classical", "prince", v06=options)
        env = Civ6EraEnv(cfg)
        for flag in B1:
            key = flag[2:].replace("-", "_")
            assert options[key] is (flag in flags)
            assert env.v06.get(key) is expected.get(key)
        if flags:
            with pytest.raises(ValueError, match="classical"):
                Civ6EraEnv(dict(cfg, stage="ancient"))
    if flags:
        with pytest.raises(SystemExit):
            relay.main(["--stage", "ancient", *flags])
        with pytest.raises(ValueError, match="classical"):
            ppo.main(["--stage", "ancient", *flags])
        with pytest.raises(ValueError, match="classical"):
            eval_compare.main(["run", "--stage", "ancient", *flags])


def test_worker():
    cfg = relay.env_config(
        Civ6EraEnv,
        "classical",
        "prince",
        v06={"conquest_edge_fixes": True, "rome_capture_effects": True},
    )
    with SubprocVecEnv(Civ6EraEnv, cfg, n=1) as workers:
        workers.reset(seed=48)
        assert workers.worker_torch == [False]


def test_gate(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "executable", "python")
    for preset, digest in {
        "gate_f": "c9c968c5bddc5f1aeed44528647bbcf4fa7b355b0046c658782f8098910710e7",
        "gate_g": "9879befcffb9dbaf811ff31db37a21a2b096e935b2d68a4f829794d95bf022f1",
        "gate_h": "ab229fd229ffaea201666e417203681faefe4a857d171d89d92276bca97d839b",
        "gate_i": "414458fb12d931cb8f09db4f5681ce252773be35cdb60ad042f0c8781f615ad8",
    }.items():
        for defaults in (
            [],
            ["--victory-capitals", "all", "--timeout-reward-mode", "sparse"],
        ):
            run_gate.main(["--preset", preset, "--dry-run", *defaults])
            assert (
                hashlib.sha256(capsys.readouterr().out.encode()).hexdigest() == digest
            )
    base = ["--preset", "gate_g", "--dry-run", "--post-eval"]
    run_gate.main([*base, *ALL])
    lines = capsys.readouterr().out.splitlines()
    for module in ("relay", "ppo", "eval_compare"):
        commands = [line.split() for line in lines if f"-m rl.{module} " in line]
        assert commands
        for cmd in commands:
            assert all(cmd.count(flag) == 1 for flag in ALL if flag.startswith("--"))
            assert run_gate.option(cmd, "--victory-capitals") == "2"
            assert run_gate.option(cmd, "--timeout-reward-mode") == "yield_gap"
    ppo.PPO(arch="v7").save(tmp_path / "v7.pt")
    run_gate.main(
        [
            *base,
            "--start-from-step",
            "g20_assembly",
            "--init-weights",
            "v7.pt",
            "--arch",
            "v8",
        ]
    )
    output = capsys.readouterr().out
    assert not any(flag in output for flag in B1)
    commands = [line.split() for line in output.splitlines() if "-m rl.ppo " in line]
    assert len(commands) == 2
    assert run_gate.option(commands[0], "--init-weights") == "v7.pt"
    assert all(run_gate.option(cmd, "--arch") == "v8" for cmd in commands)
    config = tmp_path / "gate.json"
    config.write_text(
        json.dumps(
            {
                "steps": [
                    {
                        "name": "test",
                        "module": "ppo",
                        "args": [
                            "--stage",
                            "ancient",
                            "--out",
                            "run",
                            "--updates",
                            "1",
                        ],
                    }
                ]
            }
        )
    )
    with pytest.raises(ValueError, match="classical"):
        run_gate.main(["--config", str(config), "--dry-run", *B1])
