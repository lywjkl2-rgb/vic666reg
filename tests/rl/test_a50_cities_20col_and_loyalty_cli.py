"""A50 public city columns, checkpoint conversion and CLI compatibility."""

import hashlib
import json
import sys
from unittest.mock import patch

import numpy as np
import pytest
import torch

from rl import eval_compare, ppo, relay, run_gate
from rl.mock_env import MockEnv
from rl.vec_env import SubprocVecEnv
from sim.env import Civ6EraEnv
from sim.random_agent import VICRandomPolicy


@pytest.mark.parametrize("columns", [16, 20])
def test_entry_points(columns, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    enabled = columns == 20
    flags = ["--obs-cities-columns", str(columns)]
    if enabled:
        flags.append("--loyalty")
    args = ["--stage", "medieval", *flags]
    with (
        patch.object(relay, "generate") as generate,
        patch.object(ppo, "train") as train,
        patch.object(eval_compare, "compare", return_value={}) as compare,
    ):
        relay.main(args)
        ppo.main([*args, "--arch", "v8"])
        eval_compare.main(["run", *args])
    for call in (generate, train, compare):
        kwargs = call.call_args.kwargs
        assert kwargs["obs_cities_columns"] == columns
        assert relay.v06_overrides(kwargs["v06"]) == (
            {"loyalty": True} if enabled else {}
        )
        cfg = relay.env_config(
            Civ6EraEnv,
            "medieval",
            "prince",
            v06=kwargs["v06"],
            obs_cities_columns=columns,
        )
        assert ("loyalty" in cfg) is enabled
        assert ("obs_cities_columns" in cfg) is enabled
    with SubprocVecEnv(Civ6EraEnv, cfg, n=1) as workers:
        assert workers.reset(seed=1100000)["cities"].shape == (1, 8, columns)
        assert workers.worker_torch == [False]
    run_gate.main(
        ["--preset", "gate_g", "--arch", "v8", "--post-eval", "--dry-run", *flags]
    )
    lines = capsys.readouterr().out.splitlines()
    for module in ("relay", "ppo", "eval_compare"):
        commands = [line.split() for line in lines if f"-m rl.{module} " in line]
        assert commands
        for cmd in commands:
            assert (
                cmd.count("--loyalty")
                == cmd.count("--obs-cities-columns")
                == int(enabled)
            )
            if enabled:
                assert run_gate.option(cmd, "--obs-cities-columns") == "20"


def test_ancient(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = ["--stage", "ancient", "--loyalty"]
    with pytest.raises(SystemExit):
        relay.main(args)
    with pytest.raises(ValueError, match="classical"):
        ppo.main(args)
    with pytest.raises(ValueError, match="classical"):
        eval_compare.main(["run", *args])
    step = {
        "name": "ancient",
        "module": "ppo",
        "args": ["--out", "run", "--updates", "1"],
    }
    path = tmp_path / "gate.json"
    path.write_text(json.dumps({"steps": [step]}))
    with pytest.raises(ValueError, match="classical"):
        run_gate.main(["--config", str(path), "--loyalty", "--dry-run"])


@pytest.mark.parametrize(
    "source,target", [(f"v{i}", f"v{i}") for i in range(3, 9)] + [("v7", "v8")]
)
def test_lossless(source, target, tmp_path):
    torch.manual_seed(50)
    old = ppo.PPO(arch=source)
    old.iteration = 12
    path = tmp_path / "old.pt"
    old.save(path)
    data = torch.load(path, weights_only=True)
    del data["obs_cities_columns"]
    torch.save(data, path)
    new = ppo.PPO(arch=target, obs_cities_columns=20)
    new.restore(path, weights_only=True, requested_arch=target)
    assert new.iteration == 0 and not new.opt.state
    assert new.model.units[0].in_features == 16
    layers = [new.model.cities[0]]
    if target in ("v6", "v7", "v8"):
        layers.append(new.model.critic.cities[0])
        assert new.model.critic.units[0].in_features == 13
    for layer, width in zip(layers, [20, 17]):
        assert layer.in_features == width and not layer.weight[:, -4:].count_nonzero()
    cfg = relay.env_config(Civ6EraEnv, "medieval", "prince", v06={"loyalty": True})
    env = Civ6EraEnv(cfg)
    wide = Civ6EraEnv(dict(cfg, obs_cities_columns=20))
    policy = VICRandomPolicy(50)
    obs, _ = env.reset(seed=50)
    ext, _ = wide.load_snapshot(env.export_snapshot())
    with torch.no_grad():
        for _ in range(24):
            np.testing.assert_array_equal(obs["cities"], ext["cities"][:, :16])
            np.testing.assert_array_equal(obs["action_mask"], ext["action_mask"])
            x = ppo.tensors({k: v[None] for k, v in obs.items()}, "cpu")
            y = ppo.tensors({k: v[None] for k, v in ext.items()}, "cpu")
            logits, value = old.model(x)
            y["cities"] = y["cities"].clone()
            for randomize in (False, True):
                tail = y["cities"][..., 16:]
                if randomize:
                    tail.normal_()
                else:
                    tail.zero_()
                actual, critic = new.model(y)
                assert torch.equal(logits, actual)
                assert torch.equal(value, critic)
            action = policy.select_action(obs)
            obs = env.step(action)[0]
            ext = wide.step(action)[0]
    y["action_mask"] = torch.ones_like(y["action_mask"])
    logits, value = new.model(y)
    (logits.square().mean() + value.sum()).backward()
    new.opt.step()
    for layer in layers:
        assert layer.weight[:, -4:].count_nonzero(dim=0).all()
    if len(layers) == 2:
        y["cities_mask"] = torch.ones_like(y["cities_mask"])
        ref = new.model.critic(y)
        y["cities"] = y["cities"].flip(1)
        y["cities"][..., [0, 4, 5]] = 10
        torch.testing.assert_close(ref, new.model.critic(y))


def test_guards(tmp_path):
    for arch in ("v1", "v2"):
        with pytest.raises(ValueError, match="obs_cities_columns"):
            ppo.PPO(arch=arch, obs_cities_columns=20)
    path = tmp_path / "model.pt"
    small = ppo.PPO(arch="v8")
    wide = ppo.PPO(arch="v8", obs_cities_columns=20)
    small.save(path)
    with pytest.raises(ValueError, match="obs_cities_columns"):
        wide.restore(path)
    with pytest.raises(ValueError, match="obs_cities_columns"):
        relay.checkpoint_policy(path, 20)
    wide.save(path)
    for weights_only in (False, True):
        with pytest.raises(ValueError, match="obs_cities_columns"):
            small.restore(path, weights_only=weights_only)


def test_train_and_resume(tmp_path):
    source = tmp_path / "v7.pt"
    ppo.PPO(arch="v7").save(source)
    opts = {
        "out": tmp_path,
        "workers": 1,
        "updates": 1,
        "steps": 8,
        "eval_seeds": 1,
        "arch": "v8",
    }
    ppo.train(**opts, init_weights=source, obs_cities_columns=20)
    with pytest.raises(ValueError, match="obs_cities_columns"):
        ppo.train(**opts, resume=True)
    ppo.train(**opts, resume=True, obs_cities_columns=20)
    row = json.loads((tmp_path / "train.jsonl").read_text().splitlines()[-1])
    saved = torch.load(tmp_path / "latest.pt", map_location="cpu", weights_only=True)
    assert row["obs_cities_columns"] == saved["obs_cities_columns"] == 20
    assert saved["iteration"] == 2
    a = MockEnv().reset(seed=50)[0]["cities"]
    b = MockEnv({"obs_cities_columns": 20}).reset(seed=50)[0]["cities"]
    assert b.nbytes - a.nbytes == 128 and not b[:, 16:].any()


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


def test_evaluation_and_strict_state(tmp_path):
    path = tmp_path / "wide.pt"
    agent = ppo.PPO(arch="v6", obs_cities_columns=20)
    agent.save(path)
    cfg = relay.env_config(MockEnv, "ancient", "prince", obs_cities_columns=20)
    task = ("wide", path, "greedy")
    infos = eval_compare.evaluate_group(
        task, factory=MockEnv, config=cfg, seeds=[200000, 200001], temperature=1
    )
    assert len(infos) == 2
    with pytest.raises(ValueError, match="obs_cities_columns"):
        eval_compare.evaluate_group(
            task, factory=MockEnv, config={}, seeds=[200000], temperature=1
        )
    ppo.PPO(arch="v6").save(path)
    state = torch.load(path, weights_only=True)
    state["model"]["units.0.weight"] = state["model"]["units.0.weight"][:, :15]
    torch.save(state, path)
    with pytest.raises(RuntimeError, match="units.0.weight"):
        agent.restore(path, weights_only=True)


def test_sil_layout():
    from rl.sil import SILBuffer
    from rl.vec_env import stack

    layouts = []
    for columns in (16, 20):
        obs = MockEnv({"obs_cities_columns": columns}).reset(seed=50)[0]
        layouts.append(SILBuffer(stack([obs])).layout)
    assert layouts[1]["cities"].shape == (8, 20)
    assert layouts[1].itemsize - layouts[0].itemsize == 128
