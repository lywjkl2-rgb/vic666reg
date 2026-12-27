"""A57 public observation widths, on-policy sampling and T1 event boundaries."""

import json

import pytest
import torch

from rl import eval_compare, ppo, relay, run_gate, tactical_eval
from rl.mock_env import MockEnv
from rl.sil import SILBuffer, sil_loss
from rl.vec_env import SyncVecEnv, stack
from sim.env import Civ6EraEnv

WIDE = {"obs_units_columns": 18, "obs_cities_columns": 20}


@pytest.mark.parametrize("arch", [f"v{i}" for i in range(3, 9)])
def test_lossless(arch, tmp_path):
    torch.manual_seed(57)
    old = ppo.PPO(arch=arch)
    path = tmp_path / "old.pt"
    old.save(path)
    data = torch.load(path, weights_only=True)
    del data["obs_units_columns"], data["rollout_temperature"]
    torch.save(data, path)
    new = ppo.PPO(arch=arch, **WIDE)
    new.restore(path, weights_only=True)
    layers = [new.model.units[0]]
    if arch in ("v6", "v7", "v8"):
        layers.append(new.model.critic.units[0])
    for layer, width in zip(layers, [18, 15]):
        assert layer.in_features == width and not layer.weight[:, -2:].count_nonzero()
    x, y = [
        ppo.tensors(
            stack([MockEnv(dict(stage="medieval", **cfg)).reset(seed=57)[0]]), "cpu"
        )
        for cfg in ({}, WIDE)
    ]
    assert y["units"].shape == (1, 24, 18)
    with torch.no_grad():
        ref = old.model(x)
        for randomize in (False, True):
            for key in ("units", "cities"):
                if randomize:
                    y[key][..., 16:].normal_()
                else:
                    assert not y[key][..., 16:].count_nonzero()
            for before, after in zip(ref, new.model(y)):
                assert (before - after).abs().max().item() == 0.0


def test_guards(tmp_path):
    for arch in ("v1", "v2"):
        with pytest.raises(ValueError, match="obs_units_columns"):
            ppo.PPO(arch=arch, obs_units_columns=18)
    path = tmp_path / "policy.pt"
    small = ppo.PPO(arch="v8")
    wide = ppo.PPO(arch="v8", obs_units_columns=18)
    small.save(path)
    with pytest.raises(ValueError, match="obs_units_columns"):
        wide.restore(path)
    with pytest.raises(ValueError, match="obs_units_columns"):
        relay.checkpoint_policy(path, obs_units_columns=18)
    wide.save(path)
    with pytest.raises(ValueError, match="obs_units_columns"):
        small.restore(path, weights_only=True)
    with pytest.raises(ValueError, match="obs_units_columns"):
        next(tactical_eval._checkpoint_agents({"wide": path}, {}, "cpu"))


def test_temperature():
    torch.manual_seed(57)
    agent = ppo.PPO(arch="v8", rollout_temperature=0.5, **WIDE)
    env = SyncVecEnv(MockEnv, WIDE, n=8)
    _, batch, targets, _ = agent.collect(env, env.reset(seed=57), steps=1)
    with torch.no_grad():
        logits = agent.model(batch)[0]
        dist = torch.distributions.Categorical(logits=logits / 0.5)
        assert torch.equal(
            (dist.log_prob(targets[0]) - targets[1]).exp(), torch.ones_like(targets[1])
        )
        assert agent.rollout_entropy == dist.entropy().mean().item()
        assert (
            agent.rollout_entropy
            < torch.distributions.Categorical(logits=logits).entropy().mean().item()
        )
        zeros = torch.zeros(8)
        assert torch.equal(
            sil_loss(logits, zeros, targets[0], zeros + 1, rollout_temperature=0.5),
            sil_loss(logits * 2, zeros, targets[0], zeros + 1),
        )
    agent.update(batch, targets, epochs=1)
    assert agent.kl_batches_completed == 1 and agent.approx_kl == 0.0


@pytest.mark.parametrize("temp", [0.1, 0, -1, 2.01, float("nan"), float("inf")])
def test_range(temp):
    with pytest.raises(ValueError, match="rollout_temperature"):
        ppo.PPO(rollout_temperature=temp)
    with pytest.raises(SystemExit):
        run_gate.main(
            ["--preset", "gate_g", "--dry-run", "--rollout-temperature", str(temp)]
        )


def test_sil_and_resume(tmp_path):
    opts = dict(
        out=tmp_path,
        workers=1,
        updates=1,
        steps=32,
        eval_seeds=1,
        arch="v8",
        sil_coef=0.1,
        **WIDE,
    )
    ppo.train(**opts, rollout_temperature=0.5)
    path = tmp_path / "latest.pt"
    with pytest.raises(ValueError, match="rollout_temperature"):
        ppo.train(**opts, resume=True)
    with pytest.raises(ValueError, match="rollout_temperature"):
        ppo.PPO(arch="v8", **WIDE).restore(path)
    with pytest.raises(ValueError, match="obs_units_columns"):
        ppo.train(
            **dict(opts, obs_units_columns=16), resume=True, rollout_temperature=0.5
        )
    ppo.train(**opts, resume=True, rollout_temperature=0.5)
    row = json.loads((tmp_path / "train.jsonl").read_text().splitlines()[-1])
    saved = torch.load(path, map_location="cpu", weights_only=True)
    assert saved["iteration"] == 2
    for key, value in dict(**WIDE, rollout_temperature=0.5).items():
        assert row[key] == saved[key] == value
    assert row["worker_torch"] == [False]
    assert row["rss_bytes"] < 4e9 and (row["cuda_peak_reserved"] or 0) < 2.5e9
    assert row["sil_buffer_size"] > 0
    print(
        {
            k: row[k]
            for k in (
                "rss_bytes",
                "cuda_peak_reserved",
                "buffer_bytes",
                "sil_buffer_size",
                "sil_loss",
            )
        }
    )
    agent = ppo.PPO(arch="v8", rollout_temperature=0.5, **WIDE)
    agent.restore(path)
    obs = MockEnv(WIDE).reset(seed=57)[0]
    buf = SILBuffer(stack([obs]))
    buf.add_episode([(obs, int(obs["action_mask"].argmax()), 2.0)])
    replay = tmp_path / "replay.bin"
    buf.save(replay)
    loaded = SILBuffer(stack([obs]))
    loaded.load(replay)
    assert agent.imitate(loaded, 0.1, 1) > 0
    assert all(torch.isfinite(p).all() for p in agent.model.parameters())
    assert (
        len(
            eval_compare.evaluate_group(
                ("wide", path, "greedy"),
                factory=MockEnv,
                config=WIDE,
                seeds=[200000],
                temperature=1,
            )
        )
        == 1
    )


@pytest.mark.parametrize("term", [True, False])
def test_terminal_capital(term):
    class Captured(MockEnv):
        def step(self, action):
            obs = self.obs()
            obs["cities"][0, [1, 2, 3]] = [0, 0, 1]
            return obs, -1, term, not term, {}

    env = eval_compare.T1DiagnosticsEnv(Captured, {})
    env.reset(seed=57)
    events = env.step(0)[-1]["t1_diagnostics"]
    assert not events["enemy_city_sighted"] and not events["enemy_capital_sighted"]
    assert events["decisions"] == events["pass"] == 1


def test_gate(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert "obs_units_columns" not in relay.env_config(Civ6EraEnv, "medieval", "prince")
    assert (
        relay.env_config(Civ6EraEnv, "medieval", "prince", **WIDE)["obs_units_columns"]
        == 18
    )
    run_gate.main(
        [
            "--preset",
            "gate_g",
            "--arch",
            "v8",
            "--obs-units-columns",
            "18",
            "--obs-cities-columns",
            "20",
            "--rollout-temperature",
            "0.5",
            "--post-eval",
            "--dry-run",
        ]
    )
    lines = capsys.readouterr().out.splitlines()
    for module in ("ppo", "relay", "eval_compare"):
        cmds = [line.split() for line in lines if f"-m rl.{module} " in line]
        assert cmds
        for cmd in cmds:
            assert run_gate.option(cmd, "--obs-units-columns") == "18"
            assert ("--rollout-temperature" in cmd) == (module == "ppo")
