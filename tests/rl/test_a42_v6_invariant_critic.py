"""A42 queue-invariant critic and rollout diagnostics."""

import hashlib
import json
import os
import sys

import numpy as np
import pytest
import torch

from rl import ppo, run_gate


@pytest.mark.skipif(os.getenv("A42_PROFILE") != "1", reason="isolated CUDA profile")
@pytest.mark.slow
def test_profile(tmp_path):
    torch.cuda.reset_peak_memory_stats()
    ppo.train(
        out=tmp_path,
        workers=6,
        envs_per_worker=2,
        steps=512,
        updates=1,
        eval_seeds=1,
        arch="v6",
        amp=True,
        gamma_mode="turn",
        gamma=0.98,
        shaping_coef=0.05,
        critic_warmup_updates=0,
        gae_lambda_mode="turn",
        gae_lambda=0.95,
        entropy_coef=0.002,
        lr=1e-4,
        lr_max=1.5e-4,
    )
    row = json.loads((tmp_path / "train.jsonl").read_text())
    assert row["rollout_v_turn_std"] is None and row["rollout_entropy"] > 0
    print(
        row["rollout_v_turn_std"],
        row["rollout_entropy"],
        row["parameters"],
        row["cuda_peak_allocated"],
        row["worker_torch"],
        row["cuda_peak_reserved"],
        row["rss_bytes"],
    )
    assert row["worker_torch"] == [False] * 6
    assert (
        0 < row["cuda_peak_reserved"] <= 70 * 2**20
        and 0 < row["rss_bytes"] <= 2.6 * 2**30
    )


def test_gate_defaults(tmp_path, monkeypatch, capsys):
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


def observations():
    x = {
        "global": torch.randn(4, 32),
        "tech_civic": torch.randn(4, 32),
        "local_map": torch.randn(4, 17, 17, 14),
        "action_mask": torch.ones(4, 96, dtype=torch.bool),
    }
    for key, n in (("cities", 8), ("units", 24)):
        x[key] = torch.randn(4, n, 16)
        x[key][:, :, 0] = 0
        x[key][:, 0, 0] = 1
        mask = torch.arange(n)[None, :] < torch.tensor([0, 2, n - 1, n])[:, None]
        x[key + "_mask"] = mask
        x[key][~mask] = torch.nan
    return x


@torch.random.fork_rng(devices=[])
@torch.no_grad()
def test_queue_invariance_and_actor_identity():
    torch.random.default_generator.manual_seed(42)
    old = ppo.PPO(arch="v5").model
    torch.random.default_generator.manual_seed(42)
    new = ppo.PPO(arch="v6").model
    x = observations()
    a, v = old(x)
    b, w = new(x)
    assert torch.equal(a, b)
    assert torch.isfinite(w).all()
    for change in ("map", "order", "active", "offset"):
        y = {k: t.clone() for k, t in x.items()}
        if change == "map":
            y["local_map"].normal_()
        for key, i in (("cities", 4), ("units", 9)):
            if change == "order":
                perm = torch.randperm(x[key].size(1))
                for k in (key, key + "_mask"):
                    y[k] = x[k][:, perm]
            elif change == "active":
                y[key][:, :2, 0] = torch.tensor([0.0, 1.0])
            elif change == "offset":
                y[key][..., i : i + 2] += torch.tensor([0.25, -0.125])
        c, z = old(y)
        d, u = new(y)
        assert torch.equal(c, d)
        torch.testing.assert_close(w, u, atol=1e-5, rtol=0)
        assert (v - z).abs().max() > 1e-5


@torch.random.fork_rng(devices=[])
def test_gradient_isolation():
    torch.random.default_generator.manual_seed(42)
    agent = ppo.PPO(arch="v6", weight_decay=1e-4)
    x = observations()
    model = agent.model
    logits, v = model(x)
    logits.sum().backward()
    assert all(p.grad is None for p in model.critic.parameters())
    model.zero_grad(set_to_none=True)
    v.sum().backward()
    assert all(
        p.grad is None
        for k, p in model.named_parameters()
        if not k.startswith("critic.")
    )
    actions = torch.zeros(4, dtype=torch.long)
    old = logits.detach().log_softmax(-1)[:, 0]
    base = v.detach()[:, 0]
    targets = [actions, old, base, torch.ones(4), base + 1]
    agent.update(x, targets, epochs=1)
    before = {k: p.detach().clone() for k, p in model.named_parameters()}
    agent.update(x, targets, epochs=1, critic_warmup=True)
    for k, p in model.named_parameters():
        if k.startswith("critic."):
            assert p.grad is not None and p.grad.isfinite().all()
            assert not torch.equal(before[k], p)
        else:
            assert p.grad is None
            assert torch.equal(before[k], p)


@pytest.mark.parametrize("arch", ["v1", "v2", "v3", "v4", "v5", "v6"])
def test_roundtrip(arch, tmp_path):
    x = observations()
    for t in x.values():
        if t.is_floating_point():
            t.nan_to_num_()
    agent = ppo.PPO(arch=arch)
    expected = agent.forward(x)
    path = tmp_path / "checkpoint.pt"
    agent.save(path)
    restored = ppo.PPO()
    restored.restore(path)
    assert restored.arch == arch
    for a, b in zip(expected, restored.forward(x)):
        assert a.isfinite().all() and torch.equal(a, b)


def test_turn_boundaries():
    turns = np.array([[0, 0], [0, 0], [0, 0], [0, 1]])
    values = np.array([[1, 7], [3, 7], [10, 7], [16, 55]])
    done = np.zeros_like(turns, dtype=bool)
    done[1, 0] = True
    assert ppo.rollout_v_turn_std(turns, values, done) == pytest.approx((1 + 3 + 0) / 3)
    assert ppo.rollout_v_turn_std(turns, values, np.ones_like(done)) is None


def test_collect_diagnostics():
    agent = ppo.PPO(arch="v6")
    x = observations()
    obs = {k: t.numpy() for k, t in x.items()}

    class Env:
        def step(self, actions):
            obs["local_map"] = -obs["local_map"]
            return obs, np.zeros(4), np.zeros(4, bool), np.zeros(4, bool), [{}] * 4

    _, batch, _, _ = agent.collect(Env(), obs, steps=3, mode="sparse")
    logits, _ = agent.forward(batch)
    expected = torch.distributions.Categorical(logits=logits).entropy().mean().item()
    assert agent.rollout_entropy == pytest.approx(expected)
    assert agent.rollout_v_turn_std == pytest.approx(0, abs=1e-5)
