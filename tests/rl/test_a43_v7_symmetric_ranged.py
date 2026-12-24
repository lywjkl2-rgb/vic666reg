"""A43 symmetric ranged context."""

import hashlib
import json
import os
import sys

import pytest
import torch

from rl import ppo, run_gate
from rl.models import build_policy
from sim.hexgrid import RANGED_OFFSETS


@pytest.mark.skipif(os.getenv("A43_PROFILE") != "1", reason="isolated CUDA profile")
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
        arch="v7",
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
        0 < row["cuda_peak_reserved"] <= 75 * 2**20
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
def test_queue_invariance_and_non_ranged_identity():
    torch.random.default_generator.manual_seed(42)

    old = build_policy("v6")
    torch.random.default_generator.manual_seed(42)
    new = build_policy("v7")
    assert (
        sum(p.numel() for p in new.parameters())
        - sum(p.numel() for p in old.parameters())
        == 8192
    )
    x = observations()
    a, v = old(x)
    b, w = new(x)
    assert torch.equal(a[:, :7], b[:, :7]) and torch.equal(a[:, 25:], b[:, 25:])
    assert torch.equal(v, w) and torch.isfinite(b).all()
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
        torch.testing.assert_close(w, new(y)[1], atol=1e-5, rtol=0)


@torch.random.fork_rng(devices=[])
@torch.no_grad()
@pytest.mark.parametrize(("key", "start"), [("units", 9), ("cities", 4)])
def test_target_context(key, start):
    torch.random.default_generator.manual_seed(43)
    model = build_policy("v7")
    targets = torch.tensor(RANGED_OFFSETS, dtype=torch.float32)
    torch.testing.assert_close(model.ranged_offsets, targets)
    assert "ranged_offsets" not in model.state_dict()
    assert torch.equal(model.directions, targets[:6])
    x = observations()
    for t in x.values():
        t.zero_()
    x["action_mask"].fill_(True)
    x[key + "_mask"][:, 0] = True
    # Rotating a single entity on uniform terrain permutes the aligned scores.
    x[key][:, 0, start : start + 2] = targets[[0, 1, 6, 8]] / 16
    scores = model(x)[0][:, 7:25]
    for i, j, k in ((0, 0, 1), (2, 6, 8)):
        torch.testing.assert_close(scores[i, j], scores[i + 1, k])
        assert abs(scores[i, j] - scores[i + 1, j]) > 1e-6

    # Same radius outside the patch keeps the v6 trunk and local features fixed.
    x[key][:, 0, start : start + 2] = (
        torch.tensor([[9, 0], [-9, 0], [0, 9], [0, -9]]) / 16
    )
    legacy = build_policy("v6")(x)[0][:, 7:25]
    assert torch.equal(legacy, legacy[:1].expand_as(legacy))
    scores = model(x)[0][:, 7:25]
    for ring in (scores[:, :6], scores[:, 6:]):
        assert (ring[0] - ring[1]).abs().max() > 1e-6


@pytest.mark.parametrize("actions", [slice(1, 7), slice(7, 25)])
def test_shared_context_gradient(actions):
    model = build_policy("v7")
    model(observations())[0][:, actions].sum().backward()
    for p in model.context.parameters():
        assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0


@torch.random.fork_rng(devices=[])
def test_gradient_isolation():
    torch.random.default_generator.manual_seed(42)
    agent = ppo.PPO(arch="v7", weight_decay=1e-4)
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


@pytest.mark.parametrize("arch", ["v1", "v2", "v3", "v4", "v5", "v6", "v7"])
def test_roundtrip(arch, tmp_path):
    x = observations()
    for t in x.values():
        if t.is_floating_point():
            t.nan_to_num_()
    agent = ppo.PPO(arch=arch)
    expected = agent.forward(x)
    # Optional comparison against the unmodified main module on PYTHONPATH.
    if arch != "v7" and os.getenv("A43_BASELINE") == "1":
        import a43_baseline

        torch.random.default_generator.manual_seed(43)
        reference = a43_baseline.build_policy(arch)
        torch.random.default_generator.manual_seed(43)
        candidate = build_policy(arch)
        state = candidate.state_dict()
        assert state.keys() == reference.state_dict().keys()
        for name, t in reference.state_dict().items():
            assert torch.equal(t, state[name])
        for a, b in zip(reference(x), candidate(x)):
            assert torch.equal(a, b)
    path = tmp_path / "checkpoint.pt"
    agent.save(path)
    restored = ppo.PPO()
    restored.restore(path)
    assert restored.arch == arch
    for a, b in zip(expected, restored.forward(x)):
        assert a.isfinite().all() and torch.equal(a, b)


@torch.no_grad()
def test_chunked_ranged_matches_all_offsets(monkeypatch):
    model = build_policy("v7")
    x = observations()
    actual = model(x)[0][:, 7:25]

    def all_targets(local, move_pooled, *entities):
        pooled = model._target_context(model.ranged_offsets, *entities)
        return model.ranged(torch.cat((local, *pooled), -1))

    monkeypatch.setattr(model, "_ranged_logits", all_targets)
    torch.testing.assert_close(actual, model(x)[0][:, 7:25], rtol=0, atol=1e-6)
