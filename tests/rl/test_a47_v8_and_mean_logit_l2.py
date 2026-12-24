"""A47 split target encoders and legal mean regularization."""

import hashlib
import json
import os
import sys
from types import SimpleNamespace

import pytest
import torch
from torch.distributions import Categorical

from rl import ppo, run_gate
from rl.models import build_policy


@pytest.mark.slow
@pytest.mark.skipif(os.getenv("A47_PROFILE") != "1", reason="isolated CUDA profile")
def test_profile(tmp_path):
    torch.cuda.reset_peak_memory_stats()
    ppo.train(
        out=tmp_path,
        arch="v8",
        workers=6,
        envs_per_worker=2,
        steps=512,
        updates=1,
        eval_seeds=1,
        eval_policy="greedy",
        amp=True,
        gamma_mode="turn",
        gamma=0.98,
        gae_lambda_mode="turn",
        gae_lambda=0.95,
        logit_mean_l2_coef=0.01,
        weight_decay=0.0001,
        entropy_coef=0.002,
        shaping_coef=0.05,
        lr=1e-4,
        lr_max=1.5e-4,
    )
    row = json.loads((tmp_path / "train.jsonl").read_text())
    checkpoint = torch.load(
        tmp_path / "latest.pt", map_location="cpu", weights_only=True
    )
    print(
        torch.cuda.get_device_name(),
        torch.cuda.is_bf16_supported(),
        checkpoint["iteration"],
        {
            k: row[k]
            for k in (
                "environment",
                "worker_torch",
                "cuda_peak_reserved",
                "cuda_peak_allocated",
                "rss_bytes",
                "logit_mean_l2_loss",
            )
        },
    )
    assert row["worker_torch"] == [False] * 6
    assert 0 < row["cuda_peak_reserved"] <= 80 * 2**20
    assert 0 < row["rss_bytes"] <= 2.6 * 2**30


@torch.random.fork_rng(devices=[])
def test_split_gradients_and_legacy_sizes():
    counts = [1179497, 1895977, 145115, 149211, 149211, 185115, 193307]
    for i, count in enumerate(counts, 1):
        assert sum(p.numel() for p in build_policy(f"v{i}").parameters()) == count
    torch.random.default_generator.manual_seed(47)
    model = build_policy("v8")
    assert sum(p.numel() for p in model.parameters()) == counts[-1] + 896
    x = {
        "global": torch.randn(1, 32),
        "tech_civic": torch.randn(1, 32),
        "local_map": torch.randn(1, 17, 17, 14),
        "action_mask": torch.ones(1, 96, dtype=torch.bool),
    }
    for name, n in (("units", 24), ("cities", 8)):
        x[name] = torch.randn(1, n, 16)
        x[name + "_mask"] = torch.ones(1, n, dtype=torch.bool)
    logits, value = model(x)
    for slot in range(1, 25):
        model.zero_grad(set_to_none=True)
        logits[0, slot].backward(retain_graph=True)
        active, inactive = (
            (model.context, model.ranged_context)
            if slot <= 6
            else (model.ranged_context, model.context)
        )
        assert active[0].weight.grad.abs().sum() > 0
        assert all(p.grad is None or not p.grad.any() for p in inactive.parameters())
        assert all(p.grad is None for p in model.critic.parameters())
    model.zero_grad(set_to_none=True)
    value.sum().backward()
    assert all(
        (p.grad is not None) == name.startswith("critic.")
        for name, p in model.named_parameters()
    )


def test_legal_offset_and_margins():
    mask = torch.tensor([[True, True, False], [True, True, True], [False] * 3])
    z = torch.tensor([[-2.0, 2.0, -1e9], [-3.0, 1.0, 2.0], [-1e9] * 3])
    assert ppo.legal_logit_mean_l2(z, mask) == 0
    shifted = (z + 5 * mask).requires_grad_()
    loss = ppo.legal_logit_mean_l2(shifted, mask)
    assert loss.item() == pytest.approx(50 / 3)
    loss.backward()
    assert (shifted.grad[mask] > 0).all()
    assert not shifted.grad[~mask].any()
    for row in range(2):
        grad = shifted.grad[row, mask[row]]
        assert (grad == grad[0]).all()


def test_update_matches_original_and_adds_only_mean_gradient():
    agent = ppo.PPO()
    mask = torch.tensor([[True, True, False]])
    z = torch.tensor([[1.0, 3.0, -1e9]], requires_grad=True)
    v = torch.tensor([[0.25]], requires_grad=True)
    action = torch.tensor([1])
    dist = Categorical(logits=z)
    old = dist.log_prob(action).detach()
    ratio = (dist.log_prob(action) - old).exp()
    original = (
        -torch.minimum(ratio, ratio.clamp(0.8, 1.2)).mean()
        + 0.5 * v.square().mean()
        - 0.01 * dist.entropy().mean()
    )
    dz, dv = torch.autograd.grad(original, (z, v))
    agent.forward = lambda x: (z, v)
    agent.optimize = lambda loss: loss.backward()
    for coef in (0.0, 0.01):
        z.grad = v.grad = None
        result = agent.update(
            {"action_mask": mask},
            [action, old, v.detach().flatten(), torch.ones(1), torch.zeros(1)],
            epochs=1,
            logit_mean_l2_coef=coef,
        )
        assert result == (original + coef * 4).item()
        assert agent.logit_mean_l2_loss == (4 if coef else 0)
        assert torch.equal(v.grad, dv)
        torch.testing.assert_close(
            z.grad, dz + mask * (2 * coef), rtol=0, atol=0 if not coef else 1e-7
        )


def test_checkpoint_and_resume(tmp_path):
    opts = {
        "out": tmp_path,
        "workers": 1,
        "updates": 1,
        "steps": 8,
        "arch": "v8",
        "eval_seeds": 1,
    }
    ppo.train(**opts, logit_mean_l2_coef=0.01)
    row = json.loads((tmp_path / "train.jsonl").read_text())
    assert row["worker_torch"] == [False]
    assert row["logit_mean_l2_coef"] == 0.01 and row["logit_mean_l2_loss"] > 0
    path = tmp_path / "latest.pt"
    agent = ppo.PPO()
    agent.restore(path)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    assert (
        saved["arch"] == agent.arch == "v8"
        and saved["iteration"] == agent.iteration == 1
    )
    torch.testing.assert_close(agent.model.state_dict(), saved["model"], rtol=0, atol=0)
    with pytest.raises(ValueError, match="matching logit_mean_l2_coef"):
        ppo.train(**opts, resume=True)
    gate = SimpleNamespace(
        bootstrap_on_truncation=None,
        entropy_coef=None,
        logit_l2_coef=0.0,
        logit_mean_l2_coef=0.005,
    )
    with pytest.raises(ValueError, match="matching logit_mean_l2_coef"):
        run_gate.configure_objective([], gate, [row])


@pytest.mark.parametrize("bad", [-1, float("inf"), float("nan")])
def test_invalid_coefficients(bad):
    with pytest.raises(ValueError, match="logit_mean_l2_coef"):
        ppo.train(logit_mean_l2_coef=bad)
    with pytest.raises(SystemExit):
        run_gate.main(
            ["--preset", "gate_g", "--dry-run", "--logit-mean-l2-coef", str(bad)]
        )


def test_gate_defaults_and_forwarding(tmp_path, monkeypatch, capsys):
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
    run_gate.main(
        [
            "--preset",
            "gate_g",
            "--dry-run",
            "--arch",
            "v8",
            "--logit-mean-l2-coef",
            "0.01",
        ]
    )
    commands = [
        line for line in capsys.readouterr().out.splitlines() if "-m rl.ppo " in line
    ]
    assert len(commands) == 6 and all(
        "--arch v8" in line and "--logit-mean-l2-coef 0.01" in line for line in commands
    )
