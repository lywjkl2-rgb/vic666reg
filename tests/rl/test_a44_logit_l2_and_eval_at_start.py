"""A44 legal-logit regularization, frozen rollout statistics and u0 selection."""

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.distributions import Categorical

from rl import ppo, run_gate


def test_update_and_offset():
    mask = torch.tensor([[True, True, False], [False, True, False]])
    action = torch.tensor([0, 1])
    old = torch.tensor([-0.7, 0.0])
    base = torch.zeros(2)
    adv = torch.tensor([0.4, -0.1])
    ret = torch.tensor([0.2, -0.1])

    def gradients(coef):
        actor = torch.full((2, 3), 5.0, requires_grad=True)
        critic = torch.full((2,), 0.05, requires_grad=True)
        logits = actor.masked_fill(~mask, -1e9)
        if coef is None:
            dist = Categorical(logits=logits)
            ratio = (dist.log_prob(action) - old).exp()
            policy = -torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2)).mean()
            clipped = base + (critic - base).clamp(-0.2, 0.2)
            value = torch.maximum(
                (critic - ret).square(), (clipped - ret).square()
            ).mean()
            loss = policy + 0.5 * value - 0.01 * dist.entropy().mean()
            loss.backward()
            return loss.item(), actor.grad, critic.grad
        agent = ppo.PPO()
        agent.forward = lambda x: (logits[x["id"]], critic[x["id"], None])
        agent.optimize = lambda loss: loss.backward()
        result = agent.update(
            {"action_mask": mask, "id": torch.arange(2)},
            [action, old, base, adv, ret],
            epochs=1,
            logit_l2_coef=coef,
        )
        assert agent.logit_l2_loss == (25 if coef else 0)
        return result, actor.grad, critic.grad

    original = gradients(None)
    baseline = gradients(0)
    torch.testing.assert_close(baseline, original, rtol=0, atol=0)
    loss, actor, critic = gradients(0.001)
    assert loss == pytest.approx(original[0] + 0.025)
    assert torch.equal(critic, original[2])
    torch.testing.assert_close(
        actor - original[1], torch.tensor([[0.0025, 0.0025, 0], [0, 0.005, 0]])
    )
    assert (
        ppo.legal_logit_l2(
            torch.full((1, 3), -1e9), torch.zeros((1, 3), dtype=torch.bool)
        ).item()
        == 0
    )


def test_initial_selection(tmp_path, monkeypatch):
    init = ppo.PPO(arch="v7")
    init.iteration = 9
    path = tmp_path / "init.pt"
    init.save(path)
    calls = []

    def evaluate(self, factory, config, seeds, **kwargs):
        calls.append(self.iteration)
        assert seeds == 3 and kwargs["greedy"] and kwargs["pool"] is not None
        return (0.75 if self.iteration == 0 else 0.25), np.zeros(4)

    monkeypatch.setattr(ppo.PPO, "evaluate", evaluate)
    opts = {
        "out": tmp_path,
        "arch": "v7",
        "workers": 6,
        "steps": 8,
        "eval_policy": "greedy",
        "eval_seeds": 3,
        "eval_at_start": True,
        "eval_interval": 2,
        "logit_l2_coef": 0.001,
        "critic_warmup_updates": 1,
    }
    ppo.train(
        **opts, updates=6, init_weights=path, min_stage_updates=3, stop_best_fitness=0.5
    )
    assert calls == [0, 2, 4]
    rows = [
        json.loads(line) for line in (tmp_path / "train.jsonl").read_text().splitlines()
    ]
    assert [row["stopped_on_gate_pass"] for row in rows] == [False, False, False, True]
    assert all(
        row["best_iteration"] == 0
        and row["best_ppo_fitness"] == row["initial_ppo_fitness"] == 0.75
        and row["worker_torch"] == [False] * 6
        for row in rows
    )
    assert rows[0]["logit_l2_loss"] == 0 < rows[1]["logit_l2_loss"]
    best = torch.load(tmp_path / "best_ppo.pt", map_location="cpu", weights_only=True)
    assert best["iteration"] == 0
    torch.testing.assert_close(best["model"], init.model.state_dict(), rtol=0, atol=0)
    ppo.train(**opts, updates=1, resume=True)
    assert calls == [0, 2, 4, 5]


def test_rollout_diagnostics():
    agent = ppo.PPO()
    mask = np.zeros((3, 96), bool)
    mask[0, [0, 1, 2, 7, 28]] = True
    mask[1, [0, 1]] = True
    mask[2, :] = True
    obs = {"action_mask": mask, "global": np.zeros((3, 32), np.float32)}
    obs["global"][:2, 16] = 1
    logits = torch.full((3, 96), -1e9)
    logits[0, [0, 1, 2, 7, 28]] = torch.tensor([1.0, 4.0, 2.0, -1.0, -2.0])
    logits[1, [0, 1]] = torch.tensor([3.0, 9.0])
    logits[2, :] = 100
    calls = []

    def forward(x):
        calls.append(1)
        return logits, torch.zeros(3, 1)

    agent.forward = forward

    class Env:
        def step(self, actions):
            return obs, np.zeros(3), np.zeros(3, bool), np.zeros(3, bool), [{}] * 3

    state = torch.get_rng_state()
    expected = torch.cat([Categorical(logits=logits).sample() for _ in range(2)])
    after = torch.get_rng_state()
    torch.set_rng_state(state)
    _, _, targets, _ = agent.collect(Env(), obs, steps=2, mode="sparse")
    assert len(calls) == 3 and torch.equal(targets[0], expected)
    assert torch.equal(torch.get_rng_state(), after)
    assert agent.rollout_logits == {
        "rollout_logit_mean_p": 2,
        "rollout_logit_mean_f": -2,
        "rollout_logit_mean_m": 5,
        "rollout_logit_mean_r": -1,
        "rollout_logit_maxr_minus_maxm": -5,
    }
    obs["global"][:] = 0
    assert set(ppo.rollout_logit_stats(obs, logits[:, :29].numpy()).values()) == {None}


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


def test_gate_forwarding(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    run_gate.main(
        [
            "--preset",
            "gate_g",
            "--dry-run",
            "--logit-l2-coef",
            "0.001",
            "--eval-at-start",
        ]
    )
    commands = [
        line for line in capsys.readouterr().out.splitlines() if "-m rl.ppo " in line
    ]
    assert commands and all(
        "--logit-l2-coef 0.001" in line and line.count("--eval-at-start") == 1
        for line in commands
    )


@pytest.mark.slow
@pytest.mark.skipif(
    os.getenv("A44_PROBE") != "1",
    reason="requires local GPU-32 and A44 smoke artifacts",
)
@torch.inference_mode()
def test_fixed_k8_probe():
    """Compare all three trained policies on the same greedy u0 public states."""
    from sim.env import Civ6EraEnv

    root = Path("runs")
    agent = ppo.PPO(arch="v7")
    agent.restore(
        root / "g20_s128_v32_k4_a43_r34_v7_turn_glam/best_ppo.pt", weights_only=True
    )
    pool = ppo.load_pool(root / "g20_s128_v32_va_cd_k8.jsonl", "medieval", "prince")
    cfg = ppo.with_layouts(
        ppo.env_config(Civ6EraEnv, "medieval", "prince"),
        "nearest_14_10",
        "cap_reserve_1",
    )
    factory = ppo.partial(ppo.validation_relay, factory=Civ6EraEnv, pool=pool, limit=16)
    states = []

    def capture(model, args):
        x = args[0]
        unit = x["global"][:, 16] > 0.5
        if unit.any():
            states.append({k: v[unit] for k, v in x.items()})

    hook = agent.model.register_forward_pre_hook(capture)
    fitness, _ = agent.evaluate(factory, cfg, 32)
    hook.remove()
    batch = {k: torch.cat([x[k] for x in states]) for k in states[0]}
    obs = {k: batch[k].numpy() for k in ("global", "action_mask")}
    print("u0", fitness, "decisions", len(obs["global"]))
    for coef in (None, "0", "0.0005", "0.001"):
        if coef is not None:
            path = root / f"a44_smoke_{coef}"
            rows = [
                json.loads(line)
                for line in (path / "train.jsonl").read_text().splitlines()
            ]
            assert len(rows) == 5 and all(
                row["logit_l2_coef"] == float(coef)
                and row["worker_torch"] == [False] * 6
                for row in rows
            )
            agent.restore(path / "latest.pt", weights_only=True)
        logits = torch.cat(
            [
                agent.forward({k: v[i : i + 64] for k, v in batch.items()})[0][:, :29]
                for i in range(0, len(obs["global"]), 64)
            ]
        )
        stats = ppo.rollout_logit_stats(obs, logits.numpy())
        m, r, f = (stats["rollout_logit_mean_" + key] for key in "mrf")
        assert np.isfinite([m, r, f]).all()
        print(coef, m, r, f, m - r, m - f)
