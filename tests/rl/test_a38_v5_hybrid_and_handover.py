"""A38 active-slot readout and PPO checkpoint handover."""

import hashlib
import itertools
import json
import os
import sys
from pathlib import Path

import pytest
import torch

from rl import run_gate as gate
from rl.models import build_policy
from rl.ppo import PPO, train


def observations(n, cities=8, units=24):
    return dict(
        local_map=torch.zeros(n, 17, 17, 14),
        cities=torch.zeros(n, cities, 16),
        units=torch.zeros(n, units, 16),
        cities_mask=torch.ones(n, cities, dtype=torch.bool),
        units_mask=torch.ones(n, units, dtype=torch.bool),
        action_mask=torch.ones(n, 96, dtype=torch.bool),
        tech_civic=torch.zeros(n, 32),
        **{"global": torch.zeros(n, 32)},
    )


@torch.random.fork_rng(devices=[])
def test_rotation_and_budget():
    torch.random.default_generator.manual_seed(38)
    m = build_policy("v5")
    assert sum(p.numel() for p in m.parameters()) <= 200000
    x = observations(4)
    x["local_map"].normal_()
    y = {k: v.clone() for k, v in x.items()}
    for key, i in (("cities", 4), ("units", 9)):
        mask = x[key + "_mask"]
        mask[0] = False
        mask[1, 2:] = False
        x[key].normal_()
        x[key][..., i : i + 2] = torch.randint(-8, 9, x[key][..., i : i + 2].shape) / 16
        x[key][~mask] = torch.nan
        y[key + "_mask"] = mask
        y[key] = x[key].clone()
        r, c = y[key][..., i : i + 2].unbind(-1)
        y[key][..., i : i + 2] = torch.stack((-c, r + c), -1)
    for r in range(-8, 9):
        for c in range(-8, 9):
            if abs(r + c) <= 8:
                y["local_map"][:, 8 - c, 8 + r + c] = x["local_map"][:, 8 + r, 8 + c]
    a, v = m(x)
    b, w = m(y)
    expected = a.clone()
    for start, end, shift in ((1, 7, 1), (7, 13, 1), (13, 25, 2)):
        expected[:, start:end] = a[:, start:end].roll(shift, 1)
    print("rotation", (expected - b).abs().max().item(), (v - w).abs().max().item())
    assert (expected - b).abs().max() < 1e-5 and (v - w).abs().max() < 1e-5
    (a.mean() + v.mean()).backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters())


@pytest.mark.skipif(os.getenv("A38_PROFILE") != "1", reason="isolated RTX 3050 profile")
def test_profile(tmp_path):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    train(
        out=tmp_path,
        arch="v5",
        workers=6,
        envs_per_worker=2,
        steps=512,
        updates=1,
        eval_seeds=1,
        amp=True,
        bootstrap_on_truncation=False,
        entropy_coef=0.001,
    )
    row = json.loads((tmp_path / "train.jsonl").read_text())
    print(row["worker_torch"], row["cuda_peak_reserved"], row["rss_bytes"])
    assert row["worker_torch"] == [False] * 6
    assert 0 < row["cuda_peak_reserved"] <= 60 * 2**20 and 0 < row["rss_bytes"] <= 4e9


@torch.no_grad()
def test_active_unit_ranged_readout():
    # Route just the first unit summary channel through the shared trunk.
    # Fixed background biases keep LayerNorm from undoing mean dilution.
    v5 = build_policy("v5")
    for p in v5.parameters():
        p.zero_()
    v5.units[0].weight[0, 0] = 1
    v5.trunk[0].weight[0, -3 * 24] = 1
    v5.trunk[0].bias[1::2] = 1
    v5.trunk[0].bias[2::2] = -1
    v5.trunk[1].weight.fill_(1)
    v5.trunk[3].weight[0, 0] = 2
    v5.ranged[0].weight[0, -128] = 2
    v5.ranged[2].weight[0, 0] = 2
    v4 = build_policy("v4")
    v4.load_state_dict(v5.state_dict(), strict=True)
    x = observations(2)
    x["units"][1, 0, 0] = 1

    def delta(model):
        logits = model(x)[0][:, 7:25]
        return logits[1] - logits[0]

    active, mean = delta(v5), delta(v4)
    print("ranged delta", active.min().item(), mean.max().item())
    assert (active > 1).all() and (mean.abs() < 0.05).all()
    assert (active > 20 * mean.abs()).all()


def test_hybrid_pool():
    model = build_policy("v5")
    assert model.pooled_width == 128
    context = torch.tensor([1.0, 3.0, 5.0, 9.0, 99.0]).view(1, 1, 5, 1)
    valid = context != 99
    assert [t.item() for t in model._pool_context(context, valid, 2)] == [2, 3, 7, 9]
    assert torch.equal(
        model._summary(context[:, 0], valid[:, 0, :, 0]), context[:, 0, 0]
    )


@pytest.mark.parametrize("arch", ["v1", "v2", "v3", "v4", "v5"])
def test_checkpoint(tmp_path, arch):
    original = PPO(arch=arch)
    path = tmp_path / "latest.pt"
    original.save(path)
    restored = PPO(arch="v5" if arch != "v5" else "v1")
    restored.restore(path)
    assert restored.arch == arch
    torch.testing.assert_close(
        restored.model.state_dict(), original.model.state_dict(), atol=0, rtol=0
    )


def test_default_hashes(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "executable", "python")
    for preset, digest in {
        "gate_f": "c9c968c5bddc5f1aeed44528647bbcf4fa7b355b0046c658782f8098910710e7",
        "gate_g": "9879befcffb9dbaf811ff31db37a21a2b096e935b2d68a4f829794d95bf022f1",
        "gate_h": "ab229fd229ffaea201666e417203681faefe4a857d171d89d92276bca97d839b",
        "gate_i": "414458fb12d931cb8f09db4f5681ce252773be35cdb60ad042f0c8781f615ad8",
    }.items():
        for flags in ([], ["--handover-weights", "best"]):
            gate.main(["--preset", preset, "--dry-run", *flags])
            assert (
                hashlib.sha256(capsys.readouterr().out.encode()).hexdigest() == digest
            )
        gate.main(["--preset", preset, "--dry-run", "--handover-weights", "latest"])
        commands = [
            line.split()
            for line in capsys.readouterr().out.splitlines()
            if " -m rl.ppo " in line
        ]
        if preset == "gate_f":
            assert (
                gate.option(commands[0], "--init-weights")
                == "runs/c15_hp75/best_ppo.pt"
            )
        for prior, current in itertools.pairwise(commands):
            expected = Path(gate.option(prior, "--out")) / "latest.pt"
            assert Path(gate.option(current, "--init-weights")) == expected


def test_latest(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    def commands(*extra):
        gate.main(
            [
                "--preset",
                "gate_g",
                "--train-size",
                "128",
                "--val-size",
                "32",
                "--run-tag",
                "a38_r30_v5",
                "--steps",
                "512",
                "--updates",
                "70",
                "--obs-units-layout",
                "nearest_14_10",
                "--obs-cities-layout",
                "cap_reserve_1",
                "--no-bootstrap-on-truncation",
                "--shaping-coef",
                "0.05",
                "--weight-decay",
                "0.0001",
                "--eval-policy",
                "greedy",
                "--stop-on-gate-pass",
                "--arch",
                "v5",
                "--sil-coef",
                "0",
                "--critic-warmup-updates",
                "3",
                "--min-stage-updates",
                "15",
                "--handover-weights",
                "latest",
                "--entropy-coef",
                "0.001",
                "--lr",
                "2e-4",
                "--lr-max",
                "2e-4",
                "--dry-run",
            ]
            + list(extra)
        )
        return [
            s.split()
            for s in capsys.readouterr().out.splitlines()
            if " -m rl.ppo " in s
        ]

    cmds = commands("--init-weights", "external/best_ppo.pt")
    assert len(cmds) == 6
    source = "external/best_ppo.pt"
    for args in cmds:
        assert Path(gate.option(args, "--init-weights")) == Path(source)
        assert gate.option(args, "--arch") == "v5"
        assert gate.option(args, "--min-stage-updates") == "15"
        assert gate.option(args, "--critic-warmup-updates") == "3"
        assert "--handover-weights" not in args
        source = gate.option(args, "--out") + "/latest.pt"
    k4 = Path(gate.option(cmds[2], "--out"))
    k4.mkdir(parents=True)
    (k4 / "best_ppo.pt").touch()
    start = ["--start-from-step", "g20_k8"]
    with pytest.raises(ValueError, match="latest.pt"):
        commands(*start)
    (k4 / "latest.pt").touch()
    assert commands(*start) == cmds[3:]
    external = Path("external.pt")
    external.touch()
    override = commands(*start, "--init-weights", str(external))
    assert gate.option(override[0], "--init-weights") == str(external)
    assert override[1:] == cmds[4:]
