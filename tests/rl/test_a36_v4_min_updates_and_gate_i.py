"""A36 split public context, cumulative early stopping and emperor search bands."""

import hashlib
import json
import os
import sys

import pytest
import torch

from rl import run_gate as gate
from rl.models import build_policy
from rl.ppo import PPO, train
from sim.hexgrid import DIRS, hex_dist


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


def navigation(arch, seed, cities, updates):
    torch.random.default_generator.manual_seed(seed)
    model = build_policy(arch)
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    rng = torch.Generator().manual_seed(seed)
    disk = torch.tensor(
        [(r, c) for r in range(-8, 9) for c in range(-8, 9) if 4 <= hex_dist(r, c) <= 8]
    )

    def batch(n):
        x = observations(n, cities, 40 - cities)
        for key in ("cities", "units"):
            x[key].uniform_(0, 1, generator=rng)
        if cities > 1:
            # A public synthetic marker shared by the goal and some unit decoys.
            x["cities"][:, :, 0] = 0
            x["units"][:, :, 0] = torch.randint(
                2, (n, 40 - cities), generator=rng
            ).float()
        places = torch.rand(n, len(disk), generator=rng).topk(40).indices
        coords = disk[places]
        x["cities"][:, :, 4:6] = coords[:, :cities] / 16
        x["units"][:, :, 9:11] = coords[:, cities:] / 16
        goal = coords[:, 0]
        if cities > 1:
            idx = torch.randint(cities, (n,), generator=rng)
            x["cities"][torch.arange(n), idx, 0] = 1
            goal = coords[torch.arange(n), idx]
        delta = goal[:, None] - torch.tensor(DIRS)
        d = torch.cat((delta, delta.sum(-1, keepdim=True)), -1).abs().amax(-1)
        return model(x)[0][:, 1:7], d == d.amin(-1, keepdim=True)

    for _ in range(updates):
        logits, closer = batch(32)
        loss = (
            -logits.log_softmax(-1)
            .masked_fill(~closer, -torch.inf)
            .logsumexp(-1)
            .mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        logits, closer = batch(256)
        return (logits.softmax(1) * closer).sum(1).mean().item(), closer.gather(
            1, logits.argmax(1, keepdim=True)
        ).float().mean().item()


@pytest.fixture
def cpu():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(36)
            yield
    finally:
        torch.set_num_threads(threads)


@pytest.mark.parametrize("cities,units", [(1, 39), (8, 24)])
def test_mean_signal(cpu, cities, units):
    # Unit impulse isolates the city contribution from the learned encoders.
    context = torch.zeros(1, 6, cities + units, 1)
    valid = torch.ones(1, 1, cities + units, 1, dtype=torch.bool)
    context[0, 0, 0] = 1
    joint = build_policy("v3")._pool_context(context, valid, cities)
    split = build_policy("v4")._pool_context(context, valid, cities)
    assert joint[0][0, 0, 0].item() == pytest.approx(1 / (cities + units))
    assert split[0][0, 0, 0].item() == pytest.approx(1 / cities)
    assert not split[2].any() and not split[3].any()


@pytest.mark.parametrize("cities,updates", [(1, 10), (4, 20)])
def test_decoys(cpu, cities, updates):
    # One goal and 39 decoys at distinct positions, distances 4..8.
    # Score probability over all equally good moves, independently of greedy accuracy.
    for seed in (36, 37, 38):
        v3, v4 = [navigation(a, seed, cities, updates) for a in ("v3", "v4")]
        print(seed, v3, v4)
        assert v4[0] > v3[0] + 0.05
        if cities == 1:
            assert v4[1] >= 0.95


def test_rotation_and_order(cpu):
    m = build_policy("v4")
    assert sum(p.numel() for p in m.parameters()) <= 300000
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
        y[key + "_mask"] = mask.flip(1)
        y[key] = x[key].flip(1)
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


def test_resume_minimum(tmp_path):
    opts = {
        "out": tmp_path,
        "workers": 1,
        "steps": 8,
        "updates": 5,
        "eval_interval": 1,
        "eval_seeds": 1,
        "arch": "v4",
        "stop_best_fitness": -100,
    }
    train(**opts)
    log = tmp_path / "train.jsonl"
    rows = [json.loads(log.read_text())]
    assert gate.finished(rows, 5) and not gate.finished(rows, 5, 3)
    train(**opts, resume=True, min_stage_updates=3)
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert [r["stopped_on_gate_pass"] for r in rows] == [True, False, True]
    agent = PPO()
    agent.restore(tmp_path / "best_ppo.pt")
    assert agent.arch == "v4"


def test_dry_run(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "executable", "python")
    # A36 increases emperor budgets only. Normalize just the executable.
    for preset, digest in {
        "gate_f": "c9c968c5bddc5f1aeed44528647bbcf4fa7b355b0046c658782f8098910710e7",
        "gate_g": "9879befcffb9dbaf811ff31db37a21a2b096e935b2d68a4f829794d95bf022f1",
        "gate_h": "ab229fd229ffaea201666e417203681faefe4a857d171d89d92276bca97d839b",
        "gate_i": "414458fb12d931cb8f09db4f5681ce252773be35cdb60ad042f0c8781f615ad8",
    }.items():
        gate.main(["--preset", preset, "--dry-run"])
        assert hashlib.sha256(capsys.readouterr().out.encode()).hexdigest() == digest
    args = [
        "--preset",
        "gate_g",
        "--dry-run",
        "--stop-on-gate-pass",
        "--arch",
        "v4",
        "--min-stage-updates",
    ]
    gate.main(args + ["15"])
    cmds = [s for s in capsys.readouterr().out.splitlines() if " -m rl.ppo " in s]
    assert len(cmds) == 6
    assert all(
        "--min-stage-updates 15" in s
        and "--stop-best-fitness" in s
        and "--arch v4" in s
        for s in cmds
    )
    with pytest.raises(SystemExit):
        gate.main(args + ["-1"])


@pytest.mark.parametrize("n", [16, 32, 128])
def test_seed_ranges(n):
    end = 0
    for step in gate.gate_i(train_size=n, val_size=n)[:6]:
        args = step["args"]
        start = int(gate.option(args, "--seed-start"))
        budget = int(gate.option(args, "--max-seeds"))
        assert budget == (
            max(130 * n, 4200)
            if "--turns-before-capture" in args
            else max(30 * n, 1000)
        )
        assert start >= end
        end = start + budget
    with pytest.raises(ValueError, match="overlaps"):
        gate.gate_i(train_size=700)


@pytest.mark.skipif(os.getenv("A36_PROFILE") != "1", reason="isolated RTX 3050 profile")
def test_profile(tmp_path):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    train(
        out=tmp_path,
        arch="v4",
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
    assert 0 < row["cuda_peak_reserved"] <= 80 * 2**20 and 0 < row["rss_bytes"] <= 4e9
