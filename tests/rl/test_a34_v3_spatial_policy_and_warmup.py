"""A34 public axial geometry, sparse navigation and opt-in training controls."""

import json
import os

import pytest
import torch
from torch.distributions import Categorical

from rl import run_gate
from rl.models import build_policy
from rl.ppo import PPO, train
from rl.sil import sil_loss
from sim.hexgrid import DIRS, hex_dist


@pytest.fixture(autouse=True)
def cpu_seed():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(34)
        yield
    torch.set_num_threads(threads)


def obs(n):
    return dict(
        local_map=torch.zeros(n, 17, 17, 14),
        cities=torch.zeros(n, 8, 16),
        units=torch.zeros(n, 24, 16),
        cities_mask=torch.zeros(n, 8, dtype=torch.bool),
        units_mask=torch.zeros(n, 24, dtype=torch.bool),
        action_mask=torch.ones(n, 96, dtype=torch.bool),
        tech_civic=torch.zeros(n, 32),
        **{"global": torch.zeros(n, 32)},
    )


def test_rotation():
    model = build_policy("v3")
    x = obs(4)
    x["local_map"].normal_()
    y = {k: v.clone() for k, v in x.items()}
    for key, i in (("cities", 4), ("units", 9)):
        valid = x[key + "_mask"]
        valid[1:, :5] = True
        x[key].normal_()
        x[key][:, :5, i : i + 2] = (
            torch.tensor([[0, 1], [2, -1], [0, 40], [-6, 3], [8, 8]]) / 16
        )
        x[key][~valid] = torch.nan
        y[key + "_mask"] = valid
        y[key] = x[key].clone()
        r, c = x[key][..., i : i + 2].unbind(-1)
        y[key][..., i : i + 2] = torch.stack((-c, r + c), -1)
    for r in range(-8, 9):
        for c in range(-8, 9):
            if abs(r + c) <= 8:
                y["local_map"][:, 8 - c, 8 + r + c] = x["local_map"][:, 8 + r, 8 + c]
    a, v = model(x)
    b, w = model(y)
    for start, end, shift in ((1, 7, 1), (7, 13, 1), (13, 25, 2)):
        assert (a[:, start:end].roll(shift, 1) - b[:, start:end]).abs().max() < 1e-5
    torch.testing.assert_close(v, w)
    assert a[:, 1:7].std(1).min() > 0
    (a.mean() + v.mean()).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize("key,start", [("cities", 4), ("units", 9)])
def test_scatter(key, start):
    model = build_policy("v3")
    x = obs(1)
    x[key + "_mask"][:, :4] = True
    x[key][0, :5, start : start + 2] = (
        torch.tensor([[0, 1], [0, 1], [8, -8], [0, 40], [0, -1]]) / 16
    )
    grid, emb, _, _ = model._entities(
        x[key], x[key + "_mask"], start, getattr(model, key)
    )
    assert torch.equal(grid[0, 145], emb[0, 0] + emb[0, 1])
    assert torch.equal(grid[0, 272], emb[0, 2])
    assert grid.any(-1).sum() == 2
    x[key + "_mask"][:, :3] = False
    assert model(x)[0][0, 1:7].std() > 1e-6


def navigate(arch):
    # A single public city. Only exact arrival pays +1.
    dirs = torch.tensor(DIRS)
    rings = [
        [(r, c) for r in range(-8, 9) for c in range(-8, 9) if hex_dist(r, c) == d]
        for d in range(1, 9)
    ]
    goals = torch.tensor([goal for ring in rings for goal in ring])
    torch.random.default_generator.manual_seed(34)
    model = build_policy(arch)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.004)

    def logits(delta):
        x = obs(len(delta))
        x["cities_mask"][:, 0] = True
        x["cities"][:, 0, 4:6] = delta / 16
        return model(x)[0][:, 1:7]

    @torch.no_grad()
    def success():
        # Cache the greedy policy on the whole disk. Leaving the arena ends an episode.
        table = torch.zeros(19, 19, 2, dtype=torch.long)
        table[goals[:, 0] + 9, goals[:, 1] + 9] = dirs[logits(goals).argmax(1)]
        delta = goals
        for _ in range(8):
            delta = delta - table[delta[:, 0] + 9, delta[:, 1] + 9]
        return delta.eq(0).all(1).float().mean().item()

    initial = success()
    # Short sparse training episodes test generalization beyond three tiles.
    generator = torch.Generator().manual_seed(34)
    for _ in range(5):
        delta = torch.cat(
            [
                torch.tensor(ring)[torch.randint(len(ring), (4,), generator=generator)]
                for ring in rings
            ]
        )
        logp = 0
        reached = torch.zeros(len(delta), dtype=torch.bool)
        for _ in range(3):
            dist = Categorical(logits=logits(delta))
            action = dist.sample()
            logp = logp + dist.log_prob(action) * (~reached)
            delta = delta - dirs[action]
            reached = reached | delta.eq(0).all(1)
        loss = -(logp * reached).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return initial, success()


def test_sparse_navigation():
    v2 = navigate("v2")
    v3 = navigate("v3")
    print("arrival", v2, v3)
    assert v3[1] >= 0.95 and v3[1] - v2[1] > 0.5 and v3[1] > v3[0]


@pytest.mark.parametrize("arch", ["v1", "v2", "v3"])
def test_checkpoint(tmp_path, arch):
    agent = PPO(arch=arch)
    x = obs(2)
    x["local_map"].normal_()
    x["action_mask"][:, 5] = False
    expected = agent.forward(x)
    agent.save(tmp_path / "policy.pt")
    loaded = PPO()
    loaded.restore(tmp_path / "policy.pt")
    assert loaded.arch == arch
    assert (expected[0][:, 5] == -1e9).all()
    for a, b in zip(expected, loaded.forward(x)):
        assert torch.equal(a, b)


def test_warmup(tmp_path, monkeypatch):
    original = PPO.update
    changes = []

    def track(self, *args, **kwargs):
        before = {k: v.detach().clone() for k, v in self.model.named_parameters()}
        result = original(self, *args, **kwargs)
        changes.append(
            {
                k
                for k, v in self.model.named_parameters()
                if not torch.equal(before[k], v)
            }
        )
        return result

    monkeypatch.setattr(PPO, "update", track)
    train(
        out=tmp_path,
        workers=1,
        steps=32,
        updates=3,
        eval_seeds=1,
        arch="v3",
        critic_warmup_updates=2,
        weight_decay=0.01,
        sil_coef=0.02,
        sil_max_adv=0.3,
    )
    rows = [
        json.loads(line) for line in (tmp_path / "train.jsonl").read_text().splitlines()
    ]
    assert [r["critic_warmup"] for r in rows] == [True, True, False]
    assert changes[0] == changes[1] == {"critic.weight", "critic.bias"}
    assert "actor.weight" in changes[2]
    assert all(not r["kl_stopped"] and r["sil_loss"] == 0 for r in rows[:2])


def test_sil():
    logits = torch.zeros(3, 2, requires_grad=True)
    v = torch.zeros(3, requires_grad=True)
    actions = torch.zeros(3, dtype=torch.long)
    returns = torch.tensor([-1.0, 0.1, 1.15])
    adv = returns.clamp_min(0)
    original = (torch.tensor(2.0).log() * adv + 0.5 * adv.square()).mean()
    assert torch.equal(sil_loss(logits, v, actions, returns), original)
    sil_loss(logits, v, actions, returns, sil_max_adv=0.3).backward()
    torch.testing.assert_close(logits.grad[:, 0], torch.tensor([0.0, -0.1, -0.3]) / 6)
    torch.testing.assert_close(v.grad, torch.tensor([0.0, -0.1, 0.0]) / 3)


@pytest.mark.parametrize(
    "key,value",
    [
        ("critic_warmup_updates", -1),
        ("critic_warmup_updates", 1.5),
        ("sil_max_adv", 0),
        ("sil_max_adv", -1),
        ("sil_max_adv", float("nan")),
        ("sil_max_adv", float("inf")),
    ],
)
def test_invalid(key, value):
    with pytest.raises(ValueError, match=key):
        train(**{key: value})
    with pytest.raises(SystemExit):
        run_gate.main(
            [
                "--preset",
                "gate_g",
                "--dry-run",
                "--" + key.replace("_", "-"),
                str(value),
            ]
        )


def test_gate(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    run_gate.main(
        [
            "--preset",
            "gate_g",
            "--arch",
            "v3",
            "--critic-warmup-updates",
            "2",
            "--sil-max-adv",
            "0.3",
            "--dry-run",
        ]
    )
    commands = [s for s in capsys.readouterr().out.splitlines() if " -m rl.ppo " in s]
    assert commands
    for cmd in commands:
        for flag in ("--arch v3", "--critic-warmup-updates 2", "--sil-max-adv 0.3"):
            assert flag in cmd


@pytest.mark.skipif(os.getenv("A34_PROFILE") != "1", reason="opt-in RTX 3050 profile")
@pytest.mark.parametrize("arch", ["v2", "v3"])
def test_profile(tmp_path, arch):
    torch.cuda.reset_peak_memory_stats()
    train(
        out=tmp_path,
        arch=arch,
        workers=6,
        envs_per_worker=2,
        steps=512,
        updates=1,
        eval_seeds=1,
        amp=True,
        bootstrap_on_truncation=False,
        entropy_coef=0.005,
    )
    row = json.loads((tmp_path / "train.jsonl").read_text())
    assert row["worker_torch"] == [False] * 6
    assert row["cuda_peak_reserved"] <= 2.5e9 and row["rss_bytes"] <= 4e9
    print(
        arch,
        row["collect_steps_per_second"],
        row["cuda_peak_reserved"],
        row["rss_bytes"],
    )
