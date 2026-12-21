"""Archive ranking, generic replay, and S12/S13 integration boundaries."""

import json

import numpy as np
import pytest
import torch

from rl.map_elites import Archive
from rl.mock_env import MockEnv
from rl.ppo import PPO, train
from rl.relay import DIFFICULTIES, generate, load_pool, validate
from rl.sil import SILBuffer, sil_loss
from rl.vec_env import SyncVecEnv
from sim import snapshot_pool
from sim.env import Civ6EraEnv


def test_rank_and_migration(tmp_path):
    path = tmp_path / "archive.json"
    bd = [0] * 4
    path.write_text(
        json.dumps(
            {
                "axes": [0, 1],
                "bins": 8,
                "elites": [
                    {
                        "descriptor": bd,
                        "fitness": 0,
                        "tie_break": 0.4,
                        "checkpoint": "old",
                        "order": 5,
                    },
                    {"descriptor": [1] * 4, "fitness": 0, "checkpoint": "legacy"},
                ],
            }
        )
    )
    archive = Archive.load(path)
    assert not archive.insert(bd, 0, "weak", tie_score=0.3)
    assert archive.insert(bd, 0, "strong", tie_score=0.6)
    archive.insert([1] * 4, 0, "newest", tie_score=0.5)
    archive.save(path)
    restored = Archive.load(path)
    assert restored.best()["checkpoint"] == "strong"
    assert restored.best()["tie_score"] == 0.6
    assert restored.stats()["qd_score"] == 0
    assert restored.insert(bd, 0.1, "winner", tie_score=-1)


def test_capacity_and_discount(tmp_path):
    env = SyncVecEnv(MockEnv, n=2)
    obs = env.reset()
    buf = SILBuffer(obs, capacity=3)
    buf.observe(obs, [0, 0], [0, -1], [False, True], 0.5)
    assert not buf
    buf.observe(obs, [0, 0], [1, 0], [True, False], 0.5)
    recovered, actions, returns = buf.sample()
    assert sorted(returns) == [0.5, 1] and actions == [0, 0]
    np.testing.assert_array_equal(recovered["action_mask"][0], obs["action_mask"][0])
    for _ in range(8):
        buf.observe(obs, [0, 0], [0.1, -1], [True, True], 0.5)
    assert len(buf) == 3 and buf.best_return == 1
    path = tmp_path / "sil.bin"
    buf.save(path)
    other = SILBuffer(obs, capacity=3)
    other.load(path)
    assert sorted(other.sample()[2]) == [0.1, 0.5, 1]


def test_byte_limit():
    obs = SyncVecEnv(MockEnv, n=4).reset()
    buf = SILBuffer(obs)
    rng = np.random.default_rng(3)
    for t in range(1200):
        obs["local_map"][:] = rng.random(obs["local_map"].shape)
        buf.observe(obs, [0] * 4, [1] * 4, [t % 600 == 0] * 4, 0.999)
        assert max(buf.pending_bytes) <= 32_000_000 // 4
        assert buf.used <= 13_000_000
        assert buf.nbytes <= 45_000_000
    assert buf.pending_dropped_steps > 0
    assert 0 < len(buf) < 8192
    with pytest.raises(ValueError):
        SILBuffer(obs, 8193)


def test_advantage_and_mask():
    logits = torch.tensor([[0.0, -1e9, 0.0], [0.0, -1e9, 0.0]], requires_grad=True)
    v = torch.tensor([0.0, 2.0], requires_grad=True)
    loss = sil_loss(logits, v, torch.tensor([0, 2]), torch.ones(2))
    assert loss.item() == pytest.approx((np.log(2) + 0.5) / 2)
    loss.backward()
    assert v.grad.tolist() == [-0.5, 0]
    assert logits.grad[0, 0] < 0 and logits.grad[0, 1] == 0
    assert logits.grad[1].abs().sum() == 0
    torch.set_num_threads(1)
    agent = PPO()
    obs = SyncVecEnv(MockEnv, n=1).reset()
    buf = SILBuffer(obs)
    buf.observe(obs, [0], [1], [True], 1)
    before = agent.model.actor.bias.detach().clone()
    assert agent.imitate(buf, 0.1, 2) > 0
    assert not torch.equal(agent.model.actor.bias, before)
    assert all(torch.isfinite(p).all() for p in agent.model.parameters())


def test_contact_training_and_resume(tmp_path, monkeypatch):
    # Real non-boundary states test transport only. S13 owns contact detection.
    path = tmp_path / "contact.jsonl"
    opts = {
        "size": 2,
        "stage": "medieval",
        "difficulty": "prince",
        "target": "siege_contact",
    }
    monkeypatch.delattr(snapshot_pool, "play_to_siege_contact", raising=False)
    with pytest.raises(RuntimeError, match="S13"):
        generate(path, **opts)

    def fixture(env, policy, seed, **kwargs):
        obs, _ = env.reset(seed=seed)
        while env.episode_metrics()["ended_turn"] < 2 + seed % 2:
            obs, *_ = env.step(policy(obs))
        return env.export_snapshot() | {"relay_mode": "siege_contact"}

    monkeypatch.setattr(snapshot_pool, "play_to_siege_contact", fixture, raising=False)
    generate(path, **opts)
    pool = load_pool(path, "medieval", "prince")
    first, second = pool
    assert {first["turn"], second["turn"]} == {2, 3}
    for change in (
        {"turn": 0},
        {"turn": 80},
        {"seed": 260000},
        {"relay_mode": "era"},
        {"relay_mode": "other"},
    ):
        with pytest.raises(ValueError):
            validate([first, second | change], "medieval", "prince")
    with pytest.raises(ValueError):
        load_pool(path, "medieval", "king")
    with pytest.raises(ValueError):
        load_pool(path, "classical", "prince")
    params = {
        "factory": Civ6EraEnv,
        "stage": "medieval",
        "difficulty": "prince",
        "relay_pool": path,
        "workers": 1,
        "updates": 1,
        "steps": 8,
        "eval_seeds": 1,
        "out": tmp_path,
        "sil_coef": 0.1,
    }
    train(**params)
    train(**params, resume=True)
    rows = list(map(json.loads, (tmp_path / "train.jsonl").read_text().splitlines()))
    assert [r["iteration"] for r in rows] == [1, 2]
    assert rows[1]["relay_sha256"] == rows[0]["relay_sha256"]
    assert rows[1]["sil_best_return"] is None


@pytest.mark.slow
def test_real_ladder(tmp_path):
    previous = None
    for level in DIFFICULTIES:
        out = tmp_path / level
        train(
            factory=Civ6EraEnv,
            stage="medieval",
            difficulty=level,
            init_weights=previous,
            workers=1,
            updates=1,
            steps=8,
            eval_seeds=1,
            out=out,
            sil_coef=0.1,
        )
        row = json.loads((out / "train.jsonl").read_text())
        assert row["iteration"] == 1 and row["difficulty"] == level
        assert row["sil_buffer_size"] == 0 and row["sil_loss"] == 0
        previous = out / "best_ppo.pt"
        assert previous.exists()
