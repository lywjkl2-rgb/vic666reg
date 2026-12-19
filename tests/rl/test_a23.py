"""SIL episode provenance, regularization and gate-triggered reports."""

import json
import struct
from pathlib import Path

import numpy as np
import pytest
import torch

from rl import run_gate
from rl.log_summary import read_log, summarize
from rl.ppo import PPO, train
from rl.sil import LEGACY_MAGIC, RECORD, SILBuffer
from rl.vec_env import RelayEnv, SyncVecEnv, stack

OBS = {"action_mask": np.ones(2, bool)}


@pytest.mark.parametrize("balanced", [False, True])
def test_episode_quota_and_restore(tmp_path, balanced):
    def buffer():
        return SILBuffer(stack([OBS]), max_per_seed=2, balance_pools=balanced)

    buf = buffer()
    for reward in range(1, 21):
        buf.add_episode([(OBS, 0, 0), (OBS, 1, reward)], gamma=0.5, seed=7)
    assert len(buf) == 4 and buf.unique_seeds == 1
    assert sorted(row[0] for heap in buf.heaps.values() for row in heap) == [
        9.5,
        10,
        19,
        20,
    ]
    buf.add_episode([(OBS, 1, -1)], seed=7)
    assert len(buf) == 4
    buf.add_episode([(OBS, 0, 1)], pool_key="1", seed=7)
    buf.add_episode([(OBS, 0, 1)], pool_key="0", seed=8)
    assert buf.pool_sizes == {"0": 5, "1": 1} and buf.unique_seeds == 2
    path = tmp_path / "sil.bin"
    buf.save(path)
    restored = buffer()
    restored.load(path)
    assert restored.sources == buf.sources
    restored.add_episode([(OBS, 1, 1)], seed=7)
    assert restored.pool_sizes == {"0": 4, "1": 1}
    assert restored.unique_seeds == 2
    assert len(restored.sources) == len(restored)


def test_unlimited_legacy_and_global_eviction(tmp_path):
    batch = stack([OBS])
    a, b = SILBuffer(batch), SILBuffer(batch, max_per_seed=0)
    for i in range(20):
        a.add_episode([(OBS, 0, 1)])
        b.add_episode([(OBS, 0, 1)], seed=77)
    assert a.heaps == b.heaps and len(b) == 20
    assert a.unique_seeds == 0 and b.unique_seeds == 1
    score, seq, action, payload, key = b.heaps[None][0]
    path = tmp_path / "v2.bin"
    path.write_bytes(
        LEGACY_MAGIC
        + RECORD.pack(score, seq, action, len(payload))
        + struct.pack("<H", len(key))
        + key.encode()
        + payload
    )
    c = SILBuffer(batch, capacity=1, max_per_seed=1)
    c.load(path)
    assert len(c) == 1 and c.unique_seeds == 0
    for seed in (7, 8, 9):
        c.add_episode([(OBS, 0, 2)], seed=seed)
        assert c.unique_seeds == 1 and len(c.sources) == 1
    with pytest.raises(ValueError):
        SILBuffer(batch, max_per_seed=-1)


def test_snapshot_seed_not_autoreset_seed():
    class Pool:
        def sample(self, rng):
            return {"turn": 30, "seed": 1234567}

    class OneStep:
        def load_snapshot(self, snapshot):
            return OBS, {}

        def step(self, action):
            return (
                OBS,
                1.0,
                True,
                False,
                {
                    "turn": 31,
                    "episode_metrics": {"survived": True, "captured_ai_capitals": 1},
                },
            )

    vec = SyncVecEnv(lambda _: RelayEnv(OneStep(), Pool()), n=2)
    obs = vec.reset(seed=2000000)
    agent = PPO()
    agent.forward = lambda obs: (torch.zeros(2, 2), torch.zeros(2, 1))
    buf = SILBuffer(obs, max_per_seed=2)
    agent.collect(vec, obs, steps=10, mode="sparse", sil=buf)
    assert len(buf) == 2 and buf.unique_seeds == 1
    assert {seed for _, seed, _ in buf.sources.values()} == {1234567}
    assert set(buf.sample()[0]) == {"action_mask"}


def test_optimizer_and_resume(tmp_path):
    assert type(PPO().opt) is torch.optim.Adam
    agent = PPO(weight_decay=1e-4)
    assert type(agent.opt) is torch.optim.AdamW
    assert agent.opt.param_groups[0]["weight_decay"] == 1e-4
    for bad in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="weight_decay"):
            PPO(weight_decay=bad)
    opts = {
        "out": tmp_path,
        "workers": 1,
        "steps": 32,
        "updates": 1,
        "eval_seeds": 1,
        "sil_coef": 0.1,
        "sil_max_per_seed": 3,
        "weight_decay": 1e-4,
    }
    train(**opts)
    train(**opts, resume=True)
    row = list(read_log(tmp_path / "train.jsonl"))[-1]
    assert row["weight_decay"] == 1e-4 and row["sil_max_per_seed"] == 3
    # One positive 30-step mock episode per run, each with its own fresh seed.
    assert row["sil_unique_seeds"] == 2
    assert row["sil_buffer_size"] == 60
    for field in ("sil_max_per_seed", "weight_decay"):
        with pytest.raises(ValueError, match=field):
            train(**(opts | {field: 0}), resume=True)


def test_gap_includes_unevaluated_rollouts_only_primary():
    rows = [
        {
            "evaluated": False,
            "rollout_pool_episodes": {"0": 6, "1": 10},
            "rollout_pool_conquests": {"0": 3, "1": 10},
        },
        {
            "fitness": 0.1,
            "best_ppo_fitness": 0.25,
            "rollout_pool_episodes": {"0": 4},
            "rollout_pool_conquests": {"0": 1},
            "sil_unique_seeds": 3,
        },
    ]
    result = summarize(rows)
    assert "overfit_gap" in result and "0.4 − 0.25 = 0.15" in result
    assert "sil_unique_seeds (최종) | 3" in result
    assert "overfit_gap" not in summarize([{"fitness": 0.5}])


def test_dry_run(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    run_gate.main(
        [
            "--preset",
            "gate_h",
            "--post-eval",
            "--dry-run",
            "--sil-max-per-seed",
            "4",
            "--weight-decay",
            "1e-4",
        ]
    )
    text = capsys.readouterr().out.replace("\\", "/")
    assert text.count("--sil-max-per-seed 4 --weight-decay 0.0001") == 7
    assert (
        "rl.eval_compare runs/h21_contact --env sim --stage medieval --difficulty king"
        in text
    )
    assert "rl.export_summary runs/h21_contact/best_ppo.pt" in text
    assert "--strategy-diff runs/base_king_classic_30.json" in text
    assert "h21_contact_discovery_report.md" in text
    assert not Path("runs").exists()


@pytest.mark.parametrize(
    "first_pass,checkpoint", [(True, True), (False, True), (True, False)]
)
def test_post_eval_uses_last_passed(tmp_path, monkeypatch, first_pass, checkpoint):
    monkeypatch.chdir(tmp_path)
    steps = []
    for name, passed in [("k1", first_pass), ("k2", False)]:
        run = Path("runs") / name
        run.mkdir(parents=True)
        if checkpoint:
            (run / "best_ppo.pt").touch()
        (run / "train.jsonl").write_text(
            json.dumps({"iteration": 1, "best_ppo_fitness": int(passed)})
        )
        steps.append(
            {
                "name": name,
                "module": "ppo",
                "args": ["--out", str(run), "--difficulty", "prince", "--updates", "1"],
                "min_best_fitness": 0.5,
            }
        )
    Path("cfg.json").write_text(json.dumps({"steps": steps}))
    calls = []

    def fake(cmd, emit):
        calls.append(cmd)
        if cmd[2] == "sim.replay_inspector":
            Path(run_gate.option(cmd, "--json")).write_text("{}")

    monkeypatch.setattr(run_gate, "run_child", fake)
    opts = ["--config", "cfg.json", "--log-dir", "logs"]
    run_gate.main(opts)
    assert not calls
    run_gate.main([*opts, "--post-eval"])
    if not first_pass or not checkpoint:
        assert not calls
        return
    assert [cmd[2] for cmd in calls] == [
        "rl.eval_compare",
        "rl.export_summary",
        "sim.replay_inspector",
        "eval.discovery_report",
    ]
    assert Path(calls[0][3]) == Path("runs/k1")
    assert run_gate.option(calls[0], "--ppo-checkpoint") == "best_ppo.pt"
    assert Path(calls[1][3]) == Path("runs/k1/best_ppo.pt")
    assert run_gate.option(calls[1], "--seeds") == "0:30"
    assert run_gate.option(calls[1], "--policy-name") == "VIC-Zero-k1"
    assert Path(run_gate.option(calls[3], "--out")) == Path(
        "logs/k1_discovery_report.md"
    )
    calls.clear()
    run_gate.main([*opts, "--post-eval"])
    assert [cmd[2] for cmd in calls] == [
        "rl.eval_compare",
        "rl.export_summary",
        "eval.discovery_report",
    ]
