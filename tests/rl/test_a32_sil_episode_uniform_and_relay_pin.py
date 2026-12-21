"""A32 timeline retention, compatibility and PPO wiring."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch

from rl import ppo, run_gate, sil
from rl.log_summary import read_log, summarize
from rl.relay import env_config
from sim.env import Civ6EraEnv

UNIFORM = "episode_uniform"
OBS = {"action_mask": np.ones(2, bool)}
BATCH = {"action_mask": np.ones((1, 2), bool)}


def test_k8_timeline():
    # Incompressible observations exercise the real byte limit before 8192.
    noise = np.random.default_rng(32).integers(256, size=2200, dtype=np.uint8)
    episode = [
        ({**OBS, "noise": noise, "step": np.int32(i)}, int(i != 349), float(i == 349))
        for i in range(350)
    ]
    batch = {k: np.expand_dims(v, 0) for k, v in episode[0][0].items()}
    score = sil.SILBuffer(batch)
    uniform = sil.SILBuffer(batch, eviction=UNIFORM)
    for buf in (score, uniform):
        for seed in range(150):
            buf.add_episode(episode, gamma=0.999, pool_key="k8", seed=seed)
        assert buf.used <= sil.REPLAY_BYTES and len(buf) <= 8192
        print(buf.eviction, len(buf), len(set(buf.sources.values())), buf.stats())
    assert score.stats()["sil_ep_len_max"] <= 35
    assert score.stats()["sil_min_score"] >= 0.96
    assert uniform.stats()["sil_min_score"] == pytest.approx(0.999**349)
    assert uniform.stats()["sil_min_score"] < 0.75
    assert uniform.stats()["sil_pass_frac"] == 1 / 64
    counts = Counter(uniform.sources.values())
    assert len(counts) >= 45 and set(counts.values()) == {64}
    steps = uniform.sample(len(uniform))[0]["step"]
    assert (steps == 0).sum() == (steps == 349).sum() == len(counts)
    fractions = np.histogram(steps, [0, 0.33 * 350, 0.67 * 350, 350])[0] / len(steps)
    print(fractions)
    np.testing.assert_allclose(fractions, 1 / 3, atol=0.02)


@pytest.mark.parametrize("balance", [True, False])
def test_fifo_quota_and_binary(tmp_path, balance):
    buf = sil.SILBuffer(
        BATCH,
        capacity=9,
        eviction=UNIFORM,
        max_per_episode=3,
        max_per_seed=1,
        balance_pools=balance,
    )
    for seed in range(4):
        buf.add_episode(
            [(OBS, 0, 0)] * 11 + [(OBS, 1, 1)], pool_key=int(seed > 0), seed=seed
        )
    assert buf.pool_sizes == {"0": 3, "1": 6}
    assert {s for _, s, _ in buf.sources.values()} == {0, 2, 3}
    buf.add_episode([(OBS, 1, 1)], pool_key=1, seed=2)
    assert buf.stats()["sil_ep_len_median"] == 3
    assert len(buf) == 7
    path = tmp_path / "sil.bin"
    for mode in ("score", UNIFORM):
        buf.save(path)
        assert path.read_bytes().startswith(b"VICSIL3!")
        restored = sil.SILBuffer(BATCH, eviction=mode)
        restored.load(path)
        assert restored.sources == buf.sources and restored.stats() == buf.stats()
        buf = restored


def test_observe_and_validation():
    for kwargs in ({"eviction": "bad"}, {"max_per_episode": 1}):
        with pytest.raises(ValueError):
            sil.SILBuffer(BATCH, **kwargs)
    buf = sil.SILBuffer(BATCH, eviction=UNIFORM, max_per_episode=2)
    for end in (False, False, True):
        buf.observe(BATCH, [int(end)], [int(end)], [end], 0.5)
    assert sorted(buf.sample()[2]) == [0.25, 1.0]
    assert buf.stats()["sil_ep_len_max"] == 2
    assert "sil_min_score" not in summarize([{"iteration": 1}])
    cfg = env_config(Civ6EraEnv, "medieval", "prince")
    assert cfg["obs_units_layout"] == cfg["obs_cities_layout"] == "legacy"
    assert "obs_units_layout" not in env_config(ppo.MockEnv, "medieval", "prince")


def test_gate(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    flags = ["--sil-eviction", "episode_uniform", "--sil-max-per-episode", "17"]
    base = ["--preset", "gate_g", "--dry-run"]
    run_gate.main(base + flags)
    lines = capsys.readouterr().out.splitlines()
    for module in ("ppo", "relay"):
        commands = [line for line in lines if f"-m rl.{module} " in line]
        assert commands
        for line in commands:
            assert (" ".join(flags) in line) == (module == "ppo")
    Path("warm.pt").touch()
    selected = base + ["--start-from-step", "g20_k8", "--init-weights", "warm.pt"]
    run_gate.main(selected + flags)
    commands = [
        line for line in capsys.readouterr().out.splitlines() if "-m rl.ppo " in line
    ]
    assert len(commands) == 3 and "--init-weights warm.pt" in commands[0]
    assert "runs/g20_k8/best_ppo.pt" in commands[1]
    assert "runs/g20_assembly/best_ppo.pt" in commands[2]
    out = Path("runs/g20_k8")
    out.mkdir(parents=True)
    (out / "train.jsonl").write_text('{"iteration":1}')
    with pytest.raises(ValueError, match="sil_eviction"):
        run_gate.main(selected + flags)


@pytest.mark.slow
def test_mock_memory_resume(tmp_path):
    opts = {
        "out": tmp_path,
        "workers": 6,
        "envs_per_worker": 2,
        "steps": 512,
        "updates": 1,
        "arch": "v2",
        "stage": "medieval",
        "eval_seeds": 1,
        "sil_coef": 0.05,
        "sil_eviction": UNIFORM,
        "obs_units_layout": "nearest_14_10",
        "obs_cities_layout": "cap_reserve_1",
        "compact_log": True,
    }
    ppo.train(**opts)
    log = tmp_path / "train.jsonl"
    row = next(read_log(log))
    print(
        {
            k: row[k]
            for k in (
                "rss_bytes",
                "cuda_peak_reserved",
                "buffer_bytes",
                "worker_torch",
                "sil_pending_dropped_steps",
            )
        }
    )
    assert row["worker_torch"] == [False] * 6
    assert row["rss_bytes"] <= 4e9 and (row["cuda_peak_reserved"] or 0) <= 2.5e9
    assert row["sil_eviction"] == UNIFORM and row["rollout_transitions"] == 6144
    for key in sil.SILBuffer(BATCH).stats():
        assert key in row and key in summarize([row])
    path = tmp_path / "latest.pt"
    data = torch.load(path, map_location="cpu", weights_only=True)
    assert data["sil_eviction"] == UNIFORM
    opts["resume"] = True
    for target in (row, data):
        target.pop("sil_eviction")
        log.write_text(json.dumps(row))
        torch.save(data, path)
        with pytest.raises(ValueError, match="sil_eviction"):
            ppo.train(**opts)
        target["sil_eviction"] = UNIFORM
