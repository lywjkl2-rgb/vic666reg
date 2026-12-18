import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from eval.contract_checker import verify_env_contract
from rl.eval_compare import compare
from rl.mock_env import MockEnv
from rl.models import Policy
from rl.ppo import PPO, rollout_steps
from rl.relay import generate, load_pool, validate
from rl.vec_env import SubprocVecEnv, SyncVecEnv
from sim.env import Civ6EraEnv


@pytest.mark.parametrize(("request_device", "index"), [("cuda", 2), ("cuda:1", 1)])
def test_cuda_index(monkeypatch, request_device, index):
    calls = []
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda d: SimpleNamespace(total_memory=4e9)
    )
    monkeypatch.setattr(
        torch.cuda, "set_per_process_memory_fraction", lambda f, d: calls.append((f, d))
    )
    monkeypatch.setattr(Policy, "to", lambda self, device: self)
    device = torch.device("cuda", index)
    assert PPO(request_device).device == device
    assert calls == [(0.45, device)]


def test_spawn_imports():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, rl.ppo, rl.evolve; assert 'torch' not in sys.modules",
        ],
        check=True,
    )


@pytest.fixture(scope="module")
def pool_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("relay") / "starts.jsonl"
    generate(path, size=2)
    return path


@pytest.mark.parametrize("vec", [SyncVecEnv, SubprocVecEnv])
def test_relay_resets(pool_path, vec):
    with vec(
        Civ6EraEnv, {"stage": "classical", "max_turns": 55}, 1, relay_pool=pool_path
    ) as env:
        first = env.reset(23)
        assert first["global"][0, 0] == pytest.approx(31 / 55)
        np.testing.assert_array_equal(first["global"], env.reset(23)["global"])
        obs = first
        for _ in range(3000):
            obs, _, term, trunc, info = env.step(obs["action_mask"].argmax(axis=1))
            if term[0] or trunc[0]:
                assert obs["global"][0, 0] == pytest.approx(31 / 55)
                assert "final_obs" in info[0]
                break
        else:
            pytest.fail("Relay never ended")


def test_seed_isolation(pool_path):
    snap = next(iter(load_pool(pool_path, "classical")))
    for invalid in ({"turn": 32}, {"seed": 230000}):
        with pytest.raises(ValueError):
            validate([snap, snap | invalid], "classical")
    with pytest.raises(ValueError):
        compare([], stage="classical", seed_start=999971)


def test_medieval_contract():
    report = verify_env_contract(
        lambda: MockEnv(stage="medieval"), contract_version="0.3"
    )
    assert report.overall_status.startswith("✅"), report.to_markdown()
    assert rollout_steps("medieval") == 512
    env = MockEnv(stage="medieval")
    obs, _ = env.reset(seed=0)
    for turn in range(1, 81):
        if turn in (1, 31, 56):
            assert obs["global"][26] == (1, 31, 56).index(turn)
            assert obs["global"][1] == 0
        if turn == 56:
            np.testing.assert_array_equal(
                obs["tech_civic"][[26, 27, 29, 30]], [0.75, 1, 0.75, 0.75]
            )
        obs, _, term, trunc, info = env.step(64 if turn == 32 else 0)
        assert (term or trunc) == (turn == 80)
    assert info["episode_metrics"]["ended_turn"] == 80
