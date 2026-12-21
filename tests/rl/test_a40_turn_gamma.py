"""A40 public turn discounts across PPO, shaping and positive replay."""

import hashlib
import json
import os
import sys

import numpy as np
import pytest
import torch

from rl import ppo, run_gate
from rl.rewards import shaping_rewards
from rl.sil import SILBuffer


def state(turn, hp=200):
    cities = np.zeros((1, 1, 16), np.float32)
    cities[0, 0, 3] = 1
    cities[0, 0, 7] = hp / 200
    return {
        "global": np.array([[turn]], np.float32),
        "action_mask": np.ones((1, 1), bool),
        "cities": cities,
        "cities_mask": np.ones((1, 1), bool),
    }


class PathEnv:
    """Extra decisions stand for PASS/FORT within the same public turn."""

    def __init__(self, extra, outcome):
        self.steps = iter(
            [(0.25, 0, False)] * extra + [(0.5, 0, False), (0, outcome, True)]
        )

    def step(self, actions):
        turn, reward, done = next(self.steps)
        return (
            state(turn, 100),
            np.array([reward]),
            np.array([done]),
            np.array([False]),
            [{"episode_metrics": {}, "episode_steps": 2}],
        )


@pytest.mark.parametrize("outcome", [-1, 1])
@pytest.mark.parametrize("coef", [0, 0.125])
def test_decisions_and_sil(outcome, coef):
    agent = ppo.PPO()
    agent.forward = lambda obs: (torch.zeros(1, 1), torch.zeros(1, 1))
    for mode in ("step", "turn"):
        agent.gamma_mode = mode
        for extra in (0, 2):
            obs = state(0.25)
            sil = SILBuffer(obs)
            _, _, targets, _ = agent.collect(
                PathEnv(extra, outcome),
                obs,
                steps=extra + 2,
                mode="sparse",
                gamma=0.5,
                gae_lambda=1,
                sil=sil,
                shaping_coef=coef,
            )
            expected = 0.5 if mode == "turn" else 0.5 ** (1 + extra)
            assert targets[-1][0].item() == outcome * expected + coef
            if outcome > 0:
                assert sorted(sil.sample()[2]) == (
                    [0.5] * (extra + 1) + [1]
                    if mode == "turn"
                    else [0.5**i for i in reversed(range(extra + 2))]
                )
            else:
                assert not sil


def test_public_boundaries_and_timeout():
    before = {"global": np.array([[0.2], [0.2], [0.9], [0.9]])}
    after = {"global": np.array([[0.2], [0.4], [0], [0]])}
    discounts = ppo.turn_discounts(
        before, after, np.array([False, False, True, True]), 0.5
    )
    np.testing.assert_array_equal(discounts, [1, 0.5, 0.5, 0.5])
    zeros = torch.zeros(1, 4)
    args = (zeros, zeros, torch.tensor([[False, False, True, False]]), torch.ones(4))
    opts = {
        "truncated": torch.tensor([[False, False, False, True]]),
        "bootstrap_on_truncation": True,
        "final_values": zeros + 3,
    }
    assert ppo.gae(*args, **opts, gammas=discounts[None])[1].tolist() == [
        [1, 0.5, 0, 1.5]
    ]
    assert torch.equal(
        ppo.gae(*args, **opts, gamma=0.5)[1],
        ppo.gae(*args, **opts, gammas=zeros + 0.5)[1],
    )


def test_potential_telescope():
    total, weight = 0, 1
    for hp, future, discount in [
        (200, 150, 1),
        (150, 100, 0.5),
        (100, 50, 1),
        (50, 0, 0.5),
    ]:
        term = [future == 0]
        reward = shaping_rewards(
            state(0, hp),
            state(0, future),
            [{}],
            term,
            [False],
            0.5,
            1,
            terminated=term,
            gammas=[discount],
        )
        total += weight * reward[0]
        weight *= discount
    assert total == 1


def test_resume(tmp_path):
    opts = {
        "out": tmp_path,
        "workers": 1,
        "steps": 8,
        "updates": 1,
        "eval_seeds": 1,
        "gamma_mode": "turn",
        "gamma": 0.98,
        "sil_coef": 0.1,
    }
    ppo.train(**opts)
    path = tmp_path / "latest.pt"
    agent = ppo.PPO()
    agent.restore(path)
    assert (agent.gamma_mode, agent.gamma) == ("turn", 0.98)
    row = json.loads((tmp_path / "train.jsonl").read_text())
    assert (row["gamma_mode"], row["gamma"]) == ("turn", 0.98)
    for change in ({"gamma_mode": "step"}, {"gamma": 0.99}):
        with pytest.raises(ValueError, match="gamma"):
            ppo.train(**(opts | change), resume=True)
    ppo.train(**opts, resume=True)
    data = torch.load(path, map_location="cpu", weights_only=True)
    del data["gamma_mode"], data["gamma"]
    torch.save(data, path)
    agent.restore(path)
    assert agent.gamma_mode == "step"
    with pytest.raises(ValueError, match="checkpoint"):
        ppo.train(**opts, resume=True)


@pytest.mark.skipif(os.getenv("A40_PROFILE") != "1", reason="isolated CUDA profile")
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
        arch="v5",
        amp=True,
        gamma_mode="turn",
        gamma=0.98,
        shaping_coef=0.05,
        critic_warmup_updates=3,
        entropy_coef=0.002,
        lr=1e-4,
        lr_max=1.5e-4,
    )
    row = json.loads((tmp_path / "train.jsonl").read_text())
    print(row["worker_torch"], row["cuda_peak_reserved"], row["rss_bytes"])
    assert row["worker_torch"] == [False] * 6
    assert 0 < row["cuda_peak_reserved"] <= 2.5e9 and 0 < row["rss_bytes"] <= 4e9


def test_gate_defaults(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "executable", "python")
    for preset, digest in {
        "gate_f": "c9c968c5bddc5f1aeed44528647bbcf4fa7b355b0046c658782f8098910710e7",
        "gate_g": "9879befcffb9dbaf811ff31db37a21a2b096e935b2d68a4f829794d95bf022f1",
        "gate_h": "ab229fd229ffaea201666e417203681faefe4a857d171d89d92276bca97d839b",
        "gate_i": "414458fb12d931cb8f09db4f5681ce252773be35cdb60ad042f0c8781f615ad8",
    }.items():
        for flags in ([], ["--gamma-mode", "step"]):
            run_gate.main(["--preset", preset, "--dry-run", *flags])
            assert (
                hashlib.sha256(capsys.readouterr().out.encode()).hexdigest() == digest
            )

    run_gate.main(
        ["--preset", "gate_g", "--dry-run", "--gamma-mode", "turn", "--gamma", "0.98"]
    )
    commands = [
        line for line in capsys.readouterr().out.splitlines() if " -m rl.ppo " in line
    ]
    assert commands and all(
        "--gamma-mode turn --gamma 0.98" in line for line in commands
    )


def test_gate_resume(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    log = tmp_path / "runs/g20_k8/train.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text('{"iteration":1,"gamma_mode":"turn","gamma":0.98}')
    base = ["--preset", "gate_g", "--dry-run"]
    with pytest.raises(ValueError, match="gamma_mode"):
        run_gate.main(base)
    with pytest.raises(ValueError, match=r"matching gamma\b"):
        run_gate.main(base + ["--gamma-mode", "turn"])
