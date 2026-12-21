"""A41 public turn-based GAE traces and Gate-G handover."""

import hashlib
import json
import os
import sys

import numpy as np
import pytest
import torch

from rl import ppo, run_gate


@pytest.mark.skipif(os.getenv("A41_PROFILE") != "1", reason="isolated CUDA profile")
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
        gae_lambda_mode="turn",
        gae_lambda=0.95,
        entropy_coef=0.001,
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
        for flags in ([], ["--gae-lambda-mode", "step"]):
            run_gate.main(["--preset", preset, "--dry-run", *flags])
            assert (
                hashlib.sha256(capsys.readouterr().out.encode()).hexdigest() == digest
            )


@pytest.mark.parametrize("outcome", [-1, 1])
def test_decision_count(monkeypatch, outcome):
    agent = ppo.PPO()
    agent.forward = lambda obs: (torch.zeros(1, 1), torch.zeros(1, 1))
    agent.gamma_mode = "turn"
    original = ppo.gae
    raw = []

    def capture(*args, **kwargs):
        adv, returns = original(*args, **kwargs)
        raw.append((adv[0].item(), returns[0].item()))
        return adv, returns

    monkeypatch.setattr(ppo, "gae", capture)

    def obs(turn):
        return {
            "global": np.array([[turn]], np.float32),
            "action_mask": np.ones((1, 1), bool),
        }

    class Env:
        def __init__(self, extra):
            self.path = iter([0.25] * extra + [0.5, 0])

        def step(self, actions):
            turn = next(self.path)
            return (
                obs(turn),
                np.array([outcome if turn == 0 else 0]),
                np.array([turn == 0]),
                np.array([False]),
                [{"episode_metrics": {}, "episode_steps": 2}],
            )

    for mode in ("turn", "step"):
        agent.gae_lambda_mode = mode
        for extra in (0, 2):
            agent.collect(
                Env(extra),
                obs(0.25),
                steps=extra + 2,
                mode="sparse",
                gamma=0.5,
                gae_lambda=0.8,
            )
    assert raw[0] == raw[1] == raw[2] == (np.float32(outcome * 0.4),) * 2
    assert raw[3] == pytest.approx((outcome * 0.256,) * 2)


def test_timeout_and_scalar():
    before = {"global": np.array([[0.2], [0.2], [0.9], [0.9], [0.9]])}
    after = {"global": np.array([[0.2], [0.3], [0], [0], [0]])}
    term = torch.tensor([[False, False, True, False, True], [True] * 5])
    trunc = torch.tensor([[False, False, False, True, True], [False] * 5])
    first = ppo.turn_discounts(before, after, (term | trunc)[0].numpy(), 0.8)
    np.testing.assert_array_equal(first, [1, 0.8, 0.8, 0.8, 0.8])
    v = torch.zeros(2, 5)
    args = (torch.stack([v[0], v[1] + 2]), v, term, v[0])
    opts = {
        "gamma": 0.5,
        "lam": 0.8,
        "truncated": trunc,
        "bootstrap_on_truncation": True,
        "final_values": v + 3,
    }
    for result in ppo.gae(*args, **opts, lambdas=np.stack([first, first])):
        assert result[0].tolist() == pytest.approx([1, 0.8, 0, 1.5, 0])
    for a, b in zip(
        ppo.gae(*args, **opts), ppo.gae(*args, **opts, lambdas=None), strict=True
    ):
        assert torch.equal(a, b)
        assert a[0].tolist() == pytest.approx([0.8, 0.8, 0, 1.5, 0])
    with pytest.raises(ValueError, match="lambdas"):
        ppo.gae(*args, lambdas=first)


def test_resume(tmp_path):
    opts = {
        "out": tmp_path,
        "workers": 1,
        "steps": 8,
        "updates": 1,
        "eval_seeds": 1,
        "gae_lambda_mode": "turn",
        "gae_lambda": 0.8,
    }
    ppo.train(**opts)
    path = tmp_path / "latest.pt"
    log = tmp_path / "train.jsonl"
    row = json.loads(log.read_text())
    agent = ppo.PPO()
    agent.restore(path)
    assert (
        (agent.gae_lambda_mode, agent.gae_lambda)
        == (row["gae_lambda_mode"], row["gae_lambda"])
        == ("turn", 0.8)
    )
    ppo.train(**opts, resume=True)
    data = torch.load(path, map_location="cpu", weights_only=True)
    for change in ({"gae_lambda_mode": "step"}, {"gae_lambda": 0.9}):
        with pytest.raises(ValueError, match="gae_lambda.*log"):
            ppo.train(**(opts | change), resume=True)
        torch.save(data | change, path)
        with pytest.raises(ValueError, match="gae_lambda.*checkpoint"):
            ppo.train(**opts, resume=True)
    del data["gae_lambda_mode"], data["gae_lambda"], row["gae_lambda_mode"]
    torch.save(data, path)
    agent.restore(path)
    assert agent.gae_lambda_mode == "step"
    log.write_text(json.dumps(row) + "\n")
    ppo.train(**(opts | {"gae_lambda_mode": "step"}), resume=True)


@pytest.mark.parametrize(
    "key,value", [("gae_lambda_mode", "step"), ("gae_lambda", 0.7)]
)
def test_rollback(tmp_path, monkeypatch, key, value):
    def evaluate(agent, *args, **kwargs):
        if agent.iteration == 2:
            path = tmp_path / "best_ppo.pt"
            data = torch.load(path, map_location="cpu", weights_only=True)
            torch.save(data | {key: value}, path)
        return (0.6 if agent.iteration == 1 else 0.0), np.zeros(4)

    monkeypatch.setattr(ppo.PPO, "evaluate", evaluate)
    with pytest.raises(ValueError, match="Rollback.*gae_lambda"):
        ppo.train(
            out=tmp_path,
            workers=1,
            steps=8,
            updates=2,
            gae_lambda_mode="turn",
            gae_lambda=0.8,
            max_score_drop=0.05,
            rollback_patience=1,
        )


def test_gate_resume(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    log = tmp_path / "runs/g20_k8/train.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text('{"iteration":1,"gae_lambda_mode":"turn","gae_lambda":0.95}')
    base = ["--preset", "gate_g", "--dry-run"]
    with pytest.raises(ValueError, match="gae_lambda_mode"):
        run_gate.main(base)
    with pytest.raises(ValueError, match=r"matching gae_lambda\b"):
        run_gate.main(base + ["--gae-lambda-mode", "turn"])


def test_gpu30(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    command = """--preset gate_g --train-size 128 --val-size 32
        --arch v5 --gamma-mode turn --gamma 0.98 --gae-lambda-mode turn --gae-lambda 0.95
        --run-tag a41_r32_v5_turn_glam --handover-weights best --min-stage-updates 15
        --steps 512 --updates 70 --obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1
        --no-bootstrap-on-truncation --critic-warmup-updates 3 --entropy-coef 0.001
        --sil-eviction episode_uniform --sil-max-per-episode 64 --sil-balance-pools
        --sil-max-per-seed 4 --sil-coef 0 --shaping-coef 0.05 --weight-decay 0.0001
        --lr 1.5e-4 --lr-max 1.5e-4 --eval-policy greedy --stop-on-gate-pass --dry-run"""
    run_gate.main(command.split())
    commands = [
        line.split()
        for line in capsys.readouterr().out.splitlines()
        if " -m rl.ppo " in line
    ]
    assert len(commands) == 6
    for i, args in enumerate(commands):
        for flag, value in {
            "--gamma-mode": "turn",
            "--gamma": "0.98",
            "--gae-lambda-mode": "turn",
            "--gae-lambda": "0.95",
            "--min-stage-updates": "15",
            "--entropy-coef": "0.001",
            "--handover-weights": "best",
        }.items():
            assert args.count(flag) == 1 and args[args.index(flag) + 1] == value
        if i:
            assert args[args.index("--init-weights") + 1].endswith("best_ppo.pt")
