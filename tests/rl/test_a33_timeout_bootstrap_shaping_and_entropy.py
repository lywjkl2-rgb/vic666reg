"""A33 timeout shaping, value diagnostics and fixed entropy."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from rl import ppo, run_gate
from rl.log_summary import read_log, summarize
from rl.rewards import shaping_rewards
from rl.vec_env import stack


def city(hp):
    cities = np.zeros((1, 16), np.float32)
    cities[0, 3] = 1
    cities[0, 7] = hp / 200
    return {"cities": cities, "cities_mask": np.array([True])}


@pytest.mark.parametrize("bootstrap", [False, True])
def test_timeout_potential(bootstrap):
    before = stack([city(200)] * 4)
    middle = stack([city(h) for h in (200, 100, 100, 200)])
    first = shaping_rewards(before, middle, [{}] * 4, [False] * 4, [False] * 4, 1, 0.05)
    infos = [{"final_obs": city(h)} for h in (200, 20, 0)] + [{"final_obs": None}]
    args = (
        middle,
        before,
        infos,
        [True] * 4,
        [bootstrap, bootstrap, False, bootstrap],
        1,
        0.05,
    )
    last = shaping_rewards(*args, terminated=[False, False, True, False])
    np.testing.assert_allclose(first + last, [0, 0.045, 0.05, 0], atol=1e-8)
    if bootstrap:
        np.testing.assert_array_equal(last, shaping_rewards(*args))


class Timeout:
    """One decision, zero sparse reward and the same public state after reset."""

    def __init__(self):
        self.obs = stack([city(200)])

    def step(self, actions):
        info = {"episode_metrics": {}, "episode_steps": 1, "final_obs": city(200)}
        return self.obs, np.zeros(1), np.array([False]), np.array([True]), [info]


class StateValue(torch.nn.Module):
    """Isolate the target from policy and encoder drift."""

    def __init__(self):
        super().__init__()
        self.value = torch.nn.Parameter(torch.tensor(0.44))

    def forward(self, obs):
        n = len(obs["cities"])
        return torch.zeros(n, 1), self.value.expand(n, 1)


def test_timeout_convergence():
    for bootstrap in (True, False):
        env = Timeout()
        agent = ppo.PPO()
        agent.model = StateValue()
        agent.opt = torch.optim.SGD(agent.model.parameters(), lr=0.5)

        trajectory = []
        for _ in range(6):
            _, batch, targets, _ = agent.collect(
                env,
                env.obs,
                steps=4,
                mode="sparse",
                bootstrap_on_truncation=bootstrap,
                gamma=0.999,
                shaping_coef=0.05,
            )
            assert agent.rollout_timeouts == 4
            assert agent.rollout_v_mean == agent.rollout_v_timeout_end
            trajectory.append(agent.rollout_v_timeout_end)
            agent.update(batch, targets, entropy=0.005, epochs=1)
        print("bootstrap", bootstrap, trajectory)
        assert trajectory[0] == pytest.approx(0.44)
        assert trajectory[-1] > 0.43 if bootstrap else abs(trajectory[-1]) < 0.015


def test_timeout_mask():
    agent = ppo.PPO()
    env = Timeout()
    env.obs = stack([city(hp) for hp in (100, 50, 150)])

    def forward(obs):
        return torch.zeros(len(obs["cities"]), 1), obs["cities"][:, :, 7]

    def step(actions):
        info = {"episode_metrics": {}, "episode_steps": 1, "final_obs": city(200)}
        return env.obs, np.zeros(3), np.array([False, True, False]), cuts, [info] * 3

    agent.forward = forward
    env.step = step
    cuts = np.array([False, True, True])
    agent.collect(env, env.obs, steps=1, mode="sparse", bootstrap_on_truncation=True)
    assert agent.rollout_v_mean == 0.5
    assert agent.rollout_timeouts == 1
    assert agent.rollout_v_timeout_end == 0.75
    cuts = np.array([False, True, False])
    agent.collect(env, env.obs, steps=1, mode="sparse")
    assert agent.rollout_timeouts == 0
    assert agent.rollout_v_timeout_end is None


def test_summary():
    assert "rollout_v_" not in summarize([{"iteration": 1}])
    rows = [
        {
            "rollout_v_mean": v,
            "rollout_transitions": n,
            "rollout_v_timeout_end": t,
            "rollout_timeouts": k,
        }
        for v, n, t, k in [(1, 2, 0.5, 1), (0, 4, 0, 3), (0, 2, None, 0)]
    ]
    summary = summarize(rows)
    assert "rollout_v_mean (최종 / 누적 평균) | 0 / 0.25" in summary
    assert "rollout_v_timeout_end (최종 / 누적 평균) | — / 0.125" in summary


@pytest.mark.parametrize("bad", ["-0.1", "nan", "inf"])
def test_invalid_entropy(bad):
    with pytest.raises(ValueError, match="entropy_coef"):
        ppo.train(entropy_coef=float(bad))
    with pytest.raises(SystemExit):
        run_gate.main(["--preset", "gate_g", "--dry-run", "--entropy-coef", bad])


def test_gate_resume(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    base = ["--preset", "gate_g", "--dry-run"]
    flags = ["--no-bootstrap-on-truncation", "--entropy-coef", "0"]
    run_gate.main(base + flags)
    lines = capsys.readouterr().out.splitlines()
    for module in ("ppo", "relay"):
        commands = [line for line in lines if f"-m rl.{module} " in line]
        assert commands
        for line in commands:
            assert ("--entropy-coef 0.0" in line) == (module == "ppo")
            assert (flags[0] in line) == (module == "ppo")
    log = Path("runs/g20_k8/train.jsonl")
    log.parent.mkdir(parents=True)
    log.write_text('{"iteration":1}')
    run_gate.main(base + ["--bootstrap-on-truncation"])
    assert "--resume" in capsys.readouterr().out
    with pytest.raises(ValueError, match="bootstrap_on_truncation"):
        run_gate.main(base + flags)
    log.write_text(
        '{"iteration":1}\n{"iteration":2,"bootstrap_on_truncation":false,"entropy_coef_override":0}'
    )
    with pytest.raises(ValueError, match="entropy_coef_override"):
        run_gate.main(base + flags[:1])
    run_gate.main(base + flags)
    assert "--resume" in capsys.readouterr().out


def test_default_sha256(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "executable", "python")
    # A31 baseline, only the interpreter path is normalized.
    for preset, digest in {
        "gate_f": "c9c968c5bddc5f1aeed44528647bbcf4fa7b355b0046c658782f8098910710e7",
        "gate_g": "9879befcffb9dbaf811ff31db37a21a2b096e935b2d68a4f829794d95bf022f1",
        "gate_h": "ab229fd229ffaea201666e417203681faefe4a857d171d89d92276bca97d839b",
        # A36 raises emperor search budgets.
        "gate_i": "414458fb12d931cb8f09db4f5681ce252773be35cdb60ad042f0c8781f615ad8",
    }.items():
        run_gate.main(["--preset", preset, "--dry-run"])
        assert hashlib.sha256(capsys.readouterr().out.encode()).hexdigest() == digest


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
        "sil_eviction": "episode_uniform",
        "obs_units_layout": "nearest_14_10",
        "obs_cities_layout": "cap_reserve_1",
        "compact_log": True,
        "entropy_coef": 0.005,
        "bootstrap_on_truncation": False,
        "shaping_coef": 0.05,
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
                "rollout_v_mean",
                "rollout_timeouts",
                "rollout_v_timeout_end",
            )
        }
    )
    assert row["rollout_transitions"] == 6144
    assert row["worker_torch"] == [False] * 6
    assert 0 < row["rss_bytes"] <= 4e9 and (row["cuda_peak_reserved"] or 0) <= 2.5e9
    assert np.isfinite(row["rollout_v_mean"])
    assert (row["rollout_v_timeout_end"] is None) == (row["rollout_timeouts"] == 0)
    assert row["bootstrap_on_truncation"] is False
    assert row["entropy_coef"] == row["entropy_coef_override"] == 0.005
    path = tmp_path / "latest.pt"
    data = torch.load(path, map_location="cpu", weights_only=True)
    assert data.pop("entropy_coef_override") == 0.005
    opts["resume"] = True
    for key, value in (
        ("bootstrap_on_truncation", True),
        ("entropy_coef", None),
        ("entropy_coef", 0),
    ):
        with pytest.raises(ValueError, match=key):
            ppo.train(**(opts | {key: value}))
    torch.save(data, path)
    with pytest.raises(ValueError, match="entropy_coef_override"):
        ppo.train(**opts)
    row.pop("bootstrap_on_truncation")
    log.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="bootstrap_on_truncation"):
        ppo.train(**opts)
