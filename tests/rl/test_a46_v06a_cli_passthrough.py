"""A46 simulator options, relay resets and default compatibility."""

import argparse
import hashlib
import sys
from unittest.mock import patch

import numpy as np
import pytest
import torch

from rl import eval_compare, relay, run_gate
from rl.ppo import PPO, train
from rl.vec_env import RelayEnv, SubprocVecEnv
from sim.env import V06_DEFAULTS, Civ6EraEnv
from sim.random_agent import VICRandomPolicy
from sim.snapshot_pool import SnapshotPool, play_to_era_relay

FLAGS = "--continue-after-capital --victory-capitals 2 --ai-noncapital-walls --timeout-reward-mode yield_gap"


def options(flags):
    return relay.parse_sim_args(argparse.ArgumentParser(), flags.split()).v06


def config(flags="", stage="classical"):
    return relay.env_config(Civ6EraEnv, stage, "deity", v06=options(flags))


@pytest.mark.parametrize(
    "flags", ["", "--victory-capitals all --timeout-reward-mode sparse"]
)
def test_defaults(flags):
    cfg = config(flags)
    assert cfg == {
        "stage": "classical",
        "difficulty": "deity",
        "max_turns": 55,
        "reward_mode": "sparse",
        "obs_units_layout": "legacy",
        "obs_cities_layout": "legacy",
    }
    env = Civ6EraEnv(cfg)
    env.reset(seed=46)
    snap = env.export_snapshot()
    assert env.contract_version == snap["contract_version"] == "0.3.5"
    assert V06_DEFAULTS.keys().isdisjoint(snap["config"])


def test_gate_hashes(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "executable", "python")
    for preset, digest in {
        "gate_f": "c9c968c5bddc5f1aeed44528647bbcf4fa7b355b0046c658782f8098910710e7",
        "gate_g": "9879befcffb9dbaf811ff31db37a21a2b096e935b2d68a4f829794d95bf022f1",
        "gate_h": "ab229fd229ffaea201666e417203681faefe4a857d171d89d92276bca97d839b",
        "gate_i": "414458fb12d931cb8f09db4f5681ce252773be35cdb60ad042f0c8781f615ad8",
    }.items():
        run_gate.main(["--preset", preset, "--dry-run"])
        assert hashlib.sha256(capsys.readouterr().out.encode()).hexdigest() == digest


def test_opt_in():
    cfg = config(FLAGS)
    assert cfg["victory_capitals"] == "2"
    env = Civ6EraEnv(cfg)
    assert env.contract_version == "0.6"
    assert env.v06 == {
        "ai_noncapital_walls": True,
        "continue_after_capital": True,
        "victory_capitals": 2,
        "timeout_reward_mode": "yield_gap",
    }
    assert config("--ai-noncapital-walls") == dict(config(), ai_noncapital_walls=True)
    with pytest.raises(ValueError, match="classical"):
        Civ6EraEnv(config(FLAGS, "ancient"))
    with pytest.raises(ValueError, match="continue_after_capital"):
        Civ6EraEnv(config("--victory-capitals 2"))
    with pytest.raises(ValueError, match="stage1_neutral_end"):
        Civ6EraEnv(dict(cfg, reward_mode="stage1_neutral_end"))
    with pytest.raises(ValueError, match="sparse"):
        train(
            factory=Civ6EraEnv,
            stage="classical",
            mode="conquest_draw_penalty",
            v06=options(FLAGS),
        )
    for invalid in (
        "--victory-capitals 0",
        "--victory-capitals 8",
        "--timeout-reward-mode other",
    ):
        with pytest.raises(SystemExit):
            options(invalid)


@pytest.mark.parametrize("flags", ["", FLAGS])
def test_relay(flags):
    env = Civ6EraEnv(config(flags))
    seed = 1100000
    policy = VICRandomPolicy(seed)
    snap = play_to_era_relay(env, policy.select_action, seed)
    wrapper = RelayEnv(env, SnapshotPool([snap]), relay_max_turns=1)
    original, _ = env.load_snapshot(snap)
    with (
        patch.object(env, "reset", wraps=env.reset) as reset,
        patch.object(env, "load_snapshot", wraps=env.load_snapshot) as load,
    ):
        obs, _ = wrapper.reset(seed=46)
        if flags:
            load.assert_not_called()
            reset.assert_called_once_with(
                options={"snapshot": snap, "restart_yield_gap": True}
            )
            assert snap["yield_gap"]["t0"] == 1 and any(snap["yield_gap"]["total"])
            gap = env.export_snapshot()["yield_gap"]
            assert gap["t0"] == wrapper.start_turn == 31
            assert not any(gap["total"])
        else:
            load.assert_called_once_with(snap)
    assert obs.keys() == original.keys()
    assert {"yield_gap", "won", "t0"}.isdisjoint(obs)
    for k in obs:
        np.testing.assert_array_equal(obs[k], original[k])
    for _ in range(256):
        obs, _, term, trunc, info = wrapper.step(policy.select_action(obs))
        if term or trunc:
            break
    assert info["relay_cutoff"]
    assert not eval_compare.outcome(seed, info, True).won
    assert not info["burst_conquest"] and not info["sustained_conquest"]
    if flags:
        # One capture is insufficient. Exercise both outcomes at the same elapsed turn.
        for won in (False, True):
            metrics = dict(
                info["episode_metrics"], captured_ai_capitals=1 + int(won), won=won
            )
            final = dict(info, episode_metrics=metrics)
            with patch.object(
                env, "step", return_value=(obs, float(won), True, False, final)
            ):
                result = wrapper.step(0)[-1]
            assert result["burst_conquest"] is won
            assert eval_compare.outcome(seed, result, True).won is won


def test_worker_and_checkpoint(tmp_path):
    with SubprocVecEnv(Civ6EraEnv, config(FLAGS), n=1) as workers:
        workers.reset(seed=1100000)
        assert workers.worker_torch == [False]
    agent = PPO()
    path = tmp_path / "latest.pt"
    agent.save(path)
    data = torch.load(path, map_location="cpu", weights_only=True)
    assert data["obs_cities_columns"] == 16
    assert data["obs_units_columns"] == 16
    assert data["rollout_temperature"] == 1.0
    assert set(data) == {
        "arch",
        "sil_eviction",
        "gamma_mode",
        "gamma",
        "gae_lambda_mode",
        "gae_lambda",
        "entropy_coef_override",
        "sil_max_per_episode",
        "obs_units_layout",
        "obs_cities_layout",
        "obs_cities_columns",
        "obs_units_columns",
        "rollout_temperature",
        "model",
        "optimizer",
        "scaler",
        "iteration",
    }
    PPO().restore(path)
