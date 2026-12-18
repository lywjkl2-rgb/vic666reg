"""H04 cross-AI v0.2 integration tests (S03 Classical + A03 PPO + VIC-Classic)."""

from __future__ import annotations

import numpy as np

from bridge.classic_policy import VICClassicPolicy
from bridge.l2_calibrator import STATUS_PASS
from eval.ab_verifier import audit_anti_bias
from eval.contract_checker import verify_env_contract
from rl.ppo import PPO
from rl.vec_env import SyncVecEnv
from sim.env import Civ6EraEnv


def test_h04_s03_classical_passes_v02_contract_audit() -> None:
    report = verify_env_contract(
        lambda: Civ6EraEnv({"stage": "classical"}),
        target_name="S03-Classical-Civ6EraEnv",
        seed=42,
        max_steps=1500,
        contract_version="0.2",
    )
    assert report.overall_status == STATUS_PASS
    assert report.steps_tested > 200


def test_h04_live_s03_classical_and_a03_ppo_integration() -> None:
    config = {"stage": "classical", "reward_mode": "sparse", "max_turns": 55}
    env = SyncVecEnv(Civ6EraEnv, config, 2)
    obs = env.reset(100)
    agent = PPO("cpu")

    obs, batch, targets, _scores = agent.collect(
        env,
        obs,
        steps=128,
        mode="stage3_conquest_anneal",
        progress=0.0,
        bootstrap_on_truncation=True,
        gamma=0.999,
        gae_lambda=0.995,
    )
    loss = agent.update(batch, targets, entropy=0.015, epochs=1, target_kl=0.05)
    assert np.isfinite(loss)

    score, bd = agent.evaluate(
        Civ6EraEnv,
        config,
        seeds=2,
        greedy=False,
        temperature=1.0,
    )
    assert -1.0 <= score <= 1.0
    assert bd.shape == (4,)
    assert np.all((bd >= 0.0) & (bd <= 1.0))
    assert "conquest_rate" in agent.eval_metrics
    assert "survival_rate" in agent.eval_metrics

    prof = agent.profile(batch, targets)
    assert prof["rss_bytes"] < 4e9
    assert prof["parameters"] == 1_179_497


def test_h04_vic_classic_runs_cleanly_on_s03_classical_and_passes_anti_bias() -> None:
    for seed in (0, 1):
        env = Civ6EraEnv({"stage": "classical"})
        obs, _ = env.reset(seed=seed)
        policy = VICClassicPolicy()
        done = False
        inter_rewards: list[float] = []
        while not done:
            act = policy.select_action(obs)
            obs, r, term, trunc, info = env.step(act)
            done = term or trunc
            if not done:
                inter_rewards.append(r)

        metrics = info["episode_metrics"]
        assert 1 <= metrics["ended_turn"] <= 55
        for key in ("captured_ai_capitals", "wars_declared_by_player", "legions_trained"):
            assert key in metrics
        assert audit_anti_bias(inter_rewards, reward_mode="sparse").status == STATUS_PASS
