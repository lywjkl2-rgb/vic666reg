"""Paired contact-start diagnostics only. Official comparisons always start at T1."""

import argparse
import json
from pathlib import Path

import numpy as np

from sim.env import Civ6EraEnv

from .obs_layout import with_layouts
from .ppo import PPO
from .relay import DIFFICULTIES, env_config, load_pool
from .rewards import conquest_won, episode_metrics


class ContactStart:
    def __init__(self, config, pool):
        self.env = Civ6EraEnv(config)
        pool.check_env(self.env)
        self.pool = pool

    def reset(self, *, seed):
        # Only the action sampler varies across repeats of the same snapshot.
        return self.env.load_snapshot(self.pool.snaps[seed % len(self.pool)])

    def step(self, action):
        return self.env.step(action)


def diagnose(
    pool_path,
    checkpoints,
    stage="medieval",
    difficulty="prince",
    repeats=1,
    seed=42,
    eval_policy="stochastic",
):
    from functools import partial

    import torch

    if repeats < 1:
        raise ValueError("Expected positive repeats")
    if eval_policy not in ("stochastic", "greedy", "both"):
        raise ValueError("Unknown eval_policy")
    policies = ("stochastic", "greedy") if eval_policy == "both" else (eval_policy,)
    pool = load_pool(pool_path, stage, difficulty, relay_mode="siege_contact")
    config = env_config(Civ6EraEnv, stage, difficulty)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    # Compare the first checkpoint with an untrained network of the same type.
    checkpoints = list(checkpoints)
    metadata = (
        torch.load(checkpoints[0], map_location="meta", weights_only=True)
        if checkpoints
        else {}
    )
    agent = PPO(
        arch=metadata.get("arch", "v1"),
        obs_units_layout=metadata.get("obs_units_layout", "legacy"),
        obs_cities_layout=metadata.get("obs_cities_layout", "legacy"),
    )
    count = len(pool) * repeats
    results = []
    for path in [None, *checkpoints]:
        if path is not None:
            agent.restore(path, weights_only=True)
        policy_config = with_layouts(
            config, agent.obs_units_layout, agent.obs_cities_layout
        )
        for policy in policies:
            wins = np.zeros((repeats, len(pool)), dtype=int)
            for start in range(0, count, 64):
                infos = agent.episodes(
                    partial(ContactStart, pool=pool),
                    policy_config,
                    range(start, min(start + 64, count)),
                    greedy=policy == "greedy",
                )
                for i, info in enumerate(infos, start):
                    wins.flat[i] = conquest_won(episode_metrics(info))
            repeat_rates = wins.mean(axis=1)
            results.append(
                {
                    "checkpoint": str(path) if path else None,
                    "arch": agent.arch,
                    "obs_units_layout": agent.obs_units_layout,
                    "obs_cities_layout": agent.obs_cities_layout,
                    "eval_policy": policy,
                    "conquests": int(wins.sum()),
                    "episodes": count,
                    "conquest_rate": float(wins.mean()),
                    "wins_by_snapshot": wins.sum(axis=0).tolist(),
                    "rates_by_repeat": repeat_rates.tolist(),
                    "repeat_rate_std": float(repeat_rates.std()),
                }
            )
    # Resample whole snapshots, keeping action repeats and paired policies together.
    rates = np.asarray([r["wins_by_snapshot"] for r in results], dtype=float) / repeats
    rng = np.random.default_rng(0)
    draws = []
    # Avoid materializing 10,000 copies of a potentially large pool.
    for _ in range(100):
        indices = rng.integers(len(pool), size=(100, len(pool)))
        draws.append(rates[:, indices].mean(axis=2))
    samples = np.concatenate(draws, axis=1)
    for i, row in enumerate(results):
        sample = samples[i]
        row["conquest_rate_ci95"] = np.quantile(sample, [0.025, 0.975]).tolist()
        row["delta_vs_initial_ci95"] = np.quantile(
            sample - samples[i % len(policies)], [0.025, 0.975]
        ).tolist()
    report = {
        "official": False,
        "start": "siege_contact",
        "stage": stage,
        "difficulty": difficulty,
        "initialization_seed": seed,
        "pool": str(pool_path),
        "repeats": repeats,
        "snapshot_seeds": [s["seed"] for s in pool],
        "results": results,
    }
    if eval_policy == "both":
        report["policy_gaps"] = [
            {
                "checkpoint": row["checkpoint"],
                "obs_units_layout": row["obs_units_layout"],
                "obs_cities_layout": row["obs_cities_layout"],
                "stochastic_minus_greedy": row["conquest_rate"]
                - results[i + 1]["conquest_rate"],
                "ci95": np.quantile(
                    samples[i] - samples[i + 1], [0.025, 0.975]
                ).tolist(),
            }
            for i, row in enumerate(results)
            if row["eval_policy"] == "stochastic"
        ]
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool_path", type=Path)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument(
        "--stage", choices=["classical", "medieval"], default="medieval"
    )
    parser.add_argument("--difficulty", choices=DIFFICULTIES, default="prince")
    parser.add_argument("--repeats", type=int, default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--eval-policy",
        choices=("stochastic", "greedy", "both"),
        default="stochastic",
        help="Compare on identical snapshots with both (gap = stochastic minus greedy)",
    )
    mode.add_argument(
        "--greedy",
        action="store_const",
        const="greedy",
        dest="eval_policy",
        help="Alias for --eval-policy greedy",
    )
    parser.add_argument("--seed", type=int, default=42)
    print(json.dumps(diagnose(**vars(parser.parse_args(argv))), indent=2))


if __name__ == "__main__":
    main()
