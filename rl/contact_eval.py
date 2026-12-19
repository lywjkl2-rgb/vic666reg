"""Paired contact-start diagnostics only. Official comparisons always start at T1."""

import argparse
import json
from pathlib import Path

import numpy as np

from sim.env import Civ6EraEnv

from .obs_layout import with_layout
from .ppo import PPO
from .relay import DIFFICULTIES, env_config, load_pool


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
    pool_path, checkpoints, stage="medieval", difficulty="prince", repeats=1, seed=42
):
    from functools import partial

    import torch

    if repeats < 1:
        raise ValueError("Expected positive repeats")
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
    )
    count = len(pool) * repeats
    results = []
    for path in [None, *checkpoints]:
        if path is not None:
            agent.restore(path, weights_only=True)
        policy_config = with_layout(config, agent.obs_units_layout)
        wins = [0] * len(pool)
        for start in range(0, count, 64):
            infos = agent.episodes(
                partial(ContactStart, pool=pool),
                policy_config,
                range(start, min(start + 64, count)),
                greedy=False,
            )
            for i, info in enumerate(infos, start):
                wins[i % len(pool)] += int(
                    info["episode_metrics"]["captured_ai_capitals"] >= 1
                )
        results.append(
            {
                "checkpoint": str(path) if path else None,
                "arch": agent.arch,
                "obs_units_layout": agent.obs_units_layout,
                "conquests": sum(wins),
                "episodes": count,
                "conquest_rate": sum(wins) / count,
                "wins_by_snapshot": wins,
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
    for row, sample in zip(results, samples, strict=True):
        row["conquest_rate_ci95"] = np.quantile(sample, [0.025, 0.975]).tolist()
        row["delta_vs_initial_ci95"] = np.quantile(
            sample - samples[0], [0.025, 0.975]
        ).tolist()
    return {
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool_path", type=Path)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument(
        "--stage", choices=["classical", "medieval"], default="medieval"
    )
    parser.add_argument("--difficulty", choices=DIFFICULTIES, default="prince")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    print(json.dumps(diagnose(**vars(parser.parse_args())), indent=2))
