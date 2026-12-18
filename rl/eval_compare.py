"""Held-out comparisons only. Neither baseline is imported by the trainer."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from bridge.classic_policy import VICClassicPolicy
from eval.ab_verifier import EpisodeOutcome, compare_strategies
from sim.env import Civ6EraEnv
from sim.random_agent import VICRandomPolicy

from .map_elites import Archive
from .ppo import PPO
from .rewards import terminal

SEEDS = range(200000, 200030)


def baseline(seed, classic):
    env = Civ6EraEnv()
    policy = VICClassicPolicy() if classic else VICRandomPolicy(seed)
    obs, _ = env.reset(seed=seed)
    while True:
        obs, _, term, trunc, info = env.step(policy.select_action(obs))
        if term or trunc:
            return info


def outcome(seed, info):
    m = info["episode_metrics"]
    return EpisodeOutcome(
        seed=seed,
        won=m["survived"],
        score=terminal(m, "stage1_neutral_end"),
        behavior_descriptor=tuple(info["behavior_descriptor"]),
    )


def compare(runs):
    torch.set_num_threads(2)
    agent = PPO()
    groups = {}
    summaries = {}

    def record(name, infos):
        rows = [outcome(seed, info) for seed, info in zip(SEEDS, infos, strict=True)]
        groups[name] = rows
        summaries[name] = {
            "survivors": sum(r.won for r in rows),
            "score": float(np.mean([r.score for r in rows])),
            **{
                key: float(np.mean([i["episode_metrics"][key] for i in infos]))
                for key in (
                    "cities_count",
                    "total_pop",
                    "era_score",
                    "cumulative_science",
                )
            },
        }
        print(name, summaries[name], flush=True)

    record("VIC-Random", [baseline(s, False) for s in SEEDS])
    record("VIC-Classic", [baseline(s, True) for s in SEEDS])
    comparisons = []
    for run in runs:
        archive = Archive.load(run / "archive.json")
        best = archive.best()
        for label, path in [
            ("VIC-Zero", run / "latest.pt"),
            ("VIC-Diversity", best["checkpoint"]),
        ]:
            agent.restore(path)
            name = f"{label}/{run.name}"
            record(name, agent.episodes(Civ6EraEnv, {}, SEEDS))
            for ref in ("VIC-Random", "VIC-Classic"):
                report = compare_strategies(name, groups[name], ref, groups[ref])
                comparisons.append(asdict(report))
                print(
                    ref,
                    report.score_diff_mean,
                    report.score_diff_ci95,
                    report.score_p_value,
                    flush=True,
                )
    return {
        "summary": summaries,
        "comparisons": comparisons,
        "outcomes": {k: [asdict(r) for r in rows] for k, rows in groups.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/comparison.json"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(compare(args.runs), allow_nan=False, indent=2))
