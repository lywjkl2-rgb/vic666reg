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
from .mock_env import MockEnv
from .ppo import PPO
from .rewards import terminal


def baseline(seed, classic, config, factory):
    env = factory(config)
    policy = VICClassicPolicy() if classic else VICRandomPolicy(seed)
    obs, _ = env.reset(seed=seed)
    while True:
        obs, _, term, trunc, info = env.step(policy.select_action(obs))
        if term or trunc:
            return info


def outcome(seed, info, classical):
    m = info["episode_metrics"]
    return EpisodeOutcome(
        seed=seed,
        won=m["captured_ai_capitals"] >= 1 if classical else m["survived"],
        score=terminal(m, "sparse" if classical else "stage1_neutral_end"),
        behavior_descriptor=tuple(info["behavior_descriptor"]),
    )


def compare(
    runs,
    stage="ancient",
    eval_policy="greedy",
    temperature=1.0,
    seed_start=200000,
    factory=Civ6EraEnv,
):
    seeds = range(seed_start, seed_start + 30)
    classical = stage == "classical"
    config = {"stage": stage, "max_turns": 55 if classical else 30}

    torch.set_num_threads(2)
    agent = PPO()
    groups = {}
    summaries = {}

    def record(name, infos):
        rows = [
            outcome(seed, info, classical)
            for seed, info in zip(seeds, infos, strict=True)
        ]
        groups[name] = rows
        summaries[name] = {
            "survivors": sum(i["episode_metrics"]["survived"] for i in infos),
            "conquests": sum(r.won for r in rows) if classical else 0,
            "zero_city": sum(i["episode_metrics"]["cities_count"] == 0 for i in infos),
            "surviving_zero_city": sum(
                i["episode_metrics"]["cities_count"] == 0
                and i["episode_metrics"]["survived"]
                for i in infos
            ),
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

    record("VIC-Random", [baseline(s, False, config, factory) for s in seeds])
    record("VIC-Classic", [baseline(s, True, config, factory) for s in seeds])
    comparisons = []
    for run in runs:
        archive = Archive.load(run / "archive.json")
        best = archive.best()
        for label, path in [
            ("VIC-Zero", run / "latest.pt"),
            ("VIC-Diversity", best["checkpoint"]),
        ]:
            agent.restore(path)
            policies = (
                ["greedy", "stochastic"] if eval_policy == "both" else [eval_policy]
            )
            for policy in policies:
                name = f"{label}/{run.name}/{policy}"
                record(
                    name,
                    agent.episodes(
                        factory,
                        config,
                        seeds,
                        greedy=policy == "greedy",
                        temperature=temperature,
                    ),
                )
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
        "stage": stage,
        "environment": factory.__name__,
        "temperature": temperature,
        "summary": summaries,
        "comparisons": comparisons,
        "outcomes": {k: [asdict(r) for r in rows] for k, rows in groups.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/comparison.json"))
    parser.add_argument("--env", choices=["mock", "sim"], default="sim")
    parser.add_argument("--stage", choices=["ancient", "classical"], default="ancient")
    parser.add_argument(
        "--eval-policy", choices=["greedy", "stochastic", "both"], default="greedy"
    )
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed-start", type=int, default=200000)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            compare(
                args.runs,
                args.stage,
                args.eval_policy,
                args.temperature,
                args.seed_start,
                MockEnv if args.env == "mock" else Civ6EraEnv,
            ),
            allow_nan=False,
            indent=2,
        )
    )
