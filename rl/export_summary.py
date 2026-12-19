"""Export public strategy summaries from T1 episodes of a saved PPO policy."""

import argparse
import json
from pathlib import Path

from sim.env import Civ6EraEnv
from sim.replay_inspector import forbidden_keys_in, parse_seeds, summarize_traces

from .eval_compare import evaluate_group, replay
from .relay import DIFFICULTIES, HORIZONS, env_config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--stage", choices=HORIZONS, default="medieval")
    parser.add_argument("--difficulty", choices=DIFFICULTIES, default="deity")
    parser.add_argument(
        "--seeds", default="0:30", help="start:stop or comma-separated seeds"
    )
    parser.add_argument("--policy-name", default="VIC-Zero")
    parser.add_argument(
        "--eval-policy", choices=("greedy", "stochastic"), default="greedy"
    )
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.out.resolve() == args.checkpoint.resolve() or (
        args.out.exists() and args.out.samefile(args.checkpoint)
    ):
        parser.error("Output must differ from the checkpoint")
    seeds = parse_seeds(args.seeds)
    config = env_config(Civ6EraEnv, args.stage, args.difficulty)
    # Use the same per-seed RNG and masked policy as eval_compare. Its replay
    # calls record_episode_trace from T1 and checks action count and final BD.
    games = evaluate_group(
        (args.policy_name, args.checkpoint, args.eval_policy),
        factory=Civ6EraEnv,
        config=config,
        seeds=seeds,
        temperature=1.0,
        record=True,
    )
    summary = summarize_traces(
        [
            replay(config, args.policy_name, seed, info)
            for seed, info in zip(seeds, games, strict=True)
        ]
    )
    if forbidden_keys_in(summary) or summary["forbidden_keys"]:
        raise ValueError("Forbidden keys in strategy summary")
    payload = json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(payload + "\n", encoding="utf-8")
    print(f"Saved {summary['episodes']} T1 episodes to {args.out}")


if __name__ == "__main__":
    main()
