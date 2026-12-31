"""Portable live snapshots of PPO progress, without Torch or terminal controls."""

import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path

if __package__:
    from .cli import add_wall_overflow_arg
else:  # Also support python rl/watch.py without a package installation.
    from cli import add_wall_overflow_arg


def progress_line(row, evaluated, total, best=None):
    def field(value, spec, scale=1, suffix=""):
        if value is None:
            return "-"
        return format(value / scale, spec) + suffix

    iteration = row["iteration"]
    evaluation = evaluated or {}
    diagnostics = [
        label + "=" + field(evaluation[key], ".2f")
        for label, key in (
            ("pass", "eval_pass_rate"),
            ("fort", "eval_fortify_rate"),
            ("decl", "eval_declare_war_rate"),
        )
        if key in evaluation
    ]
    return " | ".join(
        [
            f"iter {iteration}/{total} ({iteration / total:.1%})",
            f"eval={evaluation.get('iteration', '-')}",
            "fit=" + field(evaluation.get("fitness"), ".3f"),
            "best=" + field(row.get("best_ppo_fitness", best), ".3f"),
            "surv=" + field(evaluation.get("survival_rate"), ".2f"),
            "conq=" + field(evaluation.get("conquest_rate"), ".2f"),
            "lr=" + field(row.get("lr"), ".1e"),
            "kl_stop=" + field(row.get("kl_stop_rate"), ".0%"),
            "RAM=" + field(row.get("rss_bytes"), ".2f", 1e9, "GB"),
            "VRAM=" + field(row.get("cuda_peak_reserved"), ".0f", 2**20, "MiB"),
            *diagnostics,
        ]
    )


def snapshot(path, total, *, ai_capital_wall_overflow_cap=False):
    latest = evaluated = best = None
    try:
        with path.open(encoding="utf-8-sig") as log:
            for line in log:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    if not line.endswith("\n"):
                        break  # Writer may still be appending this row.
                    raise
                if ai_capital_wall_overflow_cap and not row.get("v06", {}).get(
                    "ai_capital_wall_overflow_cap", False
                ):
                    raise ValueError(
                        "Expected ai_capital_wall_overflow_cap in training log"
                    )
                latest = row
                if row.get("evaluated", True):
                    evaluated = row
                    score = row.get("fitness")
                    if score is not None and (best is None or score > best):
                        best = score
    except FileNotFoundError:
        pass
    if latest is None:
        return f"Waiting for {path}"
    line = progress_line(latest, evaluated, total, best)
    if ai_capital_wall_overflow_cap:
        line += " | ai_capital_wall_overflow_cap=True"
    return line


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--total", type=int, required=True)
    parser.add_argument("--interval", type=float, default=10)
    parser.add_argument("--once", action="store_true")
    add_wall_overflow_arg(parser, watch=True)
    args = parser.parse_args(argv)
    if args.total <= 0 or not math.isfinite(args.interval) or args.interval <= 0:
        parser.error("Expected positive total and interval")
    path = args.run
    if path.is_dir() or path.suffix.lower() != ".jsonl":
        path = path / "train.jsonl"
    try:
        while True:
            print(
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                snapshot(
                    path,
                    args.total,
                    ai_capital_wall_overflow_cap=args.ai_capital_wall_overflow_cap,
                ),
                flush=True,
            )
            if args.once:
                return
            time.sleep(args.interval)
    except ValueError as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        return


if __name__ == "__main__":
    main()
