"""Paired B (relay) minus A (T1) survival estimates from eval_compare JSON."""

import argparse
import json
from pathlib import Path

import numpy as np

from eval.ab_verifier import paired_bootstrap_ci


def paired_survival(payload, pairs, label, policy="stochastic"):
    """One row per independent training pair, one column per common map."""
    names = [name for pair in pairs for name in pair]
    if not pairs or len(set(names)) != len(names):
        raise ValueError("Specify distinct T1 and relay runs for every pair")
    panel = None
    contrasts = []
    estimates = []
    for a, b in pairs:
        samples = []
        distances = []
        for run in (a, b):
            key = f"{label}/{run}/{policy}"
            games = payload["metrics"][key]
            by_seed = {game["seed"]: float(game["survived"]) for game in games}
            if panel is None:
                panel = sorted(by_seed)
            if not panel or len(games) != len(by_seed) or sorted(by_seed) != panel:
                raise ValueError(
                    "Expected the same unique evaluation seeds across runs"
                )
            samples.append(np.array([by_seed[s] for s in panel]))
            distances.append(payload["summary"][key]["bd_l2_vs_classic"])
        control, relay = samples
        diff, ci, _ = paired_bootstrap_ci(relay, control)
        contrasts.append(relay - control)
        estimates.append(
            {
                "runs": [a, b],
                "survival": [float(control.mean()), float(relay.mean())],
                "bd_l2_vs_classic": distances,
                "difference": diff,
                "ci95": ci,
            }
        )

    # Crossed bootstrap: draw training pairs and maps independently. The same
    # map indices apply to every selected pair, retaining cross-run dependence.
    delta = np.stack(contrasts)
    rng = np.random.default_rng(0)
    rows = rng.integers(len(pairs), size=(5000, len(pairs), 1))
    cols = rng.integers(len(panel), size=(5000, 1, len(panel)))
    boot = delta[rows, cols].mean(axis=(1, 2))
    return {
        "pairs": estimates,
        "map_count": len(panel),
        "mean_survival": np.mean([r["survival"] for r in estimates], axis=0).tolist(),
        "mean_bd_l2_vs_classic": np.mean(
            [r["bd_l2_vs_classic"] for r in estimates], axis=0
        ).tolist(),
        "difference": float(delta.mean()),
        "crossed_ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path)
    parser.add_argument(
        "--pair", nargs=2, metavar=("T1", "RELAY"), action="append", required=True
    )
    parser.add_argument(
        "--policy", choices=("stochastic", "greedy"), default="stochastic"
    )
    args = parser.parse_args()
    data = json.loads(args.comparison.read_text(encoding="utf-8"))
    reports = {
        label: paired_survival(data, args.pair, label, args.policy)
        for label in ("VIC-Zero", "VIC-Diversity")
    }
    print(json.dumps(reports, allow_nan=False, indent=2))
