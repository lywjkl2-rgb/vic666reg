"""Single-process VIC-Random throughput benchmark (sim/benchmark.py).

Usage::

    python -m sim.benchmark --episodes 100 --seed 0
    python -m sim.benchmark --episodes 100 --json bench.json
    python -m sim.benchmark --episodes 100 --stage classical   # CONTRACT v0.2, T1~T55
    python -m sim.benchmark --episodes 100 --stage medieval    # CONTRACT v0.3, T1~T80

Reports env-steps/sec (step() calls only), episodes/sec (including reset),
reset latency, steps/episode, survival rate and invariant counters.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from typing import Any

import numpy as np

from sim.env import LEGACY_OBS_LAYOUTS, Civ6EraEnv
from sim.random_agent import VICRandomPolicy
from sim.rules import DIFFICULTY_CHOICES


def _peak_rss_mb() -> float | None:
    try:
        import resource

        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / 1024.0 if sys.platform != "darwin" else r / (1024.0 * 1024.0)
    except Exception:  # noqa: BLE001  # pragma: no cover - Windows
        return None


def run_benchmark(episodes: int = 100, seed: int = 0, config: dict[str, Any] | None = None) -> dict[str, Any]:
    # S33: benchmark continuity -- "legacy" observation layouts unless ``config`` names a layout.
    env = Civ6EraEnv({**LEGACY_OBS_LAYOUTS, **(config or {})})
    policy = VICRandomPolicy(seed)
    step_time = 0.0
    reset_time = 0.0
    total_steps = 0
    errors = 0
    empty_masks = 0
    survived = 0
    ended_t30 = 0
    won = 0
    per_ep_steps: list[int] = []
    metrics_acc: dict[str, list[float]] = {}
    bds: list[list[float]] = []
    t_all = time.perf_counter()
    for ep in range(episodes):
        t0 = time.perf_counter()
        obs, info = env.reset(seed=seed + ep)
        reset_time += time.perf_counter() - t0
        done = False
        steps = 0
        try:
            while not done:
                a = policy.select_action(obs)
                t1 = time.perf_counter()
                obs, _r, term, trunc, info = env.step(a)
                step_time += time.perf_counter() - t1
                steps += 1
                done = bool(term or trunc)
                if not done and not obs["action_mask"].any():
                    empty_masks += 1
        except Exception:  # noqa: BLE001  # pragma: no cover - surfaced in report
            errors += 1
            continue
        total_steps += steps
        per_ep_steps.append(steps)
        m = info["episode_metrics"]
        survived += int(m["survived"])
        won += int(m.get("won", False))
        ended_t30 += int(m["ended_turn"] == env.max_turns and not m.get("won", False))
        for k, v in m.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                metrics_acc.setdefault(k, []).append(float(v))
        bds.append(info["behavior_descriptor"])
    wall = time.perf_counter() - t_all
    return {
        "policy": VICRandomPolicy.name,
        "stage": env.stage,
        "difficulty": str(env.config["difficulty"]).lower(),
        "max_turns": env.max_turns,
        "episodes": episodes,
        "errors": errors,
        "empty_mask_violations": empty_masks,
        "total_steps": total_steps,
        "steps_per_episode_mean": float(np.mean(per_ep_steps)) if per_ep_steps else 0.0,
        "steps_per_episode_min": int(np.min(per_ep_steps)) if per_ep_steps else 0,
        "steps_per_episode_max": int(np.max(per_ep_steps)) if per_ep_steps else 0,
        "env_steps_per_sec": total_steps / step_time if step_time > 0 else 0.0,
        "env_steps_per_sec_incl_reset": total_steps / (step_time + reset_time) if step_time > 0 else 0.0,
        "episodes_per_sec": episodes / wall if wall > 0 else 0.0,
        "reset_ms_mean": 1000.0 * reset_time / max(1, episodes),
        "wall_sec": wall,
        "survival_rate": survived / max(1, episodes - errors),
        "conquest_win_rate": won / max(1, episodes - errors),
        "ended_at_max_turn_rate": ended_t30 / max(1, episodes - errors),
        "metrics_mean": {k: float(np.mean(v)) for k, v in sorted(metrics_acc.items())},
        "behavior_descriptor_mean": [float(x) for x in np.mean(np.asarray(bds), axis=0)] if bds else [],
        "peak_rss_mb": _peak_rss_mb(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "machine": platform.machine(),
        "processor": platform.processor() or platform.machine(),
    }


def to_markdown(res: dict[str, Any]) -> str:
    lines = [
        f"## VIC-Random benchmark ({res['episodes']} episodes, stage={res['stage']}, T1~T{res['max_turns']})",
        "",
        "| 지표 | 값 |",
        "|---|---|",
        f"| env-steps/sec (step only) | {res['env_steps_per_sec']:.1f} |",
        f"| env-steps/sec (incl. reset) | {res['env_steps_per_sec_incl_reset']:.1f} |",
        f"| episodes/sec | {res['episodes_per_sec']:.3f} |",
        f"| reset latency (ms) | {res['reset_ms_mean']:.1f} |",
        f"| steps/episode mean (min~max) | {res['steps_per_episode_mean']:.1f} ({res['steps_per_episode_min']}~{res['steps_per_episode_max']}) |",
        f"| errors / empty-mask violations | {res['errors']} / {res['empty_mask_violations']} |",
        f"| survival rate / reached T{res['max_turns']} | {res['survival_rate']:.2%} / {res['ended_at_max_turn_rate']:.2%} |",
        f"| conquest win rate (+1.0) | {res['conquest_win_rate']:.2%} |",
        f"| peak RSS (MB) | {res['peak_rss_mb']} |",
        f"| python / numpy | {res['python']} / {res['numpy']} |",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="VIC-Random single-process throughput benchmark")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", type=str, default=None, help="write full result JSON to this path")
    ap.add_argument("--stage", choices=["ancient", "classical", "medieval"], default="ancient")
    ap.add_argument("--difficulty", default="deity", type=str.lower, choices=DIFFICULTY_CHOICES,
                    help="S11 curriculum difficulty (CONTRACT v0.3.2 §5.3); default deity")
    args = ap.parse_args(argv)
    res = run_benchmark(args.episodes, args.seed, {"stage": args.stage, "difficulty": args.difficulty})
    print(to_markdown(res))
    print("metrics_mean:", json.dumps(res["metrics_mean"], ensure_ascii=False))
    print("behavior_descriptor_mean:", res["behavior_descriptor_mean"])
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=2)
    return 0 if res["errors"] == 0 and res["empty_mask_violations"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
