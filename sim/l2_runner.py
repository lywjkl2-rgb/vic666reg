"""Simulator L2 trajectory runner for vic666idle sim-to-real calibration (sim/l2_runner.py, S10).

Plays one episode (stage / policy / seed) and writes the per-turn ``l2_turn_summary`` trajectory the env already
emits at every turn end (CONTRACT v0.1 §4 fields) as one JSON file. ``bridge/l2_calibrator.calibrate_trajectories``
takes its ``l2_turn_summaries`` list directly as ``sim_summaries``.

Public information only: the summaries are the player's own public counters (cities, pop, yields, era score,
explored tiles, met civs / city-states, camps seen, techs / civics, military strength). The payload is checked
against both the simulator's ``FORBIDDEN_KEYS`` and the bridge's ``FORBIDDEN_PRIVATE_KEYS`` before it is written.

Usage::

    python -m sim.l2_runner --stage classical --policy classic --seed 0 --out runs/sim_l2.json
    python -m sim.l2_runner --stage ancient --policy classic --seed 0 --out runs/sim_l2.json --real idle_log.txt
    python -m sim.l2_runner --stage medieval --difficulty king --policy conquest --seed 0 \
        --obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1      # S34: CONTRACT v0.4 bundle (opt-in)

``--real`` (a vic666idle JSON summary list / ``{"l2_turn_summaries": [...]}`` file, or a sanitized ``VIC666*|``
stream log) also prints the L2 calibration report (✅ / ❌ / ⚠️ / ⬜ / 🔄) for the two trajectories.

S34: ``--obs-units-layout`` / ``--obs-cities-layout`` (default ``"legacy"`` both: S33 L2 continuity)
open the v0.4 bundle as an opt-in. With both at ``"legacy"`` the output is byte-identical to the pre-S34 CLI; any
other choice adds the two top-level keys ``obs_units_layout`` / ``obs_cities_layout`` (layout names, public).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from sim.env import Civ6EraEnv
from sim.replay_inspector import (
    POLICIES,
    add_layout_args,
    builtin_policy,
    forbidden_keys_in,
    layout_config,
    layout_tag,
)
from sim.rules import DIFFICULTY_CHOICES

L2_SCHEMA = "vic666reg.sim_l2_trajectory/1"
OUTCOME_FIELDS = (
    "survived",
    "won",
    "ended_turn",
    "cities_count",
    "techs_completed",
    "civics_completed",
    "era_score",
)

PolicyFn = Callable[[Mapping[str, np.ndarray]], int]


def check_public(payload: Any) -> None:
    """Raise ValueError if ``payload`` carries a hidden / AI-private key (simulator or bridge list)."""
    bad = forbidden_keys_in(payload)
    if bad:
        raise ValueError(f"forbidden keys in L2 payload: {bad}")
    try:
        from bridge.idle_importer import validate_no_forbidden_keys
    except ImportError:  # pragma: no cover - bridge is part of the repository
        return
    validate_no_forbidden_keys(payload)


def run_l2_trajectory(
    env: Civ6EraEnv,
    policy_fn: PolicyFn,
    seed: int,
    *,
    policy_name: str = "",
    max_turns: int | None = None,
) -> dict[str, Any]:
    """Play from ``env.reset(seed=seed)`` and collect every turn-end ``l2_turn_summary``.

    Stops at the end of the episode, or once the summary of turn ``max_turns`` has been recorded. Read-only: the
    runner only calls ``reset`` / ``step`` with the policy's actions and reads ``info``.
    """
    obs, info = env.reset(seed=seed)
    summaries: list[dict[str, Any]] = [
        dict(s) for s in info.get("l2_turn_summaries") or []
    ]
    done = False
    steps = 0
    while not done:
        if max_turns is not None and summaries and summaries[-1]["turn"] >= max_turns:
            break
        obs, _r, term, trunc, info = env.step(int(policy_fn(obs)))
        steps += 1
        summaries.extend(dict(s) for s in info["l2_turn_summaries"])
        done = bool(term or trunc)
    if max_turns is not None:
        summaries = [s for s in summaries if s["turn"] <= max_turns]
    metrics = info["episode_metrics"] if done else env.episode_metrics()
    payload: dict[str, Any] = {
        "schema": L2_SCHEMA,
        "source": "vic666reg-sim",
        "stage": env.stage,
        "difficulty": str(env.config["difficulty"]).lower(),
        "policy": policy_name,
        "seed": int(seed),
        "max_turns": int(env.max_turns),
        "turn_limit": None if max_turns is None else int(max_turns),
        "complete": done,
        "steps": steps,
        "fields": list(summaries[0]) if summaries else [],
        "l2_turn_summaries": summaries,
        "outcome": {
            k: (bool(metrics[k]) if k in ("survived", "won") else int(metrics[k]))
            for k in OUTCOME_FIELDS
        },
    }
    check_public(payload)
    return payload


def load_real_summaries(path: str | Path) -> list[dict[str, Any]]:
    """Real vic666idle summaries: a JSON list, a JSON object with ``l2_turn_summaries`` / ``turn_summaries``,
    or a sanitized ``VIC666*|`` stream log (parsed by ``bridge.idle_importer.parse_idle_stream_lines``)."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        from bridge.idle_importer import parse_idle_stream_lines

        return parse_idle_stream_lines(text.splitlines())
    if isinstance(data, Mapping):
        for key in ("l2_turn_summaries", "turn_summaries"):
            if key in data:
                return list(data[key])
        raise ValueError(
            f"{path}: JSON object without 'l2_turn_summaries' / 'turn_summaries'"
        )
    if isinstance(data, list):
        return list(data)
    raise ValueError(f"{path}: unsupported JSON payload")


def calibrate(
    payload: Mapping[str, Any], real_summaries: Sequence[Mapping[str, Any]]
) -> Any:
    """``bridge.l2_calibrator.calibrate_trajectories(sim, real)`` for a runner payload."""
    from bridge.l2_calibrator import calibrate_trajectories

    return calibrate_trajectories(payload["l2_turn_summaries"], real_summaries)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Export the simulator's per-turn L2 summary trajectory (JSON)."
    )
    ap.add_argument(
        "--stage", default="classical", choices=("ancient", "classical", "medieval")
    )
    ap.add_argument("--policy", default="classic", choices=POLICIES)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--max-turns", type=int, default=None, help="stop after this turn's summary"
    )
    ap.add_argument(
        "--out",
        default=None,
        help="JSON output path (parent folders are created); default stdout",
    )
    ap.add_argument(
        "--real",
        default=None,
        help="vic666idle summaries (JSON or VIC666 stream log) to calibrate",
    )
    ap.add_argument(
        "--difficulty",
        default="deity",
        type=str.lower,
        choices=DIFFICULTY_CHOICES,
        help="S11 curriculum difficulty (CONTRACT v0.3.2 §5.3); default deity",
    )
    add_layout_args(ap)
    args = ap.parse_args(argv)
    # S33: L2 (vic666idle) continuity -- the CLI keeps the pre-v0.4 "legacy" observation layouts explicitly.
    # S34: the v0.4 bundle is an opt-in (--obs-units-layout / --obs-cities-layout); the default stays legacy.
    env = Civ6EraEnv(
        {"stage": args.stage, "difficulty": args.difficulty, **layout_config(args)}
    )
    payload = run_l2_trajectory(
        env,
        builtin_policy(args.policy, args.seed),
        args.seed,
        policy_name=args.policy,
        max_turns=args.max_turns,
    )
    tag = layout_tag(args)
    if tag:
        payload.update(tag)
        check_public(payload)
    text = json.dumps(payload, ensure_ascii=False, indent=1, sort_keys=True)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
        sys.stderr.write(
            f"wrote {len(payload['l2_turn_summaries'])} turn summaries "
            f"(T{payload['l2_turn_summaries'][0]['turn'] if payload['l2_turn_summaries'] else '-'}"
            f"~T{payload['l2_turn_summaries'][-1]['turn'] if payload['l2_turn_summaries'] else '-'})"
            f" -> {out}\n"
        )
    elif not args.real:
        sys.stdout.write(text + "\n")
    if args.real:
        report = calibrate(payload, load_real_summaries(args.real))
        sys.stdout.write(report.to_markdown())
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
