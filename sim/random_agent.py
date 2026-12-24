"""VIC-Random baseline (sim/random_agent.py).

Uniformly samples one legal action from ``obs["action_mask"]``. It is the
throughput probe and lower-bound baseline of docs/ARCHITECTURE.md §3; it
uses no game knowledge at all (anti-bias by construction).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


class VICRandomPolicy:
    """Uniform-random policy over the CONTRACT v0.1 legal action mask."""

    name = "VIC-Random"

    def __init__(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(seed)

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

    def select_action(self, obs: Mapping[str, np.ndarray]) -> int:
        legal = np.flatnonzero(obs["action_mask"])
        if legal.size == 0:
            raise ValueError("action_mask has no legal action")
        return int(legal[self.rng.integers(legal.size)])


def run_episode(env: Any, policy: Any, seed: int) -> dict[str, Any]:
    """Play one episode; returns steps, final info and a few invariant counters."""
    obs, info = env.reset(seed=seed)
    if hasattr(policy, "reset"):
        policy.reset()
    steps = 0
    turn_summaries = 0
    empty_masks = 0
    done = False
    reward = 0.0
    while not done:
        action = policy.select_action(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        steps += 1
        done = bool(terminated or truncated)
        turn_summaries += len(info.get("l2_turn_summaries") or [])
        if not done and not obs["action_mask"].any():
            empty_masks += 1
    return {
        "seed": seed,
        "steps": steps,
        "reward": float(reward),
        "turn_summaries": turn_summaries,
        "empty_masks": empty_masks,
        "episode_metrics": info["episode_metrics"],
        "behavior_descriptor": info["behavior_descriptor"],
    }
