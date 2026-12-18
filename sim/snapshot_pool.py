"""Stage 4 era-relay snapshots (sim/snapshot_pool.py, S04 / CONTRACT v0.2.1).

A *relay snapshot* is the full ``Civ6EraEnv.export_snapshot()`` state taken at
the first decision after the T30 -> T31 Ancient -> Classical transition of a
``stage="classical"`` game: strategic stockpiles (iron/horses), the Ancient era
judgement (dark/normal/golden), Oligarchy, wall HP pools and every unit
(battering rams included) are in it. Restoring it with
``env.load_snapshot(snap)`` and replaying the same actions reproduces the same
``state_hash()`` sequence bit for bit (tests/sim/test_s04_v021_rules.py).

Snapshots are plain JSON (arrays are zlib+base64 inside the dict), so they can
be written to disk and shared between rollout workers. They are simulator
states only -- no game files, saves or real play logs are involved.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional

import numpy as np

Policy = Callable[[dict[str, np.ndarray]], int]


def dumps(snap: dict[str, Any]) -> str:
    """Canonical JSON text of a snapshot (sorted keys, no whitespace)."""
    return json.dumps(snap, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def save_snapshot(snap: dict[str, Any], path: str | Path) -> None:
    Path(path).write_text(dumps(snap), encoding="ascii")


def read_snapshot(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="ascii"))


def play_to_era_relay(env: Any, policy: Policy, seed: int) -> Optional[dict[str, Any]]:
    """Play ``env`` (stage='classical') from ``seed`` until the Classical era starts.

    Returns the snapshot at the first decision of T31 (after the T30 era judgement), or ``None``
    if the episode ended before the transition (e.g. capital lost).
    """
    if getattr(env, "stage", "ancient") != "classical":
        raise ValueError("era-relay snapshots need a stage='classical' env")
    obs, _ = env.reset(seed=seed)
    w = env.world
    while int(w.p["era"]) < 1:
        if env.done:
            return None
        obs, _, terminated, truncated, _ = env.step(int(policy(obs)))
        if (terminated or truncated) and int(w.p["era"]) < 1:
            return None
    return env.export_snapshot()


class SnapshotPool:
    """A small in-memory pool of relay snapshots with JSONL persistence."""

    def __init__(self, snaps: Iterable[dict[str, Any]] = ()) -> None:
        self.snaps: list[dict[str, Any]] = list(snaps)

    def __len__(self) -> int:
        return len(self.snaps)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return iter(self.snaps)

    def add(self, snap: dict[str, Any]) -> None:
        self.snaps.append(snap)

    def sample(self, rng: np.random.Generator) -> dict[str, Any]:
        if not self.snaps:
            raise ValueError("empty snapshot pool")
        return self.snaps[int(rng.integers(len(self.snaps)))]

    @classmethod
    def collect(cls, env: Any, policy: Policy, seeds: Iterable[int]) -> "SnapshotPool":
        pool = cls()
        for s in seeds:
            snap = play_to_era_relay(env, policy, int(s))
            if snap is not None:
                pool.add(snap)
        return pool

    def save(self, path: str | Path) -> None:
        with Path(path).open("w", encoding="ascii") as fh:
            for snap in self.snaps:
                fh.write(dumps(snap) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> "SnapshotPool":
        with Path(path).open(encoding="ascii") as fh:
            return cls(json.loads(line) for line in fh if line.strip())
