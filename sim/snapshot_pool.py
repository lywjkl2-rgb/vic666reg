"""Stage 4 era-relay snapshots (sim/snapshot_pool.py, S04 / CONTRACT v0.2.1, S05 / CONTRACT v0.3 §3).

``target_era=2`` (stage='medieval') gives the T56 Medieval relay start; everything below applies to it too.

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


def snapshot_difficulty(snap: dict[str, Any]) -> str:
    """S11: canonical difficulty key ('PRINCE' / 'EMPEROR' / 'DEITY') a snapshot was taken at.

    Snapshots from before S11 always carry ``config['difficulty'] == 'DEITY'``; a snapshot without the
    key is treated as DEITY (the only difficulty that existed).
    """
    from sim.rules import normalize_difficulty

    return normalize_difficulty(snap.get("config", {}).get("difficulty", "DEITY"))


def play_to_era_relay(env: Any, policy: Policy, seed: int, target_era: int = 1) -> Optional[dict[str, Any]]:
    """Play ``env`` from ``seed`` until era ``target_era`` starts and return the snapshot there.

    ``target_era=1``: first decision of T31 (Classical, after the T30 judgement; stage 'classical' or 'medieval').
    ``target_era=2``: first decision of T56 (Medieval, after the T55 judgement; stage 'medieval' only).
    Returns ``None`` if the episode ended before the transition (e.g. capital lost or a conquest win).
    """
    stage = getattr(env, "stage", "ancient")
    allowed = {1: ("classical", "medieval"), 2: ("medieval",)}
    if target_era not in allowed:
        raise ValueError(f"target_era must be 1 or 2, got {target_era!r}")
    if stage not in allowed[target_era]:
        raise ValueError(f"target_era={target_era} needs a stage in {allowed[target_era]}, got {stage!r}")
    obs, _ = env.reset(seed=seed)
    w = env.world
    while int(w.p["era"]) < target_era:
        if env.done:
            return None
        obs, _, terminated, truncated, _ = env.step(int(policy(obs)))
        if (terminated or truncated) and int(w.p["era"]) < target_era:
            return None
    return env.export_snapshot()


class SnapshotPool:
    """A small in-memory pool of relay snapshots with JSONL persistence.

    S11: every snapshot in a pool has the same difficulty; ``add`` raises ``ValueError`` on a mismatch,
    and ``check_env`` / ``load(path, difficulty=...)`` refuse a pool taken at another difficulty
    (``Civ6EraEnv.load_snapshot`` refuses it too).
    """

    def __init__(self, snaps: Iterable[dict[str, Any]] = ()) -> None:
        self.snaps: list[dict[str, Any]] = []
        self.difficulty: str | None = None
        for snap in snaps:
            self.add(snap)

    def __len__(self) -> int:
        return len(self.snaps)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return iter(self.snaps)

    def add(self, snap: dict[str, Any]) -> None:
        diff = snapshot_difficulty(snap)
        if self.difficulty is not None and diff != self.difficulty:
            raise ValueError(f"snapshot difficulty {diff!r} does not match the pool's {self.difficulty!r}")
        self.difficulty = diff
        self.snaps.append(snap)

    def check_env(self, env: Any) -> None:
        """Raise ``ValueError`` if ``env`` runs at another difficulty than this pool's snapshots."""
        if self.difficulty is None:
            return
        from sim.rules import normalize_difficulty

        env_diff = normalize_difficulty(env.config["difficulty"])
        if env_diff != self.difficulty:
            raise ValueError(f"snapshot pool difficulty {self.difficulty!r} != env difficulty {env_diff!r}")

    def sample(self, rng: np.random.Generator) -> dict[str, Any]:
        if not self.snaps:
            raise ValueError("empty snapshot pool")
        return self.snaps[int(rng.integers(len(self.snaps)))]

    @classmethod
    def collect(cls, env: Any, policy: Policy, seeds: Iterable[int], target_era: int = 1) -> "SnapshotPool":
        pool = cls()
        for s in seeds:
            snap = play_to_era_relay(env, policy, int(s), target_era)
            if snap is not None:
                pool.add(snap)
        return pool

    def save(self, path: str | Path) -> None:
        with Path(path).open("w", encoding="ascii") as fh:
            for snap in self.snaps:
                fh.write(dumps(snap) + "\n")

    @classmethod
    def load(cls, path: str | Path, difficulty: str | None = None) -> "SnapshotPool":
        """Read a JSONL pool; with ``difficulty`` given, refuse (``ValueError``) a pool of another difficulty."""
        with Path(path).open(encoding="ascii") as fh:
            pool = cls(json.loads(line) for line in fh if line.strip())
        if difficulty is not None and pool.difficulty is not None:
            from sim.rules import normalize_difficulty

            want = normalize_difficulty(difficulty)
            if pool.difficulty != want:
                raise ValueError(f"snapshot pool difficulty {pool.difficulty!r} != requested {want!r}")
        return pool
