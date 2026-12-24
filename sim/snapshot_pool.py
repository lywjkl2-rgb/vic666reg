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

import copy
import json
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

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


RELAY_MODE_ERA = "era"  # implicit mode of play_to_era_relay snapshots (no "relay_mode" key, pre-S13 format)
RELAY_MODE_SIEGE_CONTACT = "siege_contact"  # S13 / CONTRACT v0.3.2 §5.4 reverse curriculum
RELAY_MODES = (RELAY_MODE_ERA, RELAY_MODE_SIEGE_CONTACT)


def snapshot_contract_version(snap: dict[str, Any]) -> str | None:
    """S17: the ``"contract_version"`` tag of a snapshot (``None`` for snapshots taken before S17)."""
    v = snap.get("contract_version")
    return None if v is None else str(v)


def snapshot_relay_mode(snap: dict[str, Any]) -> str:
    """S13: ``"siege_contact"`` for reverse-curriculum snapshots, ``"era"`` for (key-less) era-relay snapshots."""
    mode = snap.get("relay_mode", RELAY_MODE_ERA)
    if mode not in RELAY_MODES:
        raise ValueError(f"unknown relay_mode {mode!r} (expected one of {RELAY_MODES})")
    return str(mode)


def siege_contact(world: Any, min_units: int = 2, max_dist: int = 3,
                  max_known_hp: float | None = None, min_known_hp: float | None = None) -> dict[str, int] | None:
    """S13 / CONTRACT v0.3.2 §5.4 contact test on *public* information only.

    True when the player is at war with a major AI whose capital the player already knows
    (``world.known_cities``: the player's last-seen city memory and its ``capital`` flag) and at least
    ``min_units`` of the player's own combat units stand within hex distance ``max_dist`` of that
    remembered capital tile. ``max_known_hp`` (optional, S13) also asks that the player's remembered total HP
    of that capital (``known_cities[cid]["hp"]``: city + wall HP when last seen) be at most this value --
    a tighter, still public, "closer to the goal" start for the reverse curriculum. ``min_known_hp``
    (optional, S15 / CONTRACT v0.3.4) is the matching exclusive lower bound, so that a capital only counts when
    ``min_known_hp < known_hp <= max_known_hp`` (disjoint HP bands such as (25, 50]); ``None`` = no bound.
    Returns ``{"target", "city_id", "r", "c", "units"}`` (most units first, then
    lowest city id) or ``None``. Hidden state (AI units, the city's true current owner) is never read.
    """
    from sim.hexgrid import dist
    from sim.world import PLAYER

    own = [(u["r"], u["c"]) for u in world.units_of(PLAYER).values() if world.is_combat(u["type"])]
    if len(own) < min_units:
        return None
    best: dict[str, int] | None = None
    for cid in sorted(world.known_cities):
        kc = world.known_cities[cid]
        pid = int(kc["owner"])
        if not kc.get("capital") or not (1 <= pid < world.n_major) or not world.players[pid]["at_war"]:
            continue
        if max_known_hp is not None and float(kc["hp"]) > max_known_hp:
            continue
        if min_known_hp is not None and float(kc["hp"]) <= min_known_hp:
            continue
        n = sum(1 for r, c in own if dist(r, c, kc["r"], kc["c"]) <= max_dist)
        if n >= min_units and (best is None or n > best["units"]):
            best = {"target": pid, "city_id": int(cid), "r": int(kc["r"]), "c": int(kc["c"]), "units": n}
    return best


def play_to_siege_contact(env: Any, policy: Policy, seed: int, *, min_units: int = 2, max_dist: int = 3,
                          max_turn: int | None = None, max_known_hp: float | None = None,
                          min_known_hp: float | None = None) -> dict[str, Any] | None:
    """S13 reverse curriculum (CONTRACT v0.3.2 §5.4): play ``env`` from T1 with ``policy`` and return the
    snapshot at the first decision point where :func:`siege_contact` holds (``max_known_hp`` and the S15
    exclusive lower bound ``min_known_hp`` passed through).

    The snapshot is ``env.export_snapshot()`` (the era-relay format: ``seed``, ``config``, ``turn`` and the
    full state) plus the top-level key ``"relay_mode": "siege_contact"``, which ``env.load_snapshot``
    ignores. Returns ``None`` if the episode ends (or passes ``max_turn``) first. Use training seeds
    (``>= 1_000_000``) for curriculum pools; held-out evaluation always starts at T1.
    """
    obs, _ = env.reset(seed=seed)
    w = env.world
    while True:
        if env.done or (max_turn is not None and w.turn > max_turn):
            return None
        if siege_contact(w, min_units, max_dist, max_known_hp, min_known_hp) is not None:
            snap = env.export_snapshot()
            snap["relay_mode"] = RELAY_MODE_SIEGE_CONTACT
            return snap
        obs, *_ = env.step(int(policy(obs)))


LADDER_THRESHOLDS: tuple[int | None, ...] = (None, 100, 50, 25)  # CONTRACT v0.3.3 §5.4, loosest first
LADDER_BANDS: tuple[tuple[int, int], ...] = ((0, 25), (25, 50), (50, 100))  # S15: disjoint (min, max] bands

LadderKey = float | None | tuple[float | None, float | None]


def _ladder_bounds(key: LadderKey) -> tuple[float | None, float | None]:
    """``(min_known_hp, max_known_hp)`` of a ladder entry: ``t`` -> ``(None, t)``, ``(lo, hi)`` -> ``(lo, hi)``."""
    if isinstance(key, tuple):
        if len(key) != 2:
            raise ValueError(f"an HP band must be a (min_known_hp, max_known_hp) pair, got {key!r}")
        lo, hi = key
        if lo is not None and hi is not None and not lo < hi:
            raise ValueError(f"empty HP band {key!r}: need min_known_hp < max_known_hp")
        return lo, hi
    return None, key


def play_to_siege_ladder(env: Any, policy: Policy, seed: int, *,
                         thresholds: Iterable[LadderKey] = LADDER_THRESHOLDS, min_units: int = 2,
                         max_dist: int = 3, max_turn: int | None = None) -> dict[LadderKey, dict[str, Any]]:
    """S14 (CONTRACT v0.3.3 §5.4): one pass from T1 -> ``{threshold: siege_contact snapshot}``.

    Plays ``seed`` once and, for every entry ``t`` in ``thresholds``, takes the snapshot at the first decision
    point where :func:`siege_contact` holds for that entry. An entry is either a plain upper bound
    ``max_known_hp`` (``None`` = plain contact; S14) or, since S15, a disjoint band ``(min_known_hp,
    max_known_hp)`` meaning ``min_known_hp < known_hp <= max_known_hp`` (either side may be ``None``); the dict
    is keyed by the entries as given. Each snapshot is byte-identical to ``play_to_siege_contact(env, policy,
    seed, max_known_hp=..., min_known_hp=..., ...)`` for a deterministic ``policy`` (same trajectory, same
    first decision point). Entries never reached before the episode ends (or passes ``max_turn``) are left
    out of the dict. For plain upper bounds a tighter bound implies the looser ones, so the turns are ordered
    ``turn(None) <= turn(100) <= turn(50) <= turn(25)``; disjoint bands carry no such order (a remembered HP
    can jump over a band). Public information only (see :func:`siege_contact`).
    """
    pending = list(dict.fromkeys(thresholds))
    bounds = {t: _ladder_bounds(t) for t in pending}
    out: dict[LadderKey, dict[str, Any]] = {}
    obs, _ = env.reset(seed=seed)
    w = env.world
    while pending:
        if env.done or (max_turn is not None and w.turn > max_turn):
            break
        hit = [t for t in pending
               if siege_contact(w, min_units, max_dist, bounds[t][1], bounds[t][0]) is not None]
        if hit:
            snap = env.export_snapshot()
            snap["relay_mode"] = RELAY_MODE_SIEGE_CONTACT
            for i, t in enumerate(hit):
                out[t] = snap if i == 0 else copy.deepcopy(snap)
                pending.remove(t)
            if not pending:
                break
        obs, *_ = env.step(int(policy(obs)))
    return out


CAPTURE_COUNTDOWN_KS: tuple[int, ...] = (1, 2, 4, 8)  # S20 (S19 §6.1 #3): reverse time ladder


def _player_ai_capitals(w: Any) -> set[int]:
    from sim.world import PLAYER

    return {int(cid) for cid, ct in w.cities.items()
            if int(ct["owner"]) == PLAYER and ct.get("orig_capital") and 1 <= int(ct["orig_owner"]) < w.n_major}


def play_to_capture_countdown(env: Any, policy: Policy, seed: int, *,
                              turns_before_capture: Iterable[int] = CAPTURE_COUNTDOWN_KS,
                              max_turn: int | None = None,
                              info: dict[str, Any] | None = None) -> dict[int, dict[str, Any] | None]:
    """S20 reverse *time* ladder (S19 §6.1 #3): play ``seed`` with ``policy`` and, if the player captures a major
    AI's original capital on turn ``T_cap``, return for every ``k`` the snapshot taken at the start (first
    decision point) of turn ``T_cap - k``.

    Only the last ``max(k) + 1`` turn-start snapshots are kept (ring buffer). The result always has one entry per
    ``k``: ``None`` when no capital falls (by the end of the episode, or by ``max_turn``) or when ``T_cap - k < 1``.
    Each snapshot is the ``env.export_snapshot()`` of that moment (so it carries ``contract_version``) plus the
    top-level keys ``"relay_mode": "siege_contact"`` (loads through ``rl.relay`` validation like the contact
    pools) and ``"turns_before_capture": k``; ``env.load_snapshot`` ignores both and ``state_hash`` is unchanged.

    Replaying the *same actions* from snapshot ``k`` re-creates the capture exactly ``k`` turns later (the
    simulator is deterministic). A stateful policy started fresh from it may play differently (the classic
    policies count their production picks). ``info``, if given, receives ``capture_turn`` and ``city_id``
    (developer metadata, never stored in a snapshot). The episode stops at the capture (a conquest win ends
    classical / medieval games), so this costs one ordinary playthrough.
    """
    from collections import deque

    ks = sorted({int(k) for k in turns_before_capture})
    if not ks or ks[0] < 1:
        raise ValueError(f"turns_before_capture must be positive integers, got {list(turns_before_capture)!r}")
    out: dict[int, dict[str, Any] | None] = {k: None for k in ks}
    ring: deque[tuple[int, dict[str, Any]]] = deque(maxlen=ks[-1] + 1)
    obs, _ = env.reset(seed=seed)
    w = env.world
    last_turn: int | None = None
    while not env.done:
        if max_turn is not None and w.turn > max_turn:
            return out
        if w.turn != last_turn:
            last_turn = int(w.turn)
            ring.append((last_turn, env.export_snapshot()))
        t_step = int(w.turn)
        before = int(w.p["captured_ai_capitals"])
        held = _player_ai_capitals(w)
        obs, *_ = env.step(int(policy(obs)))
        if int(w.p["captured_ai_capitals"]) > before:
            if max_turn is not None and t_step > max_turn:
                return out
            by_turn = dict(ring)
            for k in ks:
                snap = by_turn.get(t_step - k)
                if snap is not None:
                    snap = copy.deepcopy(snap)
                    snap["relay_mode"] = RELAY_MODE_SIEGE_CONTACT
                    snap["turns_before_capture"] = int(k)
                    out[k] = snap
            if info is not None:
                new = sorted(_player_ai_capitals(w) - held)
                info.update(capture_turn=t_step, city_id=new[0] if new else None)
            return out
    return out


def play_to_era_relay(env: Any, policy: Policy, seed: int, target_era: int = 1) -> dict[str, Any] | None:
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
    S13: likewise one relay mode per pool (``"era"`` or ``"siege_contact"``); the ``relay_mode`` key is kept
    as is through ``add`` / ``save`` / ``load``.
    S17: ``contract_versions`` is the set of ``"contract_version"`` tags in the pool (``None`` for pre-S17
    snapshots without one) and ``contract_version`` the tag shared by every snapshot (``None`` when the pool is
    empty, mixed or untagged). Mixing is allowed (old pools keep working); ``load(path, contract_version=...)``
    refuses a pool with any other or missing tag.
    """

    def __init__(self, snaps: Iterable[dict[str, Any]] = ()) -> None:
        self.snaps: list[dict[str, Any]] = []
        self.difficulty: str | None = None
        self.relay_mode: str | None = None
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
        mode = snapshot_relay_mode(snap)
        if self.relay_mode is not None and mode != self.relay_mode:
            raise ValueError(f"snapshot relay_mode {mode!r} does not match the pool's {self.relay_mode!r}")
        self.difficulty = diff
        self.relay_mode = mode
        self.snaps.append(snap)

    @property
    def contract_versions(self) -> frozenset[str | None]:
        return frozenset(snapshot_contract_version(s) for s in self.snaps)

    @property
    def contract_version(self) -> str | None:
        vs = self.contract_versions
        return next(iter(vs)) if len(vs) == 1 else None

    def check_env(self, env: Any) -> None:
        """Raise ``ValueError`` if ``env`` runs at another difficulty than this pool's snapshots, or (S44) with
        another ``max_turns`` (T80 pool / T120 env) or other opt-in v0.6 rules."""
        if self.difficulty is None:
            return
        from sim.rules import normalize_difficulty

        env_diff = normalize_difficulty(env.config["difficulty"])
        if env_diff != self.difficulty:
            raise ValueError(f"snapshot pool difficulty {self.difficulty!r} != env difficulty {env_diff!r}")
        from sim.env import V06_DEFAULTS

        for snap in self.snaps:
            cfg = snap.get("config", {})
            if "max_turns" in cfg and "max_turns" in env.config and cfg["max_turns"] != env.config["max_turns"]:
                raise ValueError(f"snapshot pool max_turns {cfg['max_turns']!r} != env {env.config['max_turns']!r}")
            for k, default in V06_DEFAULTS.items():
                if cfg.get(k, default) != env.config.get(k, default):
                    raise ValueError(f"snapshot pool {k} {cfg.get(k, default)!r} != env {env.config.get(k, default)!r}")

    def sample(self, rng: np.random.Generator) -> dict[str, Any]:
        if not self.snaps:
            raise ValueError("empty snapshot pool")
        return self.snaps[int(rng.integers(len(self.snaps)))]

    @classmethod
    def collect(cls, env: Any, policy: Policy, seeds: Iterable[int], target_era: int = 1) -> SnapshotPool:
        pool = cls()
        for s in seeds:
            snap = play_to_era_relay(env, policy, int(s), target_era)
            if snap is not None:
                pool.add(snap)
        return pool

    def save(self, path: str | Path) -> None:
        with Path(path).open("w", encoding="ascii") as fh:
            fh.writelines(dumps(snap) + "\n" for snap in self.snaps)

    @classmethod
    def load(cls, path: str | Path, difficulty: str | None = None,
             relay_mode: str | None = None, contract_version: str | None = None) -> SnapshotPool:
        """Read a JSONL pool; with ``difficulty`` / ``relay_mode`` given, refuse (``ValueError``) a pool of
        another difficulty / relay mode (S13); with ``contract_version`` given, refuse a pool in which any
        snapshot carries another tag or none (S17)."""
        with Path(path).open(encoding="ascii") as fh:
            pool = cls(json.loads(line) for line in fh if line.strip())
        if difficulty is not None and pool.difficulty is not None:
            from sim.rules import normalize_difficulty

            want = normalize_difficulty(difficulty)
            if pool.difficulty != want:
                raise ValueError(f"snapshot pool difficulty {pool.difficulty!r} != requested {want!r}")
        if relay_mode is not None and pool.relay_mode is not None and pool.relay_mode != relay_mode:
            raise ValueError(f"snapshot pool relay_mode {pool.relay_mode!r} != requested {relay_mode!r}")
        if contract_version is not None:
            bad = sorted(str(v) for v in pool.contract_versions - {contract_version})
            if bad:
                raise ValueError(f"snapshot pool contract_version(s) {bad} != requested {contract_version!r}")
        return pool
