"""Generate and validate training-only era starts. No policy actions are saved."""

import argparse
import hashlib
from pathlib import Path

from sim.snapshot_pool import SnapshotPool, play_to_era_relay

TRAIN_SEED_MIN = 1_000_000
HORIZONS = {"ancient": 30, "classical": 55, "medieval": 80}


def pool_digest(path):
    if path is None:
        return None
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate(pool, stage):
    if stage not in ("classical", "medieval") or not pool:
        raise ValueError("Expected a nonempty classical or medieval relay pool")
    turns = set()
    for snap in pool:
        if snap["seed"] < TRAIN_SEED_MIN:
            raise ValueError("Relay snapshots require training seeds >= 1000000")
        cfg = snap["config"]
        if (
            cfg["stage"] != stage
            or cfg["max_turns"] != HORIZONS[stage]
            or cfg["reward_mode"] != "sparse"
        ):
            raise ValueError("Incompatible relay snapshot configuration")
        turn = snap["turn"]
        turns.add(turn)
        era = {31: 1, 56: 2}.get(turn)
        if (
            era is None
            or turn > HORIZONS[stage]
            or snap["p"]["era"] != era
            or snap["decision"]["done"]
            or len(turns) > 1
        ):
            raise ValueError(
                "Expected live snapshots at a single era boundary (T31 or T56)"
            )
    return pool


def load_pool(path, stage):
    return validate(SnapshotPool.load(path), stage)


def generate(output, size=40, seed_start=1_100_000, stage="classical", target_era=1):
    from bridge.classic_policy import VICClassicPolicy
    from sim.env import Civ6EraEnv
    from sim.random_agent import VICRandomPolicy

    if seed_start < TRAIN_SEED_MIN or size < 1:
        raise ValueError("Use positive size and training seeds >= 1000000")
    if target_era == 2 and stage != "medieval":
        raise ValueError("T56 requires medieval stage")
    if output.exists():
        raise FileExistsError(output)
    env = Civ6EraEnv(
        {"stage": stage, "reward_mode": "sparse", "max_turns": HORIZONS[stage]}
    )
    pool = SnapshotPool()
    for seed in range(seed_start, seed_start + 10 * size):
        policy = VICClassicPolicy() if len(pool) % 2 == 0 else VICRandomPolicy(seed)
        kwargs = {} if stage == "classical" else {"target_era": target_era}
        snap = play_to_era_relay(env, policy.select_action, seed, **kwargs)
        if snap is not None and not snap["decision"]["done"]:
            pool.add(snap)
        if len(pool) == size:
            break
    if len(pool) != size:
        raise RuntimeError("Not enough games reached the requested era")
    validate(pool, stage)
    output.parent.mkdir(parents=True, exist_ok=True)
    pool.save(output)
    print(f"Saved {size} snapshots, seeds {seed_start}..{seed}, to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, default=40)
    parser.add_argument("--seed-start", type=int, default=1_100_000)
    parser.add_argument(
        "--stage", choices=["classical", "medieval"], default="classical"
    )
    parser.add_argument("--target-era", choices=[1, 2], type=int, default=1)
    generate(**vars(parser.parse_args()))
