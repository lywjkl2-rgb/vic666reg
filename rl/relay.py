"""Generate and validate training-only era starts. No policy actions are saved."""

import argparse
import hashlib
from pathlib import Path

from sim.snapshot_pool import SnapshotPool, play_to_era_relay

DIFFICULTIES = ("prince", "king", "emperor", "deity")
TRAIN_SEED_MIN = 1_000_000
HORIZONS = {"ancient": 30, "classical": 55, "medieval": 80}


def env_config(factory, stage, difficulty):
    from sim.env import Civ6EraEnv

    if difficulty not in DIFFICULTIES:
        raise ValueError("Unknown difficulty")
    config = {
        "stage": stage,
        "reward_mode": "sparse",
        "max_turns": HORIZONS[stage],
        "difficulty": difficulty,
    }
    if factory is Civ6EraEnv:
        from sim.rules import normalize_difficulty

        try:
            normalize_difficulty(difficulty)
        except ValueError as exc:
            raise ValueError(
                f"Simulator does not support difficulty {difficulty!r}. Update sim (king requires S12) or use --env mock for PPO tests."
            ) from exc
    return config


def pool_digest(path):
    if path is None:
        return None
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate(pool, stage, difficulty=None):
    if stage not in ("classical", "medieval") or not pool:
        raise ValueError("Expected a nonempty classical or medieval relay pool")
    turns = set()
    for snap in pool:
        if snap["seed"] < TRAIN_SEED_MIN:
            raise ValueError("Relay snapshots require training seeds >= 1000000")
        cfg = snap["config"]
        if difficulty and cfg.get("difficulty", "deity").lower() != difficulty.lower():
            raise ValueError("Relay snapshot difficulty mismatch")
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


def load_pool(path, stage, difficulty=None):
    return validate(SnapshotPool.load(path, difficulty=difficulty), stage, difficulty)


def checkpoint_policy(path):
    """Load once, then give each game its own sampling stream."""
    import torch

    from .ppo import PPO, tensors
    from .vec_env import stack

    torch.set_num_threads(1)
    agent = PPO()
    agent.restore(path, weights_only=True)
    agent.model.eval()

    def for_seed(seed):
        rng = torch.Generator().manual_seed(seed)

        @torch.inference_mode()
        def select(obs):
            logits, _ = agent.forward(tensors(stack([obs]), agent.device))
            return torch.multinomial(logits.softmax(-1), 1, generator=rng).item()

        return select

    return for_seed


def generate(
    output,
    size=40,
    seed_start=None,
    stage="classical",
    target_era=1,
    policies=None,
    checkpoint=None,
    difficulty="deity",
):
    from bridge.classic_policy import VICClassicConquestPolicy, VICClassicPolicy
    from sim.env import Civ6EraEnv
    from sim.random_agent import VICRandomPolicy

    if seed_start is None:
        seed_start = 1_200_000 if target_era == 2 else 1_100_000
    if seed_start < TRAIN_SEED_MIN or size < 1:
        raise ValueError("Use positive size and training seeds >= 1000000")
    if target_era == 2 and stage != "medieval":
        raise ValueError("T56 requires medieval stage")
    if output.exists():
        raise FileExistsError(output)
    sources = {
        "classic": lambda seed: VICClassicPolicy().select_action,
        "conquest": lambda seed: VICClassicConquestPolicy().select_action,
        "random": lambda seed: VICRandomPolicy(seed).select_action,
    }
    if policies is None:
        names = [] if checkpoint else ["classic", "random"]
    else:
        names = [name.strip() for name in policies.split(",")]
        if set(names) - sources.keys() or len(names) != len(set(names)):
            raise ValueError("Expected unique policies from classic,conquest,random")
    if checkpoint:
        names.append("checkpoint")
        sources["checkpoint"] = checkpoint_policy(checkpoint)
    if len(names) > size and (policies is not None or checkpoint):
        raise ValueError("Pool too small to include every requested policy")
    env = Civ6EraEnv(env_config(Civ6EraEnv, stage, difficulty))
    pool = SnapshotPool()
    for seed in range(seed_start, seed_start + 10 * size):
        # Rotate successful starts, retrying failures with a fresh seed.
        source = names[len(pool) % len(names)]
        snap = play_to_era_relay(
            env, sources[source](seed), seed, target_era=target_era
        )
        if snap is not None and not snap["decision"]["done"]:
            pool.add(snap)
        if len(pool) == size:
            break
    if len(pool) != size:
        raise RuntimeError("Not enough games reached the requested era")
    validate(pool, stage, difficulty)
    output.parent.mkdir(parents=True, exist_ok=True)
    pool.save(output)
    print("Policy rotation:", ",".join(names))
    print(f"Saved {size} snapshots, seeds {seed_start}..{seed}, to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--difficulty", choices=DIFFICULTIES, default="deity")
    parser.add_argument(
        "--policies",
        help="Comma-separated classic,conquest,random (default classic,random without checkpoint)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Use VIC-Zero alone or append it to explicit --policies",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, default=40)
    parser.add_argument(
        "--seed-start", type=int, help="Default T31 1100000, T56 1200000"
    )
    parser.add_argument(
        "--stage", choices=["classical", "medieval"], default="classical"
    )
    parser.add_argument("--target-era", choices=[1, 2], type=int, default=1)
    generate(**vars(parser.parse_args()))
