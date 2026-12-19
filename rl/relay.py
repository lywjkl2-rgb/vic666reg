"""Generate and validate training-only era starts. No policy actions are saved."""

import argparse
import hashlib
import math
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
    modes = set()
    levels = set()
    for snap in pool:
        mode = snap.get("relay_mode", "era")
        modes.add(mode)
        if mode not in ("era", "siege_contact") or len(modes) > 1:
            raise ValueError("Expected a single relay_mode: era or siege_contact")
        if not isinstance(snap["seed"], int) or snap["seed"] < TRAIN_SEED_MIN:
            raise ValueError("Relay snapshots require training seeds >= 1000000")
        cfg = snap["config"]
        level = cfg.get("difficulty", "deity").lower()
        levels.add(level)
        if (
            len(levels) > 1
            or level not in DIFFICULTIES
            or (difficulty and level != difficulty.lower())
        ):
            raise ValueError("Relay snapshot difficulty mismatch")
        if (
            cfg["stage"] != stage
            or cfg["max_turns"] != HORIZONS[stage]
            or cfg["reward_mode"] != "sparse"
        ):
            raise ValueError("Incompatible relay snapshot configuration")
        turn = snap["turn"]
        if (
            type(turn) is not int
            or not 1 <= turn < HORIZONS[stage]
            or snap["decision"]["done"]
        ):
            raise ValueError("Expected a live in-horizon snapshot")
        if mode == "siege_contact":
            continue
        turns.add(turn)
        era = {31: 1, 56: 2}.get(turn)
        if era is None or snap["p"]["era"] != era or len(turns) > 1:
            raise ValueError(
                "Expected live snapshots at a single era boundary (T31 or T56)"
            )
    return pool


def load_pool(path, stage, difficulty=None, relay_mode=None):
    return validate(
        SnapshotPool.load(path, difficulty=difficulty, relay_mode=relay_mode),
        stage,
        difficulty,
    )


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
    output=None,
    size=40,
    seed_start=None,
    stage="classical",
    target_era=1,
    policies=None,
    checkpoint=None,
    difficulty="deity",
    target=None,
    max_known_hp=None,
    ladder_hp=None,
    output_prefix=None,
):
    from bridge.classic_policy import VICClassicConquestPolicy, VICClassicPolicy
    from sim import snapshot_pool
    from sim.env import Civ6EraEnv
    from sim.random_agent import VICRandomPolicy

    ladder = ladder_hp is not None
    target = target or ("siege_contact" if ladder else "era")
    if ladder:
        if (
            output is not None
            or not output_prefix
            or max_known_hp is not None
            or target != "siege_contact"
        ):
            raise ValueError(
                "--ladder-hp requires --output-prefix and siege_contact without --max-known-hp"
            )
        thresholds = [
            None if x.strip().lower() == "none" else int(x)
            for x in ladder_hp.split(",")
        ]
        if len(set(thresholds)) != len(thresholds) or any(
            t is not None and t < 0 for t in thresholds
        ):
            raise ValueError("Expected distinct nonnegative HP thresholds or none")
        paths = {
            t: Path(
                f"{output_prefix}_" + ("contact" if t is None else f"hp{t}") + ".jsonl"
            )
            for t in thresholds
        }
    else:
        if not output or output_prefix is not None:
            raise ValueError(
                "Use --output for single pools or --ladder-hp with --output-prefix"
            )
        paths = {max_known_hp: Path(output)}
    if max_known_hp is not None and (
        target != "siege_contact" or not math.isfinite(max_known_hp) or max_known_hp < 0
    ):
        raise ValueError(
            "max_known_hp requires siege_contact and a finite nonnegative threshold"
        )
    if target not in ("era", "siege_contact"):
        raise ValueError("Unknown relay target")
    contact = getattr(snapshot_pool, "play_to_siege_contact", None)
    if not ladder and target == "siege_contact" and contact is None:
        raise RuntimeError(
            "siege_contact generation requires S13 sim.snapshot_pool.play_to_siege_contact"
        )
    if seed_start is None:
        seed_start = 1_200_000 if target_era == 2 else 1_100_000
    if seed_start < TRAIN_SEED_MIN or size < 1:
        raise ValueError("Use positive size and training seeds >= 1000000")
    if target == "era" and target_era == 2 and stage != "medieval":
        raise ValueError("T56 requires medieval stage")
    for path in paths.values():
        if path.exists():
            raise FileExistsError(path)
    sources = {
        "classic": lambda seed: VICClassicPolicy().select_action,
        "conquest": lambda seed: VICClassicConquestPolicy().select_action,
        "random": lambda seed: VICRandomPolicy(seed).select_action,
    }
    if policies is None:
        names = (
            []
            if checkpoint
            else (["conquest"] if target == "siege_contact" else ["classic", "random"])
        )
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
    pools = {hp: SnapshotPool() for hp in paths}
    last_seed = {}
    # S14 measured only 12 HP25 hits per 200 king starts. Keep the legacy single-pool budget.
    attempts = (100 if ladder else 10) * size
    for seed in range(seed_start, seed_start + attempts):
        if target == "era":
            source = names[len(pools[None]) % len(names)]
            hits = {
                None: play_to_era_relay(
                    env, sources[source](seed), seed, target_era=target_era
                )
            }
        else:
            source = names[(seed - seed_start) % len(names)]
            policy = sources[source](seed)
            limit = HORIZONS[stage] - 1
            if ladder:
                hits = snapshot_pool.play_to_siege_ladder(
                    env,
                    policy,
                    seed,
                    thresholds=[t for t in paths if t not in last_seed],
                    max_turn=limit,
                )
            else:
                hits = {
                    max_known_hp: contact(
                        env, policy, seed, max_known_hp=max_known_hp, max_turn=limit
                    )
                }
        for hp, snap in hits.items():
            if (
                snap is None
                or snap["decision"]["done"]
                or snap["turn"] >= HORIZONS[stage]
            ):
                continue
            if snap.get("relay_mode", "era") != target:
                raise ValueError("Unexpected generated relay_mode")
            pools[hp].add(snap)
            if len(pools[hp]) == size:
                last_seed[hp] = seed
        if len(last_seed) == len(paths):
            break
    else:
        raise RuntimeError("Not enough games reached the requested relay target")
    for pool in pools.values():
        validate(pool, stage, difficulty)
    print("Policy rotation:", ",".join(names))
    for hp, path in paths.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        pools[hp].save(path)
        turns = [s["turn"] for s in pools[hp]]
        print(
            f"target={target} difficulty={difficulty} max_known_hp={hp} turns={min(turns)}..{max(turns)}"
        )
        print(f"Saved {size} snapshots, seeds {seed_start}..{last_seed[hp]}, to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-known-hp", type=float)
    parser.add_argument("--target", choices=("era", "siege_contact"))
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
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--ladder-hp", help="Comma-separated public HP thresholds, e.g. 25,50,100,none"
    )
    parser.add_argument("--output-prefix", type=Path)
    parser.add_argument("--size", type=int, default=40)
    parser.add_argument(
        "--seed-start", type=int, help="Default T31 1100000, T56 1200000"
    )
    parser.add_argument(
        "--stage", choices=["classical", "medieval"], default="classical"
    )
    parser.add_argument("--target-era", choices=[1, 2], type=int, default=1)
    generate(**vars(parser.parse_args()))
