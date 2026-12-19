"""Mutate a frontier-weighted elite, refine with fresh simulator data and re-bin."""

import argparse
import json
import math
import random
from contextlib import ExitStack
from pathlib import Path

from sim.env import Civ6EraEnv

from .map_elites import Archive
from .obs_layout import with_layouts
from .ppo import PPO, entropy_schedule, rollout_steps
from .relay import DIFFICULTIES, env_config, pool_digest
from .vec_env import SubprocVecEnv

MUTATION_LAYERS = ("bias", "actor", "last", "all")


def mutation_scales(values):
    if isinstance(values, (float, int)):
        values = [values]
    scales = tuple(float(v) for v in values)
    if not scales or any(not math.isfinite(v) or v <= 0 for v in scales):
        raise ValueError("Mutation scales must be finite and positive")
    return scales


def perturb(model, std, layers="bias"):
    """Keep the original logit shift. Scale additional noise by fan-in."""
    import torch

    if layers not in MUTATION_LAYERS:
        raise ValueError("Unknown mutation layers")
    if not math.isfinite(std) or std <= 0:
        raise ValueError("Expected a positive finite mutation scale")
    with torch.no_grad():
        model.actor.bias.add_(torch.randn_like(model.actor.bias) * std)
        if layers == "bias":
            return
        # Extra draws must not advance the policy sampling stream.
        device = model.actor.bias.device
        devices = [device.index] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            modules = [model.actor]
            if layers == "last":
                modules.append(model.trunk[-2])
            elif layers == "all":
                modules = model.modules()
            for module in modules:
                for param in module.parameters(recurse=False):
                    if param is model.actor.bias:
                        continue
                    weight = (
                        module.in_proj_weight
                        if isinstance(module, torch.nn.MultiheadAttention)
                        else module.weight
                    )
                    fan_in = weight[0].numel() if weight.ndim > 1 else weight.numel()
                    param.add_(torch.randn_like(param), alpha=std / math.sqrt(fan_in))


def evolve(
    out,
    rounds=4,
    seed=73,
    mutation_std=0.15,
    mutation_layers="bias",
    eval_seeds=None,
    difficulty=None,
):
    import torch

    scales = mutation_scales(mutation_std)
    if rounds < 1:
        raise ValueError("Expected at least one round")
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    archive = Archive.load(out / "archive.json")
    settings = json.loads((out / "train.jsonl").read_text().splitlines()[-1])
    if eval_seeds is None:
        eval_seeds = settings["eval_seeds"]
    if not 1 <= eval_seeds <= 100000:
        raise ValueError("Expected 1 to 100000 validation seeds")
    if settings["environment"] != "Civ6EraEnv":
        raise ValueError("Expected a simulator run")
    if pool_digest(settings.get("relay_pool")) != settings.get("relay_sha256"):
        raise ValueError("Relay pool has changed since training")
    agent = PPO(
        "cuda" if torch.cuda.is_available() else "cpu",
        arch=settings.get("arch", "v1"),
        weight_decay=settings.get("weight_decay", 0.0),
    )
    stage = settings.get("stage", "ancient")
    trained_difficulty = settings.get("difficulty", "deity")
    if difficulty is not None and difficulty != trained_difficulty:
        raise ValueError("Use the training difficulty for this archive")
    base = env_config(Civ6EraEnv, stage, trained_difficulty)

    def policy_config():
        return with_layouts(base, agent.obs_units_layout, agent.obs_cities_layout)

    def mutate(parent):
        agent.restore(parent)
        perturb(agent.model, std, mutation_layers)
        return agent

    rollout = {}

    def refine(child):
        nonlocal env, config
        # Keep one worker pool, even when parents use different projections.
        requested = policy_config()
        if config != requested:
            stack.close()
            config = requested
            env = stack.enter_context(
                SubprocVecEnv(
                    Civ6EraEnv,
                    config,
                    settings.get("workers", 4),
                    envs_per_worker=settings.get("envs_per_worker", 1),
                    relay_pool=settings.get("relay_pool"),
                    relay_ratio=settings.get("relay_ratio", 1.0),
                )
            )
        rollout["env_seed"] = rng.randrange(2000000, 2**30)
        obs = env.reset(rollout["env_seed"])
        _, batch, targets, scores = child.collect(
            env,
            obs,
            steps=rollout_steps(stage, settings.get("steps")),
            mode=settings["mode"],
            draw_penalty=settings.get("draw_penalty", -0.25),
            gamma=settings.get("gamma", 0.99),
            gae_lambda=settings.get("gae_lambda", 0.95),
            progress=settings["progress"],
            bootstrap_on_truncation=settings.get("bootstrap_on_truncation", False),
        )
        child.update(
            batch,
            targets,
            entropy=entropy_schedule(settings["progress"])
            * rng.choice([1.0, 1.5, 2.0]),
            epochs=1,
            target_kl=settings.get("target_kl", 0.01),
        )
        rollout.update(child.profile(batch, targets))
        rollout["kl_batch_fraction"] = (
            child.kl_batches_completed / child.kl_batches_total
        )
        rollout["completed_episodes"] = len(scores)
        rollout["rollout_metrics"] = child.rollout_metrics
        child.save(path)
        return path

    def evaluate(checkpoint):
        agent.restore(checkpoint)
        score, bd = agent.evaluate(
            Civ6EraEnv,
            policy_config(),
            eval_seeds,
            progress=settings["progress"],
            greedy=settings.get("eval_policy", "greedy") == "greedy",
            temperature=settings.get("temperature", 1.0),
        )
        rollout["fitness"] = score
        return bd, score, agent.eval_metrics["eval_tie"]

    # Refresh incumbents on the same panel as children, including older archives.
    refreshed = Archive(archive.axes, archive.bins)
    for elite in archive.cells.values():
        checkpoint = elite["checkpoint"]
        bd, score, tie = evaluate(checkpoint)
        refreshed.insert(bd, score, checkpoint, tie, elite["order"])
    archive = refreshed
    initial_cells = len(archive.cells)

    with ExitStack() as stack:
        env = None
        config = None
        for i in range(rounds):
            path = out / f"mutation-{seed}-{i}.pt"
            if path.exists():
                raise FileExistsError("Choose a fresh mutation seed")
            std = scales[i % len(scales)]
            (event,) = archive.evolve(rng, mutate, refine, evaluate)
            archive.save(out / "archive.json")
            line = json.dumps(
                {
                    "eval_seeds": eval_seeds,
                    "initial_cells": initial_cells,
                    "difficulty": trained_difficulty,
                    "child": str(path),
                    "round": i + 1,
                    "seed": seed,
                    "mutation_std": std,
                    "mutation_layers": mutation_layers,
                    "occupied_cells": len(archive.cells),
                    **event,
                    **archive.stats(),
                    **agent.eval_metrics,
                    **rollout,
                },
                allow_nan=False,
            )
            with (out / "evolve.jsonl").open("a") as log:
                print(line, file=log)
            print(line, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--difficulty",
        choices=DIFFICULTIES,
        help="Check the archive training difficulty",
    )
    parser.add_argument("out", type=Path)
    parser.add_argument("--eval-seeds", type=int)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument(
        "--mutation-std",
        type=float,
        nargs="+",
        default=[0.15],
        help="One or more scales cycled in round order (e.g. 0.1 0.25 0.4)",
    )
    parser.add_argument(
        "--mutation-layers",
        choices=MUTATION_LAYERS,
        default="bias",
        help="Actor bias only, whole actor, actor plus last hidden layer, or all layers",
    )
    parser.add_argument("--seed", type=int, default=73)
    evolve(**vars(parser.parse_args()))
