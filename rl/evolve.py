"""Mutate a frontier-weighted elite, refine with fresh simulator data and re-bin."""

import argparse
import json
import random
from pathlib import Path

from sim.env import Civ6EraEnv

from .map_elites import Archive
from .ppo import PPO, entropy_schedule, rollout_steps, selection_tie
from .relay import HORIZONS, pool_digest
from .vec_env import SubprocVecEnv


def evolve(out, rounds=4, seed=73):
    import torch

    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    archive = Archive.load(out / "archive.json")
    settings = json.loads((out / "train.jsonl").read_text().splitlines()[-1])
    if settings["environment"] != "Civ6EraEnv":
        raise ValueError("Expected a simulator run")
    if pool_digest(settings.get("relay_pool")) != settings.get("relay_sha256"):
        raise ValueError("Relay pool has changed since training")
    agent = PPO("cuda" if torch.cuda.is_available() else "cpu")
    stage = settings.get("stage", "ancient")
    config = {
        "reward_mode": "sparse",
        "stage": stage,
        "max_turns": HORIZONS[stage],
    }

    def mutate(parent):
        agent.restore(parent)
        with torch.no_grad():
            agent.model.actor.bias.add_(torch.randn_like(agent.model.actor.bias) * 0.15)
        return agent

    rollout = {}

    def refine(child):
        obs = env.reset(rng.randrange(2000000, 2**30))
        _, batch, targets, scores = child.collect(
            env,
            obs,
            steps=rollout_steps(stage, settings.get("steps")),
            mode=settings["mode"],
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
        rollout["completed_episodes"] = len(scores)
        rollout["rollout_metrics"] = child.rollout_metrics
        child.save(path)
        return path

    def evaluate(checkpoint):
        agent.restore(checkpoint)
        score, bd = agent.evaluate(
            Civ6EraEnv,
            config,
            settings["eval_seeds"],
            progress=settings["progress"],
            greedy=settings.get("eval_policy", "greedy") == "greedy",
            temperature=settings.get("temperature", 1.0),
        )
        rollout["fitness"] = score
        return bd, score, selection_tie(settings["mode"], agent.eval_metrics)

    with SubprocVecEnv(
        Civ6EraEnv,
        config,
        settings.get("workers", 4),
        relay_pool=settings.get("relay_pool"),
    ) as env:
        for i in range(rounds):
            path = out / f"mutation-{seed}-{i}.pt"
            if path.exists():
                raise FileExistsError("Choose a fresh mutation seed")
            archive.evolve(rng, mutate, refine, evaluate)
            archive.save(out / "archive.json")
            print(
                json.dumps(
                    {
                        "child": str(path),
                        **archive.stats(),
                        **agent.eval_metrics,
                        **rollout,
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--seed", type=int, default=73)
    evolve(**vars(parser.parse_args()))
