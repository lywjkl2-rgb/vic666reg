"""Mutate a uniformly sampled elite, refine with fresh simulator data and re-bin."""

import argparse
import json
import random
from pathlib import Path

import torch

from sim.env import Civ6EraEnv

from .map_elites import Archive
from .ppo import PPO
from .vec_env import SubprocVecEnv


def evolve(out, rounds=4, seed=73):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    archive = Archive.load(out / "archive.json")
    settings = json.loads((out / "train.jsonl").read_text().splitlines()[-1])
    if settings["environment"] != "Civ6EraEnv":
        raise ValueError("Expected a simulator run")
    agent = PPO()
    config = {"reward_mode": "sparse"}

    def mutate(parent):
        agent.restore(parent)
        with torch.no_grad():
            agent.model.actor.bias.add_(torch.randn_like(agent.model.actor.bias) * 0.15)
        return agent

    def refine(child):
        obs = env.reset(rng.randrange(2000000, 2**30))
        _, batch, targets, _ = child.collect(env, obs)
        child.update(batch, targets, entropy=rng.choice([0.005, 0.02, 0.05]), epochs=1)
        child.save(path)
        return path

    def evaluate(checkpoint):
        agent.restore(checkpoint)
        score, bd = agent.evaluate(Civ6EraEnv, config, settings["eval_seeds"])
        return bd, score

    with SubprocVecEnv(Civ6EraEnv, config, 2) as env:
        for i in range(rounds):
            path = out / f"mutation-{seed}-{i}.pt"
            if path.exists():
                raise FileExistsError("Choose a fresh mutation seed")
            archive.evolve(rng, mutate, refine, evaluate)
            archive.save(out / "archive.json")
            print(json.dumps({"child": str(path), **archive.stats()}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--seed", type=int, default=73)
    evolve(**vars(parser.parse_args()))
