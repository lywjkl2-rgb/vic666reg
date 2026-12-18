"""VIC-Zero. Both defeat and the Stage 1 horizon are final outcomes."""

import argparse
import json
from pathlib import Path

import numpy as np
import psutil
import torch
from torch.distributions import Categorical

from .map_elites import Archive
from .mock_env import MockEnv
from .models import Policy
from .rewards import terminal
from .vec_env import SubprocVecEnv, SyncVecEnv


def tensors(obs, device):
    return {k: torch.as_tensor(v, device=device) for k, v in obs.items()}


def gae(rewards, values, done, last, gamma=0.99, lam=0.95):
    adv = torch.empty_like(values)
    carry = 0.0
    for t in reversed(range(len(values))):
        discount = gamma * (~done[t]).float()
        carry = rewards[t] - values[t] + discount * (last + lam * carry)
        adv[t] = carry
        last = values[t]
    return adv, adv + values


class PPO:
    def __init__(self, device="cpu"):
        self.device = torch.device(device)
        if self.device.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(
                min(
                    1.0,
                    1.8e9 / torch.cuda.get_device_properties(self.device).total_memory,
                ),
                self.device,
            )
        self.model = Policy().to(self.device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=3e-4, eps=1e-5)
        self.iteration = 0

    def save(self, path):
        torch.save(
            {
                "model": self.model.state_dict(),
                "optimizer": self.opt.state_dict(),
                "iteration": self.iteration,
            },
            path,
        )

    def restore(self, path):
        data = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(data["model"])
        self.opt.load_state_dict(data["optimizer"])
        self.iteration = data["iteration"]

    @torch.no_grad()
    def collect(self, env, obs, steps, mode, progress):
        buffer = {k: np.empty((steps, *v.shape), v.dtype) for k, v in obs.items()}
        rows = []
        scores = []
        for t in range(steps):
            for k, v in obs.items():
                buffer[k][t] = v
            logits, value = self.model(tensors(obs, self.device))
            dist = Categorical(logits=logits)
            action = dist.sample()
            obs, raw, term, trunc, infos = env.step(action.cpu().numpy())
            rewards = (
                raw
                if mode == "sparse"
                else [terminal(i["episode_metrics"], mode, progress) for i in infos]
            )
            done = term | trunc
            scores.extend(float(r) for r, d in zip(rewards, done) if d)
            rows.append(
                (
                    action.cpu(),
                    dist.log_prob(action).cpu(),
                    value[:, 0].cpu(),
                    torch.as_tensor(rewards, dtype=torch.float32),
                    torch.from_numpy(done),
                )
            )
        last = self.model(tensors(obs, self.device))[1][:, 0].cpu()
        actions, old, values, r, dones = map(torch.stack, zip(*rows))
        adv, returns = gae(r, values, dones, last)
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        batch = {k: torch.from_numpy(v).flatten(0, 1) for k, v in buffer.items()}
        return (
            obs,
            batch,
            [x.flatten() for x in (actions, old, values, adv, returns)],
            scores,
        )

    def update(self, batch, targets, entropy=0.01, epochs=3):
        for _ in range(epochs):
            for idx in torch.randperm(len(targets[0])).split(64):
                x = {k: v[idx].to(self.device) for k, v in batch.items()}
                action, old, base, adv, ret = [v[idx].to(self.device) for v in targets]
                logits, v = self.model(x)
                dist = Categorical(logits=logits)
                ratio = (dist.log_prob(action) - old).exp()
                policy = -torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2)).mean()
                v = v[:, 0]
                clipped = base + (v - base).clamp(-0.2, 0.2)
                critic = torch.maximum(
                    (v - ret).square(), (clipped - ret).square()
                ).mean()
                loss = policy + 0.5 * critic - entropy * dist.entropy().mean()
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), 0.5, error_if_nonfinite=True
                )
                self.opt.step()
        self.iteration += 1
        return loss.item()

    @torch.no_grad()
    def evaluate(self, factory, config, seeds, random=False):
        env = SyncVecEnv(factory, config, seeds)
        obs = env.reset(100000)
        rng = np.random.default_rng(7)
        results = {}
        while len(results) < seeds:
            if random:
                actions = [rng.choice(np.flatnonzero(m)) for m in obs["action_mask"]]
            else:
                actions = (
                    self.model(tensors(obs, self.device))[0].argmax(-1).cpu().numpy()
                )
            obs, r, term, trunc, infos = env.step(actions)
            for i in np.flatnonzero(term | trunc):
                results.setdefault(i, (float(r[i]), infos[i]["behavior_descriptor"]))
        scores, bd = zip(*results.values())
        return float(np.mean(scores)), np.mean(bd, axis=0)

    def profile(self, batch, targets):
        p = psutil.Process()
        rss = sum(child.memory_info().rss for child in [p, *p.children(recursive=True)])
        params = sum(x.numel() for x in self.model.parameters())
        buffer = sum(x.nbytes for x in [*batch.values(), *targets])
        gpu = self.device.type == "cuda"
        reserved = torch.cuda.max_memory_reserved(self.device) if gpu else None
        if rss >= 4e9 or (gpu and reserved >= 2.5e9):
            raise MemoryError((rss, reserved))
        return {
            "parameters": params,
            "rss_bytes": rss,
            "buffer_bytes": buffer,
            "cuda_peak_reserved": reserved,
            "fp32_state_bytes": params * 16,
            # FP32 Adam state + estimated forward/backward activations for 64 samples.
            "estimated_tensor_bytes": params * 16
            + 64
            * 4
            * 4
            * (17 * 17 * 14 + 24 * 9 * 9 + 32 * 5 * 5 + 32 * (64 + 128) + 4096),
        }


def train(
    factory=MockEnv,
    workers=4,
    updates=10,
    mode="stage1_neutral_end",
    out="runs/a01",
    resume=False,
):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    agent = PPO("cuda" if torch.cuda.is_available() else "cpu")
    path = out / "archive.json"
    archive = Archive()
    if resume:
        agent.restore(out / "latest.pt")
        archive = Archive.load(path)
    elif path.exists():
        raise FileExistsError("Use --resume or another --out")
    config = {"reward_mode": "sparse"}
    with SubprocVecEnv(factory, config, workers) as env:
        obs = env.reset(agent.iteration * 1000)
        for _ in range(updates):
            progress = min(1.0, agent.iteration / 100)
            obs, batch, targets, scores = agent.collect(env, obs, 128, mode, progress)
            loss = agent.update(batch, targets, 0.01 * (1 - progress))
            # Evaluate a frozen policy on whole episodes, independent of rollout boundaries.
            score, bd = agent.evaluate(
                factory, {"reward_mode": "stage1_neutral_end"}, 8
            )
            ckpt = out / f"elite-{agent.iteration}.pt"
            if archive.insert(bd, score, ckpt):
                agent.save(ckpt)
            archive.save(path)
            agent.save(out / "latest.pt")
            row = dict(
                iteration=agent.iteration,
                loss=loss,
                fitness=score,
                reward=float(np.mean(scores)) if scores else None,
                **archive.stats(),
                **agent.profile(batch, targets),
            )
            line = json.dumps(row, allow_nan=False)
            print(line, flush=True)
            with (out / "train.jsonl").open("a") as log:
                print(line, file=log)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=["local_rtx3050"], default="local_rtx3050")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--updates", type=int, default=10)
    parser.add_argument(
        "--mode",
        choices=["sparse", "stage1_neutral_end", "anneal"],
        default="stage1_neutral_end",
    )
    parser.add_argument("--out", default="runs/a01")
    parser.add_argument("--resume", action="store_true")
    options = vars(parser.parse_args())
    options.pop("profile")
    train(**options)
