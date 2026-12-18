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
from .vec_env import SubprocVecEnv, stack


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
    def __init__(self, device="cpu", amp=False):
        self.device = torch.device(device)
        self.amp = amp
        if amp and (self.device.type != "cuda" or not torch.cuda.is_bf16_supported()):
            raise ValueError("--amp requires CUDA with BF16 support")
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

    def forward(self, x):
        # Policy casts logits and values back to FP32 before masking and losses.
        if not self.amp:
            return self.model(x)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.model(x)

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
    def collect(self, env, obs, steps=256, mode="stage1_neutral_end", progress=0.0):
        buffer = {k: np.empty((steps, *v.shape), v.dtype) for k, v in obs.items()}
        rows = []
        scores = []
        for t in range(steps):
            for k, v in obs.items():
                buffer[k][t] = v
            logits, value = self.forward(tensors(obs, self.device))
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
        last = self.forward(tensors(obs, self.device))[1][:, 0].cpu()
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
                logits, v = self.forward(x)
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
    def episodes(self, factory, config, seeds, random=False):
        """Batch only unfinished games, retaining seed order and terminal metrics."""
        envs = [factory(config) for _ in seeds]
        active = {
            i: env.reset(seed=seed)[0]
            for i, (env, seed) in enumerate(zip(envs, seeds, strict=True))
        }
        rng = np.random.default_rng(7)
        results = [None] * len(envs)
        while active:
            indices = list(active)
            obs = stack(list(active.values()))
            if random:
                actions = [rng.choice(np.flatnonzero(m)) for m in obs["action_mask"]]
            else:
                actions = (
                    self.forward(tensors(obs, self.device))[0].argmax(-1).cpu().numpy()
                )
            for i, a in zip(indices, actions, strict=True):
                state, _, term, trunc, info = envs[i].step(int(a))
                if term or trunc:
                    results[i] = info
                    del active[i]
                else:
                    active[i] = state
        return results

    def evaluate(self, factory, config, seeds, random=False):
        if not 1 <= seeds <= 100000:
            raise ValueError("validation seeds must stay below the held-out range")
        infos = []
        for start in range(100000, 100000 + seeds, 128):
            block = range(start, min(start + 128, 100000 + seeds))
            infos.extend(self.episodes(factory, config, block, random))
        # Contract 8.3: raw survival rewards may be zero without a callback.
        scores = [
            terminal(i["episode_metrics"], "stage1_neutral_end", 0.0) for i in infos
        ]
        return float(np.mean(scores)), np.mean(
            [i["behavior_descriptor"] for i in infos], axis=0
        )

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
            "cuda_peak_allocated": torch.cuda.max_memory_allocated(self.device)
            if gpu
            else None,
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
    out="runs/a02",
    steps=256,
    eval_seeds=8,
    resume=False,
    amp=False,
):
    if min(steps, eval_seeds, workers, updates) < 1 or eval_seeds > 100000:
        raise ValueError("invalid rollout or evaluation size")
    torch.set_num_threads(2)
    torch.manual_seed(42)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    agent = PPO("cuda" if torch.cuda.is_available() else "cpu", amp=amp)
    path = out / "archive.json"
    archive = Archive()
    if resume:
        previous = json.loads((out / "train.jsonl").read_text().splitlines()[-1])
        if (
            previous.get("environment") != factory.__name__
            or previous.get("eval_seeds") != eval_seeds
        ):
            raise ValueError(
                "Resume with the same environment and validation seed count"
            )
        agent.restore(out / "latest.pt")
        archive = Archive.load(path)
    elif path.exists():
        raise FileExistsError("Use --resume or another --out")
    config = {"reward_mode": "sparse"}
    with SubprocVecEnv(factory, config, workers) as env:
        obs = env.reset(1000000 + agent.iteration * (steps + 1) * workers)
        for _ in range(updates):
            progress = min(1.0, agent.iteration / 100)
            obs, batch, targets, scores = agent.collect(env, obs, steps, mode, progress)
            loss = agent.update(batch, targets, 0.01 * (1 - progress))
            # Evaluate a frozen policy on whole episodes, independent of rollout boundaries.
            score, bd = agent.evaluate(
                factory, {"reward_mode": "stage1_neutral_end"}, eval_seeds
            )
            ckpt = out / f"elite-{agent.iteration}.pt"
            if archive.insert(bd, score, ckpt):
                agent.save(ckpt)
            archive.save(path)
            agent.save(out / "latest.pt")
            row = dict(
                iteration=agent.iteration,
                amp=amp,
                mode=mode,
                steps=steps,
                workers=workers,
                eval_seeds=eval_seeds,
                environment=factory.__name__,
                progress=progress,
                bd=bd.tolist(),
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
    parser.add_argument("--env", choices=["mock", "sim"], default="sim")
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--eval-seeds", type=int, default=8)
    parser.add_argument("--out", default="runs/a02")
    parser.add_argument("--amp", action="store_true", help="CUDA BF16 autocast")
    parser.add_argument("--resume", action="store_true")
    options = vars(parser.parse_args())
    options.pop("profile")
    from sim.env import Civ6EraEnv

    train(factory=Civ6EraEnv if options.pop("env") == "sim" else MockEnv, **options)
