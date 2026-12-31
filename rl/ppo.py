"""VIC-Zero. Masked PPO for era campaigns."""

import argparse
import json
from collections import Counter
from contextlib import nullcontext
from copy import deepcopy
from functools import partial, wraps
from math import fsum
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil

from .map_elites import Archive
from .mock_env import MockEnv
from .obs_layout import (
    OBS_CITIES_LAYOUTS,
    OBS_UNITS_LAYOUTS,
    validate_cities_columns,
    validate_cities_layout,
    validate_layout,
    validate_units_columns,
    with_layouts,
)
from .relay import (
    DIFFICULTIES,
    HORIZONS,
    TRAIN_SEED_MIN,
    check_pool_rules,
    env_config,
    load_pool,
    load_pools,
    parse_pool_weights,
    parse_relay_pools,
    parse_sim_args,
    pool_digest,
    v06_overrides,
)
from .rewards import (
    conquest_won,
    default_bootstrap,
    episode_metrics,
    shaping_rewards,
    terminal,
    validate_draw_penalty,
    validate_eval_score_mode,
    validate_resume_objective,
)
from .sil import (
    EVICTIONS,
    MAX_CAPACITY,
    SILBuffer,
    scale_rollout_logits,
    sil_loss,
    validate_eviction,
    validate_rollout_temperature,
)
from .vec_env import (
    VALIDATION_START,
    EvaluationPool,
    SubprocVecEnv,
    check_turn_limit,
    stack,
    validation_relay,
)
from .watch import progress_line

MINIBATCH_SIZE = 64


def tensors(obs, device):
    import torch

    return {k: torch.as_tensor(v, device=device) for k, v in obs.items()}


def turn_discounts(obs, next_obs, done, gamma):
    """Public normalized turn increases within episodes. Auto-reset always ends a turn."""
    advanced = next_obs["global"][:, 0] > obs["global"][:, 0]
    return np.where(done | advanced, gamma, 1.0)


def gae(
    rewards,
    values,
    terminated,
    last,
    gamma=0.99,
    lam=0.95,
    *,
    gammas=None,
    lambdas=None,
    truncated=None,
    final_values=None,
    bootstrap_on_truncation=False,
):
    """Time limits may bootstrap, but traces never cross an auto-reset."""
    import torch

    if truncated is None:
        truncated = torch.zeros_like(terminated)
    if bootstrap_on_truncation and final_values is None and truncated.any():
        raise ValueError("Time limits require pre-reset values")
    if gammas is not None:
        gammas = torch.as_tensor(gammas, dtype=values.dtype, device=values.device)
        if gammas.shape != values.shape:
            raise ValueError("gammas must match values")
    if lambdas is not None:
        lambdas = torch.as_tensor(lambdas, dtype=values.dtype, device=values.device)
        if lambdas.shape != values.shape:
            raise ValueError("lambdas must match values")
    adv = torch.empty_like(values)
    carry = 0.0
    for t in reversed(range(len(values))):
        boundary = terminated[t] | truncated[t]
        next_v = last.masked_fill(boundary, 0)
        if bootstrap_on_truncation and final_values is not None:
            next_v = torch.where(truncated[t] & ~terminated[t], final_values[t], next_v)
        discount = gamma if gammas is None else gammas[t]
        delta = rewards[t] + discount * next_v - values[t]
        trace = lam if lambdas is None else lambdas[t]
        carry = delta + discount * trace * (~boundary) * carry
        adv[t] = carry
        last = values[t]
    return adv, adv + values


def rollout_v_turn_std(turns, values, done):
    """Equally weight multi-decision turns, splitting each env at auto-resets."""
    starts = np.ones_like(done, dtype=bool)
    starts[1:] = done[:-1] | (turns[1:] != turns[:-1])
    # Public turns are monotone within an episode. Flatten environment first.
    indices = np.flatnonzero(starts.T)
    counts = np.diff(np.append(indices, values.size))
    multi = counts > 1
    if not multi.any():
        return None
    v = values.T.flatten().astype(np.float64)
    means = np.add.reduceat(v, indices) / counts
    squared = (v - np.repeat(means, counts)) ** 2
    variances = np.add.reduceat(squared, indices) / counts
    return float(np.sqrt(variances[multi]).mean())


def entropy_schedule(progress):
    return 0.005 + 0.015 * (1 - min(1.0, max(0.0, progress)))


def rollout_logit_stats(obs, logits):
    """Raw legal action means and paired max gap on public PH_UNIT decisions."""
    stats = {f"rollout_logit_mean_{k}": None for k in "pfmr"}
    stats["rollout_logit_maxr_minus_maxm"] = None
    if (
        "global" not in obs
        or "action_mask" not in obs
        or obs["global"].shape[-1] <= 16
        or logits.shape[-1] < 29
    ):
        return stats
    unit = obs["global"][..., 16] > 0.5
    legal = obs["action_mask"][unit, :29].astype(bool)
    values = logits[unit, :29]
    move, ranged = slice(1, 7), slice(7, 25)
    for name, group in (("p", 0), ("f", 28), ("m", move), ("r", ranged)):
        samples = values[:, group][legal[:, group]]
        if samples.size:
            stats[f"rollout_logit_mean_{name}"] = float(samples.mean(dtype=np.float64))
    paired = legal[:, move].any(-1) & legal[:, ranged].any(-1)
    if paired.any():
        masked = np.where(legal[paired], values[paired], -np.inf)
        gap = masked[:, ranged].max(-1) - masked[:, move].max(-1)
        stats["rollout_logit_maxr_minus_maxm"] = float(gap.mean(dtype=np.float64))
    return stats


def legal_logit_l2(logits, mask):
    legal = logits.masked_fill(~mask, 0.0)
    return (legal.square().sum(-1) / mask.sum(-1).clamp_min(1)).mean()


def legal_logit_mean_l2(logits, mask):
    """Penalize the common legal offset with equal gradients across legal slots."""
    denom = mask.sum(-1).clamp_min(1)
    mean_legal = logits.masked_fill(~mask, 0.0).sum(-1) / denom
    return mean_legal.square().mean()


def frontline_stats(obs):
    """Return active decision count and frontline share over public rollout rows."""
    # Minimal diagnostic environments may omit entity observations entirely.
    if not {"units", "units_mask", "cities", "cities_mask"}.issubset(obs):
        return 0, None
    units, cities = obs["units"], obs["cities"]
    active = obs["units_mask"][..., 0].astype(bool) & (units[..., 0, 0] > 0.5)
    count = int(active.sum())
    if not count:
        return 0, None

    def nearby(offsets, radius):
        dr, dc = np.moveaxis(np.rint(offsets * 16), -1, 0)
        return (abs(dr) <= radius) & (abs(dc) <= radius) & (abs(dr + dc) <= radius)

    capitals = (
        obs["cities_mask"].astype(bool)
        & (cities[..., 1] < 0.5)
        & (cities[..., 2] < 0.5)
        & (cities[..., 3] > 0.5)
        & nearby(cities[..., 4:6], 3)
    )
    enemies = (
        obs["units_mask"].astype(bool)
        & (units[..., 1] < 0)
        & nearby(units[..., 9:11], 2)
    )
    frontline = active & (capitals.any(axis=-1) | enemies.any(axis=-1))
    return count, int(frontline.sum()) / count


def rollout_steps(stage, steps=None):
    if steps is not None:
        return steps
    return 512 if stage in ("classical", "medieval") else 256


def diagnostics(metrics, progress):
    """Separate the scheduled reward from a comparable fixed-scale tie-break."""

    def mean_reward(p):
        return float(
            np.mean([terminal(m, "stage3_conquest_anneal", p) for m in metrics])
        )

    return {
        **{
            key: float(np.mean([m[key] for m in metrics]))
            for key in (
                "captured_ai_capitals",
                "captured_enemy_cities",
                "legions_trained",
                "wars_declared_by_player",
            )
        },
        "anneal_score": mean_reward(progress),
        "aux_score": mean_reward(0.0),
    }


def selection_tie(mode, metrics):
    return metrics["aux_score"] if mode == "stage3_conquest_anneal" else 0.0


# Windows spawn replays this module in each worker. Load torch only when
# learner code actually runs, including when entering inference mode.
def inference(fn):
    @wraps(fn)
    def run(*args, **kwargs):
        import torch

        with torch.inference_mode():
            return fn(*args, **kwargs)

    return run


class PPO:
    def __init__(
        self,
        device="cpu",
        amp=False,
        rollout_device="auto",
        weight_decay=0.0,
        arch="v1",
        obs_units_layout="legacy",
        obs_cities_layout="legacy",
        obs_cities_columns=16,
        obs_units_columns=16,
        rollout_temperature=1.0,
        rollout_temperature_end=None,
        relay_ratio_end=None,
    ):
        import torch

        if not np.isfinite(weight_decay) or weight_decay < 0:
            raise ValueError("weight_decay must be finite and nonnegative")
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        if rollout_device not in ("auto", "cpu", "cuda"):
            raise ValueError("Invalid rollout_device")
        if rollout_device == "cuda" and not torch.cuda.is_available():
            raise ValueError("--rollout-device cuda requires CUDA")
        self.rollout_device = (
            self.device
            if rollout_device in ("auto", self.device.type)
            else torch.device(rollout_device)
        )
        self.amp = amp
        if amp and self.device.type != "cuda":
            raise ValueError("--amp requires CUDA (BF16 or FP16)")
        self.amp_dtype = (
            torch.bfloat16 if amp and torch.cuda.is_bf16_supported() else torch.float16
        )
        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=amp and self.amp_dtype == torch.float16
        )
        if self.device.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(
                min(
                    1.0,
                    1.8e9 / torch.cuda.get_device_properties(self.device).total_memory,
                ),
                self.device,
            )
        self.obs_units_layout = validate_layout(obs_units_layout)
        self.obs_cities_layout = validate_cities_layout(obs_cities_layout)
        self.sil_eviction = "score"
        self.entropy_coef_override = None
        self.gamma_mode = "step"
        self.gamma = None
        self.gae_lambda_mode = "step"
        self.gae_lambda = None
        self.sil_max_per_episode = 64
        self.weight_decay = weight_decay
        self.rollout_temperature = validate_rollout_temperature(rollout_temperature)
        if (
            rollout_temperature_end is not None
            and not 0.1 < rollout_temperature_end <= 2
        ):
            raise ValueError("rollout_temperature_end must be in (0.1, 2.0]")
        if relay_ratio_end is not None and not 0 <= relay_ratio_end <= 1:
            raise ValueError("relay_ratio_end must be in [0,1]")
        self.rollout_temperature_end = rollout_temperature_end
        self.relay_ratio_end = relay_ratio_end
        self.current_rollout_temperature = rollout_temperature
        self.current_relay_ratio = 0.0
        self.annealing_updates = 0
        self.ai_capital_walls = False
        self.siege_no_move_and_fire = False
        self.ai_capital_wall_overflow_cap = False
        self._build(arch, obs_cities_columns, obs_units_columns)

    def _build(self, arch, columns, units_columns):
        import torch

        from .models import build_policy

        self.model = build_policy(arch, columns, units_columns).to(self.device)
        self.obs_units_columns = units_columns
        self.obs_cities_columns = columns
        self.arch = arch
        weight_decay = self.weight_decay
        self.rollout_model = None
        if self.rollout_device != self.device:
            self.rollout_model = (
                deepcopy(self.model)
                .to(self.rollout_device)
                .eval()
                .requires_grad_(False)
            )
        params = self.model.parameters()
        self.opt = (
            torch.optim.AdamW(params, lr=3e-4, eps=1e-5, weight_decay=weight_decay)
            if weight_decay
            else torch.optim.Adam(params, lr=3e-4, eps=1e-5)
        )
        self.iteration = 0

    def forward(self, x):
        # Policy casts logits and values back to FP32 before masking and losses.
        import torch

        if not self.amp:
            return self.model(x)
        with torch.autocast("cuda", dtype=self.amp_dtype):
            return self.model(x)

    def schedule_metadata(self):
        if self.rollout_temperature_end is None and self.relay_ratio_end is None:
            return {}
        return {
            "rollout_temperature_end": self.rollout_temperature_end,
            "relay_ratio_end": self.relay_ratio_end,
            "current_rollout_temperature": self.current_rollout_temperature,
            "current_relay_ratio": self.current_relay_ratio,
            "annealing_updates": self.annealing_updates,
        }

    def check_schedule(self, saved):
        for key in ("rollout_temperature_end", "relay_ratio_end"):
            if saved.get(key) != getattr(self, key):
                raise ValueError(f"Resume requires matching {key}")

    def save(self, path):
        import torch

        torch.save(
            {
                "arch": self.arch,
                "sil_eviction": self.sil_eviction,
                "gamma_mode": self.gamma_mode,
                "gamma": self.gamma,
                "gae_lambda_mode": self.gae_lambda_mode,
                "gae_lambda": self.gae_lambda,
                "entropy_coef_override": self.entropy_coef_override,
                "sil_max_per_episode": self.sil_max_per_episode,
                "obs_units_layout": self.obs_units_layout,
                "obs_cities_layout": self.obs_cities_layout,
                "obs_cities_columns": self.obs_cities_columns,
                "obs_units_columns": self.obs_units_columns,
                "rollout_temperature": self.rollout_temperature,
                **self.schedule_metadata(),
                **({"ai_capital_walls": True} if self.ai_capital_walls else {}),
                **(
                    {"siege_no_move_and_fire": True}
                    if self.siege_no_move_and_fire
                    else {}
                ),
                **(
                    {"ai_capital_wall_overflow_cap": True}
                    if self.ai_capital_wall_overflow_cap
                    else {}
                ),
                "model": self.model.state_dict(),
                "optimizer": self.opt.state_dict(),
                "scaler": self.scaler.state_dict(),
                "iteration": self.iteration,
            },
            path,
        )

    def restore(
        self,
        path,
        *,
        weights_only=False,
        requested_arch=None,
        requested_columns=None,
        requested_units_columns=None,
        allow_expansion=True,
        expected_capital_walls=None,
        expected_siege_no_move_and_fire=None,
        expected_ai_capital_wall_overflow_cap=None,
    ):
        import torch

        data = torch.load(path, map_location=self.device, weights_only=True)
        for key, expected in (
            ("ai_capital_walls", expected_capital_walls),
            ("siege_no_move_and_fire", expected_siege_no_move_and_fire),
            ("ai_capital_wall_overflow_cap", expected_ai_capital_wall_overflow_cap),
        ):
            if expected is not None and data.get(key, False) != expected:
                raise ValueError(f"Resume requires matching {key} in checkpoint")
        self.obs_units_layout = validate_layout(data.get("obs_units_layout", "legacy"))
        self.obs_cities_layout = validate_cities_layout(
            data.get("obs_cities_layout", "legacy")
        )
        arch = data.get("arch", "v1")
        if requested_arch is not None and requested_arch != arch:
            if not (weights_only and arch == "v7" and requested_arch == "v8"):
                raise ValueError(
                    f"Requested --arch {requested_arch} conflicts with checkpoint {arch}"
                )
            # Start both projections at the shared v7 mapping, without sharing gradients.
            state = data["model"]
            for suffix in ("weight", "bias"):
                key = f"ranged_context.0.{suffix}"
                if key in state:
                    raise ValueError(f"Unexpected v7 parameter {key}")
                state[key] = state[f"context.0.{suffix}"].clone()
            arch = requested_arch
        if (
            not weights_only
            and data.get("rollout_temperature", 1.0) != self.rollout_temperature
        ):
            raise ValueError(
                "Resume requires matching rollout_temperature in checkpoint and CLI"
            )

        if not weights_only:
            self.check_schedule(data)

        def restore_width(entity, requested, current, validate):
            field = f"obs_{entity}_columns"
            saved = validate(data.get(field, 16))
            width = current if requested is None else validate(requested)
            if saved == width:
                return width
            if not (weights_only and allow_expansion and saved == 16):
                raise ValueError(
                    f"Checkpoint {field}={saved} conflicts with requested {width}"
                )
            if arch in ("v1", "v2"):
                raise ValueError(f"{field}={width} requires v3 or later")
            keys = [f"{entity}.0.weight"]
            if arch in ("v6", "v7", "v8"):
                keys.append(f"critic.{entity}.0.weight")
            for key in keys:
                data["model"][key] = torch.nn.functional.pad(
                    data["model"][key], (0, width - saved)
                )
            return width

        columns = restore_width(
            "cities",
            requested_columns,
            self.obs_cities_columns,
            validate_cities_columns,
        )
        units_columns = restore_width(
            "units",
            requested_units_columns,
            self.obs_units_columns,
            validate_units_columns,
        )
        if (
            arch != self.arch
            or columns != self.obs_cities_columns
            or units_columns != self.obs_units_columns
            or (weights_only and (self.iteration or self.opt.state))
        ):
            self._build(arch, columns, units_columns)
        self.model.load_state_dict(data["model"], strict=True)
        if weights_only:
            return
        self.ai_capital_walls = data.get("ai_capital_walls", False)
        self.siege_no_move_and_fire = data.get("siege_no_move_and_fire", False)
        self.ai_capital_wall_overflow_cap = data.get(
            "ai_capital_wall_overflow_cap", False
        )
        self.gamma_mode = data.get("gamma_mode", "step")
        self.gamma = data.get("gamma")
        self.gae_lambda_mode = data.get("gae_lambda_mode", "step")
        self.gae_lambda = data.get("gae_lambda")
        self.sil_eviction = data.get("sil_eviction", "score")
        self.entropy_coef_override = data.get("entropy_coef_override")
        self.sil_max_per_episode = data.get("sil_max_per_episode", 64)
        self.opt.load_state_dict(data["optimizer"])
        if self.scaler.is_enabled() and data.get("scaler"):
            self.scaler.load_state_dict(data["scaler"])
        self.iteration = data["iteration"]
        self.current_rollout_temperature = data.get(
            "current_rollout_temperature", self.rollout_temperature
        )
        self.current_relay_ratio = data.get("current_relay_ratio", 0.0)
        self.annealing_updates = data.get("annealing_updates", 0)

    def _check_obs_widths(self, obs):
        if "units" in obs and obs["units"].shape[-1] != self.obs_units_columns:
            raise ValueError(
                f"Expected obs_units_columns={self.obs_units_columns}, got {obs['units'].shape[-1]}"
            )
        if "cities" in obs and obs["cities"].shape[-1] != self.obs_cities_columns:
            raise ValueError(
                f"Expected obs_cities_columns={self.obs_cities_columns}, got {obs['cities'].shape[-1]}"
            )

    @inference
    def collect(
        self,
        env,
        obs,
        steps=None,
        mode="stage1_neutral_end",
        progress=0.0,
        bootstrap_on_truncation=False,
        gamma=None,
        gae_lambda=None,
        draw_penalty=-0.25,
        sil=None,
        shaping_coef=0.0,
    ):
        import torch
        from torch.distributions import Categorical

        if gamma is None:
            gamma = self.gamma if self.gamma is not None else 0.99
        if gae_lambda is None:
            gae_lambda = self.gae_lambda if self.gae_lambda is not None else 0.95
        self._check_obs_widths(obs)
        forward = self.forward
        if self.rollout_model is not None:
            # Freeze one synchronized copy for this entire rollout, including GAE bootstrap.
            self.rollout_model.load_state_dict(self.model.state_dict())
            forward = self.rollout_model
        steps = rollout_steps(getattr(env, "stage", "ancient"), steps)
        buffer = {k: np.empty((steps, *v.shape), v.dtype) for k, v in obs.items()}
        discounts = (
            np.empty((steps, len(obs["global"])), dtype=np.float32)
            if self.gamma_mode == "turn"
            else None
        )
        lambdas = (
            np.empty((steps, len(obs["global"])), dtype=np.float32)
            if self.gae_lambda_mode == "turn"
            else None
        )
        rows = []
        entropies = []
        raw_logits = []
        scores = []
        finished = []
        completed_steps = 0
        pool_episodes = {}
        pool_conquests = {}
        burst, sustained, deltas = {}, {}, {}
        for t in range(steps):
            for k, v in obs.items():
                buffer[k][t] = v
            logits, value = forward(tensors(obs, self.rollout_device))
            dist = Categorical(
                logits=scale_rollout_logits(logits, self.current_rollout_temperature)
            )
            action = dist.sample()
            entropies.append(dist.entropy())
            actions_cpu = action.cpu()
            # Keep only the public action prefix through FORTIFY, before normalization.
            raw_logits.append(logits[:, :29].detach().to("cpu", copy=True))
            previous_obs = obs
            obs, raw, term, trunc, infos = env.step(actions_cpu.numpy())
            rewards = (
                raw
                if mode == "sparse"
                else [
                    0.0
                    if i.get("relay_cutoff")
                    else terminal(
                        episode_metrics(i), mode, progress, draw_penalty=draw_penalty
                    )
                    for i in infos
                ]
            )
            final_v = torch.zeros(len(term))
            if bootstrap_on_truncation:
                indices = np.flatnonzero(trunc & ~term)
                if len(indices):
                    final = stack([infos[i]["final_obs"] for i in indices])
                    final_v[indices] = forward(tensors(final, self.rollout_device))[1][
                        :, 0
                    ].cpu()
            done = term | trunc
            gammas = None
            if discounts is not None:
                gammas = turn_discounts(previous_obs, obs, done, gamma)
                discounts[t] = gammas
            if lambdas is not None:
                lambdas[t] = turn_discounts(previous_obs, obs, done, gae_lambda)
            if sil is not None:
                # Shaping never changes which episodes qualify for positive replay.
                sil.observe(
                    previous_obs,
                    actions_cpu.numpy(),
                    rewards,
                    done,
                    gamma,
                    gammas=gammas,
                    seeds=[i.get("relay_source_seed") for i in infos],
                    pool_keys=[
                        "fresh"
                        if i.get("relay_pool_idx") is None
                        else str(i["relay_pool_idx"])
                        for i in infos
                    ],
                )
            for i, d in zip(infos, done):
                if not d:
                    continue
                metrics = episode_metrics(i)
                finished.append(metrics)
                completed_steps += i["episode_steps"]
                if "relay_pool_idx" in i:
                    key = (
                        "fresh"
                        if i["relay_pool_idx"] is None
                        else str(i["relay_pool_idx"])
                    )
                    pool_episodes[key] = pool_episodes.get(key, 0) + 1
                    if conquest_won(metrics):
                        pool_conquests[key] = pool_conquests.get(key, 0) + 1
                        counts = sustained if i.get("sustained_conquest") else burst
                        counts[key] = counts.get(key, 0) + 1
                    elif i.get("hp_delta") is not None:
                        deltas.setdefault(key, []).append(i["hp_delta"])
            scores.extend(float(r) for r, d in zip(rewards, done) if d)
            if shaping_coef:
                rewards = np.asarray(rewards, dtype=np.float32) + shaping_rewards(
                    previous_obs,
                    obs,
                    infos,
                    done,
                    trunc & ~term & bootstrap_on_truncation,
                    gamma,
                    shaping_coef,
                    terminated=term,
                    gammas=gammas,
                )
            rows.append(
                (
                    actions_cpu,
                    dist.log_prob(action).cpu(),
                    value[:, 0].cpu(),
                    torch.as_tensor(rewards, dtype=torch.float32),
                    torch.from_numpy(term),
                    torch.from_numpy(trunc),
                    final_v,
                )
            )
        self.rollout_logits = rollout_logit_stats(
            buffer, torch.stack(raw_logits).numpy()
        )
        self.rollout_mean_ep_steps = (
            completed_steps / len(finished) if finished else None
        )
        self.rollout_conquests = sum(conquest_won(m) for m in finished)
        self.rollout_pool_burst_conquests = burst if pool_episodes else None
        self.rollout_pool_sustained_conquests = sustained if pool_episodes else None
        self.rollout_pool_hp_delta_mean = (
            {k: float(np.mean(v)) for k, v in deltas.items()} if pool_episodes else None
        )
        self.rollout_pool_hp_delta_count = (
            {k: len(v) for k, v in deltas.items()} if pool_episodes else None
        )
        self.rollout_pool_episodes = pool_episodes or None
        self.rollout_pool_conquests = pool_conquests if pool_episodes else None
        self.rollout_metrics = (
            diagnostics(finished, progress)
            if finished
            and getattr(env, "stage", "ancient") in ("classical", "medieval")
            else None
        )
        self.rollout_unit_decisions, self.rollout_frontline_unit_ratio = (
            frontline_stats(buffer)
        )
        last = forward(tensors(obs, self.rollout_device))[1][:, 0].cpu()
        actions, old, values, r, terms, truncs, finals = map(torch.stack, zip(*rows))
        timeout_values = values[truncs & ~terms]
        self.rollout_v_mean = values.mean().item()
        self.rollout_v_turn_std = (
            rollout_v_turn_std(
                buffer["global"][..., 0], values.numpy(), (terms | truncs).numpy()
            )
            if "global" in buffer
            else None
        )
        self.rollout_entropy = torch.stack(entropies).mean().item()
        self.rollout_timeouts = timeout_values.numel()
        self.rollout_v_timeout_end = (
            timeout_values.mean().item() if self.rollout_timeouts else None
        )
        adv, returns = gae(
            r,
            values,
            terms,
            last,
            gamma=gamma,
            lam=gae_lambda,
            gammas=discounts,
            lambdas=lambdas,
            truncated=truncs,
            final_values=finals,
            bootstrap_on_truncation=bootstrap_on_truncation,
        )
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        # Keep the NumPy-backed observations zero-copy and return mutable,
        # ordinary tensors for the autograd update outside inference mode.
        with torch.inference_mode(False):
            batch = {k: torch.from_numpy(v).flatten(0, 1) for k, v in buffer.items()}
            targets = [
                x.flatten().clone() for x in (actions, old, values, adv, returns)
            ]
        return obs, batch, targets, scores

    def optimize(self, loss, *, critic_only=False):
        import torch

        self.opt.zero_grad(set_to_none=True)
        # Leave shared parameters without gradients, even with AdamW momentum.
        inputs = tuple(self.model.critic.parameters()) if critic_only else None
        self.scaler.scale(loss).backward(inputs=inputs)
        self.scaler.unscale_(self.opt)
        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(),
            0.5,
            error_if_nonfinite=not self.scaler.is_enabled(),
        )
        self.scaler.step(self.opt)
        self.scaler.update()

    def imitate(self, buffer, coef, updates, sil_max_adv=None):
        import torch

        if not buffer or not coef:
            return 0.0
        total = 0.0
        for _ in range(updates):
            obs, actions, returns = buffer.sample()
            logits, values = self.forward(tensors(obs, self.device))
            loss = sil_loss(
                logits,
                values[:, 0],
                torch.tensor(actions, device=self.device),
                torch.tensor(returns, dtype=torch.float32, device=self.device),
                sil_max_adv=sil_max_adv,
                rollout_temperature=self.current_rollout_temperature,
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite SIL loss")
            if loss.item() > 0:
                self.optimize(coef * loss)
                total += loss.item()
        return total / updates

    def update(
        self,
        batch,
        targets,
        entropy=0.01,
        epochs=3,
        target_kl=None,
        *,
        critic_warmup=False,
        logit_l2_coef=0.0,
        logit_mean_l2_coef=0.0,
    ):
        import torch
        from torch.distributions import Categorical

        self.approx_kl = 0.0
        self.kl_stopped = False
        self.kl_batches_completed = 0
        self.logit_l2_loss = 0.0
        self.logit_mean_l2_loss = 0.0
        mean_penalties = []
        penalties = []
        self.kl_batches_total = epochs * (
            (len(targets[0]) + MINIBATCH_SIZE - 1) // MINIBATCH_SIZE
        )
        for _ in range(epochs):
            for idx in torch.randperm(len(targets[0])).split(MINIBATCH_SIZE):
                x = {k: v[idx].to(self.device) for k, v in batch.items()}
                action, old, base, adv, ret = [v[idx].to(self.device) for v in targets]
                logits, v = self.forward(x)
                v = v[:, 0]
                clipped = base + (v - base).clamp(-0.2, 0.2)
                critic = torch.maximum(
                    (v - ret).square(), (clipped - ret).square()
                ).mean()
                if critic_warmup:
                    loss = 0.5 * critic
                    self.optimize(loss, critic_only=True)
                    self.kl_batches_completed += 1
                    continue
                dist = Categorical(
                    logits=scale_rollout_logits(
                        logits, self.current_rollout_temperature
                    )
                )
                log_ratio = dist.log_prob(action) - old
                ratio = log_ratio.exp()
                self.approx_kl = float((ratio - 1 - log_ratio).detach().mean())
                policy = -torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2)).mean()
                loss = policy + 0.5 * critic - entropy * dist.entropy().mean()
                if target_kl is not None and self.approx_kl > target_kl:
                    self.kl_stopped = True
                    break
                if logit_l2_coef > 0:
                    penalty = legal_logit_l2(logits, x["action_mask"])
                    loss = loss + logit_l2_coef * penalty
                    penalties.append(penalty.detach())
                if logit_mean_l2_coef > 0:
                    penalty = legal_logit_mean_l2(logits, x["action_mask"])
                    loss = loss + logit_mean_l2_coef * penalty
                    mean_penalties.append(penalty.detach())
                self.optimize(loss)
                # Count processed batches, excluding the one rejected by KL.
                self.kl_batches_completed += 1
            if self.kl_stopped:
                break
        if mean_penalties:
            self.logit_mean_l2_loss = torch.stack(mean_penalties).mean().item()
        if penalties:
            self.logit_l2_loss = torch.stack(penalties).mean().item()
        self.iteration += 1
        return loss.item()

    @inference
    def episodes(
        self,
        factory,
        config,
        seeds,
        random=False,
        *,
        greedy=True,
        temperature=1.0,
        eval_jobs=1,
        pool=None,
        action_traces=None,
        action_counts=None,
    ):
        """Batch only unfinished games, retaining seed order and terminal metrics."""
        import torch

        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be positive")
        seeds = list(seeds)
        rngs = [
            np.random.default_rng(int(seed) if random else [7, int(seed)])
            for seed in seeds
        ]
        results = [None] * len(seeds)
        context = (
            nullcontext(pool)
            if pool is not None
            else EvaluationPool(factory, config, min(eval_jobs, len(seeds)))
        )
        with context as games:
            active = games.exchange(enumerate(seeds), reset=True)
            while active:
                obs = stack([row[0] for row in active.values()])
                self._check_obs_widths(obs)
                if random:
                    actions = [
                        rngs[i].choice(np.flatnonzero(m))
                        for i, m in zip(active, obs["action_mask"], strict=True)
                    ]
                else:
                    logits = self.forward(tensors(obs, self.device))[0]
                    if greedy:
                        actions = logits.argmax(-1).cpu().numpy()
                    else:
                        scaled = (logits - logits.amax(-1, keepdim=True)) / temperature
                        probs = scaled.masked_fill(
                            ~torch.as_tensor(obs["action_mask"], device=self.device),
                            -torch.inf,
                        ).softmax(-1)
                        cdf = np.cumsum(probs.cpu().numpy(), axis=1, dtype=np.float64)
                        draws = np.array([rngs[i].random() for i in active])
                        actions = (cdf <= (draws * cdf[:, -1])[:, None]).sum(axis=1)
                items = list(zip(active, map(int, actions), strict=True))
                if action_counts is not None:
                    for i, action in items:
                        action_counts[i][action] += 1
                if action_traces is not None:
                    for i, action in items:
                        action_traces[i].append(action)
                active = {}
                for i, row in games.exchange(items).items():
                    if row[1] is None:
                        active[i] = row
                    else:
                        results[i] = row[1]
        return results

    def evaluate(
        self,
        factory,
        config,
        seeds,
        random=False,
        *,
        greedy=True,
        temperature=1.0,
        progress=0.0,
        eval_jobs=1,
        pool=None,
        eval_score_mode="sparse",
        draw_penalty=-0.25,
    ):
        if eval_score_mode not in ("sparse", "draw_penalty"):
            raise ValueError("Unknown eval_score_mode")
        if not 1 <= seeds <= 100000:
            raise ValueError("validation seeds must stay below the held-out range")
        infos = []
        decisions = passes = fortifies = declarations = 0
        if factory is not MockEnv:
            from sim.env import A_DECLARE_WAR, A_FORTIFY, A_PASS
        for start in range(VALIDATION_START, VALIDATION_START + seeds, 128):
            block = range(start, min(start + 128, VALIDATION_START + seeds))
            counts = [Counter() for _ in block] if factory is not MockEnv else None
            infos.extend(
                self.episodes(
                    factory,
                    config,
                    block,
                    random,
                    eval_jobs=eval_jobs,
                    pool=pool,
                    greedy=greedy,
                    temperature=temperature,
                    action_counts=counts,
                )
            )
            for actions in counts or ():
                decisions += actions.total()
                passes += actions[A_PASS]
                fortifies += actions[A_FORTIFY]
                declarations += int(actions[A_DECLARE_WAR] > 0)
        metrics = [episode_metrics(i) for i in infos]
        classical = config.get("stage") in ("classical", "medieval")
        self.eval_metrics = {
            "mean_cities": float(np.mean([m["cities_count"] for m in metrics])),
            "zero_city_rate": float(np.mean([m["cities_count"] == 0 for m in metrics])),
            "survival_rate": float(np.mean([m["survived"] for m in metrics])),
            "conquest_rate": float(np.mean([conquest_won(m) for m in metrics]))
            if classical
            else 0.0,
        }
        if decisions:
            self.eval_metrics.update(
                eval_pass_rate=passes / decisions,
                eval_fortify_rate=fortifies / decisions,
                eval_declare_war_rate=declarations / len(infos),
            )
        # Simulator R_T includes yield_gap on timeout. Keep selection scores separate.
        if all("terminal_reward" in info for info in infos):
            self.eval_metrics["eval_reward"] = float(
                np.mean([info["terminal_reward"] for info in infos])
            )
        if classical:
            self.eval_metrics.update(diagnostics(metrics, progress))
        self.eval_metrics["eval_tie"] = self.eval_metrics.get(
            "aux_score", self.eval_metrics["survival_rate"]
        )
        scores = [
            terminal(m, "sparse" if classical else "stage1_neutral_end")
            for m in metrics
        ]
        score = float(np.mean(scores))
        if eval_score_mode == "draw_penalty":
            if not classical:
                raise ValueError(
                    "draw_penalty evaluation requires classical or medieval"
                )
            self.eval_metrics["eval_sparse_fitness"] = score
            # Make exact ties independent of episode order for custom penalties.
            score = fsum(
                terminal(m, "conquest_draw_penalty", draw_penalty=draw_penalty)
                for m in metrics
            ) / len(metrics)
        return score, np.mean([i["behavior_descriptor"] for i in infos], axis=0)

    def profile(self, batch, targets):
        import torch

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
            * (
                17 * 17 * 14
                + 24 * 9 * 9
                + 32 * 5 * 5
                + 32 * (64 + 128)
                + 8 * (self.obs_cities_columns - 16)
                + 24 * (self.obs_units_columns - 16)
                + 4096
                + (32 * 4 * 128 + 2 * 384 + 64 if self.arch == "v2" else 0)
                + (
                    289 * 94 + 6 * 32 * 59
                    if self.arch in ("v3", "v4", "v5", "v6", "v7", "v8")
                    else 0
                )
                + (
                    32 * (13 + 2 * 32) + 256 + 128
                    if self.arch in ("v6", "v7", "v8")
                    else 0
                )
                + (18 * 32 * 59 if self.arch in ("v7", "v8") else 0)
            ),
        }


def adaptive_lr(lr, approx_kl, target_kl, fraction=1.0, *, max_lr=3e-4):
    """Use a stronger reduction when the guard rejects most of an update."""
    if approx_kl > target_kl:
        lr *= 0.5 if fraction < 0.25 else 0.7
    elif approx_kl < 0.5 * target_kl:
        lr *= 1.1
    return min(max_lr, max(1e-5, lr))


def _inspect_relay_pools(
    pool_paths,
    eval_relay_pool,
    stage,
    difficulty,
    *,
    include_countdowns=False,
    ai_capital_walls=False,
    siege_no_move_and_fire=False,
    ai_capital_wall_overflow_cap=False,
    max_turns=None,
):
    """Extract pool metadata and seed overlap, then let training pools leave scope."""
    loaded_pools = (
        load_pools(
            pool_paths, stage, difficulty, metadata_only=True, max_turns=max_turns
        )
        if pool_paths
        else []
    )
    # Check even unsampled starts before launching workers.
    for pool in loaded_pools:
        check_pool_rules(
            pool, ai_capital_walls, siege_no_move_and_fire, ai_capital_wall_overflow_cap
        )
    # Pre-war pools use siege_contact on disk. Validation enforces a single
    # kind per file, so the first record identifies the whole pool.
    pool_modes = [
        "pre_war_countdown" if "turns_before_war" in p.snaps[0] else p.relay_mode
        for p in loaded_pools
    ] or None
    pool_versions = (
        [
            sorted("legacy" if v is None else str(v) for v in p.contract_versions)
            for p in loaded_pools
        ]
        if loaded_pools and hasattr(loaded_pools[0], "contract_versions")
        else None
    )
    overlap = None
    hold = None
    if eval_relay_pool:
        hold = load_pool(eval_relay_pool, stage, difficulty, max_turns=max_turns)
        check_pool_rules(
            hold, ai_capital_walls, siege_no_move_and_fire, ai_capital_wall_overflow_cap
        )
        training_seeds = {s["seed"] for pool in loaded_pools for s in pool}
        overlap = len(training_seeds & {s["seed"] for s in hold})
    result = pool_modes, pool_versions, overlap, hold
    if include_countdowns:
        # Check key presence, since pw0 is a valid zero offset even on resume.
        countdowns = [
            sorted(
                {
                    s[key]
                    for s in pool
                    for key in ("turns_before_capture", "turns_before_war")
                    if key in s
                }
            )
            for pool in loaded_pools
        ]
        return *result, countdowns or None
    return result


def anneal(start, end, completed, total):
    """Use the absolute update index, including updates before a resume."""
    if end is None or total == 1:
        return start
    if completed >= total - 1:
        return end
    return start + completed / (total - 1) * (end - start)


def train(
    factory=MockEnv,
    workers=4,
    updates=10,
    mode=None,
    out="runs/a03",
    stage="ancient",
    gamma=0.999,
    gae_lambda=0.995,
    init_weights=None,
    relay_pool=None,
    target_kl=0.02,
    lr=None,
    lr_schedule=None,
    seed=None,
    env_seed_start=None,
    max_score_drop=None,
    rollback_patience=3,
    bootstrap_on_truncation=None,
    eval_policy="stochastic",
    temperature=1.0,
    steps=None,
    eval_seeds=8,
    resume=False,
    amp=False,
    relay_ratio=1.0,
    eval_jobs=1,
    eval_interval=1,
    difficulty="deity",
    compact_log=False,
    draw_penalty=-0.25,
    sil_coef=0.0,
    sil_capacity=MAX_CAPACITY,
    sil_updates=2,
    envs_per_worker=1,
    rollout_device="auto",
    relay_max_turns=None,
    eval_relay_pool=None,
    relay_pool_weights=None,
    sil_balance_pools=False,
    shaping_coef=0.0,
    stop_best_fitness=None,
    stop_min_pool0_conquests=None,
    sil_max_per_seed=0,
    weight_decay=0.0,
    arch=None,
    obs_units_layout=None,
    lr_max=None,
    obs_cities_layout=None,
    obs_cities_columns=16,
    sil_eviction="score",
    sil_max_per_episode=64,
    entropy_coef: float | None = None,
    critic_warmup_updates=0,
    sil_max_adv=None,
    min_stage_updates=0,
    gamma_mode="step",
    gae_lambda_mode="step",
    handover_weights=None,
    logit_l2_coef=0.0,
    eval_at_start=False,
    v06=None,
    logit_mean_l2_coef=0.0,
    max_turns=None,
    obs_units_columns=16,
    rollout_temperature=1.0,
    rollout_temperature_end=None,
    relay_ratio_end=None,
    eval_score_mode="sparse",
    save_best_conquest=False,
    archive_axes="0,1",
    archive_bins=8,
):
    import torch

    if type(archive_bins) is not int or archive_bins < 1:
        raise ValueError("archive_bins must be a positive integer")
    try:
        axes = tuple(int(axis) for axis in archive_axes.split(","))
        archive = Archive(axes=axes, bins=archive_bins)
    except ValueError as exc:
        raise ValueError(
            "archive_axes requires 2 or 3 distinct indices in 0..3"
        ) from exc
    if not np.isfinite(logit_l2_coef) or logit_l2_coef < 0:
        raise ValueError("logit_l2_coef must be finite and nonnegative")
    if not np.isfinite(logit_mean_l2_coef) or logit_mean_l2_coef < 0:
        raise ValueError("logit_mean_l2_coef must be finite and nonnegative")
    if entropy_coef is not None and (not np.isfinite(entropy_coef) or entropy_coef < 0):
        raise ValueError("entropy_coef must be finite and nonnegative")
    if type(critic_warmup_updates) is not int or critic_warmup_updates < 0:
        raise ValueError("critic_warmup_updates must be a nonnegative integer")
    if sil_max_adv is not None and (not np.isfinite(sil_max_adv) or sil_max_adv <= 0):
        raise ValueError("sil_max_adv must be finite and positive")
    validate_eviction(sil_eviction, sil_max_per_episode)
    validate_draw_penalty(draw_penalty)
    validate_eval_score_mode(mode, eval_score_mode)
    if type(sil_max_per_seed) is not int or sil_max_per_seed < 0:
        raise ValueError("sil_max_per_seed must be a nonnegative integer")
    if type(min_stage_updates) is not int or min_stage_updates < 0:
        raise ValueError("min_stage_updates must be a nonnegative integer")
    if stop_best_fitness is not None and not np.isfinite(stop_best_fitness):
        raise ValueError("stop_best_fitness must be finite")
    if stop_min_pool0_conquests is not None and (
        type(stop_min_pool0_conquests) is not int or stop_min_pool0_conquests < 0
    ):
        raise ValueError("stop_min_pool0_conquests must be a nonnegative integer")
    gate_enabled = stop_best_fitness is not None or stop_min_pool0_conquests is not None
    pool0_wins = 0
    if not np.isfinite(shaping_coef) or shaping_coef < 0:
        raise ValueError("shaping_coef must be finite and nonnegative")
    if (
        not np.isfinite(sil_coef)
        or sil_coef < 0
        or not 1 <= sil_capacity <= MAX_CAPACITY
        or sil_updates < 1
    ):
        raise ValueError(
            "Expected finite nonnegative sil_coef, sil_capacity 1..8192 and positive sil_updates"
        )
    if not 0 <= relay_ratio <= 1:
        raise ValueError("relay_ratio must be in [0,1]")
    if min(eval_jobs, eval_interval) < 1:
        raise ValueError("eval_jobs and eval_interval must be positive")

    pool_paths = parse_relay_pools(relay_pool)
    if relay_ratio_end is not None and not pool_paths:
        raise ValueError("relay_ratio_end requires --relay-pool")
    check_turn_limit(pool_paths, relay_max_turns)
    pool_weights = parse_pool_weights(relay_pool_weights, len(pool_paths))
    if (pool_paths or eval_relay_pool) and factory is MockEnv:
        raise ValueError("Relay pools require the simulator")
    pool_hash = pool_digest(pool_paths)
    eval_hash = pool_digest(eval_relay_pool)
    overlap = None
    validation_factory = factory
    ai_capital_walls = (v06 or {}).get("ai_capital_walls", False)
    siege_no_move_and_fire = (v06 or {}).get("siege_no_move_and_fire", False)
    ai_capital_wall_overflow_cap = (v06 or {}).get(
        "ai_capital_wall_overflow_cap", False
    )
    pool_modes, pool_versions, overlap, hold, countdowns = _inspect_relay_pools(
        pool_paths,
        eval_relay_pool,
        stage,
        difficulty,
        include_countdowns=True,
        ai_capital_walls=ai_capital_walls,
        siege_no_move_and_fire=siege_no_move_and_fire,
        ai_capital_wall_overflow_cap=ai_capital_wall_overflow_cap,
        max_turns=max_turns,
    )
    if hold is not None:
        validation_factory = partial(
            validation_relay, factory=factory, pool=hold, limit=relay_max_turns
        )
    steps = rollout_steps(stage, steps)
    if (
        min(steps, eval_seeds, workers, updates, envs_per_worker) < 1
        or eval_seeds > 100000
    ):
        raise ValueError("invalid rollout or evaluation size")
    if gamma_mode not in ("step", "turn"):
        raise ValueError("Unknown gamma_mode")
    if gae_lambda_mode not in ("step", "turn"):
        raise ValueError("Unknown gae_lambda_mode")
    if not (0 <= gamma <= 1 and 0 <= gae_lambda <= 1):
        raise ValueError("gamma and gae_lambda must be in [0,1]")
    if target_kl is not None and (target_kl <= 0 or not np.isfinite(target_kl)):
        raise ValueError("target_kl must be positive")
    classical = stage in ("classical", "medieval")
    mode = mode or ("sparse" if classical else "stage1_neutral_end")
    if mode not in (
        ("sparse", "stage3_conquest_anneal", "conquest_draw_penalty")
        if classical
        else ("sparse", "stage1_neutral_end", "anneal")
    ):
        raise ValueError("Reward mode incompatible with stage")
    if lr is not None and (not np.isfinite(lr) or lr <= 0):
        raise ValueError("lr must be finite and positive")
    if rollback_patience < 1:
        raise ValueError("rollback_patience must be positive")
    if max_score_drop is not None and not 0 <= max_score_drop <= 2:
        raise ValueError("max_score_drop must be between 0 and 2")
    if resume and init_weights:
        raise ValueError("Choose resume or init_weights")
    if bootstrap_on_truncation is None:
        # In the draw objective the time limit itself is a scored outcome.
        bootstrap_on_truncation = default_bootstrap(stage, mode)
    v06 = v06_overrides(v06)
    base_config = env_config(
        factory,
        stage,
        difficulty,
        v06=v06,
        obs_cities_columns=obs_cities_columns,
        obs_units_columns=obs_units_columns,
        max_turns=max_turns,
    )
    if "timeout_reward_mode" in v06 and mode != "sparse":
        raise ValueError(
            "yield_gap requires --mode sparse to preserve simulator rewards"
        )
    if v06 or obs_units_columns != 16:
        factory(base_config)  # Validate in the parent before spawning workers.
    torch.set_num_threads(2)
    drop_streak = kl_stops = 0
    previous = {}
    last_evaluation = None
    best_conquest = None
    best_conquest_iteration = None
    if resume:
        with (Path(out) / "train.jsonl").open() as log:
            for line in log:
                previous = json.loads(line)
                if (
                    save_best_conquest
                    and previous.get("best_conquest_iteration") is not None
                ):
                    best_conquest = (
                        previous["best_conquest_rate"],
                        previous["best_conquest_survival_rate"],
                    )
                    best_conquest_iteration = previous["best_conquest_iteration"]
                if gate_enabled:
                    pool0_wins += (previous.get("rollout_pool_conquests") or {}).get(
                        "0", 0
                    )
                if previous.get("evaluated", True):
                    last_evaluation = previous
                kl_stops += int(previous.get("kl_stopped", False))
        if (
            tuple(previous.get("archive_axes", (0, 1))),
            previous.get("archive_bins", 8),
        ) != (axes, archive_bins):
            raise ValueError(
                "Resume requires matching archive_axes and archive_bins in log"
            )
        if previous.get("eval_score_mode", "sparse") != eval_score_mode:
            raise ValueError("Resume requires matching eval_score_mode")
        if previous.get("obs_units_columns", 16) != obs_units_columns:
            raise ValueError(
                "Resume requires matching obs_units_columns in log and CLI"
            )
        if previous.get("rollout_temperature", 1.0) != rollout_temperature:
            raise ValueError(
                "Resume requires matching rollout_temperature in log and CLI"
            )
        if previous.get("obs_cities_columns", 16) != obs_cities_columns:
            raise ValueError(
                "Resume requires matching obs_cities_columns in log and CLI"
            )
        if (
            previous.get("gamma_mode", "step") != gamma_mode
            or previous.get("gamma", gamma) != gamma
        ):
            raise ValueError("Resume requires matching gamma_mode and gamma in log")
        if (
            previous.get("gae_lambda_mode", "step") != gae_lambda_mode
            or previous.get("gae_lambda", gae_lambda) != gae_lambda
        ):
            raise ValueError(
                "Resume requires matching gae_lambda_mode and gae_lambda in log"
            )
        if previous.get("logit_l2_coef", 0.0) != logit_l2_coef:
            raise ValueError("Resume requires matching logit_l2_coef")
        if previous.get("logit_mean_l2_coef", 0.0) != logit_mean_l2_coef:
            raise ValueError("Resume requires matching logit_mean_l2_coef")
        validate_resume_objective(
            previous, stage, mode, bootstrap_on_truncation, entropy_coef
        )
    if seed is None:
        seed = previous.get("seed", 42)
    if env_seed_start is None:
        env_seed_start = previous.get("env_seed_start", TRAIN_SEED_MIN)
    if env_seed_start < TRAIN_SEED_MIN:
        raise ValueError("Training environment seeds must be >= 1000000")
    if lr_max is None:
        lr_max = previous.get("lr_max")
    if lr_max is not None and (not np.isfinite(lr_max) or lr_max <= 0):
        raise ValueError("lr_max must be finite and positive")
    if lr_schedule is None:
        lr_schedule = previous.get("lr_schedule", "constant")
    if lr_schedule not in ("constant", "adaptive", "linear"):
        raise ValueError("Unknown learning rate schedule")
    if lr_schedule == "adaptive" and target_kl is None:
        raise ValueError("adaptive requires target_kl")
    torch.manual_seed(seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    agent = PPO(
        "cuda" if torch.cuda.is_available() else "cpu",
        amp=amp,
        rollout_device=rollout_device,
        weight_decay=weight_decay,
        arch=arch or previous.get("arch", "v1"),
        rollout_temperature=rollout_temperature,
        rollout_temperature_end=rollout_temperature_end,
        relay_ratio_end=relay_ratio_end,
        # With an inferred warm-start architecture the temporary model is v1.
        obs_units_columns=16 if init_weights and not arch else obs_units_columns,
        obs_cities_columns=16 if init_weights and not arch else obs_cities_columns,
    )
    agent.ai_capital_walls = ai_capital_walls
    agent.siege_no_move_and_fire = siege_no_move_and_fire
    agent.ai_capital_wall_overflow_cap = ai_capital_wall_overflow_cap
    path = out / "archive.json"
    best_tie = 0.0
    best_score = -float("inf")
    if resume:
        agent.check_schedule(previous)
        if (
            previous.get("weight_decay", 0.0) != weight_decay
            or previous.get("sil_max_per_seed", 0) != sil_max_per_seed
        ):
            raise ValueError(
                "Resume with matching weight_decay and sil_max_per_seed or use --init-weights"
            )
        if (
            seed != previous.get("seed", 42)
            or env_seed_start != previous.get("env_seed_start", TRAIN_SEED_MIN)
            or lr_schedule != previous.get("lr_schedule", "constant")
        ):
            raise ValueError("Resume with matching seeds and LR schedule")
        if (
            previous.get("max_score_drop") == max_score_drop
            and previous.get("rollback_patience") == rollback_patience
            and not previous["rolled_back"]
        ):
            drop_streak = previous.get("drop_streak", 0)
        prev_weights = previous.get("relay_pool_weights")
        weights_mismatch = bool(
            pool_paths
            and prev_weights is not None
            and (
                len(prev_weights) != len(pool_weights)
                or not np.allclose(prev_weights, pool_weights)
            )
        )
        if (
            previous.get("environment") != factory.__name__
            or previous.get("max_turns", HORIZONS[stage]) != base_config["max_turns"]
            or previous.get("v06", {}) != v06
            or previous.get("stage", "ancient") != stage
            or previous.get("difficulty", "deity") != difficulty
            or previous.get("relay_sha256") != pool_hash
            or previous.get("shaping_coef", 0.0) != shaping_coef
            or previous.get("sil_balance_pools", False) != sil_balance_pools
            or weights_mismatch
            or previous.get("relay_max_turns") != relay_max_turns
            or previous.get("eval_relay_sha256") != eval_hash
            or (pool_paths and previous.get("relay_ratio", 1.0) != relay_ratio)
            or (classical and previous.get("mode") != mode)
            or (
                mode == "conquest_draw_penalty"
                and previous.get("draw_penalty", -0.25) != draw_penalty
            )
            or previous.get("eval_policy", "greedy") != eval_policy
            or previous.get("temperature", 1.0) != temperature
            or previous.get("eval_seeds") != eval_seeds
        ):
            raise ValueError(
                "Resume with matching stage, difficulty, max_turns, relay pool/weights, relay ratio, relay_max_turns, eval_relay_pool, classical reward mode, draw_penalty and evaluation settings (including v06)"
            )
        best_tie = previous.get("best_tie", 0.0)
        if isinstance(best_tie, list):
            best_tie = tuple(best_tie)
        best_score = previous.get("best_ppo_fitness", -float("inf"))
        if best_score is None:
            best_score = -float("inf")
        agent.restore(
            out / "latest.pt",
            requested_arch=arch or previous.get("arch"),
            expected_capital_walls=ai_capital_walls,
            expected_siege_no_move_and_fire=siege_no_move_and_fire,
            expected_ai_capital_wall_overflow_cap=ai_capital_wall_overflow_cap,
        )
        if agent.gamma_mode != gamma_mode or agent.gamma not in (None, gamma):
            raise ValueError(
                "Resume requires matching gamma_mode and gamma in checkpoint"
            )
        if agent.gae_lambda_mode != gae_lambda_mode or agent.gae_lambda not in (
            None,
            gae_lambda,
        ):
            raise ValueError(
                "Resume requires matching gae_lambda_mode and gae_lambda in checkpoint"
            )
        if agent.entropy_coef_override != entropy_coef:
            raise ValueError(
                "Resume requires matching entropy_coef_override in checkpoint"
            )
        if (
            previous.get("sil_eviction", "score") != sil_eviction
            or agent.sil_eviction != sil_eviction
            or previous.get("sil_max_per_episode", 64) != sil_max_per_episode
            or agent.sil_max_per_episode != sil_max_per_episode
        ):
            raise ValueError(
                "Resume requires matching sil_eviction and sil_max_per_episode in log, checkpoint and CLI"
            )
        if np.isfinite(best_score):
            archive = Archive.load(path)
            if (archive.axes, archive.bins) != (axes, archive_bins):
                raise ValueError(
                    "Resume requires matching archive_axes and archive_bins in archive.json"
                )
    elif path.exists() or (out / "train.jsonl").exists():
        raise FileExistsError("Use --resume or another --out")
    agent.sil_eviction = sil_eviction
    agent.gae_lambda_mode = gae_lambda_mode
    agent.gae_lambda = gae_lambda
    agent.gamma_mode = gamma_mode
    agent.gamma = gamma
    agent.entropy_coef_override = entropy_coef
    agent.sil_max_per_episode = sil_max_per_episode
    if init_weights:
        agent.restore(
            init_weights,
            weights_only=True,
            requested_arch=arch,
            requested_columns=obs_cities_columns,
            requested_units_columns=obs_units_columns,
        )
    # A warm start can deliberately change projection. A resume must keep
    # the original projection for the replay buffer and archived policies.
    for key, requested, validate in (
        ("obs_units_layout", obs_units_layout, validate_layout),
        ("obs_cities_layout", obs_cities_layout, validate_cities_layout),
    ):
        if resume:
            saved = getattr(agent, key)
            if previous.get(key, "legacy") != saved or requested not in (None, saved):
                raise ValueError(
                    f"Resume requires matching {key} in log, checkpoint and CLI"
                )
        elif requested is not None:
            setattr(agent, key, validate(requested))
    # A repeated CLI initial rate must not reset a resumed schedule.
    if lr is None:
        lr = 1e-4 if lr_schedule == "adaptive" else agent.opt.param_groups[0]["lr"]
    initial_lr = lr
    if lr_schedule != "constant":
        initial_lr = previous.get("initial_lr", lr)
        lr = previous.get("next_lr", initial_lr)
    if lr_max is not None:
        initial_lr = min(initial_lr, lr_max)
        lr = min(lr, lr_max)
    adaptive_max = lr_max if lr_max is not None else 3e-4
    if lr_schedule == "adaptive" and not min(1e-5, adaptive_max) <= lr <= adaptive_max:
        raise ValueError(f"adaptive lr outside allowed range up to {adaptive_max}")
    first_seed = previous.get(
        "next_env_seed",
        env_seed_start + agent.iteration * (steps + 1) * workers * envs_per_worker,
    )
    config = with_layouts(
        base_config,
        agent.obs_units_layout,
        agent.obs_cities_layout,
    )
    total = agent.iteration + updates
    # Keep the original ramp across partial resumes and extensions. A one-update
    # run has only sampled the start, so it has not yet established a slope.
    horizon = agent.annealing_updates if agent.annealing_updates > 1 else total

    def schedule(completed):
        agent.annealing_updates = horizon
        agent.current_rollout_temperature = anneal(
            rollout_temperature, rollout_temperature_end, completed, horizon
        )
        agent.current_relay_ratio = (
            anneal(relay_ratio, relay_ratio_end, completed, horizon)
            if pool_paths
            else 0.0
        )

    schedule(agent.iteration)
    best_iteration = previous.get("best_iteration")
    with (
        SubprocVecEnv(
            factory,
            config,
            workers,
            relay_pool=pool_paths or None,
            relay_ratio=agent.current_relay_ratio,
            envs_per_worker=envs_per_worker,
            relay_max_turns=relay_max_turns,
            relay_pool_weights=pool_weights,
        ) as env,
        EvaluationPool(
            validation_factory, config, min(eval_jobs, eval_seeds, 128)
        ) as validation,
    ):
        obs = env.reset(first_seed)
        sil = (
            SILBuffer(
                obs,
                sil_capacity,
                seed,
                balance_pools=sil_balance_pools,
                max_per_seed=sil_max_per_seed,
                eviction=sil_eviction,
                max_per_episode=sil_max_per_episode,
            )
            if sil_coef
            else None
        )
        sil_path = out / "sil.bin"
        if resume and sil is not None and previous.get("sil_buffer_size"):
            sil.load(sil_path)

        def evaluate_candidate(progress):
            nonlocal best_score, best_tie, best_iteration
            nonlocal best_conquest, best_conquest_iteration
            # Evaluate a frozen policy on whole episodes, independent of rollout boundaries.
            score, bd = agent.evaluate(
                factory,
                config,
                eval_seeds,
                pool=validation,
                greedy=eval_policy == "greedy",
                temperature=temperature,
                progress=progress,
                eval_score_mode=eval_score_mode,
                draw_penalty=draw_penalty,
            )
            metrics = agent.eval_metrics
            tie = selection_tie(mode, metrics)
            if save_best_conquest or eval_score_mode == "draw_penalty":
                rank = (metrics["conquest_rate"], metrics["survival_rate"])
                if eval_score_mode == "draw_penalty":
                    tie = (*rank, metrics["eval_tie"])
                if save_best_conquest and (
                    best_conquest is None or rank >= best_conquest
                ):
                    agent.save(out / "best_conquest.pt")
                    best_conquest = rank
                    best_conquest_iteration = agent.iteration
            ckpt = out / f"elite-{agent.iteration}.pt"
            if archive.insert(
                bd, score, ckpt, tie_score=agent.eval_metrics.get("eval_tie", tie)
            ):
                agent.save(ckpt)
            archive.save(path)
            # Keep PPO selection independent of mutated MAP-Elites candidates.
            # Rejected proposals remain visible in the log and the archive.
            # On a classical tie prefer the latest equally ranked candidate.
            improved = score > best_score or (
                classical and score == best_score and tie >= best_tie
            )
            if improved:
                best_iteration = agent.iteration
                best_tie = tie
                best_score = score
                agent.save(out / "best_ppo.pt")
            return score, bd, improved

        initial_fitness = previous.get("initial_ppo_fitness")
        initial_reward = previous.get("initial_eval_reward")
        if eval_at_start and not resume:
            agent.opt.param_groups[0]["lr"] = lr
            agent.eval_metrics = {}
            initial_fitness, _, _ = evaluate_candidate(0.0)
            initial_reward = agent.eval_metrics.get("eval_reward")

        for local_iteration in range(1, updates + 1):
            if sil is not None:
                sil.reset_step_stats()
            progress = min(1.0, agent.iteration / 100)
            if local_iteration > 1:
                schedule(agent.iteration)
                if relay_ratio_end is not None:
                    env.set_relay_ratio(agent.current_relay_ratio)
            collect_start = perf_counter()
            obs, batch, targets, scores = agent.collect(
                env,
                obs,
                steps,
                mode,
                progress,
                bootstrap_on_truncation,
                gamma,
                gae_lambda,
                draw_penalty=draw_penalty,
                sil=sil,
                shaping_coef=shaping_coef,
            )
            collect_seconds = perf_counter() - collect_start
            entropy = (
                entropy_schedule(progress) if entropy_coef is None else entropy_coef
            )
            agent.opt.param_groups[0]["lr"] = lr
            critic_warmup = local_iteration <= critic_warmup_updates
            loss = agent.update(
                batch,
                targets,
                entropy,
                target_kl=target_kl,
                critic_warmup=critic_warmup,
                logit_l2_coef=logit_l2_coef,
                logit_mean_l2_coef=logit_mean_l2_coef,
            )
            imitation = (
                0.0
                if critic_warmup
                else agent.imitate(sil, sil_coef, sil_updates, sil_max_adv)
            )
            evaluated = (
                agent.iteration % eval_interval == 0 or local_iteration == updates
            )
            improved = rollback = False
            agent.eval_metrics = {}
            score = bd = None
            start = perf_counter()
            if evaluated:
                score, bd, improved = evaluate_candidate(progress)
                below_threshold = (
                    max_score_drop is not None and best_score - score > max_score_drop
                )
                drop_streak = drop_streak + 1 if below_threshold else 0
                # A resumed best checkpoint can contain a different actor.
                rollback = not critic_warmup and drop_streak >= rollback_patience
                if rollback:
                    iteration = agent.iteration
                    agent.restore(
                        out / "best_ppo.pt",
                        expected_capital_walls=ai_capital_walls,
                        expected_siege_no_move_and_fire=siege_no_move_and_fire,
                        expected_ai_capital_wall_overflow_cap=ai_capital_wall_overflow_cap,
                    )
                    if agent.gamma_mode != gamma_mode or agent.gamma not in (
                        None,
                        gamma,
                    ):
                        raise ValueError(
                            "Rollback requires matching gamma_mode and gamma"
                        )
                    if (
                        agent.gae_lambda_mode != gae_lambda_mode
                        or agent.gae_lambda not in (None, gae_lambda)
                    ):
                        raise ValueError(
                            "Rollback requires matching gae_lambda_mode and gae_lambda"
                        )
                    agent.gae_lambda = gae_lambda
                    agent.gamma = gamma
                    agent.iteration = iteration
                    schedule(iteration - 1)
            eval_seconds = perf_counter() - start if evaluated else 0.0
            kl_stops += int(agent.kl_stopped)
            fraction = agent.kl_batches_completed / agent.kl_batches_total
            next_lr = lr
            if lr_schedule == "adaptive" and not critic_warmup:
                next_lr = adaptive_lr(
                    lr, agent.approx_kl, target_kl, fraction, max_lr=adaptive_max
                )
            elif lr_schedule == "linear":
                next_lr = initial_lr * max(0.1, 1 - agent.iteration / 100)
            # The latest optimizer is ready for the next update, even after rollback.
            agent.opt.param_groups[0]["lr"] = next_lr
            agent.save(out / "latest.pt")
            if sil:
                sil.save(sil_path)
            row = dict(
                iteration=agent.iteration,
                arch=agent.arch,
                obs_units_layout=agent.obs_units_layout,
                obs_cities_layout=agent.obs_cities_layout,
                obs_cities_columns=agent.obs_cities_columns,
                obs_units_columns=agent.obs_units_columns,
                rollout_temperature=agent.rollout_temperature,
                **agent.schedule_metadata(),
                sil_coef=sil_coef,
                critic_warmup=critic_warmup,
                critic_warmup_updates=critic_warmup_updates,
                sil_max_adv=sil_max_adv,
                sil_eviction=sil_eviction,
                sil_max_per_episode=sil_max_per_episode,
                **(sil.stats() if sil is not None else {}),
                shaping_coef=shaping_coef,
                sil_balance_pools=sil_balance_pools,
                sil_pool_sizes=dict(sil.pool_sizes) if sil else {},
                sil_max_per_seed=sil_max_per_seed,
                sil_unique_seeds=sil.unique_seeds if sil else 0,
                weight_decay=weight_decay,
                sil_capacity=sil_capacity,
                sil_updates=sil_updates,
                sil_buffer_size=len(sil) if sil else 0,
                sil_best_return=sil.best_return if sil else None,
                sil_buffer_bytes=sil.nbytes if sil is not None else 0,
                sil_pending_dropped_steps=sil.pending_dropped_steps
                if sil is not None
                else 0,
                sil_loss=imitation,
                difficulty=difficulty,
                lr_schedule=lr_schedule,
                lr_max=lr_max,
                initial_lr=initial_lr,
                next_lr=next_lr,
                seed=seed,
                env_seed_start=env_seed_start,
                next_env_seed=env.next_seed,
                rollback_patience=rollback_patience,
                drop_streak=drop_streak,
                kl_stop_rate=kl_stops / agent.iteration,
                kl_batches_completed=agent.kl_batches_completed,
                kl_batches_total=agent.kl_batches_total,
                kl_batch_fraction=fraction,
                rolled_back=rollback,
                retained_fitness=best_score if rollback else score,
                best_ppo_fitness=best_score if np.isfinite(best_score) else None,
                best_iteration=best_iteration,
                initial_ppo_fitness=initial_fitness,
                **(
                    {"initial_eval_reward": initial_reward}
                    if initial_reward is not None
                    else {}
                ),
                logit_l2_coef=logit_l2_coef,
                logit_mean_l2_coef=logit_mean_l2_coef,
                logit_l2_loss=agent.logit_l2_loss,
                logit_mean_l2_loss=agent.logit_mean_l2_loss,
                **agent.rollout_logits,
                evaluated=evaluated,
                eval_interval=eval_interval,
                eval_jobs=eval_jobs,
                eval_seconds=eval_seconds,
                relay_ratio=relay_ratio if pool_paths else 0.0,
                best_tie=best_tie,
                best_updated=improved,
                completed_episodes=len(scores),
                rollout_mean_ep_steps=agent.rollout_mean_ep_steps,
                rollout_v_mean=agent.rollout_v_mean,
                rollout_v_turn_std=agent.rollout_v_turn_std,
                rollout_entropy=agent.rollout_entropy,
                rollout_v_timeout_end=agent.rollout_v_timeout_end,
                rollout_timeouts=agent.rollout_timeouts,
                # Pre-action global[11:17] is the public phase one-hot (unit = 5).
                rollout_unit_phase_ratio=batch["global"][:, 16].mean().item(),
                rollout_unit_decisions=agent.rollout_unit_decisions,
                rollout_frontline_unit_ratio=agent.rollout_frontline_unit_ratio,
                rollout_conquests=agent.rollout_conquests,
                rollout_pool_episodes=agent.rollout_pool_episodes,
                rollout_pool_burst_conquests=agent.rollout_pool_burst_conquests,
                rollout_pool_sustained_conquests=agent.rollout_pool_sustained_conquests,
                rollout_pool_hp_delta_mean=agent.rollout_pool_hp_delta_mean,
                rollout_pool_hp_delta_count=agent.rollout_pool_hp_delta_count,
                relay_pool_stems={str(i): p.stem for i, p in enumerate(pool_paths)},
                rollout_pool_conquests=agent.rollout_pool_conquests,
                draw_penalty=draw_penalty,
                rollout_metrics=agent.rollout_metrics,
                max_score_drop=max_score_drop,
                amp=amp,
                stage=stage,
                relay_pool=(
                    str(pool_paths[0])
                    if len(pool_paths) == 1
                    else (",".join(str(p) for p in pool_paths) if pool_paths else None)
                ),
                relay_pools=[str(p) for p in pool_paths] if pool_paths else None,
                relay_pool_weights=pool_weights,
                relay_pool_modes=pool_modes,
                relay_pool_countdowns=countdowns,
                relay_pool_contract_versions=pool_versions,
                relay_sha256=pool_hash,
                relay_max_turns=relay_max_turns,
                eval_relay_pool=str(eval_relay_pool) if eval_relay_pool else None,
                eval_relay_sha256=eval_hash,
                eval_relay_seed_overlap=overlap,
                official=False,
                worker_torch=env.worker_torch,
                eval_policy=eval_policy,
                temperature=temperature,
                entropy_coef=entropy,
                entropy_coef_override=entropy_coef,
                gamma=gamma,
                gamma_mode=gamma_mode,
                gae_lambda_mode=gae_lambda_mode,
                handover_weights=handover_weights,
                gae_lambda=gae_lambda,
                lr=lr,
                target_kl=target_kl,
                kl_stopped=agent.kl_stopped,
                approx_kl=agent.approx_kl,
                bootstrap_on_truncation=bootstrap_on_truncation,
                **agent.eval_metrics,
                mode=mode,
                steps=steps,
                workers=workers,
                envs_per_worker=envs_per_worker,
                rollout_device=str(agent.rollout_device),
                rollout_transitions=steps * env.n,
                collect_seconds=collect_seconds,
                collect_steps_per_second=steps * env.n / collect_seconds,
                eval_seeds=eval_seeds,
                environment=factory.__name__,
                progress=progress,
                bd=bd.tolist() if evaluated else None,
                loss=loss,
                fitness=score,
                reward=float(np.mean(scores)) if scores else None,
                **({"max_turns": max_turns} if max_turns is not None else {}),
                **({"v06": v06} if v06 else {}),
                **archive.stats(),
                **agent.profile(batch, targets),
            )
            if (axes, archive_bins) != ((0, 1), 8):
                row.update(archive_axes=axes, archive_bins=archive_bins)
            if eval_score_mode == "draw_penalty":
                row["eval_score_mode"] = eval_score_mode
                row.setdefault("eval_sparse_fitness", None)
            if save_best_conquest:
                row.update(
                    best_conquest_rate=best_conquest[0] if best_conquest else None,
                    best_conquest_survival_rate=best_conquest[1]
                    if best_conquest
                    else None,
                    best_conquest_iteration=best_conquest_iteration,
                )
            if rollback:
                drop_streak = 0
            lr = next_lr
            if gate_enabled:
                pool0_wins += (agent.rollout_pool_conquests or {}).get("0", 0)
                row["stopped_on_gate_pass"] = bool(
                    evaluated
                    and agent.iteration >= min_stage_updates
                    and np.isfinite(best_score)
                    and (stop_best_fitness is None or best_score >= stop_best_fitness)
                    and pool0_wins >= (stop_min_pool0_conquests or 0)
                )
            line = json.dumps(row, allow_nan=False)
            with (out / "train.jsonl").open("a") as log:
                print(line, file=log)
            if evaluated:
                last_evaluation = row
            print(
                progress_line(row, last_evaluation, total) if compact_log else line,
                flush=True,
            )
            if row.get("stopped_on_gate_pass"):
                break


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--difficulty", choices=DIFFICULTIES, default="deity")
    parser.add_argument(
        "--draw-penalty",
        type=float,
        default=-0.25,
        help="Timeout reward in conquest_draw_penalty mode [-0.9, 0]",
    )
    parser.add_argument(
        "--eval-score-mode", choices=("sparse", "draw_penalty"), default="sparse"
    )
    parser.add_argument("--save-best-conquest", action="store_true")
    parser.add_argument("--sil-eviction", choices=EVICTIONS, default="score")
    parser.add_argument("--sil-max-per-episode", type=int, default=64)
    parser.add_argument("--sil-balance-pools", action="store_true")
    parser.add_argument(
        "--sil-max-per-seed",
        type=int,
        default=0,
        help="Maximum SIL episodes per pool and source seed (0: unlimited)",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.0,
        help="Positive values enable AdamW instead of Adam",
    )
    parser.add_argument("--shaping-coef", type=float, default=0.0)
    parser.add_argument("--critic-warmup-updates", type=int, default=0)
    parser.add_argument("--sil-max-adv", type=float)
    parser.add_argument("--sil-coef", type=float, default=0.0)
    parser.add_argument("--sil-capacity", type=int, default=MAX_CAPACITY)
    parser.add_argument("--sil-updates", type=int, default=2)
    parser.add_argument("--compact-log", action="store_true")
    parser.add_argument("--min-stage-updates", type=int, default=0)
    parser.add_argument(
        "--stop-best-fitness",
        type=float,
        help="Stop after evaluation when best fitness reaches this threshold",
    )
    parser.add_argument(
        "--stop-min-pool0-conquests",
        type=int,
        help="Require this many cumulative primary-pool wins before early stopping",
    )
    parser.add_argument("--profile", choices=["local_rtx3050"], default="local_rtx3050")
    parser.add_argument("--envs-per-worker", type=int, default=1)
    parser.add_argument(
        "--rollout-device", choices=["auto", "cpu", "cuda"], default="auto"
    )
    parser.add_argument("--workers", type=int, choices=range(1, 65), default=4)
    parser.add_argument("--updates", type=int, default=10)
    parser.add_argument(
        "--mode",
        choices=[
            "sparse",
            "stage1_neutral_end",
            "anneal",
            "stage3_conquest_anneal",
            "conquest_draw_penalty",
        ],
    )
    parser.add_argument("--stage", choices=HORIZONS, default="ancient")
    parser.add_argument(
        "--entropy-coef",
        type=float,
        help="Fixed entropy coefficient instead of the schedule",
    )
    parser.add_argument(
        "--bootstrap-on-truncation", action=argparse.BooleanOptionalAction
    )
    parser.add_argument(
        "--relay-ratio",
        type=float,
        default=1.0,
        help="Probability of restoring a snapshot on each training reset with --relay-pool",
    )
    parser.add_argument(
        "--eval-jobs",
        type=int,
        default=1,
        help="Parallel simulator processes for validation (1 runs locally)",
    )
    parser.add_argument(
        "--eval-interval",
        type=int,
        default=1,
        help="Validate every N updates and on the last update",
    )
    parser.add_argument(
        "--relay-pool",
        type=str,
        help="Single JSONL snapshot pool path or comma-separated paths for multi-pool mixture",
    )
    parser.add_argument(
        "--relay-pool-weights",
        type=str,
        help="Comma-separated nonnegative weights matching --relay-pool (default uniform)",
    )
    parser.add_argument(
        "--relay-max-turns",
        type=int,
        help="Truncate after K elapsed turns from a restored snapshot only",
    )
    parser.add_argument(
        "--eval-relay-pool",
        type=Path,
        help="Non-official validation snapshots in file order, cycling for --eval-seeds games. Use disjoint seeds.",
    )
    parser.add_argument(
        "--arch",
        choices=("v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8"),
        help="Default v1 for new runs, otherwise inferred from checkpoint",
    )
    parser.add_argument(
        "--obs-cities-layout",
        choices=OBS_CITIES_LAYOUTS,
        help="PPO city projection, inherited from checkpoints by default. cap_reserve_1 requires S30.",
    )
    parser.add_argument(
        "--obs-units-layout",
        choices=OBS_UNITS_LAYOUTS,
        help="Default legacy for new runs, otherwise inherited from the checkpoint. nearest_14_10 requires S27.",
    )
    parser.add_argument("--init-weights", type=Path)
    parser.add_argument("--gamma-mode", choices=("step", "turn"), default="step")
    parser.add_argument("--gamma", type=float, default=0.999)
    parser.add_argument("--gae-lambda-mode", choices=("step", "turn"), default="step")
    parser.add_argument(
        "--handover-weights",
        choices=("best", "latest"),
        help="Gate handover policy for logging. --init-weights selects the actual checkpoint.",
    )
    parser.add_argument("--gae-lambda", type=float, default=0.995)
    parser.add_argument(
        "--max-score-drop",
        type=float,
        help="Count validations this far below the best score toward rollback",
    )
    parser.add_argument("--seed", type=int, help="Torch training seed (default 42)")
    parser.add_argument(
        "--env-seed-start", type=int, help="First training environment seed (>=1000000)"
    )
    parser.add_argument("--lr-schedule", choices=("constant", "linear", "adaptive"))
    parser.add_argument(
        "--lr-max",
        type=float,
        help="Cap initial, resumed and scheduled LR (adaptive default 3e-4)",
    )
    parser.add_argument("--target-kl", type=float, default=0.02)
    parser.add_argument(
        "--lr",
        type=float,
        help="Adam learning rate (adaptive 1e-4, otherwise 3e-4, or resumed value)",
    )
    parser.add_argument(
        "--rollback-patience",
        type=int,
        default=3,
        help="Consecutive validation drops beyond --max-score-drop before restoring best (default 3)",
    )
    parser.add_argument(
        "--eval-policy", choices=["greedy", "stochastic"], default="stochastic"
    )
    parser.add_argument("--logit-l2-coef", type=float, default=0.0)
    parser.add_argument("--logit-mean-l2-coef", type=float, default=0.0)
    parser.add_argument("--eval-at-start", action="store_true")
    parser.add_argument("--rollout-temperature", type=float, default=1.0)
    parser.add_argument("--rollout-temperature-end", type=float)
    parser.add_argument("--relay-ratio-end", type=float)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--env", choices=["mock", "sim"], default="sim")
    parser.add_argument(
        "--steps",
        type=int,
        help="Rollout per environment (ancient 256, classical/medieval 512)",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        choices=[120],
        help="Extend medieval to T120 (must match relay pools)",
    )
    parser.add_argument("--eval-seeds", type=int, default=8)
    parser.add_argument("--out", default="runs/a03")
    parser.add_argument(
        "--amp", action="store_true", help="CUDA BF16 or scaled FP16 autocast"
    )
    parser.add_argument(
        "--archive-axes",
        default="0,1",
        help="Two or three comma-separated MAP-Elites axes (0 expansion, 1 military, 2 chopping, 3 exploration)",
    )
    parser.add_argument(
        "--archive-bins", type=int, default=8, help="Bins per MAP-Elites axis"
    )
    parser.add_argument("--resume", action="store_true")
    options = vars(parse_sim_args(parser, argv))
    options.pop("profile")
    from sim.env import Civ6EraEnv

    train(factory=Civ6EraEnv if options.pop("env") == "sim" else MockEnv, **options)


if __name__ == "__main__":
    main()
