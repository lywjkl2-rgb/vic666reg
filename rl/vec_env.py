"""Auto-reset at contract episode boundaries, retaining terminal info."""

import multiprocessing as mp
import sys
from contextlib import ExitStack
from itertools import batched

import numpy as np

from .relay import (
    SnapshotPool,
    load_pools,
    parse_pool_weights,
    parse_relay_pools,
    validate,
)
from .rewards import conquest_won, episode_metrics, known_capital_hp

VALIDATION_START = 100_000


def check_turn_limit(pool, limit):
    if limit is not None and (not pool or not isinstance(limit, int) or limit < 1):
        raise ValueError("relay_max_turns requires a relay_pool and a positive integer")


class RelayEnv:
    """Restore training or selection snapshots, never official evaluation games."""

    def __init__(
        self,
        env,
        pool,
        ratio=1.0,
        relay_max_turns=None,
        *,
        validation=False,
        weights=None,
    ):
        check_turn_limit(pool, relay_max_turns)
        self.limit = relay_max_turns
        self.validation = validation
        if not 0 <= ratio <= 1:
            raise ValueError("relay_ratio must be in [0,1]")
        pools = list(pool) if isinstance(pool, (list, tuple)) else [pool]
        if not pools:
            raise ValueError("Expected at least one relay pool")
        if validation and len(pools) != 1:
            raise ValueError("validation RelayEnv expects a single pool")
        for p in pools:
            if isinstance(p, SnapshotPool):
                p.check_env(env)
                validate(p, env.config["stage"], max_turns=env.config.get("max_turns"))
        self.pools = pools
        self.pool = pools[0]
        self.weights = parse_pool_weights(weights, len(pools))
        self.ratio = ratio
        self.env = env
        self.rng = np.random.default_rng()
        self.active_pool_idx = None

    def _start(self, result, turn):
        obs, info = result
        self.start_turn = info.get("turn", turn)
        self.start_hp = known_capital_hp(obs)
        return result

    def reset(self, *, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.deadline = None
        if self.ratio < 1 and self.rng.random() >= self.ratio:
            self.active_pool_idx = None
            self.source_seed = seed
            return self._start(self.env.reset(seed=seed), 1)
        if self.validation:
            # PPO validation starts at seed 100000. Visit each snapshot before repeating.
            self.active_pool_idx = 0
            snap = self.pool.snaps[(seed - VALIDATION_START) % len(self.pool)]
        elif len(self.pools) == 1:
            self.active_pool_idx = 0
            snap = self.pools[0].sample(self.rng)
        else:
            idx = int(self.rng.choice(len(self.pools), p=self.weights))
            self.active_pool_idx = idx
            snap = self.pools[idx].sample(self.rng)
        self.source_seed = snap.get("seed") if isinstance(snap, dict) else None
        if self.limit is not None:
            self.deadline = snap["turn"] + self.limit
        if getattr(self.env, "v06", {}).get("timeout_reward_mode") == "yield_gap":
            result = self.env.reset(
                options={"snapshot": snap, "restart_yield_gap": True}
            )
        else:
            result = self.env.load_snapshot(snap)
        return self._start(result, snap["turn"] if isinstance(snap, dict) else 1)

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        if (
            not (term or trunc)
            and self.deadline is not None
            and info["turn"] >= self.deadline
        ):
            info = dict(
                info,
                relay_cutoff=True,
                relay_pool_idx=self.active_pool_idx,
                episode_metrics=self.env.episode_metrics(),
                behavior_descriptor=self.env.behavior_descriptor(),
            )
            r, trunc = 0.0, True
        if term or trunc:
            elapsed = info.get("turn", self.start_turn) - self.start_turn
            won = conquest_won(episode_metrics(info) or {})
            end_hp = known_capital_hp(obs)
            delta = (
                None
                if won or self.start_hp is None or end_hp is None
                else self.start_hp - end_hp
            )
            info = dict(
                info,
                relay_pool_idx=self.active_pool_idx,
                relay_elapsed_turns=elapsed,
                relay_source_seed=self.source_seed,
                burst_conquest=won and elapsed <= 3,
                sustained_conquest=won and elapsed >= 4,
                hp_delta=delta,
            )
        return obs, r, term, trunc, info


def validation_relay(config, *, factory, pool, limit):
    return RelayEnv(factory(config), pool, relay_max_turns=limit, validation=True)


def advance(env, action, next_seed=None):
    obs, r, term, trunc, info = env.step(int(action))
    if term or trunc:
        info = {**info, "final_obs": {k: v.copy() for k, v in obs.items()}}
        obs, _ = env.reset(seed=next_seed)
    return obs, r, term, trunc, info


def worker(
    pipe, factory, config, relay_pool, relay_ratio, count, limit, relay_pool_weights
):
    with pipe:
        try:
            # One pool set per process, independent envs and reset streams per lane.
            local = SyncVecEnv(
                factory,
                config,
                count,
                relay_pool=relay_pool,
                relay_ratio=relay_ratio,
                relay_max_turns=limit,
                relay_pool_weights=relay_pool_weights,
            )
            pipe.send("torch" in sys.modules)
            while True:
                cmd, args = pipe.recv()
                if cmd == "close":
                    return
                pipe.send(local.dispatch(cmd, args))
        except EOFError:
            return
        except Exception as exc:  # noqa: BLE001 - relay environment errors to parent
            pipe.send(exc)


def stack(rows):
    return {k: np.stack([row[k] for row in rows]) for k in rows[0]}


class SyncVecEnv:
    def __init__(
        self,
        factory,
        config=None,
        n=4,
        *,
        relay_pool=None,
        relay_ratio=1.0,
        envs_per_worker=1,
        relay_max_turns=None,
        relay_pool_weights=None,
    ):
        paths = parse_relay_pools(relay_pool)
        check_turn_limit(paths, relay_max_turns)
        weights = parse_pool_weights(relay_pool_weights, len(paths))
        if envs_per_worker < 1:
            raise ValueError("envs_per_worker must be positive")
        self.envs_per_worker = envs_per_worker
        self.envs = [factory(config) for _ in range(n * envs_per_worker)]
        if paths:
            pools = load_pools(
                paths,
                config["stage"],
                config.get("difficulty", "deity"),
                max_turns=config.get("max_turns"),
            )
            self.envs = [
                RelayEnv(env, pools, relay_ratio, relay_max_turns, weights=weights)
                for env in self.envs
            ]
        self.n = n * envs_per_worker
        self.stage = (config or {}).get("stage", "ancient")

    def set_relay_ratio(self, ratio):
        """Change future resets on every lane without interrupting live games."""
        if not 0 <= ratio <= 1:
            raise ValueError("relay_ratio must be in [0,1]")
        self.dispatch("relay_ratio", [ratio] * self.n)

    def dispatch(self, cmd, args):
        if cmd == "relay_ratio":
            for env, ratio in zip(self.envs, args, strict=True):
                if not isinstance(env, RelayEnv):
                    raise TypeError("relay_ratio requires a relay pool")
                env.ratio = ratio
            return []
        return [
            e.reset(seed=a)[0] if cmd == "reset" else advance(e, *a)
            for e, a in zip(self.envs, args, strict=True)
        ]

    def reset(self, seed=0):
        self.episode_steps = [0] * self.n
        self.episode_seeds = list(range(seed, seed + self.n))
        self.next_seed = seed + self.n
        return stack(self.dispatch("reset", range(seed, self.next_seed)))

    def step(self, actions):
        args = zip(actions, range(self.next_seed, self.next_seed + self.n), strict=True)
        self.next_seed += self.n
        obs, r, term, trunc, info = zip(*self.dispatch("step", args))
        for i, details in enumerate(info):
            # One public decision per slot, carried across rollout boundaries.
            self.episode_steps[i] += 1
            if term[i] or trunc[i]:
                details["episode_steps"] = self.episode_steps[i]
                self.episode_steps[i] = 0
                details.setdefault("relay_source_seed", self.episode_seeds[i])
                self.episode_seeds[i] = self.next_seed - self.n + i
        return stack(obs), np.asarray(r), np.asarray(term), np.asarray(trunc), info

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


class SubprocVecEnv(SyncVecEnv):
    def __init__(
        self,
        factory,
        config=None,
        n=4,
        *,
        relay_pool=None,
        relay_ratio=1.0,
        envs_per_worker=1,
        relay_max_turns=None,
        relay_pool_weights=None,
    ):
        paths = parse_relay_pools(relay_pool)
        check_turn_limit(paths, relay_max_turns)
        weights = parse_pool_weights(relay_pool_weights, len(paths))
        if envs_per_worker < 1:
            raise ValueError("envs_per_worker must be positive")
        self.envs_per_worker = envs_per_worker
        ctx = mp.get_context("spawn")
        self.n = n * envs_per_worker
        self.stage = (config or {}).get("stage", "ancient")
        self.pipes = []
        self.cleanup = ExitStack()
        with self.cleanup as stack:
            for _ in range(n):
                parent, child = ctx.Pipe()
                proc = ctx.Process(
                    target=worker,
                    args=(
                        child,
                        factory,
                        config,
                        paths or None,
                        relay_ratio,
                        envs_per_worker,
                        relay_max_turns,
                        weights,
                    ),
                    daemon=True,
                )
                proc.start()
                child.close()
                self.pipes.append(parent)
                stack.callback(proc.join)
                stack.callback(parent.close)
            self.worker_torch = [p.recv() for p in self.pipes]
            for status in self.worker_torch:
                if isinstance(status, Exception):
                    raise status
            self.cleanup = stack.pop_all()

    def dispatch(self, cmd, args):
        for pipe, arg in zip(
            self.pipes, batched(args, self.envs_per_worker), strict=True
        ):
            pipe.send((cmd, arg))
        rows = [p.recv() for p in self.pipes]
        for row in rows:
            if isinstance(row, Exception):
                raise row
        return [row for group in rows for row in group]

    def __exit__(self, *args):
        self.cleanup.close()


def _games(envs, factory, config, reset, items):
    """One persistent simulator per active seed, without auto-reset."""
    rows = {}
    for i, arg in items:
        if reset:
            envs[i] = factory(config)
            rows[i] = (envs[i].reset(seed=arg)[0], None)
        else:
            obs, reward, term, trunc, info = envs[i].step(arg)
            if term or trunc:
                rows[i] = (None, dict(info, terminal_reward=float(reward)))
                del envs[i]
            else:
                rows[i] = (obs, None)
    return rows


def _evaluation_worker(pipe, factory, config):
    envs = {}
    with pipe:
        while True:
            try:
                reset, items = pipe.recv()
            except EOFError:
                return
            try:
                pipe.send(_games(envs, factory, config, reset, items))
            except Exception as exc:  # noqa: BLE001 - propagate simulator failures
                pipe.send(exc)
                return


class EvaluationPool(ExitStack):
    """Keep Torch in the parent and partition simulator states by seed index."""

    def __init__(self, factory, config, jobs):
        super().__init__()
        if jobs < 1:
            raise ValueError("eval_jobs must be positive")
        self.factory, self.config = factory, config
        self.envs = {}
        self.pipes = []
        if jobs == 1:
            return
        ctx = mp.get_context("spawn")
        try:
            for _ in range(jobs):
                parent, child = ctx.Pipe()
                proc = ctx.Process(
                    target=_evaluation_worker,
                    args=(child, factory, config),
                    daemon=True,
                )
                proc.start()
                child.close()
                self.callback(proc.join)
                self.callback(parent.close)
                self.pipes.append(parent)
        except BaseException:
            self.close()
            raise

    def exchange(self, items, *, reset=False):
        if not self.pipes:
            return _games(self.envs, self.factory, self.config, reset, items)
        groups = {}
        for i, arg in items:
            pipe = self.pipes[i % len(self.pipes)]
            groups.setdefault(pipe, []).append((i, arg))
        for pipe, group in groups.items():
            pipe.send((reset, group))
        rows = {}
        for pipe in groups:
            result = pipe.recv()
            if isinstance(result, Exception):
                raise result
            rows.update(result)
        return dict(sorted(rows.items()))
