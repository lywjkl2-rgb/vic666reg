"""Auto-reset at contract episode boundaries, retaining terminal info."""

import multiprocessing as mp
from contextlib import ExitStack

import numpy as np


def advance(env, action, next_seed=None):
    obs, r, term, trunc, info = env.step(int(action))
    if term or trunc:
        info = {**info, "final_obs": {k: v.copy() for k, v in obs.items()}}
        obs, _ = env.reset(seed=next_seed)
    return obs, r, term, trunc, info


def worker(pipe, factory, config):
    with pipe:
        try:
            env = factory(config)
            while True:
                cmd, arg = pipe.recv()
                if cmd == "close":
                    return
                pipe.send(
                    env.reset(seed=arg)[0] if cmd == "reset" else advance(env, *arg)
                )
        except EOFError:
            return
        except Exception as exc:  # noqa: BLE001 - relay environment errors to parent
            pipe.send(exc)


def stack(rows):
    return {k: np.stack([row[k] for row in rows]) for k in rows[0]}


class SyncVecEnv:
    def __init__(self, factory, config=None, n=4):
        self.envs = [factory(config) for _ in range(n)]
        self.n = n
        self.stage = (config or {}).get("stage", "ancient")

    def dispatch(self, cmd, args):
        return [
            e.reset(seed=a)[0] if cmd == "reset" else advance(e, a)
            for e, a in zip(self.envs, args, strict=True)
        ]

    def reset(self, seed=0):
        return stack(self.dispatch("reset", range(seed, seed + self.n)))

    def step(self, actions):
        obs, r, term, trunc, info = zip(*self.dispatch("step", actions))
        return stack(obs), np.asarray(r), np.asarray(term), np.asarray(trunc), info

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


class SubprocVecEnv(SyncVecEnv):
    def __init__(self, factory, config=None, n=4):
        ctx = mp.get_context("spawn")
        self.n = n
        self.stage = (config or {}).get("stage", "ancient")
        self.pipes = []
        self.cleanup = ExitStack()
        with self.cleanup as stack:
            for _ in range(n):
                parent, child = ctx.Pipe()
                proc = ctx.Process(
                    target=worker, args=(child, factory, config), daemon=True
                )
                proc.start()
                child.close()
                self.pipes.append(parent)
                stack.callback(proc.join)
                stack.callback(parent.close)
            self.cleanup = stack.pop_all()

    def dispatch(self, cmd, args):
        # Reserve a deterministic seed per worker/step, even across early defeats.
        if cmd == "reset":
            self.next_seed = args.stop
        else:
            args = zip(
                args, range(self.next_seed, self.next_seed + self.n), strict=True
            )
            self.next_seed += self.n
        for pipe, arg in zip(self.pipes, args, strict=True):
            pipe.send((cmd, arg))
        rows = [p.recv() for p in self.pipes]
        for row in rows:
            if isinstance(row, Exception):
                raise row
        return rows

    def __exit__(self, *args):
        self.cleanup.close()
