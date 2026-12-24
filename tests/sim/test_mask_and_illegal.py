"""L1: legal action mask integrity and ValueError on illegal input."""

from __future__ import annotations

import numpy as np
import pytest

from sim.env import Civ6EraEnv
from tests.sim.conftest import random_rollout


def _states(env: Civ6EraEnv):  # type: ignore[no-untyped-def]
    """Yield 4 non-terminal decision states (reset + 3 mid-game) from random play."""
    for seed in range(31, 60):
        rng = np.random.default_rng(seed)
        obs, _ = env.reset(seed=seed)
        ok = True
        for k in range(3):
            for _ in range(20 + 10 * k):
                obs, _r, t, tr, _ = env.step(int(rng.choice(np.flatnonzero(obs["action_mask"]))))
                if t or tr:
                    ok = False
                    break
            if not ok:
                break
        if not ok:
            continue
        # replay deterministically, yielding at each checkpoint
        rng = np.random.default_rng(seed)
        obs, _ = env.reset(seed=seed)
        yield obs
        for k in range(3):
            for _ in range(20 + 10 * k):
                obs, *_ = env.step(int(rng.choice(np.flatnonzero(obs["action_mask"]))))
            yield obs
        return
    raise AssertionError("no surviving seed found")


def test_illegal_actions_raise_and_do_not_mutate(env: Civ6EraEnv) -> None:
    for obs in _states(env):
        h = env.state_hash()
        illegal = np.flatnonzero(~obs["action_mask"])
        assert len(illegal) > 0
        assert set(range(92, 96)) <= set(illegal.tolist())
        for a in illegal.tolist():
            with pytest.raises(ValueError):
                env.step(a)
        for bad in (-1, 96, 1000, 1.5, True, "3", None):
            with pytest.raises(ValueError):
                env.step(bad)  # type: ignore[arg-type]
        assert env.state_hash() == h


def test_numpy_integer_actions_accepted(env: Civ6EraEnv) -> None:
    obs, _ = env.reset(seed=4)
    a = np.int64(np.flatnonzero(obs["action_mask"])[0])
    env.step(a)
    obs = env._build_obs()
    env.step(np.array(np.flatnonzero(obs["action_mask"])[0]))


def test_mask_nonempty_and_every_legal_action_executes() -> None:
    """Many seeds x random play: mask always non-empty, every masked action executes."""
    for seed in range(6):
        env = Civ6EraEnv()
        n = {"steps": 0}

        def on_step(obs, r, term, trunc, info, n=n):  # type: ignore[no-untyped-def]
            n["steps"] += 1
            if not (term or trunc):
                assert obs["action_mask"].any()
                assert not obs["action_mask"][92:].any()

        random_rollout(env, seed=100 + seed, policy_seed=seed, on_step=on_step)
        assert env.done and n["steps"] > 0


def test_mask_matches_phase_groups(env: Civ6EraEnv) -> None:
    groups = {
        0: set(range(52, 68)),
        1: set(range(68, 78)),
        2: {0} | set(range(78, 86)),
        3: set(range(86, 92)),
        4: {0} | set(range(30, 52)),
        5: set(range(30)),
    }

    def on_step(obs, r, term, trunc, info):  # type: ignore[no-untyped-def]
        if term or trunc:
            return
        legal = set(np.flatnonzero(obs["action_mask"]).tolist())
        assert legal <= groups[info["decision_phase"]], (info["decision_phase"], legal)

    random_rollout(env, seed=55, on_step=on_step)


def test_step_after_done_raises(env: Civ6EraEnv) -> None:
    random_rollout(env, seed=1)
    assert env.done
    with pytest.raises(RuntimeError):
        env.step(0)
