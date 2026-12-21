from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim.env import Civ6EraEnv  # noqa: E402, RUF100
from tests.sim.deity_fp import DeityFingerprints  # noqa: E402, RUF100


def pytest_configure(config: pytest.Config) -> None:
    # S41 P3: two-step L1 -- while working, ``pytest -m "not slow" <files>``; once before submission, the whole suite.
    config.addinivalue_line(
        "markers", "slow: heavy deity fingerprint / Gate pool collection / CLI test (deselect with -m 'not slow')")


@pytest.fixture(scope="session")
def deity_fp() -> DeityFingerprints:
    """S41 P4: deity 90/90 digests shared by the whole session (one computation per stage and xdist worker)."""
    return DeityFingerprints()


@pytest.fixture
def env() -> Civ6EraEnv:
    return Civ6EraEnv()


def random_rollout(env: Civ6EraEnv, seed: int, n_steps: int | None = None, policy_seed: int = 0,
                   on_step: Any = None) -> tuple[list[int], dict[str, Any], dict[str, np.ndarray]]:
    """Seeded uniform-random rollout. Returns (actions, last_info, last_obs)."""
    rng = np.random.default_rng(policy_seed)
    obs, info = env.reset(seed=seed)
    actions: list[int] = []
    done = False
    while not done and (n_steps is None or len(actions) < n_steps):
        a = int(rng.choice(np.flatnonzero(obs["action_mask"])))
        obs, r, term, trunc, info = env.step(a)
        actions.append(a)
        done = bool(term or trunc)
        if on_step is not None:
            on_step(obs, r, term, trunc, info)
    return actions, info, obs


def refresh_decision(env: Civ6EraEnv) -> dict[str, np.ndarray]:
    """After directly editing hidden state in a scenario test, recompute the decision + obs."""
    assert env._find_decision()
    env._mask = env._compute_mask()
    return env._build_obs()


def advance_to_unit_phase(env: Civ6EraEnv, obs: dict[str, np.ndarray], unit_type: int) -> dict[str, np.ndarray]:
    """From the current state, take deterministic legal actions until a player unit of
    ``unit_type`` is the active decision (techs/civics: first legal slot; others: PASS if legal)."""
    for _ in range(400):
        if env.phase == 5 and env.world.units[env.active_unit]["type"] == unit_type:
            return obs
        legal = np.flatnonzero(obs["action_mask"])
        a = 0 if obs["action_mask"][0] else int(legal[0])
        obs, _r, term, trunc, _info = env.step(a)
        assert not (term or trunc)
    raise AssertionError("unit phase not reached")
