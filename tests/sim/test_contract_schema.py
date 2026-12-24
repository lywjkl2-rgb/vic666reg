"""L1: CONTRACT v0.1 §2/§4/§5 schema checks (obs keys/dtype/shape, info keys, BD)."""

from __future__ import annotations

import json

import numpy as np

from sim.env import DEFAULT_CONFIG, OBS_SPEC, Civ6EraEnv
from tests.sim.conftest import random_rollout

CONTRACT_OBS = {
    "global": ((32,), np.float32),
    "local_map": ((17, 17, 14), np.float32),
    "cities": ((8, 16), np.float32),
    "cities_mask": ((8,), np.bool_),
    "units": ((24, 16), np.float32),
    "units_mask": ((24,), np.bool_),
    "tech_civic": ((32,), np.float32),
    "action_mask": ((96,), np.bool_),
}
L2_FIELDS = (
    "turn", "cities_count", "total_pop", "gold", "gold_pt", "science_pt", "culture_pt", "faith", "faith_pt",
    "era_score", "explored_tiles", "known_civs", "known_city_states", "barb_camps_seen", "techs_completed",
    "civics_completed", "military_strength",
)
METRIC_KEYS = {
    "survived", "ended_turn", "cities_count", "total_pop", "cumulative_science", "cumulative_culture",
    "cumulative_production", "cumulative_gold", "military_strength", "units_lost", "enemies_killed",
    "camps_cleared", "era_score", "golden_age_achieved", "dark_age_triggered", "captured_enemy_cities",
}


def _check_obs(obs: dict[str, np.ndarray]) -> None:
    assert set(obs) == set(CONTRACT_OBS)
    for k, (shape, dtype) in CONTRACT_OBS.items():
        assert isinstance(obs[k], np.ndarray), k
        assert obs[k].shape == shape, (k, obs[k].shape)
        assert obs[k].dtype == np.dtype(dtype), (k, obs[k].dtype)
        if obs[k].dtype == np.float32:
            assert np.all(np.isfinite(obs[k])), k
    assert not obs["action_mask"][92:].any(), "reserved slots 92..95 must be False"
    total_bytes = sum(v.nbytes for v in obs.values())
    assert total_bytes <= 18 * 1024 + 512, total_bytes  # contract: ~18 KB per step


def test_class_constants_and_default_config() -> None:
    assert Civ6EraEnv.ACTION_SPACE_SIZE == 96
    assert Civ6EraEnv.MAX_CITIES == 8
    assert Civ6EraEnv.MAX_UNITS == 24
    assert Civ6EraEnv.LOCAL_PATCH_SIZE == 17
    assert DEFAULT_CONFIG == {
        "stage": "ancient", "max_turns": 30, "reward_mode": "sparse", "player_civ": "ROME_TRAJAN",
        "map_type": "PANGAEA", "map_size": "STANDARD", "difficulty": "DEITY", "game_speed": "ONLINE",
        "data_dir": "data",
    }
    assert {k: (v[0], np.dtype(v[1])) for k, v in OBS_SPEC.items()} == {
        k: (v[0], np.dtype(v[1])) for k, v in CONTRACT_OBS.items()
    }


def test_reset_obs_and_info(env: Civ6EraEnv) -> None:
    obs, info = env.reset(seed=42)
    _check_obs(obs)
    assert obs["action_mask"].any()
    assert info["turn"] == 1 and info["turn_ended"] is False
    assert 0 <= info["decision_phase"] <= 5
    assert info["l2_turn_summary"] is None and info["episode_metrics"] is None
    assert info["behavior_descriptor"] is None
    # phase one-hot matches info
    assert obs["global"][11 + info["decision_phase"]] == 1.0
    assert obs["global"][11:17].sum() == 1.0


def test_every_step_schema_info_and_terminal_payload(env: Civ6EraEnv) -> None:
    seen_turn_end = 0
    checked = {"done": False}

    def on_step(obs, r, term, trunc, info):  # type: ignore[no-untyped-def]
        nonlocal seen_turn_end
        _check_obs(obs)
        done = term or trunc
        assert isinstance(r, float) and np.isfinite(r)
        for k in ("turn", "decision_phase", "turn_ended", "l2_turn_summary", "episode_metrics",
                  "behavior_descriptor"):
            assert k in info
        assert 1 <= info["turn"] <= 30
        assert 0 <= info["decision_phase"] <= 5
        if not done:
            assert obs["action_mask"].any()
            assert obs["global"][11 + info["decision_phase"]] == 1.0
            assert r == 0.0  # sparse: no intermediate reward
        if info["turn_ended"]:
            seen_turn_end += 1
            s = info["l2_turn_summary"]
            assert isinstance(s, dict) and set(L2_FIELDS) <= set(s)
            for f in L2_FIELDS:
                assert isinstance(s[f], (int, float)) and not isinstance(s[f], bool), f
            json.dumps(s)
        else:
            assert info["l2_turn_summary"] is None
        if done:
            checked["done"] = True
            m = info["episode_metrics"]
            assert METRIC_KEYS <= set(m)
            assert isinstance(m["survived"], bool)
            bd = info["behavior_descriptor"]
            assert isinstance(bd, list) and len(bd) == 4
            assert all(isinstance(x, float) and 0.0 <= x <= 1.0 for x in bd)
            json.dumps(m)
        else:
            assert info["episode_metrics"] is None and info["behavior_descriptor"] is None

    _, info, _ = random_rollout(env, seed=3, on_step=on_step)
    assert checked["done"]
    # every played turn emits a summary (a single step may span several turns)
    assert seen_turn_end >= info["episode_metrics"]["ended_turn"] - 1


def test_turn_summaries_cover_every_turn(env: Civ6EraEnv) -> None:
    turns: list[int] = []

    def on_step(obs, r, term, trunc, info):  # type: ignore[no-untyped-def]
        turns.extend(s["turn"] for s in info["l2_turn_summaries"])

    _, info, _ = random_rollout(env, seed=11, on_step=on_step)
    ended = info["episode_metrics"]["ended_turn"]
    assert turns == list(range(1, ended + 1))
    if info["episode_metrics"]["survived"]:
        assert ended == 30


def test_reward_modes_and_terminal_hook() -> None:
    env = Civ6EraEnv({"reward_mode": "stage1_neutral_end", "terminal_reward_fn": lambda m: 0.25 + 0 * m["cities_count"]})
    outcomes = set()
    for seed in range(12):
        rewards: list[float] = []
        _, info, _ = random_rollout(env, seed=seed, on_step=lambda o, r, t, tr, i, out=rewards: out.append(r))
        assert all(r == 0.0 for r in rewards[:-1])
        survived = info["episode_metrics"]["survived"]
        assert rewards[-1] == (0.25 if survived else -1.0)  # survived -> hook value, defeat -> -1
        outcomes.add(survived)
        if True in outcomes:
            break
    assert True in outcomes
