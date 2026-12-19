"""A15 training-only horizons and held-out checkpoint selection."""

import json

import numpy as np
import pytest
import torch

from rl.ppo import PPO, train
from rl.relay import generate, load_pool
from rl.vec_env import RelayEnv, SyncVecEnv
from sim import snapshot_pool
from sim.env import Civ6EraEnv

CFG = {"stage": "medieval", "difficulty": "prince"}


@pytest.fixture(scope="module")
def ladder(tmp_path_factory):
    prefix = tmp_path_factory.mktemp("ladder") / "prince"
    generate(
        output_prefix=prefix,
        ladder_hp="25,50,100,none",
        size=1,
        seed_start=1400006,
        **CFG,
    )
    return prefix


def test_ladder(ladder, tmp_path, monkeypatch):
    turns = []
    for suffix in ("contact", "hp100", "hp50", "hp25"):
        (snap,) = load_pool(
            f"{ladder}_{suffix}.jsonl", "medieval", "prince", "siege_contact"
        )
        assert snap["seed"] == 1400006
        turns.append(snap["turn"])
    assert turns == sorted(turns)
    calls = []
    original = snapshot_pool.play_to_siege_ladder

    def spy(*args, **kwargs):
        calls.append(kwargs["max_turn"])
        return original(*args, **kwargs)

    monkeypatch.setattr(snapshot_pool, "play_to_siege_ladder", spy)
    generate(
        output_prefix=tmp_path / "test",
        ladder_hp="25,50,none",
        size=1,
        seed_start=1400006,
        **CFG,
    )
    assert calls == [79]
    assert (tmp_path / "test_hp25.jsonl").read_bytes() == ladder.with_name(
        "prince_hp25.jsonl"
    ).read_bytes()
    with pytest.raises(FileExistsError):
        generate(output_prefix=ladder, ladder_hp="25,none", **CFG)
    for hp in ["25,25", "-1", "25,foo"]:
        with pytest.raises(ValueError):
            generate(output_prefix=tmp_path / "x", ladder_hp=hp)


class Turns:
    def load_snapshot(self, snap):
        self.turn = snap["turn"]
        return self.obs(), {}

    def reset(self, *, seed):
        self.turn = 1
        return self.obs(), {}

    def obs(self):
        return {
            "global": np.array([self.turn], np.float32),
            "action_mask": np.ones(1, bool),
        }

    def step(self, action):
        self.turn += 1
        return (
            self.obs(),
            float(action),
            bool(action),
            False,
            {"turn": self.turn, "episode_metrics": None},
        )

    def episode_metrics(self):
        return {"survived": True}

    def behavior_descriptor(self):
        return np.zeros(4)


class Starts:
    def sample(self, rng):
        return {"turn": 31}


def test_limit_and_bootstrap():
    env = SyncVecEnv(lambda _: Turns(), n=1)
    relay = RelayEnv(Turns(), Starts(), relay_max_turns=2)
    env.envs = [relay]
    agent = PPO()
    agent.forward = lambda x: (
        torch.zeros_like(x["action_mask"], dtype=torch.float32),
        x["global"],
    )
    obs, batch, targets, scores = agent.collect(
        env,
        env.reset(),
        4,
        "conquest_draw_penalty",
        gamma=0.5,
        gae_lambda=1,
        bootstrap_on_truncation=True,
    )
    assert scores == [0, 0] and agent.rollout_conquests == 0
    assert obs["global"].item() == 31
    assert batch["global"].flatten().tolist() == [31, 32, 31, 32]
    assert targets[-1].tolist() == [8.25, 16.5] * 2
    relay.reset(seed=1)
    relay.step(0)
    assert relay.step(1)[1:4] == (1, True, False)
    relay.ratio = 0
    relay.reset(seed=1)
    for _ in range(33):
        assert not relay.step(0)[3]


def test_invalid_limits(tmp_path):
    for pool, limit in [(None, 10), (tmp_path, 0), (tmp_path, -1)]:
        with pytest.raises(ValueError, match="relay_max_turns"):
            train(relay_pool=pool, relay_max_turns=limit, out=tmp_path)


def test_selection_and_resume(ladder, tmp_path):
    path = ladder.with_name("prince_hp25.jsonl")
    params = dict(
        factory=Civ6EraEnv,
        workers=1,
        steps=96,
        updates=1,
        eval_seeds=1,
        relay_pool=path,
        eval_relay_pool=path,
        relay_max_turns=1,
        out=tmp_path,
        **CFG,
    )
    train(**params)
    train(**params, resume=True)
    rows = list(map(json.loads, (tmp_path / "train.jsonl").read_text().splitlines()))
    for row in rows:
        assert row["eval_relay_pool"] == str(path) and not row["official"]
        assert row["eval_relay_seed_overlap"] == 1 and row["relay_max_turns"] == 1
        assert row["completed_episodes"] > 0
        assert row["fitness"] == row["conquest_rate"] + row["survival_rate"] - 1
    best = torch.load(tmp_path / "best_ppo.pt", weights_only=True)["iteration"]
    assert best == rows[-1]["best_iteration"]
    assert rows[best - 1]["fitness"] == max(r["fitness"] for r in rows)
    for change in ({"relay_max_turns": 2}, {"eval_relay_pool": None}):
        with pytest.raises(ValueError, match="Resume"):
            train(**(params | change), resume=True)


def test_validation_uses_panel_and_deadline(ladder):
    from rl.vec_env import VALIDATION_START, validation_relay

    pool = load_pool(f"{ladder}_hp25.jsonl", "medieval", "prince")
    env = validation_relay(CFG, factory=Civ6EraEnv, pool=pool, limit=1)
    for seed in (VALIDATION_START, VALIDATION_START + 1):
        obs, info = env.reset(seed=seed)
        start = pool.snaps[0]["turn"]
        assert info["turn"] == start > 1
        for _ in range(200):
            obs, reward, term, trunc, info = env.step(
                int(np.flatnonzero(obs["action_mask"])[0])
            )
            if term or trunc:
                break
        assert info["turn"] == start + 1 and info["relay_cutoff"]
        assert trunc and not term and reward == 0
        assert info["episode_metrics"]["ended_turn"] == start + 1
        assert len(info["behavior_descriptor"]) == 4
