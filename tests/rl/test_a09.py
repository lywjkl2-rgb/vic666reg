"""Mixed curriculum, deterministic evaluation and exact strategy replay."""

import json

import numpy as np
import pytest
import torch

from rl.eval_compare import evaluate_group, write_card
from rl.evolve import evolve
from rl.mock_env import MockEnv
from rl.ppo import PPO, train
from rl.vec_env import RelayEnv, advance
from sim.env import Civ6EraEnv


class OneStep:
    def reset(self, *, seed):
        return {"turn": np.array(1)}, {"seed": seed}

    def load_snapshot(self, snapshot):
        return {"turn": np.array(snapshot)}, {}

    def step(self, action):
        return {"turn": np.array(55)}, 0, False, True, {}


class Pool:
    def sample(self, rng):
        return 31


@pytest.mark.parametrize("ratio", [0, 0.75, 1])
def test_mixed_autoreset(ratio):
    env = RelayEnv(OneStep(), Pool(), ratio)
    for seed in range(1000000, 1000040):
        initial, info = env.reset(seed=seed)
        expected = 31 if np.random.default_rng(seed).random() < ratio else 1
        assert initial["turn"] == expected
        if expected == 1:
            assert info["seed"] == seed
        state, *_, end = advance(env, 0, seed)
        assert state["turn"] == expected
        assert end["final_obs"]["turn"] == 55


@pytest.mark.parametrize(
    "options",
    [
        {"relay_ratio": -0.1},
        {"relay_ratio": 1.01},
        {"eval_interval": 0},
        {"eval_jobs": 0},
    ],
)
def test_invalid_options(options):
    with pytest.raises(ValueError):
        train(**options)


def test_parallel_seed_equivalence():
    torch.set_num_threads(1)
    agent = PPO()
    config = {"stage": "ancient", "max_turns": 10}
    for greedy in (False, True):
        score, bd = agent.evaluate(MockEnv, config, 5, greedy=greedy)
        metrics = agent.eval_metrics
        parallel, descriptor = agent.evaluate(
            MockEnv, config, 5, greedy=greedy, eval_jobs=2
        )
        assert parallel == score and metrics == agent.eval_metrics
        np.testing.assert_array_equal(bd, descriptor)
    traces = [[], [], []]
    reverse = [[], [], []]
    agent.episodes(MockEnv, config, [1, 2, 3], greedy=False, action_traces=traces)
    agent.episodes(
        MockEnv, config, [3, 2, 1], greedy=False, eval_jobs=2, action_traces=reverse
    )
    assert traces == reverse[::-1]


def test_interval_and_last(tmp_path):
    train(
        out=tmp_path,
        workers=1,
        steps=8,
        updates=4,
        eval_interval=3,
        eval_jobs=2,
        eval_seeds=2,
    )
    rows = list(map(json.loads, (tmp_path / "train.jsonl").read_text().splitlines()))
    assert [r["evaluated"] for r in rows] == [False, False, True, True]
    for r in rows[:2]:
        assert r["fitness"] is r["bd"] is r["best_iteration"] is None
        assert not r["best_updated"] and not r["rolled_back"]
        assert r["coverage"] == 0 and "zero_city_rate" not in r
    assert rows[2]["best_updated"] and rows[2]["best_iteration"] == 3
    assert not (tmp_path / "elite-1.pt").exists()


def test_rebin_and_replay(tmp_path):
    train(factory=Civ6EraEnv, out=tmp_path, workers=1, steps=8, updates=1, eval_seeds=1)
    evolve(tmp_path, rounds=1, mutation_layers="actor", eval_seeds=2)
    event = json.loads((tmp_path / "evolve.jsonl").read_text())
    assert event["eval_seeds"] == 2 and event["initial_cells"] == 1
    config = {"stage": "ancient", "max_turns": 30, "reward_mode": "sparse"}
    name = "VIC-Zero/test/stochastic"
    (info,) = evaluate_group(
        (name, tmp_path / "latest.pt", "stochastic"),
        factory=Civ6EraEnv,
        config=config,
        seeds=[240000],
        temperature=1,
        record=True,
    )
    path = tmp_path / "cards" / "strategy.md"
    write_card(path, config, name, 240000, info)
    assert name in path.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="diverged"):
        write_card(
            path, config, name, 240000, info | {"actions": info["actions"] + [0]}
        )
