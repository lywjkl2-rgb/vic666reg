"""Public-only siege measurements, SIL fairness and unattended gate controls."""

import itertools
import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rl import run_gate
from rl.log_summary import summarize
from rl.ppo import PPO
from rl.rewards import known_capital_hp, potential, shaping_rewards
from rl.sil import RECORD, SILBuffer
from rl.vec_env import RelayEnv, SyncVecEnv, stack


def observation(hp):
    cities = np.zeros((5, 16), dtype=np.float32)
    cities[:, 3] = 1
    cities[0, 1] = 1
    cities[1, 2] = 1
    cities[2, 3] = 0
    cities[3, 7] = (hp or 0) / 200
    return {
        "cities": cities,
        "cities_mask": np.array([True, True, True, hp is not None, False]),
        "action_mask": np.ones(2, bool),
    }


class Start:
    def sample(self, rng):
        return {"turn": 40}


class Siege:
    def __init__(self, elapsed, win, hp=100):
        self.elapsed, self.win, self.hp = elapsed, win, hp

    def load_snapshot(self, snap):
        self.turn = snap["turn"]
        return observation(self.hp), {}

    def reset(self, *, seed):
        return self.load_snapshot({"turn": 1})

    def step(self, action):
        return (
            observation(50),
            float(self.win),
            True,
            False,
            {
                "turn": self.turn + self.elapsed,
                "episode_metrics": {
                    "survived": True,
                    "captured_ai_capitals": int(self.win),
                },
            },
        )


def test_public_diagnostics_and_shaping_separation():
    torch.set_num_threads(1)
    env = SyncVecEnv(lambda _: Siege(1, False), n=4)
    env.envs = [
        RelayEnv(Siege(3, True), Start()),
        RelayEnv(Siege(4, True), Start()),
        RelayEnv(Siege(8, False), Start(), ratio=0),
        RelayEnv(Siege(7, False, None), Start(), ratio=0),
    ]
    agent = PPO()
    agent.forward = lambda obs: (
        torch.zeros_like(obs["action_mask"], dtype=torch.float32),
        torch.zeros(len(obs["cities"]), 1),
    )
    obs = env.reset()
    sil = SILBuffer(obs, balance_pools=True)
    _, _, targets, scores = agent.collect(
        env, obs, 1, "sparse", sil=sil, shaping_coef=0.1
    )
    assert scores == [1, 1, 0, 0]
    assert agent.rollout_pool_conquests == {"0": 2}
    assert (
        agent.rollout_pool_burst_conquests
        == agent.rollout_pool_sustained_conquests
        == {"0": 1}
    )
    assert agent.rollout_pool_hp_delta_mean == {"fresh": 50}
    assert agent.rollout_pool_hp_delta_count == {"fresh": 1}
    torch.testing.assert_close(targets[-1], torch.tensor([1.05, 1.05, 0.05, 0]))
    assert sil.pool_sizes == {"0": 2} and sil.best_return == 1
    _, _, plain, _ = agent.collect(env, obs, 1, "sparse", shaping_coef=0.0)
    torch.testing.assert_close(plain[-1], torch.tensor(scores, dtype=torch.float32))


def test_validation_sparse_even_after_training(monkeypatch):
    agent = PPO()
    outcomes = []
    for win, survive in [(1, 1), (0, 1), (0, 0)]:
        m = {
            "captured_ai_capitals": win,
            "survived": survive,
            "cities_count": 1,
            "captured_enemy_cities": 0,
            "legions_trained": 0,
            "wars_declared_by_player": 0,
            "ended_turn": 55,
        }
        m.update(
            {
                "cumulative_" + k: 100
                for k in ("production", "science", "culture", "gold")
            }
        )
        outcomes.append({"episode_metrics": m, "behavior_descriptor": [0] * 4})
    monkeypatch.setattr(agent, "episodes", lambda *a, **kw: outcomes)
    assert agent.evaluate(None, {"stage": "medieval"}, 3)[0] == 0


def test_telescoping_truncation():
    assert known_capital_hp(observation(None)) is None
    assert potential(observation(None)) == 0
    # Telescoping requires known potentials throughout the trajectory.
    states = [observation(x) for x in [150, 100, 75, 50]]
    gamma = 0.95
    total = 0
    for t, (s, n) in enumerate(itertools.pairwise(states)):
        last = t == 2
        future = observation(200) if last else n
        bonus = shaping_rewards(
            stack([s]), stack([future]), [{"final_obs": n}], [last], [last], gamma, 0.1
        )
        total += gamma**t * bonus[0]
    assert total == pytest.approx(
        0.1 * (gamma**3 * potential(states[-1]) - potential(states[0]))
    )


@pytest.mark.parametrize("balanced", [False, True])
def test_sil_100_to_1_and_resume(tmp_path, balanced):
    obs = observation(100)
    buf = SILBuffer(stack([obs]), capacity=40, balance_pools=balanced)
    for _ in range(20):
        buf.add_episode([(obs, 1, 0.2)], pool_key="1")
        for _ in range(100):
            buf.add_episode([(obs, 0, 1)], pool_key="0")
    assert buf.pool_sizes == ({"0": 20, "1": 20} if balanced else {"0": 40})
    path = tmp_path / "sil.bin"
    buf.save(path)
    restored = SILBuffer(stack([obs]), capacity=40, balance_pools=balanced)
    restored.load(path)
    assert restored.pool_sizes == buf.pool_sizes
    if balanced:
        restored.add_episode([(obs, 1, 0.1)], pool_key="fresh")
        # Even a singleton receives a third of draws.
        rare = sum(restored.sample(1)[2][0] == 0.1 for _ in range(1000))
        assert 270 < rare < 400
    else:
        _, actions, returns = restored.sample(40)
        assert actions == [0] * 40 and returns == [1] * 40
        score, seq, action, data, _ = buf.heaps[None][0]
        path.write_bytes(RECORD.pack(score, seq, action, len(data)) + data)
        restored = SILBuffer(stack([obs]))
        restored.load(path)
        assert restored.pool_sizes == {"0": 1}


def test_summary_all_rollouts():
    rows = [
        {
            "evaluated": False,
            "rollout_pool_episodes": {"0": 3},
            "rollout_pool_conquests": {"0": 1},
            "rollout_pool_burst_conquests": {"0": 1},
            "rollout_pool_hp_delta_count": {"0": 2},
            "rollout_pool_hp_delta_mean": {"0": 30},
        },
        {
            "fitness": 0,
            "rollout_pool_episodes": {"0": 2},
            "rollout_pool_conquests": {"0": 1},
            "rollout_pool_sustained_conquests": {"0": 1},
            "rollout_pool_hp_delta_count": {"0": 1},
            "rollout_pool_hp_delta_mean": {"0": 0},
            "sil_pool_sizes": {"0": 5},
            "relay_pool_stems": {"0": "hp100"},
        },
    ]
    assert "0 hp100 | 5 | 2 | 1 | 1 | 20 | 5" in summarize(rows)
    assert "폭발" not in summarize([{"fitness": 0}])


def test_dry_run_and_light_import(tmp_path):
    text = subprocess.check_output(
        [
            sys.executable,
            "-X",
            "utf8",
            "-c",
            "import sys,rl.run_gate as g; g.main(['--preset','gate_f','--dry-run','--sil-balance-pools','--shaping-coef','.05','--log-dir',sys.argv[1]]); assert 'torch' not in sys.modules",
            str(tmp_path / "logs"),
        ],
        encoding="utf-8",
    )
    assert (
        "f18_hp150" in text
        and "--shaping-coef 0.05" in text
        and "--sil-balance-pools" in text
    )
    assert not (tmp_path / "logs").exists()


@pytest.mark.parametrize(
    "wins,best,passed", [(24, 0.25, False), (25, 0.125, False), (25, 0.25, True)]
)
def test_gate_skip_resume_stop(tmp_path, monkeypatch, wins, best, passed):
    pool = tmp_path / "pool.jsonl"
    pool.write_text("{}")
    out = tmp_path / "train"
    out.mkdir()
    log = out / "train.jsonl"
    log.write_text(
        json.dumps(
            {
                "iteration": 1,
                "rollout_pool_conquests": {"0": wins},
                "best_ppo_fitness": best,
            }
        )
        + "\n"
    )
    config = tmp_path / "gate.json"
    config.write_text(
        json.dumps(
            {
                "steps": [
                    {
                        "name": "pool",
                        "module": "relay",
                        "args": ["--output", str(pool)],
                    },
                    {
                        "name": "one",
                        "module": "ppo",
                        "args": [
                            "--out",
                            str(out),
                            "--updates",
                            "2",
                            "--init-weights",
                            "base.pt",
                        ],
                        "min_pool0_conquests": 25,
                        "min_best_fitness": 0.25,
                    },
                    {
                        "name": "two",
                        "module": "relay",
                        "args": ["--output", str(tmp_path / "new.jsonl")],
                    },
                ]
            }
        )
    )
    commands = []

    def fake(cmd, emit):
        commands.append(cmd)
        if "rl.ppo" in cmd:
            with log.open("a") as f:
                print('{"iteration":2,"rollout_pool_conquests":{"1":100}}', file=f)
        else:
            (tmp_path / "new.jsonl").write_text("{}")

    monkeypatch.setattr(run_gate, "run_child", fake)
    args = ["--config", str(config), "--log-dir", str(tmp_path / "logs")]
    run_gate.main(args)
    run_gate.main(args)
    assert len(commands) == 1 + passed
    assert "--resume" in commands[0] and "--init-weights" not in commands[0]
    assert run_gate.option(commands[0], "--updates") == "1"
    for path in (tmp_path / "logs").glob("*.log"):
        assert ("STOP" in path.read_text(encoding="utf-8")) != passed


def test_awake_finally(monkeypatch):
    calls = []

    def state(flag):
        calls.append(flag)
        return 1

    monkeypatch.setattr(run_gate, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(
        run_gate.ctypes,
        "windll",
        SimpleNamespace(kernel32=SimpleNamespace(SetThreadExecutionState=state)),
        raising=False,
    )
    with pytest.raises(RuntimeError), run_gate.keep_awake():
        raise RuntimeError
    with run_gate.keep_awake(False):
        pass
    assert calls == [0x80000001, 0x80000000]
