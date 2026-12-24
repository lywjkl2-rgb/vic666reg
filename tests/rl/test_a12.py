"""S11 difficulty and snapshot boundaries, transfer and official scoring."""

import json
import subprocess
import sys

import pytest

from eval.discovery_report import main as discover
from rl.eval_compare import outcome
from rl.mock_env import MockEnv
from rl.ppo import PPO, train
from rl.relay import DIFFICULTIES, env_config, load_pool
from rl.rewards import terminal
from rl.vec_env import RelayEnv, SyncVecEnv
from sim.env import Civ6EraEnv
from sim.snapshot_pool import SnapshotPool

MODE = "conquest_draw_penalty"


def test_ladder(tmp_path):
    assert DIFFICULTIES == ("prince", "king", "emperor", "deity")
    previous = None
    for level in DIFFICULTIES:
        out = tmp_path / level
        train(
            stage="medieval",
            difficulty=level,
            mode=MODE,
            draw_penalty=-0.5,
            init_weights=previous,
            workers=1,
            steps=8,
            updates=1,
            eval_seeds=1,
            out=out,
        )
        row = json.loads((out / "train.jsonl").read_text())
        assert row["difficulty"] == level and row["iteration"] == 1
        assert row["draw_penalty"] == -0.5
        previous = out / "best_ppo.pt"
        assert previous.is_file()
    with pytest.raises(ValueError, match="draw_penalty"):
        train(stage="medieval", out=out, mode=MODE, resume=True, eval_seeds=1)
    # The same CLI should work unchanged when the simulator gains KING.
    from sim.rules import DIFFICULTIES as supported

    if "KING" in supported:
        assert (
            Civ6EraEnv(env_config(Civ6EraEnv, "medieval", "king")).config["difficulty"]
            == "KING"
        )
    else:
        with pytest.raises(ValueError, match="king requires S12"):
            env_config(Civ6EraEnv, "medieval", "king")


@pytest.mark.parametrize("penalty", [-0.9, -0.5, -0.25, 0.0])
def test_draw_penalty(penalty):
    assert terminal(None, MODE, draw_penalty=penalty) == 0
    for captured, alive, score in [(1, True, 1), (0, False, -1), (0, True, 0)]:
        metrics = {"captured_ai_capitals": captured, "survived": alive}
        assert terminal(metrics, MODE, draw_penalty=penalty) == (score or penalty)
        info = {"episode_metrics": metrics, "behavior_descriptor": [0] * 4}
        assert outcome(260000, info, True).score == score


@pytest.mark.parametrize("bad", [-0.90001, 0.00001, float("nan"), float("inf")])
def test_invalid_draw_penalty(bad):
    with pytest.raises(ValueError, match="draw_penalty"):
        train(mode=MODE, stage="medieval", draw_penalty=bad)
    with pytest.raises(ValueError, match="draw_penalty"):
        terminal(None, MODE, draw_penalty=bad)


def test_collect_override_and_sparse_validation():
    class Draw(MockEnv):
        def reset(self, **kw):
            obs, info = super().reset(**kw)
            self.s["threat"] = 0
            return obs, info

    config = {"stage": "medieval", "max_turns": 1, "difficulty": "king"}
    agent = PPO()
    with SyncVecEnv(Draw, config, n=1) as env:
        *_, scores = agent.collect(
            env, env.reset(), steps=1, mode=MODE, draw_penalty=-0.5
        )
        assert scores == [-0.5] and agent.rollout_conquests == 0
    assert agent.evaluate(Draw, config, 1)[0] == 0


def cli(module, *args):
    return subprocess.check_output(
        [sys.executable, "-m", module, *map(str, args)], text=True
    )


def test_prince_pipeline(tmp_path):
    path = tmp_path / "t56.jsonl"
    run = tmp_path / "prince"
    result = tmp_path / "diagnostic.json"
    common = ["--stage", "medieval", "--difficulty", "prince"]
    cli(
        "rl.relay",
        *common,
        "--size",
        1,
        "--target-era",
        2,
        "--seed-start",
        1300000,
        "--output",
        path,
    )
    with pytest.raises(ValueError, match="difficulty"):
        SnapshotPool.load(path, difficulty="deity")
    with pytest.raises(ValueError, match="difficulty"):
        load_pool(path, "medieval", "emperor")
    pool = load_pool(path, "medieval", "prince")
    assert pool.difficulty == "PRINCE"
    with pytest.raises(ValueError, match="difficulty"):
        RelayEnv(Civ6EraEnv({"stage": "medieval"}), pool)
    # S44 checks the pool horizon before the general relay stage validation.
    with pytest.raises(ValueError, match="snapshot pool max_turns 80 != env 55"):
        RelayEnv(Civ6EraEnv({"stage": "classical", "difficulty": "prince"}), pool)

    log = cli(
        "rl.ppo",
        *common,
        "--env",
        "sim",
        "--relay-pool",
        path,
        "--compact-log",
        "--mode",
        MODE,
        "--draw-penalty",
        "-0.5",
        "--workers",
        1,
        "--steps",
        16,
        "--updates",
        1,
        "--eval-seeds",
        1,
        "--out",
        run,
    )
    assert "iter 1/1" in log
    row = json.loads((run / "train.jsonl").read_text())
    assert row["difficulty"] == "prince" and row["draw_penalty"] == -0.5
    assert "eval=1" in cli("rl.watch", run, "--total", 1, "--once")
    assert "fitness" in cli("rl.log_summary", run / "train.jsonl")
    cli(
        "rl.eval_compare",
        run,
        *common,
        "--env",
        "sim",
        "--ppo-checkpoint",
        "best_ppo.pt",
        "--jobs",
        2,
        "--seed-start",
        270000,
        "--output",
        result,
    )
    data = json.loads(result.read_text())
    assert data["difficulty"] == "prince" and not data["official"]
    assert data["ppo_checkpoint"] == "best_ppo.pt"
    games = data["outcomes"]["VIC-Zero/prince/greedy"]
    assert len(games) == 30 and all(g["score"] in (-1, 0, 1) for g in games)
    with pytest.raises(ValueError, match="Official evaluation required"):
        discover([str(result), "--require-official"])
