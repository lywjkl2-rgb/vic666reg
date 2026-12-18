import json
import math

import pytest
import torch

from rl.eval_compare import outcome, summarize
from rl.map_elites import Archive
from rl.mock_env import MockEnv
from rl.ppo import PPO, diagnostics, rollout_steps, selection_tie, train
from rl.vec_env import SyncVecEnv


def test_stage_defaults_and_buffer():
    assert rollout_steps("ancient") == 256
    assert rollout_steps("classical", 128) == 128
    env = SyncVecEnv(MockEnv, {"stage": "classical"}, 4)
    agent = PPO()
    _, batch, targets, scores = agent.collect(
        env, env.reset(42), mode="sparse", bootstrap_on_truncation=True
    )
    assert len(targets[0]) == 2048
    assert scores and set(scores) <= {-1.0, 0.0, 1.0}
    assert agent.profile(batch, targets)["buffer_bytes"] == 38174720
    assert "legions_trained" in agent.rollout_metrics


def test_archive_plateau_and_legacy_load(tmp_path):
    bd = [0.0] * 4
    path = tmp_path / "archive.json"
    path.write_text(
        json.dumps(
            {
                "axes": [0, 1],
                "bins": 8,
                "elites": [{"descriptor": bd, "fitness": 0.0, "checkpoint": "old"}],
            }
        )
    )
    archive = Archive.load(path)
    assert archive.insert(bd, 0.0, "new", 0.1)
    assert not archive.insert(bd, 0.0, "weaker", 0.08)
    assert not archive.insert(bd, -0.01, "loss", 1.0)
    assert archive.insert([1.0, 1.0, 0.0, 0.0], 0.0, "other", 0.09)
    assert archive.best()["checkpoint"] == "new"
    assert archive.stats() == {"coverage": 2 / 64, "qd_score": 0.0}
    archive.save(path)
    restored = Archive.load(path)
    assert restored.cells == archive.cells
    assert restored.insert(bd, 0.0, "latest", 0.1)
    assert restored.best()["checkpoint"] == "latest"
    assert restored.insert(bd, 0.01, "winner", 0.0)


def test_annealed_diagnostics_never_change_official_score():
    env = MockEnv(stage="classical")
    env.reset(seed=11)
    for _ in range(55):
        info = env.step(0)[-1]
    m = info["episode_metrics"]
    m.update(captured_enemy_cities=2, legions_trained=3, wars_declared_by_player=1)
    early = diagnostics([m], 0.0)
    late = diagnostics([m], 1.0)
    assert early["anneal_score"] > late["anneal_score"] == 0.0
    assert early["aux_score"] == late["aux_score"]
    assert selection_tie("sparse", early) == 0.0
    assert selection_tie("stage3_conquest_anneal", early) > 0
    assert early["legions_trained"] == 3 and early["wars_declared_by_player"] == 1
    games = [
        info,
        info | {"episode_metrics": m | {"survived": False}},
        info | {"episode_metrics": m | {"captured_ai_capitals": 1}},
    ]
    rows = [outcome(seed, game, True) for seed, game in enumerate(games)]
    assert [r.score for r in rows] == [0.0, -1.0, 1.0]
    summary = summarize(games, rows, True)
    assert summary["score"] == 0.0 and summary["conquest_rate"] == 1 / 3
    assert summary["ci95"]["legions_trained"] == [3.0, 3.0]
    assert summary["ci95"]["score"][0] < 0 < summary["ci95"]["score"][1]


@pytest.mark.parametrize(
    ("mode", "expected"), [("stage3_conquest_anneal", 2), ("sparse", 3)]
)
def test_tied_checkpoint_selection(tmp_path, monkeypatch, mode, expected):
    def validate(agent, *args, **kwargs):
        agent.eval_metrics = {"aux_score": [0.1, 0.2, 0.15][agent.iteration - 1]}
        return 0.0, torch.zeros(4)

    monkeypatch.setattr(PPO, "evaluate", validate)
    train(stage="classical", mode=mode, updates=3, workers=1, steps=8, out=tmp_path)
    state = torch.load(tmp_path / "best_ppo.pt", map_location="cpu", weights_only=True)
    assert state["iteration"] == expected
    archive = Archive.load(tmp_path / "archive.json")
    assert archive.best()["checkpoint"].endswith(f"elite-{expected}.pt")
    assert archive.stats()["qd_score"] == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA hardware")
def test_cuda_amp_classical_update():
    agent = PPO("cuda", amp=True)
    env = SyncVecEnv(MockEnv, {"stage": "classical"}, 4)
    _, batch, targets, _ = agent.collect(
        env, env.reset(42), mode="stage3_conquest_anneal", bootstrap_on_truncation=True
    )
    assert math.isfinite(agent.update(batch, targets, epochs=1))
    profile = agent.profile(batch, targets)
    assert 0 < profile["cuda_peak_allocated"] <= profile["cuda_peak_reserved"] < 2.5e9
    assert agent.scaler.is_enabled() == (agent.amp_dtype == torch.float16)
