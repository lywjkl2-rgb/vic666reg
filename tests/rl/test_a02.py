import json
import subprocess
import sys

import pytest
import torch

from rl.ppo import PPO, train
from sim.env import Civ6EraEnv


def test_real_survival_fitness():
    torch.set_num_threads(2)
    agent = PPO()
    config = {"reward_mode": "stage1_neutral_end"}
    # Uniform legal actions avoid depending on a particular network initialization.
    fitness, bd = agent.evaluate(Civ6EraEnv, config, 2, random=True)
    assert 0 < fitness < 1
    assert bd.shape == (4,)


@pytest.mark.slow
def test_real_train_and_cli_resume(tmp_path):
    train(factory=Civ6EraEnv, updates=1, out=tmp_path, eval_seeds=2)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "rl.ppo",
            "--env",
            "sim",
            "--updates",
            "1",
            "--eval-seeds",
            "2",
            "--resume",
            "--out",
            str(tmp_path),
        ],
        check=True,
    )
    rows = [
        json.loads(line) for line in (tmp_path / "train.jsonl").read_text().splitlines()
    ]
    assert [row["iteration"] for row in rows] == [1, 2]
    for row in rows:
        assert row["environment"] == "Civ6EraEnv"
        assert row["steps"] == 256 and row["workers"] == 4
        assert 19e6 < row["buffer_bytes"] < 20e6
        assert row["rss_bytes"] < 4e9
        if torch.cuda.is_available():
            assert 0 < row["cuda_peak_allocated"] <= row["cuda_peak_reserved"] < 2.5e9
        else:
            assert row["cuda_peak_allocated"] is row["cuda_peak_reserved"] is None
    agent = PPO()
    agent.restore(tmp_path / "latest.pt")
    assert agent.iteration == 2 and agent.opt.state


def test_cpu_rejects_cuda_amp():
    with pytest.raises(ValueError, match="BF16"):
        PPO("cpu", amp=True)


def test_elite_selection(tmp_path):
    from rl.map_elites import Archive

    archive = Archive()
    archive.insert([0, 0, 0, 0], 0.6, "first.pt")
    archive.insert([0, 1, 0, 0], 0.4, "latest.pt")
    archive.save(tmp_path / "archive.json")
    restored = Archive.load(tmp_path / "archive.json")
    assert restored.best()["checkpoint"] == "first.pt"
    assert restored.stats()["coverage"] == 2 / 64
