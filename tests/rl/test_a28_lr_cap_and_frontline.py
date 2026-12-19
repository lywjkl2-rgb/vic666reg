import numpy as np
import pytest

from rl import run_gate
from rl.log_summary import read_log, summarize
from rl.ppo import adaptive_lr, frontline_stats, train


def test_adaptive_cap():
    assert adaptive_lr(2.99e-4, 0, 0.02) == 3e-4
    lr = 5e-5
    for _ in range(35):
        lr = adaptive_lr(lr, 0, 0.02, max_lr=7.5e-5)
        assert lr <= 7.5e-5
    assert lr == 7.5e-5
    assert adaptive_lr(lr, 0.03, 0.02, 0.06, max_lr=lr) == lr / 2


@pytest.mark.parametrize("bad", ["0", "-1", "nan", "inf"])
def test_invalid_cap(bad):
    with pytest.raises(ValueError, match="lr_max"):
        train(lr_max=float(bad))
    with pytest.raises(SystemExit):
        run_gate.main(["--preset", "gate_g", "--lr-max", bad, "--dry-run"])


def test_gate_g(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    args = ["--preset", "gate_g", "--dry-run"]
    run_gate.main(args)
    baseline = capsys.readouterr().out.splitlines()
    default = [line for line in baseline if "rl.ppo " in line]
    assert len(default) == 6
    assert "--init-weights" not in default[0]
    assert all(
        "--lr 1e-4 --lr-schedule adaptive" in line and "--lr-max" not in line
        for line in default
    )
    run_gate.main(
        [*args, "--init-weights", "latest.pt", "--lr", "5e-5", "--lr-max", "7.5e-5"]
    )
    lines = capsys.readouterr().out.splitlines()
    assert [s for s in lines if "rl.ppo " not in s] == [
        s for s in baseline if "rl.ppo " not in s
    ]
    commands = [s.split() for s in lines if "rl.ppo " in s]
    assert len(commands) == 6
    for i, cmd in enumerate(commands):
        assert cmd.count("--lr") == cmd.count("--lr-max") == 1
        assert float(run_gate.option(cmd, "--lr")) == 5e-5
        assert float(run_gate.option(cmd, "--lr-max")) == 7.5e-5
        weights = run_gate.option(cmd, "--init-weights")
        assert weights == (
            "latest.pt"
            if not i
            else run_gate.option(default[i].split(), "--init-weights")
        )
    with pytest.raises(SystemExit):
        run_gate.main(
            ["--preset", "gate_f", "--dry-run", "--init-weights", "latest.pt"]
        )


def test_public_frontline():
    units = np.zeros((10, 3, 16), np.float32)
    cities = np.zeros((10, 2, 16), np.float32)
    obs = {
        "units": units,
        "cities": cities,
        "units_mask": np.ones((10, 3), bool),
        "cities_mask": np.ones((10, 2), bool),
    }
    assert frontline_stats(obs) == (0, None)
    units[:, 0, :2] = 1
    cities[:, 1, 3] = 1
    cities[:, 1, 4:6] = np.array([3, -3]) / 16
    cities[1, 1, 4:6] = np.array([2, 2]) / 16
    cities[2, 1, 1] = 1  # own
    cities[3, 1, 2] = 1  # city-state
    cities[4, 1, 3] = 0  # ordinary city
    obs["cities_mask"][5:8, 1] = False
    units[5:8, 2, 1] = -0.5
    units[5, 2, 9:11] = np.array([-2, 2]) / 16
    units[6, 2, 9:11] = np.array([-2, -1]) / 16
    obs["units_mask"][7, 2] = False
    units[8, 0, 0] = 0
    obs["units_mask"][9, 0] = False
    units[0, 2, 1] = -1  # both conditions count once
    assert frontline_stats(obs) == (8, 2 / 8)
    units[0, 2, 1] = 1
    assert frontline_stats(obs) == (8, 2 / 8)


def test_summary():
    key = "rollout_frontline_unit_ratio"
    rows = [{"evaluated": False}]
    assert key not in summarize(rows)
    for ratio, count in [(None, 0), (0.25, 4), (1, 2)]:
        rows.append({key: ratio, "rollout_unit_decisions": count, "evaluated": False})
    assert f"{key} (최종 / 누적 평균) | 1 / 0.5 |" in summarize(rows)


def test_collect_and_resume_cap(tmp_path):
    kwargs = {
        "out": tmp_path,
        "workers": 1,
        "stage": "classical",
        "steps": 8,
        "updates": 1,
        "eval_seeds": 1,
        "target_kl": 10.0,
    }
    train(**kwargs, lr_schedule="adaptive", lr=1e-4, lr_max=7.5e-5)
    train(**kwargs, resume=True)
    first, second = read_log(tmp_path / "train.jsonl")
    for row in (first, second):
        assert row["lr"] == row["lr_max"] == row["next_lr"] == 7.5e-5
        assert row["worker_torch"] == [False]
        assert row["rollout_unit_decisions"] > 0
        assert 0 <= row["rollout_frontline_unit_ratio"] <= 1
