import hashlib
import json
import sys

import pytest
import torch

from rl import contact_eval, eval_compare, ppo, run_gate
from rl.rewards import conquest_won
from sim.env import Civ6EraEnv


def test_compare_cli(tmp_path, monkeypatch):
    checkpoint = tmp_path / "mock.pt"
    checkpoint.touch()
    out = tmp_path / "report.json"
    args = [
        "--extra-checkpoints",
        f"mock={checkpoint}",
        "--output",
        str(out),
        "--seed-start",
        "234567",
    ]

    def group(task, *, seeds, **kwargs):
        return [
            {
                "episode_metrics": {
                    "survived": True,
                    "cities_count": 1,
                    "total_pop": 1,
                    "era_score": 0,
                    "cumulative_science": 2,
                },
                "behavior_descriptor": [0] * 4,
                "arch": "v1",
                "obs_units_layout": "legacy",
                "obs_cities_layout": "legacy",
            }
            for _ in seeds
        ]

    monkeypatch.setattr(eval_compare, "evaluate_group", group)

    def run(*flags):
        eval_compare.main(args + list(flags))
        return json.loads(out.read_text())

    default = run()
    assert default == run("--episodes", "30")
    for n, report in [
        (30, default),
        (4, run("--episodes", "4")),
        (1, run("--episodes", "1")),
    ]:
        assert report.keys() == default.keys()
        for rows in report["outcomes"].values():
            assert [r["seed"] for r in rows] == list(range(234567, 234567 + n))
    monkeypatch.setattr(eval_compare, "compare", lambda *a, **kw: kw["jobs"])
    assert run("--jobs", "8") == 8
    for flag in ["--jobs", "--episodes"]:
        for bad in ["0", "-1"]:
            with pytest.raises(SystemExit) as exc:
                run(flag, bad)
            assert exc.value.code == 2


def test_gate_resources(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "executable", "python")
    for preset, digest in {
        "gate_f": "c9c968c5bddc5f1aeed44528647bbcf4fa7b355b0046c658782f8098910710e7",
        "gate_g": "9879befcffb9dbaf811ff31db37a21a2b096e935b2d68a4f829794d95bf022f1",
        "gate_h": "ab229fd229ffaea201666e417203681faefe4a857d171d89d92276bca97d839b",
        "gate_i": "414458fb12d931cb8f09db4f5681ce252773be35cdb60ad042f0c8781f615ad8",
    }.items():
        args = ["--preset", preset, "--dry-run"]
        run_gate.main(args)
        assert hashlib.sha256(capsys.readouterr().out.encode()).hexdigest() == digest
        for workers, jobs in [("4", "4"), ("64", "8")]:
            run_gate.main(
                args
                + [
                    "--workers",
                    workers,
                    "--envs-per-worker",
                    "3",
                    "--eval-jobs",
                    jobs,
                    "--no-amp",
                ]
            )
            commands = [
                line.split()
                for line in capsys.readouterr().out.splitlines()
                if "-m rl.ppo " in line
            ]
            assert commands
            for command in commands:
                assert "--amp" not in command
                assert run_gate.option(command, "--workers") == workers
                assert run_gate.option(command, "--envs-per-worker") == "3"
                assert run_gate.option(command, "--eval-jobs") == jobs
    for flag, bad in [
        ("--workers", "65"),
        ("--workers", "0"),
        ("--envs-per-worker", "-1"),
        ("--eval-jobs", "0"),
    ]:
        with pytest.raises(SystemExit):
            run_gate.main(args + [flag, bad])


@pytest.mark.parametrize("continued", [False, True])
def test_capital_result(continued, monkeypatch):
    config = {"stage": "medieval"}
    if continued:
        config.update(continue_after_capital=True, victory_capitals=2)
    env = Civ6EraEnv(config)
    env.reset(seed=0)
    world = env.world
    settler = next(u for u in world.units_of(0).values() if u["type"] == world.SETTLER)
    world.remove_unit(settler["id"])
    world.found_city(0, settler["r"], settler["c"])
    world.refresh_vision()
    for n in range(3 if continued else 2):
        if n:
            world._capture_city(0, world.cities[world.players[n]["capital"]])
            env._check_defeat(False)
        metrics = env.episode_metrics()
        assert metrics["captured_ai_capitals"] == n
        assert metrics["won"] == (n >= (2 if continued else 1))
        legacy = metrics.copy()
        del legacy["won"]
        assert conquest_won(legacy) == (n >= 1)
        if not continued:
            assert conquest_won(legacy) == metrics["won"]
        info = {"episode_metrics": metrics, "behavior_descriptor": [0] * 4}
        assert eval_compare.outcome(0, info, True).won == metrics["won"]
        if continued and n == 1:
            assert not env.done
            loss = dict(info, episode_metrics=dict(metrics, survived=False))
            top = dict(info, episode_metrics=legacy, won=False)
            infos = [loss, top]
            assert [
                eval_compare.outcome(i, x, True).score for i, x in enumerate(infos)
            ] == [-1, 0]
            monkeypatch.setattr(ppo.PPO, "episodes", lambda *a, rows=infos, **kw: rows)
            agent = ppo.PPO()
            assert agent.evaluate(Civ6EraEnv, config, 2)[0] == -0.5
            assert agent.eval_metrics["conquest_rate"] == 0
            monkeypatch.setattr(
                contact_eval, "load_pool", lambda *a, **kw: [{"seed": 0}, {"seed": 1}]
            )
            assert contact_eval.diagnose("unused", [])["results"][0][
                "wins_by_snapshot"
            ] == [0, 0]


def test_worker_checkpoint(tmp_path):
    ppo.train(out=tmp_path, workers=1, steps=8, updates=1, eval_seeds=1)
    row = json.loads((tmp_path / "train.jsonl").read_text())
    assert row["worker_torch"] == [False]
    assert row["rss_bytes"] < 4e9
    path = tmp_path / "latest.pt"
    data = torch.load(path, map_location="cpu", weights_only=True)
    assert data["obs_cities_columns"] == row["obs_cities_columns"] == 16
    assert data["obs_units_columns"] == row["obs_units_columns"] == 16
    assert data["rollout_temperature"] == row["rollout_temperature"] == 1.0
    assert set(data) == {
        "arch",
        "sil_eviction",
        "gamma_mode",
        "gamma",
        "gae_lambda_mode",
        "gae_lambda",
        "entropy_coef_override",
        "sil_max_per_episode",
        "obs_units_layout",
        "obs_cities_layout",
        "obs_cities_columns",
        "obs_units_columns",
        "rollout_temperature",
        "model",
        "optimizer",
        "scaler",
        "iteration",
    }
    agent = ppo.PPO()
    agent.restore(path)
    assert agent.iteration == data["iteration"] == 1
