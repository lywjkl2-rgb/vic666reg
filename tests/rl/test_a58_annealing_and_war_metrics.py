"""A58 opt-in annealing, public war attribution and wide replay."""

import json

import pytest
import torch

from rl import eval_compare, ppo, relay, run_gate
from rl.mock_env import MockEnv
from sim.env import Civ6EraEnv


def test_schedule(tmp_path, monkeypatch):
    prefix = tmp_path / "prince"
    cfg = {"stage": "medieval", "difficulty": "prince"}
    relay.generate(
        output_prefix=prefix,
        ladder_hp="25,50,100,none",
        size=1,
        seed_start=1400006,
        **cfg,
    )
    pool = tmp_path / "prince_hp25.jsonl"
    opts = dict(
        factory=Civ6EraEnv,
        workers=1,
        steps=1,
        envs_per_worker=8,
        eval_seeds=1,
        relay_pool=pool,
        eval_relay_pool=pool,
        relay_max_turns=1,
        out=tmp_path,
        **cfg,
        rollout_temperature=1.0,
        rollout_temperature_end=0.5,
        relay_ratio=0.5,
        relay_ratio_end=0.1,
    )
    first = []
    optimize = ppo.PPO.optimize

    def track(self, *args, **kwargs):
        if not self.kl_batches_completed:
            first.append((self.current_rollout_temperature, self.approx_kl))
        return optimize(self, *args, **kwargs)

    monkeypatch.setattr(ppo.PPO, "optimize", track)
    ppo.train(**opts, updates=1)
    for key in ("rollout_temperature_end", "relay_ratio_end"):
        with pytest.raises(ValueError, match=key):
            ppo.train(**(opts | {key: None}), resume=True, updates=2)
    ppo.train(**opts, resume=True, updates=2)
    ppo.train(**opts, resume=True, updates=2)
    rows = list(map(json.loads, (tmp_path / "train.jsonl").read_text().splitlines()))
    assert first == [(1.0, 0.0), (0.75, 0.0), (0.5, 0.0)] + [(0.5, 0.0)] * 2
    assert [r["current_rollout_temperature"] for r in rows] == [1, 0.75, 0.5, 0.5, 0.5]
    assert [r["current_relay_ratio"] for r in rows] == [0.5, 0.3, 0.1, 0.1, 0.1]
    saved = torch.load(tmp_path / "latest.pt", map_location="cpu", weights_only=True)
    for key in (
        "rollout_temperature_end",
        "relay_ratio_end",
        "current_rollout_temperature",
        "current_relay_ratio",
    ):
        assert rows[-1][key] == saved[key]
    for r in rows:
        assert r["worker_torch"] == [False]
        assert r["rss_bytes"] < 4e9 and (r["cuda_peak_reserved"] or 0) < 2.5e9
    print(
        "A58 memory",
        max(r["rss_bytes"] for r in rows),
        max(r["cuda_peak_reserved"] or 0 for r in rows),
    )


def test_card(tmp_path):
    path = tmp_path / "wide.pt"
    ppo.PPO(arch="v8", obs_units_columns=18, obs_cities_columns=20).save(path)
    card = tmp_path / "card.md"
    output = tmp_path / "eval.json"
    eval_compare.main(
        [
            "--extra-checkpoints",
            f"wide={path}",
            "--stage",
            "medieval",
            "--difficulty",
            "prince",
            "--obs-units-columns",
            "18",
            "--obs-cities-columns",
            "20",
            "--episodes",
            "1",
            "--strategy-card-out",
            str(card),
            "--output",
            str(output),
        ]
    )
    data = json.loads(output.read_text())
    assert data["strategy_card"]["seed"] == 200000
    assert data["strategy_card"]["policy"] == "wide"
    assert card.read_text(encoding="utf8").strip()


@pytest.mark.parametrize(
    "key,invalid",
    [
        ("rollout_temperature_end", 0.1),
        ("rollout_temperature_end", 2.01),
        ("relay_ratio_end", -0.1),
        ("relay_ratio_end", 1.01),
        ("relay_ratio_end", float("nan")),
    ],
)
def test_ranges(key, invalid):
    with pytest.raises(ValueError, match=key):
        ppo.PPO(**{key: invalid})
    with pytest.raises(SystemExit):
        run_gate.main(
            [
                "--preset",
                "gate_g",
                "--dry-run",
                "--" + key.replace("_", "-"),
                str(invalid),
            ]
        )


def test_gate(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="relay-pool"):
        ppo.train(relay_ratio_end=0.0)
    args = [
        "--preset",
        "gate_t120",
        "--include-k48",
        "--include-t1",
        "--dry-run",
        "--rollout-temperature-end",
        "0.5",
        "--relay-ratio-end",
        "0.1",
    ]
    run_gate.main(args)
    lines = capsys.readouterr().out.splitlines()
    commands = [line.split() for line in lines if "-m rl.ppo " in line]
    assert commands
    for cmd in commands:
        assert run_gate.option(cmd, "--rollout-temperature-end") == "0.5"
        assert run_gate.option(cmd, "--relay-ratio-end") == "0.1"
    with pytest.raises(SystemExit):
        run_gate.main([*args, "--t1-relay-ratio", "0"])


def test_war_wins():
    class Public(MockEnv):
        def reset(self, *, seed):
            obs, info = super().reset(seed=seed)
            obs["global"][24] = 0
            self.frames = ([1, 0], [1, 0], [0], [1], [1, 0, 1, 0])[seed]
            self.won = seed != 3
            return obs, info

        def step(self, action):
            obs = self.obs()
            obs["global"][24] = self.frames.pop(0) / 7
            return (
                obs,
                0,
                not self.frames,
                False,
                {
                    "won": self.won,
                    "episode_metrics": {"wars_declared_by_player": int(action == 93)},
                },
            )

    env = eval_compare.T1DiagnosticsEnv(Public, {})
    games = []
    for seed, actions in enumerate(([93, 0], [0, 0], [0], [0], [93, 0, 0, 0])):
        env.reset(seed=seed)
        for action in actions:
            info = env.step(action)[-1]
        events = info["t1_diagnostics"]
        assert sum(events[k] for k in eval_compare.WAR_WINS) == int(info["won"])
        events["win"] = info["won"]
        games.append(info)
    summary = eval_compare.t1_summary(games)
    assert [summary[k + "_count"] for k in eval_compare.WAR_WINS] == [1, 2, 1]
    assert [summary[k + "_rate"] for k in eval_compare.WAR_WINS] == [0.2, 0.4, 0.2]


def test_three_updates(tmp_path, monkeypatch):
    seen = []
    original = ppo.sil_loss

    def record(*args, **kwargs):
        seen.append(kwargs["rollout_temperature"])
        return original(*args, **kwargs)

    monkeypatch.setattr(ppo, "sil_loss", record)
    ppo.train(
        out=tmp_path,
        workers=1,
        steps=32,
        updates=3,
        eval_seeds=1,
        sil_coef=0.1,
        sil_updates=1,
        rollout_temperature_end=0.5,
    )
    assert seen == [1, 0.75, 0.5]
    with pytest.raises(ValueError, match="rollout_temperature_end"):
        ppo.PPO().restore(tmp_path / "latest.pt")
