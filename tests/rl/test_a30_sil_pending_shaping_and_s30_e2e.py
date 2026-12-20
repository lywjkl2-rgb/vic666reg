"""A30 long siege replay, partial observations and S30 integration."""

import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from bridge.classic_policy import VICClassicConquestPolicy
from rl import eval_compare, export_summary, ppo, run_gate, sil
from rl.log_summary import read_log, summarize
from rl.rewards import known_capital_hp, shaping_rewards
from rl.vec_env import stack
from sim.env import Civ6EraEnv

CAP = "cap_reserve_1"
NEAR = "nearest_14_10"
DROP = "sil_pending_dropped_steps"


def test_long_siege():
    # Incompressible bytes bring each charged record close to H32's 2141 B.
    obs = {
        "action_mask": np.ones((12, 1), bool),
        "payload": np.random.default_rng(30).integers(
            256, size=(12, 1800), dtype=np.uint8
        ),
        "id": np.zeros(12, np.int32),
    }
    buf = sil.SILBuffer(obs)
    assert sil.PENDING_BYTES == 16_000_000
    for t in range(450):
        obs["id"][:] = np.arange(12) * 450 + t
        last = t == 449
        buf.observe(obs, [0] * 12, [float(last)] * 12, [last] * 12, 0.999)
        if t == 448:
            assert min(buf.pending_bytes) > 4_000_000 // 12
            buf.reset_step_stats()
        assert buf.pending_dropped_steps == 0
    assert len(buf) == 5400
    batch, _, scores = buf.sample(5400)
    np.testing.assert_array_equal(np.sort(batch["id"]), np.arange(5400))
    assert min(scores) == pytest.approx(0.999**449)


def test_drop_statistics(monkeypatch, tmp_path):
    monkeypatch.setattr(sil, "PENDING_BYTES", 1)
    ppo.train(out=tmp_path, workers=1, steps=8, updates=2, eval_seeds=1, sil_coef=0.05)
    rows = list(read_log(tmp_path / "train.jsonl"))
    assert [r[DROP] for r in rows] == [8, 8]
    assert DROP not in summarize([{"evaluated": False}])
    assert f"{DROP} (누적) | 16 |" in summarize([{}, *rows, {"evaluated": False}])


def city(hp):
    cities = np.zeros((1, 16), np.float32)
    cities[0, 3] = 1
    cities[0, 7] = (hp or 0) / 200
    return {"cities": cities, "cities_mask": np.array([hp is not None])}


def test_missing_capital():
    before = stack([city(h) for h in (180, None, 180, None, 180, 180, 0)])
    after = stack([city(h) for h in (None, 180, 200, 200, 200, 200, 180)])
    infos = [{}, {}, {}, {}, {"final_obs": city(None)}, {"final_obs": city(100)}, {}]
    rewards = shaping_rewards(
        before,
        after,
        infos,
        [False, False, True, True, True, True, False],
        [False, False, False, False, True, True, False],
        0.95,
        0.05,
    )
    np.testing.assert_allclose(
        rewards,
        [0, 0, 0.045, 0, 0, 0.05 * (0.9 - 0.95 * 0.5), -0.05 * 0.95 * 0.9],
        rtol=1e-6,
    )


def test_t50_cut():
    cfg = {"stage": "medieval", "difficulty": "deity"}
    legacy = Civ6EraEnv(dict(cfg, obs_cities_layout="legacy"))
    reserve = Civ6EraEnv(dict(cfg, obs_cities_layout=CAP))
    policy = VICClassicConquestPolicy().select_action
    a, _ = legacy.reset(seed=1_700_021)
    while legacy.world.turn < 50:
        a = legacy.step(int(policy(a)))[0]
    b, _ = reserve.load_snapshot(legacy.export_snapshot())
    missing = decisions = 0
    while legacy.world.turn == 50:
        assert known_capital_hp(b) is not None
        if known_capital_hp(a) is None:
            missing += 1
            assert not np.array_equal(a["cities"], b["cities"])
        action = int(policy(a))
        a, b = legacy.step(action)[0], reserve.step(action)[0]
        decisions += 1
    assert (decisions, missing) == (34, 14)


def test_sim_resume_mixed_and_replay(tmp_path, monkeypatch):
    cmd = [
        sys.executable,
        "-m",
        "rl.ppo",
        "--env",
        "sim",
        "--stage",
        "ancient",
        "--workers",
        "1",
        "--steps",
        "8",
        "--updates",
        "1",
        "--eval-seeds",
        "1",
        "--out",
        str(tmp_path),
    ]
    subprocess.run(
        [*cmd, "--arch", "v2", "--obs-units-layout", NEAR, "--obs-cities-layout", CAP],
        check=True,
    )
    subprocess.run([*cmd, "--resume"], check=True)
    rows = list(read_log(tmp_path / "train.jsonl"))
    assert [r["iteration"] for r in rows] == [1, 2]
    for row in rows:
        assert row["worker_torch"] == [False]
        assert row["obs_units_layout"] == NEAR and row["obs_cities_layout"] == CAP
    modern = tmp_path / "latest.pt"
    state = torch.load(modern, map_location="cpu", weights_only=True)
    assert state.pop("obs_cities_layout") == CAP
    old = tmp_path / "legacy.pt"
    torch.save(state, old)
    seen = []
    original = Civ6EraEnv.__init__

    def track(self, config=None):
        original(self, config)
        seen.append((self.obs_units_layout, self.obs_cities_layout))

    monkeypatch.setattr(Civ6EraEnv, "__init__", track)
    report = eval_compare.compare(
        [],
        stage="ancient",
        seed_start=277000,
        extra_checkpoints=f"legacy={old},cap={modern}",
    )
    assert report["official"]
    assert (NEAR, CAP) in seen and (NEAR, "legacy") in seen
    replayed = []

    def verify_replay(config, name, seed, info):
        trace = eval_compare.replay(config, name, seed, info)
        assert trace["complete"] and trace["steps"] == len(info["actions"])
        replayed.append((seed, tuple(trace["outcome"]["behavior_descriptor"])))
        return trace

    monkeypatch.setattr(export_summary, "replay", verify_replay)
    for label, path, layout in [("legacy", old, "legacy"), ("cap", modern, CAP)]:
        assert report["summary"][label]["obs_cities_layout"] == layout
        outcomes = report["outcomes"][label]
        assert [r["seed"] for r in outcomes] == list(range(277000, 277030))
        seen.clear()
        replayed.clear()
        output = tmp_path / f"{label}.json"
        export_summary.main(
            [
                str(path),
                "--stage",
                "ancient",
                "--seeds",
                "277000:277030",
                "--out",
                str(output),
            ]
        )
        payload = json.loads(output.read_text(encoding="utf-8"))
        assert len(seen) >= 60 and set(seen) == {(NEAR, layout)}
        assert payload["episodes"] == 30 and payload["forbidden_keys"] == 0
        assert replayed == [
            (r["seed"], tuple(r["behavior_descriptor"])) for r in outcomes
        ]


@pytest.mark.parametrize("steps", ["768", "1024"])
def test_steps(tmp_path, monkeypatch, capsys, steps):
    monkeypatch.chdir(tmp_path)
    args = ["--preset", "gate_g", "--dry-run"]
    run_gate.main(args)
    default = capsys.readouterr().out
    run_gate.main([*args, "--steps", steps])
    assert default.count("--steps 512") == 6
    assert capsys.readouterr().out == default.replace("--steps 512", f"--steps {steps}")


@pytest.mark.parametrize("steps", ["0", "-1", "1.5"])
def test_invalid_steps(steps):
    with pytest.raises(SystemExit):
        run_gate.main(["--preset", "gate_g", "--dry-run", "--steps", steps])


def test_mock_memory(tmp_path):
    ppo.train(
        out=tmp_path,
        workers=6,
        envs_per_worker=2,
        steps=1024,
        updates=1,
        arch="v2",
        stage="medieval",
        eval_seeds=1,
        sil_coef=0.05,
        shaping_coef=0.05,
        obs_units_layout=NEAR,
        obs_cities_layout=CAP,
        compact_log=True,
    )
    row = next(read_log(tmp_path / "train.jsonl"))
    print(
        {
            k: row[k]
            for k in (
                "worker_torch",
                "rss_bytes",
                "cuda_peak_reserved",
                "buffer_bytes",
                DROP,
            )
        }
    )
    assert row["worker_torch"] == [False] * 6
    assert row["rollout_transitions"] == 12 * 1024 and row[DROP] == 0
    assert row["rss_bytes"] <= 4e9 and (row["cuda_peak_reserved"] or 0) <= 2.5e9
