"""A68 checkpoint projections and opt-in MAP-Elites grids."""

import hashlib
import json
import tarfile

import numpy as np
import pytest
import test_a67_siege_nmf_and_eval_meta as a67
import torch

from eval.kaggle_runner import extract_diverse_elites_from_tar
from rl import ppo, relay, tactical_eval
from rl.map_elites import Archive
from sim.env import Civ6EraEnv

dry = a67.dry
TRAIN = ["--workers", "1", "--steps", "16", "--eval-seeds", "1"]


def test_legacy_plans(dry):
    a67.test_gate(dry)  # A56's seven, A61–65 and the A66 weighted pw0 plan.


def test_v8_rotation_and_update(tmp_path, monkeypatch, capsys):
    torch.manual_seed(68)
    ckpt = tmp_path / "v8.pt"
    ppo.PPO(
        arch="v8", obs_units_layout="nearest_14_10", obs_cities_layout="cap_reserve_1"
    ).save(ckpt)
    play = relay._play
    layouts = []

    def record(env, *args, **kwargs):
        layouts.append((env.obs_units_layout, env.obs_cities_layout))
        return play(env, *args, **kwargs)

    monkeypatch.setattr(relay, "_play", record)
    args = ["--stage", "classical", "--difficulty", "prince", "--seed-start", "6050000"]
    teacher = tmp_path / "teacher.jsonl"
    relay.main(
        [*args, "--size", "1", "--policies", "conquest", "--output", str(teacher)]
    )
    assert layouts.pop() == ("legacy", "legacy")
    flags = ["--checkpoint", str(ckpt), "--checkpoint-eval-policy", "greedy"]
    mixed = tmp_path / "both-1.jsonl"
    for jobs in ("1", "2"):
        path = tmp_path / f"both-{jobs}.jsonl"
        relay.main(
            [
                *args,
                *flags,
                "--size",
                "2",
                "--policies",
                "conquest",
                "--jobs",
                jobs,
                "--output",
                str(path),
            ]
        )
        if jobs == "1":
            assert layouts == [("legacy", "legacy"), a67.LAYOUTS]
        else:
            assert layouts == [a67.LAYOUTS]
            assert "worker_torch=[False]" in capsys.readouterr().out
            assert path.read_bytes() == mixed.read_bytes()
        layouts.clear()
    assert mixed.read_bytes().startswith(teacher.read_bytes())
    path = tmp_path / "self.jsonl"
    relay.main(
        [*args, *flags, "--seed-start", "6050001", "--size", "1", "--output", str(path)]
    )
    assert layouts == [a67.LAYOUTS]
    assert mixed.read_bytes() == teacher.read_bytes() + path.read_bytes()
    snap = relay.load_pool(path, "classical", "prince").snaps[0]
    assert not {"obs_units_layout", "obs_cities_layout"}.intersection(snap["config"])
    ppo.main(
        [
            "--stage",
            "classical",
            "--difficulty",
            "prince",
            *TRAIN,
            "--updates",
            "1",
            "--out",
            str(tmp_path),
            "--init-weights",
            str(ckpt),
            "--relay-pool",
            str(path),
            "--relay-max-turns",
            "1",
        ]
    )
    row = json.loads((tmp_path / "train.jsonl").read_text())
    assert row["iteration"] == 1 and row["worker_torch"] == [False]
    assert a67.layouts(row) == a67.LAYOUTS
    assert 0 < row["rss_bytes"] < 4e9 and (row["cuda_peak_reserved"] or 0) < 2.5e9
    assert not {"archive_axes", "archive_bins"}.intersection(row)


def test_temperature(tmp_path):
    path = tmp_path / "legacy.pt"
    ppo.PPO().save(path)
    obs, _ = Civ6EraEnv({}).reset(seed=6050000)

    def sample(**opts):
        factory = relay.checkpoint_policy(path, **opts)
        assert factory.layouts == ("legacy", "legacy")
        act = factory(68)
        return [act(obs) for _ in range(10)]

    assert sample() == sample(eval_policy="stochastic", temperature=1.0)
    assert len(set(sample(eval_policy="greedy"))) == 1
    assert all(obs["action_mask"][a] for a in sample(temperature=1e30))
    for temp in (0, -1, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="temperature"):
            relay.checkpoint_policy(path, temperature=temp)


def test_pw0_replay(tmp_path):
    from test_a64_walled_target_relay import B1

    relay.main(
        [
            *B1,
            "--target",
            "pre_war_countdown",
            "--turns-before-war",
            "0",
            "--policies",
            "conquest",
            "--seed-start",
            "6050004",
            "--size",
            "1",
            "--max-seeds",
            "1",
            "--output-prefix",
            str(tmp_path / "start"),
        ]
    )
    pool = tactical_eval.saved_pool(
        tmp_path / "start_pw0.jsonl", "prince", "pw0", ai_capital_walls=True
    )
    assert len(pool["cids"]) == 1 and pool["cids"][0] is not None
    assert tactical_eval._stage_spec(pool, "prince", "pw0") == (32, None)


@pytest.mark.parametrize("axes", ["0", "0,0", "0,4", "0,1,2,3", "0,,1", "x,3"])
def test_invalid_axes(axes):
    with pytest.raises(ValueError, match="archive_axes"):
        ppo.train(archive_axes=axes)


def test_grid_and_extraction(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="archive_bins"):
        ppo.train(archive_bins=0)

    # Keep the training and saved weights real. Vary only evaluation fixtures
    # so the two equal-military policies must separate on exploration.
    def evaluate(self, *args, **kwargs):
        self.eval_metrics = {}
        return 0.5 - self.iteration * 0.05, np.array([0, 1, 0, self.iteration / 4])

    monkeypatch.setattr(ppo.PPO, "evaluate", evaluate)
    out = tmp_path / "run"
    args = ["--env", "mock", *TRAIN, "--out", str(out)]
    grid = ["--archive-axes", "0,3", "--archive-bins", "8"]
    ppo.main([*args, *grid, "--updates", "1"])
    resume = [*args, "--updates", "1", "--resume"]
    for flags in ([], ["--archive-axes", "0,1,3"], [*grid[:-1], "9"]):
        with pytest.raises(ValueError, match="archive_axes"):
            ppo.main([*resume, *flags])
    ppo.main([*resume, *grid])
    archive = out / "archive.json"
    assert set(Archive.load(archive).cells) == {(0, 2), (0, 4)}
    for row in map(json.loads, (out / "train.jsonl").read_text().splitlines()):
        assert row["archive_axes"] == [0, 3] and row["archive_bins"] == 8
    tar = tmp_path / "results.tar"
    with tarfile.open(tar, "w") as tf:
        for path in [archive, *out.glob("elite-*.pt")]:
            tf.add(path, arcname=f"runs/run/{path.name}")
    dest = tmp_path / "extracted"
    seen = {hashlib.sha256((out / "elite-1.pt").read_bytes()).hexdigest()}
    assert len(extract_diverse_elites_from_tar(tar, dest, existing_hashes=seen)) == 1
    assert (dest / "run/best_diverse.pt").read_bytes() == (
        out / "elite-2.pt"
    ).read_bytes()
    assert not extract_diverse_elites_from_tar(tar, dest, existing_hashes=seen)
    archive.write_text(json.dumps({**json.loads(archive.read_text()), "bins": 9}))
    with pytest.raises(ValueError, match="archive.json"):
        ppo.main([*args, *grid, "--resume", "--updates", "3"])
