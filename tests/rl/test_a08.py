"""Mutation controls, archive events and the H08 discovery interface."""

import json
import random
import subprocess
import sys

import pytest
import torch

from eval.discovery_report import analyze_eval_compare
from rl.evolve import mutation_scales, perturb
from rl.map_elites import Archive
from rl.models import Policy
from rl.ppo import PPO, train
from rl.relay_compare import paired_survival
from sim.env import Civ6EraEnv


@pytest.mark.parametrize("layers", ["bias", "actor", "last", "all"])
def test_mutation_scope_and_sampling_stream(layers):
    model = Policy()
    before = {k: v.clone() for k, v in model.named_parameters()}
    state = torch.get_rng_state()
    expected_bias = before["actor.bias"] + 0.15 * torch.randn_like(model.actor.bias)
    expected_rng = torch.get_rng_state()
    torch.set_rng_state(state)
    perturb(model, 0.15, layers)
    assert torch.equal(torch.get_rng_state(), expected_rng)
    torch.testing.assert_close(model.actor.bias, expected_bias)
    changed = {k for k, v in model.named_parameters() if not torch.equal(v, before[k])}
    expected = {"actor.bias"}
    if layers in ("actor", "last"):
        expected.add("actor.weight")
    if layers == "last":
        expected.update(("trunk.3.weight", "trunk.3.bias"))
    assert changed == (set(before) if layers == "all" else expected)
    assert all(torch.isfinite(v).all() for v in model.parameters())


@pytest.mark.parametrize("bad", [[], 0, -1, [0.1, float("nan")], float("inf")])
def test_invalid_scales(bad):
    with pytest.raises(ValueError):
        mutation_scales(bad)


def test_archive_events():
    archive = Archive()
    archive.insert([0] * 4, 1.0, "parent")
    scores = iter([0.4, 0.2, 0.6])
    events = archive.evolve(
        random.Random(0),
        lambda p: p + "x",
        lambda p: p,
        lambda _: ([1, 1, 0, 0], next(scores)),
        rounds=3,
    )
    assert [e["new_cell"] for e in events] == [True, False, False]
    assert [e["accepted"] for e in events] == [True, False, True]
    assert all(e["cell"] == (7, 7) for e in events)
    assert archive.stats() == {"coverage": 2 / 64, "qd_score": 1.6}


def test_multiscale_cli(tmp_path):
    train(factory=Civ6EraEnv, out=tmp_path, steps=8, workers=1, updates=1, eval_seeds=1)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "rl.evolve",
            str(tmp_path),
            "--rounds",
            "4",
            "--mutation-std",
            ".1",
            ".25",
            ".4",
            "--mutation-layers",
            "last",
        ],
        check=True,
    )
    rows = list(map(json.loads, (tmp_path / "evolve.jsonl").read_text().splitlines()))
    assert [r["mutation_std"] for r in rows] == [0.1, 0.25, 0.4, 0.1]
    assert all(r["mutation_layers"] == "last" for r in rows)
    archive = Archive.load(tmp_path / "archive.json")
    assert rows[-1]["occupied_cells"] == 1 + sum(r["new_cell"] for r in rows)
    for k, v in archive.stats().items():
        assert rows[-1][k] == pytest.approx(v)


def test_compare_cli_to_discovery_cli(tmp_path):
    # Use real JSON from both policy paths, not a hand-written reporter fixture.
    run = tmp_path / "smoke"
    run.mkdir()
    agent = PPO()
    checkpoint = run / "latest.pt"
    agent.save(checkpoint)
    archive = Archive()
    archive.insert([0] * 4, 0, checkpoint)
    archive.save(run / "archive.json")
    result = tmp_path / "comparison.json"
    report = tmp_path / "report.md"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "rl.eval_compare",
            str(run),
            "--env",
            "mock",
            "--stage",
            "classical",
            "--seed-start",
            "240000",
            "--eval-policy",
            "stochastic",
            "--output",
            str(result),
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "eval.discovery_report",
            str(result),
            "--out",
            str(report),
        ],
        check=True,
    )
    data = json.loads(result.read_text())
    verdicts = analyze_eval_compare(data)
    md = report.read_text(encoding="utf-8")
    assert {v.name for v in verdicts} == {
        "VIC-Zero/smoke/stochastic",
        "VIC-Diversity/smoke/stochastic",
    }
    for v in verdicts:
        summary = data["summary"][v.name]
        assert v.n_episodes == 30
        assert v.bd_mean == pytest.approx(summary["bd_mean"])
        assert v.bd_l2_vs_classic == pytest.approx(summary["bd_l2_vs_classic"])
        assert v.score_mean == pytest.approx(summary["score"])
        assert v.survival_rate == pytest.approx(summary["survival_rate"])
        assert v.win_rate == pytest.approx(summary["conquest_rate"])
        assert v.name in md and v.verdict in md


def test_survival_pairs_share_map_draws():
    payload = {"metrics": {}, "summary": {}}
    for run in ("a", "b", "c", "d"):
        key = f"VIC-Zero/{run}/stochastic"
        payload["metrics"][key] = [
            {"seed": i, "survived": i == 1 and run in ("b", "d")} for i in range(2)
        ]
        payload["summary"][key] = {"bd_l2_vs_classic": 0.2}
    pairs = [("a", "b"), ("c", "d")]
    payload["metrics"]["VIC-Zero/b/stochastic"].reverse()
    report = paired_survival(payload, pairs, "VIC-Zero")
    assert report["difference"] == 0.5
    assert report["crossed_ci95"] == [0, 1]
    assert report["mean_survival"] == [0, 0.5]
    payload["metrics"]["VIC-Zero/b/stochastic"][0]["seed"] = 0
    with pytest.raises(ValueError, match="evaluation seeds"):
        paired_survival(payload, pairs, "VIC-Zero")
