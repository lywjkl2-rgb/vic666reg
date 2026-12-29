"""A64 public target memory, pool determinism and tactical partitions."""

import hashlib
import json
import sys

import pytest

from rl import ppo, relay, run_gate, tactical_eval
from sim.env import Civ6EraEnv

RULES = [
    "--difficulty",
    "prince",
    "--ai-capital-walls",
    "--include-close-siege",
    "--continue-after-capital",
    "--victory-capitals",
    "1",
    "--conquest-edge-fixes",
    "--rome-capture-effects",
]
B1 = [
    "--stage",
    "medieval",
    "--max-turns",
    "120",
    *[x for x in RULES if x != "--include-close-siege"],
]
FLAG = "--require-walled-target"


def test_gate(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "executable", "python")
    args = ["--preset", "gate_t120", *RULES, "--post-eval", "--dry-run"]
    run_gate.main(args)
    # main 6407d72, A63 B-16b example. A56/A63 tests pin the earlier plans.
    plan, marker, preview = capsys.readouterr().out.partition("POST-EVAL preview")
    canonical = plan + marker + preview.replace("/", "\\")
    assert (
        hashlib.sha256(canonical.encode()).hexdigest()
        == "f8bb3ab8781fb83e550b366ee171ea4abac5bbade6a424924676c81164d49e74"
    )
    run_gate.main([*args, FLAG])
    commands = [
        line for line in capsys.readouterr().out.splitlines() if line.startswith("RUN ")
    ]
    assert len(commands) > 2
    for line in commands:
        assert "t120_capital_walls_walled_siege" in line
        assert line.count(FLAG) == int("rl.relay" in line)
    with pytest.raises(ValueError, match="require-walled"):
        relay.generate(target="pre_war_countdown", require_walled_target=True)


def test_public_only():
    kc = {"capital": True, "owner": 1, "hp": 300, "walls": True}
    snap = {"known_cities": {"2": kc}, "cities": {"1": {"wall_hp": 100}}}
    assert not relay.walled_target(snap, 1)
    assert relay.walled_target(snap, 2)
    for override in (
        {"hp": 200},
        {"owner": 0},
        {"capital": False},
        {"wall_hp": 0},
        {"walls": False},
    ):
        assert not relay.walled_target({"known_cities": {"2": kc | override}}, 2)


def test_real_contact(tmp_path):
    path = tmp_path / "contact.jsonl"
    relay.main(
        [
            *B1,
            FLAG,
            "--target",
            "siege_contact",
            "--seed-start",
            "4700095",
            "--size",
            "1",
            "--max-seeds",
            "1",
            "--output",
            str(path),
        ]
    )
    pool = tactical_eval.saved_pool(
        path, "prince", "contact", max_turns=120, ai_capital_walls=True
    )
    assert relay.walled_target(pool["snaps"][0], pool["cids"][0])


def test_real_pool(tmp_path):
    paths = []
    for jobs in ("1", "2"):
        relay.main(
            [
                *B1,
                FLAG,
                "--target",
                "capture_countdown",
                "--turns-before-capture",
                "16",
                "--size",
                "2",
                "--jobs",
                jobs,
                "--seed-start",
                "4700095",
                "--max-seeds",
                "6",
                "--output-prefix",
                str(tmp_path / jobs),
            ]
        )
        paths.append(tmp_path / f"{jobs}_k16.jsonl")
    assert paths[0].read_bytes() == paths[1].read_bytes()
    pool = tactical_eval.saved_pool(paths[1], "prince", "k16", ai_capital_walls=True)
    assert len(pool["snaps"]) == 2
    env = Civ6EraEnv(tactical_eval._config(pool["snaps"][0], "prince"))
    for snap, cid in zip(pool["snaps"], pool["cids"], strict=True):
        env.load_snapshot(snap)
        city = env.world.known_cities[cid]
        assert city["capital"] and 0 < city["owner"] < env.world.n_major
        assert city["walls"] and city["hp"] > 200
    out = tmp_path / "ppo"
    ppo.main(
        [
            *B1,
            "--out",
            str(out),
            "--workers",
            "1",
            "--steps",
            "16",
            "--updates",
            "1",
            "--eval-seeds",
            "1",
            "--relay-max-turns",
            "1",
            "--relay-pool",
            str(paths[1]),
        ]
    )
    r = json.loads((out / "train.jsonl").read_text())
    assert r["worker_torch"] == [False] and r["iteration"] == 1
    assert r["rss_bytes"] < 4e9 and (r["cuda_peak_reserved"] or 0) < 2.5e9


def test_mixed_starts(monkeypatch):
    def rollout(env, snap, act, cid, limit):
        act({"global": [0] * 25})
        return {"won": snap["seed"] != 2}

    monkeypatch.setattr(tactical_eval.siege, "summarize_tactics", lambda rows: {})
    monkeypatch.setattr(tactical_eval.siege, "summarize_split", lambda rows: {})
    rows = []
    for seed, hp in enumerate([300, 200, 201]):
        snap = {
            "seed": seed,
            "known_cities": {
                "7": {"owner": 1, "capital": True, "walls": True, "hp": hp}
            },
        }
        row = tactical_eval._tracked_rollout(rollout, None, snap, lambda obs: 0, 7, 16)
        rows.append(dict(row, tactics={}))
    result = tactical_eval._tactics_summary(rows)
    assert result["won"] == 2 and result["walled_starts"] == 2
    assert result["walled_conquests"] == 1 and result["walled_win_rate"] == 0.5
    assert "| test | 2 | 1 | 50.0% |" in tactical_eval._subgroup_table(
        {"policies": {"test": result}}, lambda x: f"{x:.1%}" if x is not None else "-"
    )
    assert tactical_eval._walled_summary(rows[1:2]) == {
        "walled_starts": 0,
        "walled_conquests": 0,
        "walled_win_rate": None,
    }
