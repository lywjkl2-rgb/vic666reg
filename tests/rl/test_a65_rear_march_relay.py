"""A65 public rear-distance selection and T120 isolation."""

import hashlib
import json
import sys

import pytest
from test_a64_walled_target_relay import B1, FLAG

from rl import ppo, relay, run_gate, tactical_eval
from sim.env import Civ6EraEnv
from sim.hexgrid import dist
from sim.rules import UNIT_CLASS_SCOUT

DIST = "--min-rear-unit-dist"
FRAC = "--min-rear-unit-frac"


def test_gate(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "executable", "python")
    args = [
        "--preset",
        "gate_t120",
        "--difficulty",
        "king",
        FLAG,
        "--include-k48",
        "--post-eval",
        "--dry-run",
    ]
    run_gate.main(args)
    # c896350 A64 plan, alongside A56/A63/A64 pins for previous plans.
    canonical = capsys.readouterr().out.replace(chr(92), "/")
    assert (
        hashlib.sha256(canonical.encode()).hexdigest()
        == "0f92dd950664b2216e0331ea49e0e3fb517ecae6beb3290898a139ff49ba3118"
    )
    run_gate.main([*args, DIST, "9", "--include-t1", "--t1-pre-war-k", "0"])
    commands = [
        line for line in capsys.readouterr().out.splitlines() if line.startswith("RUN ")
    ]
    assert sum("rl.relay" in line for line in commands) == 3
    for line in commands:
        assert "t120_king_walled_rear9_f0.5" in line
        assert (
            line.count(DIST)
            == line.count(FRAC)
            == line.count(FLAG)
            == int("rl.relay" in line)
        )
        if "rl.relay" in line:
            assert f"{DIST} 9 {FRAC} 0.5" in line
    run_gate.main([*args, DIST, "9", FRAC, "0.51"])
    assert "_rear9_f0.51" in capsys.readouterr().out


@pytest.mark.parametrize(
    "d,f",
    [
        (None, 0.5),
        (0, None),
        (-1, None),
        (1.5, None),
        (9, 0),
        (9, -1),
        (9, 1.01),
        (9, float("nan")),
    ],
)
def test_invalid(d, f):
    for fn in (relay.generate, run_gate.gate_t120):
        with pytest.raises(ValueError, match="min-rear-unit"):
            fn(min_rear_unit_dist=d, min_rear_unit_frac=f)


def test_public_fraction():
    env = Civ6EraEnv({"stage": "medieval"})
    env.reset(seed=4700002)
    w = env.world
    ids = w.r.item_by_key
    far = {"owner": 0, "type": ids["WARRIOR"], "hp": 1, "r": 0, "c": 9}
    near = far | {"type": ids["CATAPULT"], "c": 8}
    city = {"owner": 1, "capital": True, "r": 0, "c": 0}
    snap = {
        "known_cities": {"7": city},
        "cities": [city],
        "units": [
            near | {"type": w.SCOUT},
            near | {"type": ids["SETTLER"]},
            near | {"hp": 0},
            near | {"owner": 1},
        ],
    }
    assert not relay.rear_start(snap, 7, w, 9, 0.5)
    snap["units"].extend([far, near])
    assert relay.rear_start(snap, 7, w, 9, 0.5)
    assert not relay.rear_start(snap, 7, w, 9, 0.51)
    assert not relay.rear_start(snap, 8, w, 9, 0.5)
    assert not relay.rear_start(snap | {"known_cities": {}}, 7, w, 9, 0.5)


def test_contact(tmp_path):
    path = tmp_path / "contact.jsonl"
    relay.main(
        [
            *B1,
            FLAG,
            DIST,
            "1",
            FRAC,
            "1",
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
    assert path.exists()


def test_pre_war(tmp_path):
    from test_a60_prewar_countdown import B1 as plain

    prefix = tmp_path / "war"
    relay.main(
        [
            *plain,
            DIST,
            "9",
            "--target",
            "pre_war_countdown",
            "--turns-before-war",
            "0",
            "--seed-start",
            "1100106",
            "--size",
            "1",
            "--max-seeds",
            "1",
            "--output-prefix",
            str(prefix),
        ]
    )
    snap = relay.load_pool(
        tmp_path / "war_pw0.jsonl", "medieval", "prince", max_turns=120
    ).snaps[0]
    env = Civ6EraEnv(snap["config"])
    env.load_snapshot(snap)
    assert relay.rear_start(snap, 0, env.world, 9, 0.5)


def test_joint_capture(tmp_path):
    args = [
        *B1,
        FLAG,
        DIST,
        "9",
        FRAC,
        "0.5",
        "--target",
        "capture_countdown",
        "--turns-before-capture",
        "24,36",
        "--size",
        "1",
        "--max-seeds",
        "1",
        "--output-prefix",
        str(tmp_path / "joint"),
    ]
    with pytest.raises(RuntimeError, match="Not enough games"):
        relay.main([*args, "--seed-start", "4700100"])
    relay.main([*args, "--seed-start", "4700110"])
    for k in (24, 36):
        pool = tactical_eval.saved_pool(
            tmp_path / f"joint_k{k}.jsonl", "prince", f"k{k}", ai_capital_walls=True
        )
        snap, cid = pool["snaps"][0], pool["cids"][0]
        env = Civ6EraEnv(snap["config"])
        env.load_snapshot(snap)
        assert relay.walled_target(snap, cid) and relay.rear_start(
            snap, cid, env.world, 9, 0.5
        )


def test_real_pool(tmp_path, capsys):
    paths = []
    for jobs in ("1", "2"):
        relay.main(
            [
                *B1,
                DIST,
                "9",
                "--target",
                "capture_countdown",
                "--turns-before-capture",
                "24",
                "--seed-start",
                "4700002",
                "--size",
                "1",
                "--max-seeds",
                "2",
                "--jobs",
                jobs,
                "--output-prefix",
                str(tmp_path / jobs),
            ]
        )
        paths.append(tmp_path / f"{jobs}_k24.jsonl")
    assert "worker_torch=[False" in capsys.readouterr().out
    assert paths[0].read_bytes() == paths[1].read_bytes()
    pool = tactical_eval.saved_pool(paths[1], "prince", "k24", ai_capital_walls=True)
    assert pool["snaps"]
    for snap, cid in zip(pool["snaps"], pool["cids"], strict=True):
        env = Civ6EraEnv(snap["config"])
        env.load_snapshot(snap)
        w = env.world
        city = w.known_cities[cid]
        assert city["capital"] and 0 < city["owner"] < w.n_major
        distances = [
            dist(u["r"], u["c"], city["r"], city["c"])
            for u in w.units_of(0).values()
            if u["hp"] > 0
            and w.is_combat(u["type"])
            and w.it_class[u["type"]] != UNIT_CLASS_SCOUT
        ]
        assert distances and 2 * sum(d >= 9 for d in distances) >= len(distances)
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
