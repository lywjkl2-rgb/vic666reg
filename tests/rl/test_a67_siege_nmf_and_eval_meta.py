"""A67 siege rules and reproducible T1 teacher comparisons."""

import hashlib
import json

import pytest
import test_a56_t1_eval_funnel_and_ratio as a56
import test_a66_tactical_rear_and_diag as a66
import torch
from test_a64_walled_target_relay import B1

from rl import eval_compare, ppo, relay, tactical_eval
from sim.t1_anatomy import run_anatomy

dry = a56.dry
FLAG = "--siege-no-move-and-fire"
RULE = "siege_no_move_and_fire"
LAYOUTS = ("nearest_14_10", "cap_reserve_1")
BASELINES = ("VIC-Random", "VIC-Classic", "VIC-Classic-Conquest")


def test_gate(dry):
    # Reuse all 12 A56/A61–65 digest pins and add H75's A66 weighted plan.
    a66.test_legacy_plans(dry)
    flags = (
        a56.T1 + " --t1-pw0-weight 0.25 --ai-capital-walls --require-walled-target"
        " --min-rear-unit-dist 9 --continue-after-capital --victory-capitals 1"
        " --conquest-edge-fixes --rome-capture-effects"
    )
    assert hashlib.sha256(dry(flags).encode()).hexdigest() == (
        "2384d1ea5ba7a5d5f4cba59e94038f5153c7462ef4bc8d9baa2aa02e5e607e91"
    )
    for prefix in ("", "--ai-capital-walls"):
        cmds = a56.commands(
            dry(f"{a56.T1} {prefix} {FLAG} --post-eval --t1-pre-war-k 0")
        )
        assert {cmd[3] for cmd in cmds} == {"rl.relay", "rl.ppo", "rl.eval_compare"}
        base = "t120_capital_walls" if prefix else "t120"
        for cmd in cmds:
            assert cmd.count(FLAG) == 1
            assert f"{base}_siege_nmf_" in " ".join(cmd)


def layouts(row):
    return row["obs_units_layout"], row["obs_cities_layout"]


def test_real_pipeline(tmp_path, capsys):
    relay.main(
        [
            *B1,
            FLAG,
            "--target",
            "capture_countdown",
            "--turns-before-capture",
            "8",
            "--policies",
            "conquest",
            "--seed-start",
            "1100106",
            "--size",
            "1",
            "--max-seeds",
            "1",
            "--output-prefix",
            str(tmp_path / "on"),
        ]
    )
    path = tmp_path / "on_k8.jsonl"
    assert json.loads(path.read_text())["config"][RULE] is True
    for option in ("--relay-pool", "--eval-relay-pool"):
        with pytest.raises(ValueError, match=RULE):
            ppo.main([*B1, option, str(path)])
    with pytest.raises(ValueError, match=RULE):
        tactical_eval.saved_pool(
            path, "prince", "k8", max_turns=120, ai_capital_walls=True
        )
    train = [
        *B1,
        "--out",
        str(tmp_path),
        "--workers",
        "1",
        "--steps",
        "16",
        "--updates",
        "1",
        "--eval-seeds",
        "1",
        "--relay-pool",
        str(path),
        "--relay-max-turns",
        "1",
    ]
    ppo.main([*train, FLAG])
    row = json.loads((tmp_path / "train.jsonl").read_text())
    assert row["iteration"] == 1 and row["worker_torch"] == [False]
    assert 0 < row["rss_bytes"] < 4e9 and (row["cuda_peak_reserved"] or 0) < 2.5e9
    assert row["v06"][RULE] is True
    latest = tmp_path / "latest.pt"
    ckpt = torch.load(latest, map_location="cpu", weights_only=True)
    assert ckpt.pop(RULE) is True
    with pytest.raises(ValueError, match=RULE):
        ppo.main([*train, "--resume"])
    with pytest.raises(ValueError, match=RULE):
        ppo.PPO().restore(latest, expected_siege_no_move_and_fire=False)
    alias = f"trained={latest}"
    out = tmp_path / "eval.json"
    tactical_eval.main(
        [
            "--ai-capital-walls",
            FLAG,
            "--pool-file",
            str(path),
            "--max-turns",
            "120",
            "--checkpoints",
            alias,
            "--json",
            str(out),
        ]
    )
    assert json.loads(out.read_text())[RULE] is True
    eval_compare.main(
        [
            *B1,
            FLAG,
            "--episodes",
            "1",
            "--extra-checkpoints",
            alias,
            "--baseline-units-layout",
            LAYOUTS[0],
            "--output",
            str(out),
        ]
    )
    report = json.loads(out.read_text())
    assert report["v06"] == row["v06"]
    assert report["v06_options"][RULE] is True
    for name in BASELINES:
        assert layouts(report["summary"][name]) == (LAYOUTS[0], "legacy")
    assert layouts(report["summary"]["trained"]) == ("legacy", "legacy")
    assert "trained | legacy | legacy" in capsys.readouterr().out
    ppo.main([*train, FLAG, "--resume"])
    last = json.loads((tmp_path / "train.jsonl").read_text().splitlines()[-1])
    assert last["iteration"] == 2 and last["v06"][RULE] is True
    # Even with matching CLI, log and pool, reject a swapped legacy checkpoint.
    torch.save(ckpt, latest)
    with pytest.raises(ValueError, match=f"{RULE} in checkpoint"):
        ppo.main([*train, FLAG, "--resume"])


def test_no_capital_walls():
    pool = tactical_eval._capital_walls_pool(
        "prince", "k8", 1, ai_capital_walls=False, siege_no_move_and_fire=True
    )
    cfg = pool["snaps"][0]["config"]
    assert cfg[RULE] is True and "ai_capital_walls" not in cfg
    result = tactical_eval.evaluate(
        pool, "prince", "k8", {}, ["conquest"], "greedy", "cpu", True
    )
    assert result["failures"]["starts"] == 1


def test_legacy_defaults(capsys):
    result = eval_compare.compare([], stage="classical", episodes=1)
    assert RULE not in result["v06_options"]
    console = capsys.readouterr().out
    for name in BASELINES:
        assert layouts(result["summary"][name]) == ("legacy", "legacy")
        assert f"{name} | legacy | legacy" in console
    with pytest.raises(ValueError, match=RULE):
        relay.check_pool_rules([{"config": {RULE: True}}, {"config": {}}], False, True)


@pytest.mark.parametrize("episodes", [8, pytest.param(64, marks=pytest.mark.slow)])
def test_teacher_parity(episodes, capsys):
    # Independent implementations of per-seed scoring, including timeout.
    seed_start = 210000
    teacher = run_anatomy(
        policy="conquest",
        preset="b1",
        difficulty="prince",
        rules_on=["ai_capital_walls", RULE],
        seed_start=seed_start,
        episodes=episodes,
    )
    result = eval_compare.compare(
        [],
        stage="medieval",
        difficulty="prince",
        max_turns=120,
        v06={
            "ai_capital_walls": True,
            RULE: True,
            "continue_after_capital": True,
            "victory_capitals": "1",
            "timeout_reward_mode": "yield_gap",
            "rome_capture_effects": True,
            "conquest_edge_fixes": True,
        },
        seed_start=seed_start,
        episodes=episodes,
        baseline_units_layout=LAYOUTS[0],
        baseline_cities_layout=LAYOUTS[1],
    )
    assert result["v06_options"] == teacher["v06_options"]
    console = capsys.readouterr().out
    for name in BASELINES:
        assert layouts(result["summary"][name]) == layouts(teacher) == LAYOUTS
        assert f"{name} | nearest_14_10 | cap_reserve_1" in console
    labels = {1: "win", 0: "timeout", -1: "loss"}
    assert [
        (r["seed"], labels[r["score"]]) for r in result["outcomes"][BASELINES[-1]]
    ] == [(g["seed"], g["outcome"]) for g in teacher["games"]]
