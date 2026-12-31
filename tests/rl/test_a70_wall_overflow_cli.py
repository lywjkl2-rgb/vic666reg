"""S69 overflow rule across relay, training, evaluation and monitoring."""

import json

import pytest
import test_a56_t1_eval_funnel_and_ratio as a56
import test_a67_siege_nmf_and_eval_meta as a67
import torch
from test_a64_walled_target_relay import B1

from rl import eval_compare, ppo, relay, tactical_eval, watch

dry = a56.dry
RULE = "ai_capital_wall_overflow_cap"
FLAG = "--ai-capital-wall-overflow-cap"


def test_default_plans(dry):
    a67.test_gate(dry)  # A56 (7), A61–65 (5), A66 weighted pw0.


@pytest.mark.parametrize(
    "preset", ["gate_f", "gate_g", "gate_h", "gate_i", "gate_t120"]
)
def test_isolated_gate_paths(dry, preset):
    flags = f"--preset {preset} {FLAG} --post-eval"
    prefix = "_wall_ovf"
    if preset == "gate_t120":
        flags += " --difficulty king --siege-no-move-and-fire --require-walled-target"
        prefix = "t120_king_siege_nmf_wall_ovf_walled"
    commands = a56.commands(dry(flags))
    assert {cmd[3] for cmd in commands} == {"rl.relay", "rl.ppo", "rl.eval_compare"}
    for cmd in commands:
        assert cmd.count(FLAG) == 1
        assert prefix in " ".join(cmd)
        for key in (
            "--output",
            "--output-prefix",
            "--relay-pool",
            "--eval-relay-pool",
            "--out",
        ):
            if key in cmd:
                assert all(
                    prefix in path for path in cmd[cmd.index(key) + 1].split(",")
                )


def test_generated_pool_and_failure_analysis():
    pool = tactical_eval._capital_walls_pool(
        "prince", "k8", 1, ai_capital_walls=False, ai_capital_wall_overflow_cap=True
    )
    cfg = pool["snaps"][0]["config"]
    assert cfg[RULE] is True and "ai_capital_walls" not in cfg
    result = tactical_eval.evaluate(
        pool, "prince", "k8", {}, ["conquest"], "greedy", "cpu", True
    )
    assert result[RULE] is True and result["failures"]["starts"] == 1


def test_watch_requires_capped_log_only_when_requested(tmp_path, capsys):
    log = tmp_path / "train.jsonl"
    log.write_text('{"iteration": 1}\n')
    args = [str(log), "--total", "1", "--once"]
    watch.main(args)
    assert RULE not in capsys.readouterr().out
    with pytest.raises(SystemExit):
        watch.main([*args, FLAG])


def _pool(tmp_path, seed, enabled):
    prefix = tmp_path / f"{seed}_{enabled}"
    flags = [FLAG] if enabled else []
    relay.main(
        [
            *B1,
            *flags,
            "--target",
            "capture_countdown",
            "--turns-before-capture",
            "8",
            "--policies",
            "conquest",
            "--seed-start",
            str(seed),
            "--size",
            "1",
            "--max-seeds",
            "1",
            "--output-prefix",
            str(prefix),
        ]
    )
    return tmp_path / f"{prefix.name}_k8.jsonl"


def test_rule_round_trip(tmp_path, capsys):
    snapshots = []
    paths = {enabled: _pool(tmp_path, 1100106, enabled) for enabled in (False, True)}
    for enabled, path in paths.items():
        snap = json.loads(path.read_text())
        assert (RULE in snap["config"]) == enabled
        snapshots.append(snap)
        opposite = [] if enabled else [FLAG]
        for opt in ("--relay-pool", "--eval-relay-pool"):
            with pytest.raises(ValueError, match=RULE):
                ppo.main([*B1, *opposite, opt, str(path)])
        with pytest.raises(ValueError, match=RULE):
            tactical_eval.saved_pool(
                path,
                "prince",
                "k8",
                max_turns=120,
                ai_capital_walls=True,
                ai_capital_wall_overflow_cap=not enabled,
            )
        with pytest.raises(ValueError, match=RULE):
            relay.validate(
                [snap],
                "medieval",
                "prince",
                max_turns=120,
                ai_capital_wall_overflow_cap=not enabled,
            )
    with pytest.raises(ValueError, match=RULE):
        relay.validate(snapshots, "medieval", "prince", max_turns=120)

    path = paths[True]
    holdout = _pool(tmp_path, 6150013, True)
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
        "--eval-relay-pool",
        str(holdout),
        "--relay-max-turns",
        "1",
    ]
    ppo.main([*train, FLAG])
    log = tmp_path / "train.jsonl"
    row = json.loads(log.read_text())
    assert row["v06"][RULE] is True and row["worker_torch"] == [False]
    assert 0 < row["rss_bytes"] < 4e9 and (row["cuda_peak_reserved"] or 0) < 2.5e9
    watch.main([str(tmp_path), "--total", "1", "--once", FLAG])
    assert f"{RULE}=True" in capsys.readouterr().out
    latest = tmp_path / "latest.pt"
    state = torch.load(latest, map_location="cpu", weights_only=True)
    assert state.pop(RULE) is True
    with pytest.raises(ValueError, match=RULE):
        ppo.main([*train, "--resume"])
    with pytest.raises(ValueError, match=RULE):
        ppo.PPO().restore(latest, expected_ai_capital_wall_overflow_cap=False)

    report = tmp_path / "report.json"
    alias = f"trained={latest}"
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
            str(report),
        ]
    )
    assert json.loads(report.read_text())[RULE] is True
    eval_compare.main(
        [
            *B1,
            FLAG,
            "--episodes",
            "1",
            "--extra-checkpoints",
            alias,
            "--output",
            str(report),
        ]
    )
    comparison = json.loads(report.read_text())
    assert comparison["v06"] == row["v06"]
    assert comparison["v06_options"][RULE] is True

    # Check the log independently of pool and checkpoint checks.
    original = log.read_text()
    row["v06"].pop(RULE)
    log.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="v06"):
        ppo.main([*train, FLAG, "--resume"])
    log.write_text(original)
    ppo.main([*train, FLAG, "--resume"])
    assert json.loads(log.read_text().splitlines()[-1])["iteration"] == 2
    torch.save(state, latest)
    with pytest.raises(ValueError, match=f"{RULE} in checkpoint"):
        ppo.main([*train, FLAG, "--resume"])
