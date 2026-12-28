"""A62 close-siege entry, T1-only annealing and public multi-seed cards."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import test_a56_t1_eval_funnel_and_ratio as a56

from rl import eval_compare, ppo
from rl.run_gate import option
from sim.replay_inspector import forbidden_keys_in

dry = a56.dry
RECIPE = (
    "--preset gate_t120 --difficulty king --include-close-siege --include-k48 "
    "--include-t1 --t1-pre-war-k 0 --mode conquest_draw_penalty --draw-penalty -0.40 "
    "--eval-score-mode draw_penalty --save-best-conquest --rollout-temperature 0.9 "
    "--rollout-temperature-end 0.7 --t1-relay-ratio 0.2 --t1-relay-ratio-end 0.0"
)


def test_legacy_dry_run_hashes(dry):
    # Reuse all seven pinned digests, including A56's cross-platform preview rule.
    a56.test_defaults(dry)


def test_king_siege_recipe(dry):
    plan = dry(RECIPE)
    assert plan == dry(RECIPE + " --start-from-step t120_k8")
    assert [line.split()[0] for line in plan.splitlines() if " gate pool_" in line] == [
        "t120_k8",
        "t120_k16",
        "t120_k24",
        "t120_k36",
        "t120_k48",
        "t120_t1",
    ]
    train, val, *stages, pw, t1 = a56.commands(plan)
    assert option(train, "--turns-before-capture") == "4,8,12,16,24,36,48"
    assert option(val, "--turns-before-capture") == "8,16,24,36,48"
    assert option(pw, "--turns-before-war") == "0"
    for pool in (train, val, pw):
        assert option(pool, "-m") == "rl.relay"
        assert not {"--mode", "--save-best-conquest", "--relay-ratio-end"} & set(pool)
    prefix = option(train, "--output-prefix")
    for cmd, (k, review) in zip(
        stages, [(8, 4), (16, 12), (24, 16), (36, 24), (48, 36)], strict=True
    ):
        assert (
            option(cmd, "--relay-pool")
            == f"{prefix}_k{k}.jsonl,{prefix}_k{review}.jsonl"
        )
        assert option(cmd, "--relay-pool-weights") == (
            "0.70,0.30" if k <= 16 else "0.80,0.20"
        )
        assert (
            option(cmd, "--eval-relay-pool")
            == f"{option(val, '--output-prefix')}_k{k}.jsonl"
        )
        assert option(cmd, "--relay-ratio") == "1.0"
        assert "--relay-ratio-end" not in cmd
    assert option(stages[0], "--relay-max-turns") == "24"
    assert (
        option(t1, "--relay-pool")
        == f"{option(pw, '--output-prefix')}_pw0.jsonl,{prefix}_k36.jsonl"
    )
    assert option(t1, "--relay-ratio") == "0.2"
    assert option(t1, "--relay-ratio-end") == "0.0"
    assert "--eval-relay-pool" not in t1
    previous = None
    for cmd in [*stages, t1]:
        assert option(cmd, "--difficulty") == "king"
        assert option(cmd, "--mode") == "conquest_draw_penalty"
        assert option(cmd, "--draw-penalty") == "-0.4"
        assert option(cmd, "--eval-score-mode") == "draw_penalty"
        assert cmd.count("--save-best-conquest") == 1
        assert option(cmd, "--rollout-temperature") == "0.9"
        assert option(cmd, "--rollout-temperature-end") == "0.7"
        assert "--timeout-reward-mode" not in cmd
        if previous:
            assert option(cmd, "--init-weights") == f"{previous}/best_ppo.pt"
        previous = option(cmd, "--out")
        # Exercise PPO's own argument parser without starting the long curriculum.
        with patch.object(ppo, "train") as train_ppo:
            ppo.main(cmd[cmd.index("rl.ppo") + 1 :])
            assert train_ppo.call_args.kwargs["relay_ratio_end"] == (
                0.0 if cmd is t1 else None
            )


def test_close_siege_standalone(dry):
    Path("init.pt").touch()
    flags = "--preset gate_t120 --include-close-siege --train-size 1 --val-size 1"
    for stage in ("k8", "k16"):
        tr, va, first, *rest = a56.commands(
            dry(f"{flags} --start-from-step t120_{stage} --init-weights init.pt")
        )
        assert option(tr, "--turns-before-capture") == "4,8,12,16,24,36"
        assert option(va, "--turns-before-capture") == "8,16,24,36"
        assert option(first, "--out").endswith(f"_{stage}")
        assert option(first, "--init-weights") == "init.pt"
        assert option(rest[-1], "--out").endswith("_k36")
    tr, pw, t1 = a56.commands(
        dry(RECIPE + " --start-from-step t120_t1 --init-weights init.pt")
    )
    assert option(tr, "--turns-before-capture") == "36"
    assert option(pw, "--turns-before-war") == "0"
    assert option(t1, "--relay-ratio-end") == "0.0"
    assert option(t1, "--init-weights") == "init.pt"


def test_gate_conflicts(dry, capsys):
    with pytest.raises(ValueError, match="yield_gap"):
        dry(RECIPE + " --timeout-reward-mode yield_gap")
    assert "RUN " not in capsys.readouterr().out
    for flags in (
        "--preset gate_g --include-close-siege",
        "--preset gate_t120 --t1-relay-ratio-end 0",
        RECIPE + " --relay-ratio-end 0.1",
    ):
        with pytest.raises(SystemExit):
            dry(flags)
    for flag in ("--t1-relay-ratio-end nan", "--t1-relay-ratio 0"):
        with pytest.raises(ValueError, match="t1-relay-ratio-end"):
            dry(f"{RECIPE} {flag}")


def test_panel_counts_only_completed_production_and_attributed_wins():
    traces = [
        {"units_produced": {"CATAPULT": 2, "ARCHER": 1}, "units_bought": {"ARCHER": 5}},
        {"units_produced": {"WARRIOR": 3, "SLINGER": 2}},
        {"units_produced": {"SLINGER": 1}},
    ]
    games = [
        (
            i,
            {
                "t1_diagnostics": {
                    "player_declared_war_win": i == 0,
                    "ai_declared_war_win": i > 0,
                }
            },
        )
        for i in range(3)
    ]
    rows = eval_compare.panel_metrics(traces, games)
    for item in (
        "전사 3기 (1.00)",
        "투석기 2기 (0.67)",
        "궁수 1기 (0.33)",
        "투석병 3기 (1.00)",
        "pWarW) 1",
        "aWarW) 2",
    ):
        assert item in rows


def test_select_policy_real_panel(tmp_path):
    checkpoint = tmp_path / "model.pt"
    ppo.PPO(device="cpu").save(checkpoint)
    card = tmp_path / "card.md"
    output = tmp_path / "eval.json"
    # A tie would select the first alias automatically.
    args = [
        "--extra-checkpoints",
        f"first={checkpoint},selected={checkpoint}",
        "--stage",
        "medieval",
        "--difficulty",
        "king",
        "--episodes",
        "2",
        "--card-seeds",
        "2",
        "--strategy-card-out",
        str(card),
        "--output",
        str(output),
    ]
    with patch.object(eval_compare, "replay", wraps=eval_compare.replay) as replay:
        eval_compare.main([*args, "--strategy-card-policy", "selected"])
        assert [c.args[1:3] for c in replay.call_args_list] == [
            ("selected", 200000),
            ("selected", 200001),
        ]
    data = json.loads(output.read_text(encoding="utf-8"))
    assert data["environment"] == "Civ6EraEnv"
    assert data["strategy_card"]["policy"] == "selected"
    assert data["strategy_card"]["seeds"] == [200000, 200001]
    assert data["outcomes"]["first"] == data["outcomes"]["selected"]
    md = card.read_text(encoding="utf-8")
    assert len(md.splitlines()) <= 20
    for label in ("selected", "투석기", "전사", "궁수", "투석병", "금지 키 0건"):
        assert label in md
    diagnostics = data["summary"]["selected"]["t1_diagnostics"]
    assert f"pWarW) {diagnostics['player_declared_war_win_count']}" in md
    assert f"aWarW) {diagnostics['ai_declared_war_win_count']}" in md
    assert not forbidden_keys_in(data["metrics"]["selected"])
    assert not forbidden_keys_in(data["strategy_card"])


def test_card_policy_errors(tmp_path):
    with pytest.raises(ValueError, match="requires --strategy-card-out"):
        eval_compare.compare([], strategy_card_policy="missing")
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    for name in ("VIC-Random", "missing", "alias"):
        with pytest.raises(ValueError, match="alias/greedy"):
            eval_compare.compare(
                [],
                extra_checkpoints=f"alias={checkpoint}",
                eval_policy="both",
                strategy_card_policy=name,
                strategy_card_out=tmp_path / "card.md",
            )
