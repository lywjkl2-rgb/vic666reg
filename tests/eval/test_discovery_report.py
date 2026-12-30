"""Unit tests for eval/discovery_report.py (H08)."""

from __future__ import annotations

import json
from pathlib import Path

from bridge.l2_calibrator import STATUS_FAIL, STATUS_PASS, STATUS_UNOBSERVED
from eval.discovery_report import (
    STRATEGY_SUMMARY_SCHEMA,
    analyze_eval_compare,
    build_strategy_diff_markdown,
    main,
    render_discovery_markdown,
    wilson_ci95,
)


def _make_payload(stage: str = "classical") -> dict:
    classic_rows = [
        {
            "seed": 260000 + i,
            "won": False,
            "score": -1.0 if i < 2 else 0.0,
            "behavior_descriptor": [0.10, 0.85, 0.05, 0.80],
        }
        for i in range(30)
    ]
    unconventional_winner = [
        {
            "seed": 260000 + i,
            "won": i < 15,
            "score": 1.0 if i < 15 else 0.0,
            "behavior_descriptor": [
                0.45,
                0.55,
                0.60,
                0.35,
            ],  # high L2 divergence vs Classic
        }
        for i in range(30)
    ]
    zero_conquest = [
        {
            "seed": 260000 + i,
            "won": False,
            "score": -1.0 if i < 6 else 0.0,
            "behavior_descriptor": [0.05, 0.60, 0.05, 0.45],
        }
        for i in range(30)
    ]
    return {
        "stage": stage,
        "difficulty": "deity",
        "official": True,
        "environment": "Civ6EraEnv",
        "summary": {
            "VIC-Classic": {"survivors": 28},
            "VIC-Zero/unconventional": {"survivors": 30},
            "VIC-Zero/zero_conq": {"survivors": 24},
        },
        "outcomes": {
            "VIC-Classic": classic_rows,
            "VIC-Zero/unconventional": unconventional_winner,
            "VIC-Zero/zero_conq": zero_conquest,
        },
    }


def test_wilson_ci95_zero_of_30_matches_expected_upper_bound() -> None:
    lo, hi = wilson_ci95(0, 30)
    assert lo == 0.0
    assert 0.11 <= hi <= 0.12  # ~11.35%


def test_discovery_report_flags_unconventional_winner_and_holds_zero_conquest(
    tmp_path: Path,
) -> None:
    payload = _make_payload("classical")
    verdicts = analyze_eval_compare(payload, n_bootstrap=1000, seed=42)
    by_name = {v.name: v for v in verdicts}

    win_v = by_name["VIC-Zero/unconventional"]
    assert win_v.verdict == STATUS_PASS
    assert win_v.l3_briefing_eligible is True
    assert win_v.bd_l2_vs_classic > 0.5
    assert win_v.score_p_value < 0.01

    zero_v = by_name["VIC-Zero/zero_conq"]
    assert zero_v.verdict == STATUS_UNOBSERVED
    assert zero_v.l3_briefing_eligible is False

    md = render_discovery_markdown(payload, verdicts)
    assert "VIC-Zero/unconventional" in md
    assert "승인" in md
    assert "보류" in md

    # CLI smoke test with optional strategy card embedding
    in_file = tmp_path / "compare.json"
    card_file = tmp_path / "card.md"
    out_file = tmp_path / "report.md"
    in_file.write_text(json.dumps(payload), encoding="utf-8")
    card_file.write_text("### 전략 카드\n- 빌드: WARRIOR → LEGION\n", encoding="utf-8")
    assert (
        main([str(in_file), "--strategy-card", str(card_file), "--out", str(out_file)])
        == 0
    )
    rendered = out_file.read_text(encoding="utf-8")
    assert "파격 전략 발굴" in rendered
    assert "대표 리플레이 전략 카드" in rendered
    assert "WARRIOR → LEGION" in rendered


def test_discovery_report_marks_statistically_inferior_ancient_policy_fail() -> None:
    payload = {
        "stage": "ancient",
        "environment": "Civ6EraEnv",
        "summary": {
            "VIC-Classic": {"survivors": 30},
            "VIC-Zero/weak": {"survivors": 15},
        },
        "outcomes": {
            "VIC-Classic": [
                {
                    "seed": i,
                    "won": True,
                    "score": 0.70,
                    "behavior_descriptor": [0.2, 0.5, 0.1, 0.6],
                }
                for i in range(30)
            ],
            "VIC-Zero/weak": [
                {
                    "seed": i,
                    "won": i < 15,
                    "score": 0.10 if i < 15 else -1.0,
                    "behavior_descriptor": [0.1, 0.4, 0.1, 0.3],
                }
                for i in range(30)
            ],
        },
    }
    verdicts = analyze_eval_compare(payload, n_bootstrap=1000, seed=7)
    assert verdicts[0].verdict == STATUS_FAIL
    assert verdicts[0].l3_briefing_eligible is False


def test_discovery_report_blocks_non_deity_from_l3_briefing(tmp_path: Path) -> None:
    import pytest

    payload = _make_payload("medieval")
    payload["difficulty"] = "prince"
    payload["official"] = False

    verdicts = analyze_eval_compare(payload, n_bootstrap=1000, seed=42)
    by_name = {v.name: v for v in verdicts}
    win_v = by_name["VIC-Zero/unconventional"]
    assert win_v.verdict == STATUS_PASS
    assert win_v.l3_briefing_eligible is False
    assert "진단용: difficulty=prince" in win_v.rationale

    md = render_discovery_markdown(payload, verdicts)
    assert "진단용·비공식" in md
    assert "L3 실전 브리핑 후보를 자동 보류했습니다" in md

    in_file = tmp_path / "prince_compare.json"
    in_file.write_text(json.dumps(payload), encoding="utf-8")
    assert main([str(in_file)]) == 0
    with pytest.raises(ValueError, match="Official evaluation required"):
        main([str(in_file), "--require-official"])


def _make_strategy_summary(
    policy: str,
    *,
    won: float,
    survived: float,
    cap: float,
    cities: float,
    chops: float,
    legions: float,
    bd: list[float],
) -> dict:
    return {
        "schema": STRATEGY_SUMMARY_SCHEMA,
        "episodes": 30,
        "seeds": list(range(30)),
        "stages": ["medieval"],
        "difficulties": ["deity"],
        "policies": [policy],
        "rates": {
            "won": won,
            "survived": survived,
            "ai_capital_captured": cap,
            "conquest": cap,
            "declared_war": 0.6 if cap > 0 else 0.0,
        },
        "per_episode_mean": {
            "cities_count": cities,
            "cities_captured": cap * 2.0,
            "ended_turn": 72.0,
            "chops": chops,
            "trained_legion": legions,
            "trained_trebuchet": 0.2 if cap > 0 else 0.0,
            "trained_battering_ram": 1.0 if cap > 0 else 0.0,
            "trained_siege_tower": 0.0,
            "upgrades": 1.0,
            "techs_completed": 7.0,
        },
        "second_city_turn": {"mean": 20.0, "n": 20},
        "third_city_turn": {"mean": None, "n": 0},
        "first_war_declared_turn": {
            "mean": 25.0 if cap > 0 else None,
            "n": 18 if cap > 0 else 0,
        },
        "behavior_descriptor_mean": bd,
        "top_build_openings": [],
        "top_tech_openings": [],
        "top_civic_openings": [],
        "forbidden_keys": 0,
    }


def test_discovery_report_embeds_strategy_diff_and_guards_forbidden_keys(
    tmp_path: Path,
) -> None:
    import pytest

    payload = _make_payload("medieval")
    base_summary = _make_strategy_summary(
        "classic",
        won=0.0,
        survived=0.97,
        cap=0.0,
        cities=1.40,
        chops=0.50,
        legions=0.0,
        bd=[0.07, 0.89, 0.05, 0.65],
    )
    cand_summary = _make_strategy_summary(
        "VIC-Zero",
        won=0.30,
        survived=0.90,
        cap=0.30,
        cities=2.10,
        chops=0.80,
        legions=0.60,
        bd=[0.37, 0.89, 0.45, 0.65],
    )

    in_file = tmp_path / "compare.json"
    base_file = tmp_path / "classic.json"
    cand_file = tmp_path / "vic_zero.json"
    out_file = tmp_path / "report.md"
    in_file.write_text(json.dumps(payload), encoding="utf-8")
    base_file.write_text(json.dumps(base_summary), encoding="utf-8")
    cand_file.write_text(json.dumps(cand_summary), encoding="utf-8")

    assert (
        main(
            [
                str(in_file),
                "--strategy-diff",
                str(base_file),
                str(cand_file),
                "--out",
                str(out_file),
            ]
        )
        == 0
    )
    rendered = out_file.read_text(encoding="utf-8")
    assert "전략 비교 카드" in rendered
    assert "VIC-Zero vs classic" in rendered
    assert "L2 0.500" in rendered
    assert "금지 키 0건" in rendered

    bad_summary = dict(cand_summary, ai_units=[{"secret": 1}])
    with pytest.raises(ValueError, match="forbidden keys"):
        build_strategy_diff_markdown(base_summary, bad_summary)

    wrong_schema = dict(cand_summary, schema="wrong/0")
    with pytest.raises(ValueError, match="not a valid strategy summary"):
        build_strategy_diff_markdown(base_summary, wrong_schema)


def test_p02_discovery_report_matches_ab_verifier_on_small_n_and_missing_metadata() -> (
    None
):
    """P0-2 (H75): 8-episode synthetic sample must never pass or unlock L3, and missing metadata is diagnostic."""
    from bridge.l2_calibrator import STATUS_CHECK
    from eval.ab_verifier import EpisodeOutcome, compare_strategies

    cand_rows = [
        {
            "seed": i,
            "won": i == 0,
            "score": 1.0 if i == 0 else 0.0,
            "behavior_descriptor": [0.4, 0.7, 0.2, 0.6],
        }
        for i in range(8)
    ]
    base_rows = [
        {
            "seed": i,
            "won": False,
            "score": -1.0,
            "behavior_descriptor": [0.1, 0.8, 0.05, 0.8],
        }
        for i in range(8)
    ]
    ab = compare_strategies(
        "cand8",
        [EpisodeOutcome(r["seed"], r["won"], r["score"]) for r in cand_rows],
        "VIC-Classic",
        [EpisodeOutcome(r["seed"], r["won"], r["score"]) for r in base_rows],
        n_resamples=500,
        seed=42,
    )
    assert ab.status == STATUS_CHECK
    assert ab.win_rate_p_value is not None

    payload_small = {
        "stage": "medieval",
        "difficulty": "deity",
        "official": True,
        "environment": "Civ6EraEnv",
        "summary": {"VIC-Classic": {"survivors": 0}, "cand8": {"survivors": 8}},
        "outcomes": {"VIC-Classic": base_rows, "cand8": cand_rows},
    }
    verdicts_small = analyze_eval_compare(payload_small, n_bootstrap=500, seed=42)
    assert len(verdicts_small) == 1
    assert verdicts_small[0].verdict == STATUS_CHECK
    assert verdicts_small[0].l3_briefing_eligible is False

    # Missing difficulty/official keys must default to diagnostic-only (no L3 eligibility)
    payload_missing = _make_payload("classical")
    del payload_missing["difficulty"]
    del payload_missing["official"]
    verdicts_missing = analyze_eval_compare(payload_missing, n_bootstrap=500, seed=42)
    win_missing = next(
        v for v in verdicts_missing if v.name == "VIC-Zero/unconventional"
    )
    assert win_missing.verdict == STATUS_PASS
    assert win_missing.l3_briefing_eligible is False
    assert "진단용: difficulty=unknown" in win_missing.rationale


def test_build_strategy_diff_markdown_delegates_to_s18_replay_inspector(
    monkeypatch,
) -> None:
    import sys
    import types

    calls: list[tuple[str, str]] = []

    def fake_compare(b, c, *, baseline_name="baseline", candidate_name="candidate"):
        calls.append((baseline_name, candidate_name))
        return {
            "schema": "vic666reg.strategy_diff/1",
            "bn": baseline_name,
            "cn": candidate_name,
        }

    def fake_format(diff):
        return f"### S18 MOCK DIFF {diff['cn']} vs {diff['bn']}\n"

    fake_sim = types.ModuleType("sim")
    fake_inspector = types.ModuleType("sim.replay_inspector")
    fake_inspector.compare_summary_cards = fake_compare  # type: ignore[attr-defined]
    fake_inspector.format_comparison_card = fake_format  # type: ignore[attr-defined]
    fake_sim.replay_inspector = fake_inspector  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "sim", fake_sim)
    monkeypatch.setitem(sys.modules, "sim.replay_inspector", fake_inspector)

    base_summary = _make_strategy_summary(
        "classic",
        won=0.0,
        survived=1.0,
        cap=0.0,
        cities=1.5,
        chops=0.5,
        legions=0.0,
        bd=[0.1, 0.8, 0.1, 0.6],
    )
    cand_summary = _make_strategy_summary(
        "conquest",
        won=0.3,
        survived=0.9,
        cap=0.3,
        cities=2.0,
        chops=0.7,
        legions=0.4,
        bd=[0.2, 0.9, 0.1, 0.5],
    )

    md = build_strategy_diff_markdown(
        base_summary, cand_summary, baseline_name="classic", candidate_name="conquest"
    )
    assert calls == [("classic", "conquest")]
    assert md == "### S18 MOCK DIFF conquest vs classic\n"
