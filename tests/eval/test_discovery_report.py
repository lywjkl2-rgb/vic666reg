"""Unit tests for eval/discovery_report.py (H08)."""

from __future__ import annotations

import json
from pathlib import Path

from bridge.l2_calibrator import STATUS_FAIL, STATUS_PASS, STATUS_UNOBSERVED
from eval.discovery_report import (
    analyze_eval_compare,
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
            "behavior_descriptor": [0.45, 0.55, 0.60, 0.35],  # high L2 divergence vs Classic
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


def test_discovery_report_flags_unconventional_winner_and_holds_zero_conquest(tmp_path: Path) -> None:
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
    assert main([str(in_file), "--strategy-card", str(card_file), "--out", str(out_file)]) == 0
    rendered = out_file.read_text(encoding="utf-8")
    assert "파격 전략 발굴" in rendered
    assert "대표 리플레이 전략 카드" in rendered
    assert "WARRIOR → LEGION" in rendered


def test_discovery_report_marks_statistically_inferior_ancient_policy_fail() -> None:
    payload = {
        "stage": "ancient",
        "environment": "Civ6EraEnv",
        "summary": {"VIC-Classic": {"survivors": 30}, "VIC-Zero/weak": {"survivors": 15}},
        "outcomes": {
            "VIC-Classic": [
                {"seed": i, "won": True, "score": 0.70, "behavior_descriptor": [0.2, 0.5, 0.1, 0.6]}
                for i in range(30)
            ],
            "VIC-Zero/weak": [
                {"seed": i, "won": i < 15, "score": 0.10 if i < 15 else -1.0, "behavior_descriptor": [0.1, 0.4, 0.1, 0.3]}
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

