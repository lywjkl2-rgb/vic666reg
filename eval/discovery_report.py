"""Unconventional Strategy Discovery & L3 Briefing Report Generator (eval/discovery_report.py).

Reads held-out A/B comparison JSON produced by `rl/eval_compare.py` and synthesizes:
1. Paired bootstrap statistical comparison vs `VIC-Classic` / `VIC-Classic-Conquest` / `VIC-Random`.
2. Wilson 95% confidence bounds for zero-event conquest counts.
3. Behavioral Divergence (4-axis BD vs `VIC-Classic`) classification.
4. `vic666idle` L3 free-play briefing candidates (strictly filtering out statistically
   unproven or low-survival noise).

CLI:
    python -m eval.discovery_report runs/a07_rtx_compare.json --out runs/discovery_report.md
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from bridge.l2_calibrator import (
    STATUS_FAIL,
    STATUS_PASS,
    STATUS_UNOBSERVED,
    STATUS_CHECK,
)
from eval.ab_verifier import EpisodeOutcome, compare_strategies

BASELINE_NAMES: frozenset[str] = frozenset(
    {"VIC-Random", "VIC-Classic", "VIC-Classic-Conquest"}
)


def wilson_ci95(successes: int, trials: int) -> tuple[float, float]:
    """Return 95% Wilson score confidence interval (lower, upper) in [0, 1]."""
    if trials <= 0:
        return (0.0, 1.0)
    z = 1.959963984540054
    p = successes / trials
    denom = 1.0 + (z * z) / trials
    center = (p + (z * z) / (2.0 * trials)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * trials)) / trials)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def _l2_distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b, strict=True)))


def _outcomes_from_payload(rows: Sequence[Mapping[str, Any]]) -> list[EpisodeOutcome]:
    return [
        EpisodeOutcome(
            seed=int(r["seed"]),
            won=bool(r["won"]),
            score=float(r["score"]),
            behavior_descriptor=tuple(float(v) for v in r["behavior_descriptor"]),
        )
        for r in rows
    ]


@dataclass(frozen=True)
class CandidateDiscoveryVerdict:
    name: str
    n_episodes: int
    win_rate: float
    win_ci95: tuple[float, float]
    survival_rate: float | None
    score_mean: float
    score_diff_vs_classic: float
    score_diff_ci95: tuple[float, float]
    score_p_value: float
    bd_mean: tuple[float, float, float, float]
    bd_l2_vs_classic: float
    verdict: str
    l3_briefing_eligible: bool
    rationale: str


def _payload_official_status(payload: Mapping[str, Any]) -> tuple[str, bool]:
    """Return normalized (difficulty, is_official) for an eval_compare payload.

    Legacy payloads without `difficulty`/`official` default to official `deity` on `Civ6EraEnv`.
    """
    difficulty = str(payload.get("difficulty", "deity")).strip().lower() or "deity"
    env_name = str(payload.get("environment", "Civ6EraEnv"))
    inferred_official = difficulty == "deity" and env_name == "Civ6EraEnv"
    raw_official = payload.get("official")
    if raw_official is None:
        is_official = inferred_official
    else:
        is_official = bool(raw_official) and inferred_official
    return difficulty, is_official


def analyze_eval_compare(
    payload: Mapping[str, Any],
    *,
    reference: str = "VIC-Classic",
    min_divergence_l2: float = 0.25,
    alpha: float = 0.05,
    n_bootstrap: int = 4000,
    seed: int = 2026,
) -> list[CandidateDiscoveryVerdict]:
    """Analyze all non-baseline policies in an `rl/eval_compare.py` JSON payload."""
    outcomes_map = payload.get("outcomes", {})
    summary_map = payload.get("summary", {})
    if reference not in outcomes_map:
        raise ValueError(f"Reference policy '{reference}' not found in payload['outcomes']")

    difficulty, is_official = _payload_official_status(payload)
    ref_outcomes = _outcomes_from_payload(outcomes_map[reference])
    ref_bd = [
        sum(o.behavior_descriptor[i] for o in ref_outcomes) / len(ref_outcomes)
        for i in range(4)
    ]

    verdicts: list[CandidateDiscoveryVerdict] = []
    for name, raw_rows in outcomes_map.items():
        if name in BASELINE_NAMES:
            continue
        cand_outcomes = _outcomes_from_payload(raw_rows)
        n = len(cand_outcomes)
        if n == 0:
            continue

        report = compare_strategies(
            name,
            cand_outcomes,
            reference,
            ref_outcomes,
            n_resamples=n_bootstrap,
            seed=seed,
        )
        wins = sum(1 for o in cand_outcomes if o.won)
        win_rate = wins / n
        win_ci = wilson_ci95(wins, n)
        score_mean = sum(o.score for o in cand_outcomes) / n

        cand_bd = tuple(
            sum(o.behavior_descriptor[i] for o in cand_outcomes) / n for i in range(4)
        )
        bd_l2 = _l2_distance(cand_bd, ref_bd)

        summ = summary_map.get(name, {})
        surv_rate: float | None = None
        if "survivors" in summ:
            surv_rate = float(summ["survivors"]) / n
        elif "survival_rate" in summ:
            surv_rate = float(summ["survival_rate"])

        statistically_superior = (
            report.score_diff_ci95[0] > 0.0 and report.score_p_value < alpha
        )
        statistically_inferior = (
            report.score_diff_ci95[1] < 0.0 and report.score_p_value < alpha
        )
        competitive = report.score_diff_ci95[0] >= -0.05 and not statistically_inferior
        divergent = bd_l2 >= min_divergence_l2

        if wins == 0 and payload.get("stage") in ("classical", "medieval"):
            verdict = STATUS_UNOBSERVED
            eligible = False
            rationale = (
                f"수도 정복 0/{n} (Wilson 95% 상한 {win_ci[1] * 100:.1f}%): "
                f"{reference} 대비 점수 차 {report.score_diff_mean:+.3f}, 행동 L2 편차 {bd_l2:.3f}"
            )
        elif statistically_superior and divergent:
            verdict = STATUS_PASS
            eligible = True
            rationale = (
                f"파격 고승률 후보! {reference} 대비 점수 {report.score_diff_mean:+.3f} "
                f"(p={report.score_p_value:.4f}, 95% CI [{report.score_diff_ci95[0]:+.3f}, "
                f"{report.score_diff_ci95[1]:+.3f}]) & 행동 편차 L2={bd_l2:.3f}"
            )
        elif statistically_superior:
            verdict = STATUS_PASS
            eligible = True
            rationale = (
                f"{reference} 대비 통계적 우위({report.score_diff_mean:+.3f}, "
                f"p={report.score_p_value:.4f}), 행동 편차 L2={bd_l2:.3f} (정석 근접)"
            )
        elif competitive and divergent:
            verdict = STATUS_CHECK
            eligible = False
            rationale = (
                f"행동 편차(L2={bd_l2:.3f})가 크고 {reference}와 대등하나 "
                f"통계적 우위 미확정(p={report.score_p_value:.4f}) — 표본 확대 권장"
            )
        elif statistically_inferior:
            verdict = STATUS_FAIL
            eligible = False
            rationale = (
                f"{reference} 대비 통계적 열위({report.score_diff_mean:+.3f}, "
                f"p={report.score_p_value:.4f})"
            )
        else:
            verdict = STATUS_CHECK
            eligible = False
            rationale = (
                f"{reference} 대비 유의 차이 미확정({report.score_diff_mean:+.3f}, "
                f"p={report.score_p_value:.4f})"
            )

        if not is_official:
            eligible = False
            rationale = (
                f"[진단용: difficulty={difficulty} · L3 브리핑은 deity 공식 평가 전용] "
                f"{rationale}"
            )

        verdicts.append(
            CandidateDiscoveryVerdict(
                name=name,
                n_episodes=n,
                win_rate=win_rate,
                win_ci95=win_ci,
                survival_rate=surv_rate,
                score_mean=score_mean,
                score_diff_vs_classic=report.score_diff_mean,
                score_diff_ci95=report.score_diff_ci95,
                score_p_value=report.score_p_value,
                bd_mean=cand_bd,
                bd_l2_vs_classic=bd_l2,
                verdict=verdict,
                l3_briefing_eligible=eligible,
                rationale=rationale,
            )
        )

    return verdicts


def render_discovery_markdown(
    payload: Mapping[str, Any],
    verdicts: Sequence[CandidateDiscoveryVerdict],
    *,
    reference: str = "VIC-Classic",
    strategy_card_md: str | None = None,
) -> str:
    """Render a Markdown discovery report & `vic666idle` L3 briefing summary."""
    stage = payload.get("stage", "unknown")
    env_name = payload.get("environment", "Civ6EraEnv")
    difficulty, is_official = _payload_official_status(payload)
    eval_label = (
        f"공식 held-out (`difficulty={difficulty}`, `{env_name}`)"
        if is_official
        else f"진단용·비공식 (`difficulty={difficulty}`, `{env_name}` — L3 브리핑 차단)"
    )
    lines = [
        f"# 파격 전략 발굴 및 통계 검증 리포트 (`stage={stage}`, `difficulty={difficulty}`, `{env_name}`)",
        "",
        f"- **평가 구분**: {eval_label}",
        f"- **비교 기준선**: `{reference}`",
        f"- **분석 후보 수**: {len(verdicts)}개",
        f"- **`vic666idle` L3 실전 브리핑 승인 후보**: {sum(v.l3_briefing_eligible for v in verdicts)}개",
        "",
        "| 후보 정책 | 승률 (Wilson 95% CI) | 생존율 | 점수 평균 | vs 기준선 차이 [95% CI] | p-value | 행동 L2 편차 | 판정 | L3 브리핑 |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for v in verdicts:
        surv_str = f"{v.survival_rate * 100:.1f}%" if v.survival_rate is not None else "—"
        win_str = f"{v.win_rate * 100:.1f}% [{v.win_ci95[0] * 100:.1f}, {v.win_ci95[1] * 100:.1f}]"
        diff_str = f"{v.score_diff_vs_classic:+.3f} [{v.score_diff_ci95[0]:+.3f}, {v.score_diff_ci95[1]:+.3f}]"
        l3_str = "승인" if v.l3_briefing_eligible else "보류"
        lines.append(
            f"| `{v.name}` | {win_str} | {surv_str} | {v.score_mean:+.3f} | {diff_str} | "
            f"{v.score_p_value:.4f} | {v.bd_l2_vs_classic:.3f} | {v.verdict} | {l3_str} |"
        )

    lines.append("")
    lines.append("## 후보별 상세 해석")
    lines.append("")
    for v in verdicts:
        bd_txt = ", ".join(f"{x:.3f}" for x in v.bd_mean)
        lines.append(f"- **`{v.name}`** ({v.verdict}): {v.rationale} · BD(확장,군사,벌목,탐험)=`({bd_txt})`")

    eligible = [v for v in verdicts if v.l3_briefing_eligible]
    lines.append("")
    lines.append("## `vic666idle` L3 실전 자유 플레이 브리핑 후보")
    lines.append("")
    if not is_official:
        lines.append(
            f"- 비공식 진단 평가(`difficulty={difficulty}`, `{env_name}`)이므로 "
            "L3 실전 브리핑 후보를 자동 보류했습니다. 공식 `difficulty=deity` (`Civ6EraEnv`) 평가로 재검증하세요."
        )
    elif not eligible:
        lines.append(
            "- 현재 통계 검증 기준(`95% CI > 0`, `p < 0.05`)을 통과한 L3 실전 브리핑 후보가 없습니다. "
            "장기 학습 또는 표본 확충 후 재검증하세요."
        )
    else:
        for v in eligible:
            lines.append(
                f"- **`{v.name}`**: {v.rationale} (자유 플레이 참고용 — 강제 상황 재현 금지)"
            )

    if strategy_card_md:
        lines.append("")
        lines.append("## 대표 리플레이 전략 카드 (`sim/replay_inspector.py` 공개 행동 기록)")
        lines.append("")
        lines.append(strategy_card_md.strip())

    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate vic666reg strategy discovery report.")
    parser.add_argument("compare_json", type=Path, help="Output JSON from rl/eval_compare.py")
    parser.add_argument("--reference", default="VIC-Classic")
    parser.add_argument("--min-divergence", type=float, default=0.25)
    parser.add_argument("--strategy-card", type=Path, default=None, help="Optional Markdown card from sim/replay_inspector.py")
    parser.add_argument(
        "--require-official",
        action="store_true",
        help="Exit with error if compare_json is not an official difficulty=deity Civ6EraEnv evaluation.",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    payload = json.loads(args.compare_json.read_text(encoding="utf-8"))
    difficulty, is_official = _payload_official_status(payload)
    if args.require_official and not is_official:
        raise ValueError(
            f"Official evaluation required (difficulty='deity', environment='Civ6EraEnv'), "
            f"got difficulty={difficulty!r}, environment={payload.get('environment')!r}, "
            f"official={payload.get('official')!r}"
        )
    verdicts = analyze_eval_compare(
        payload,
        reference=args.reference,
        min_divergence_l2=args.min_divergence,
    )
    card_md = (
        args.strategy_card.read_text(encoding="utf-8")
        if args.strategy_card is not None
        else None
    )
    md = render_discovery_markdown(
        payload, verdicts, reference=args.reference, strategy_card_md=card_md
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    else:
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
