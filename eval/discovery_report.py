"""Unconventional Strategy Discovery & L3 Briefing Report Generator (eval/discovery_report.py).

Reads held-out A/B comparison JSON produced by `rl/eval_compare.py` and synthesizes:
1. Paired bootstrap statistical comparison vs `VIC-Classic` / `VIC-Classic-Conquest` / `VIC-Random`.
2. Wilson 95% confidence bounds for zero-event conquest counts.
3. Behavioral Divergence (4-axis BD vs `VIC-Classic`) classification.
4. `vic666idle` L3 free-play briefing candidates (strictly filtering out statistically
   unproven or low-survival noise).

CLI:
    python -m eval.discovery_report runs/a07_rtx_compare.json --out runs/discovery_report.md
    python -m eval.discovery_report runs/e17_prince_eval.json --strategy-diff base.json cand.json --out runs/report.md
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bridge.l2_calibrator import (
    STATUS_CHECK,
    STATUS_FAIL,
    STATUS_PASS,
    STATUS_UNOBSERVED,
)
from eval.ab_verifier import EpisodeOutcome, compare_strategies

BASELINE_NAMES: frozenset[str] = frozenset(
    {"VIC-Random", "VIC-Classic", "VIC-Classic-Conquest"}
)

STRATEGY_SUMMARY_SCHEMA = "vic666reg.strategy_summary/1"
_STRATEGY_FORBIDDEN_KEYS: frozenset[str] = frozenset(
    {
        "rng",
        "seed_state",
        "players",
        "units",
        "cities",
        "camps",
        "known_cities",
        "ai_units",
        "ai_cities",
        "ai_production",
        "ai_yields",
        "tile_owner",
        "terrain",
        "resource",
        "mil",
        "civ",
        "sup",
        "arrays",
    }
)


def _find_forbidden_keys(obj: Any) -> list[str]:
    found: set[str] = set()
    stack: list[Any] = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                if k in _STRATEGY_FORBIDDEN_KEYS:
                    found.add(str(k))
                stack.append(v)
        elif isinstance(cur, (list, tuple)):
            stack.extend(cur)
    return sorted(found)


def _validate_strategy_summary(summary: Mapping[str, Any], label: str) -> None:
    if summary.get("schema") != STRATEGY_SUMMARY_SCHEMA:
        raise ValueError(
            f"{label} is not a valid strategy summary "
            f"(expected schema {STRATEGY_SUMMARY_SCHEMA!r}, got {summary.get('schema')!r})"
        )
    bad = _find_forbidden_keys(summary)
    if bad:
        raise ValueError(f"{label} contains forbidden keys: {bad}")


def _summary_display_name(summary: Mapping[str, Any], fallback: str) -> str:
    policies = summary.get("policies")
    if (
        isinstance(policies, Sequence)
        and not isinstance(policies, (str, bytes))
        and policies
    ):
        return "/".join(str(p) for p in policies)
    return fallback


def _fallback_strategy_diff_markdown(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    baseline_name: str,
    candidate_name: str,
) -> str:
    """Stdlib fallback comparison card when S18 `sim.replay_inspector.compare_summary_cards` is unavailable."""
    rates_b = baseline.get("rates", {})
    rates_c = candidate.get("rates", {})
    mean_b = baseline.get("per_episode_mean", {})
    mean_c = candidate.get("per_episode_mean", {})

    rows: list[tuple[str, str, str, str]] = []
    rate_specs = (
        ("승리율", "won"),
        ("생존율", "survived"),
        ("AI 수도 점령률", "ai_capital_captured"),
        ("도시 점령(≥1)율", "conquest"),
        ("선전포고율", "declared_war"),
    )
    for label, key in rate_specs:
        if key in rates_b and key in rates_c:
            bv, cv = float(rates_b[key]), float(rates_c[key])
            rows.append(
                (
                    label,
                    f"{bv * 100:.0f}%",
                    f"{cv * 100:.0f}%",
                    f"{(cv - bv) * 100:+.0f}%p",
                )
            )

    count_specs = (
        ("평균 도시 수", "cities_count"),
        ("판당 점령 도시", "cities_captured"),
        ("판당 벌목", "chops"),
        ("판당 군단병", "trained_legion"),
        ("판당 트레뷰셋", "trained_trebuchet"),
    )
    for label, key in count_specs:
        if key in mean_b and key in mean_c:
            bv, cv = float(mean_b[key]), float(mean_c[key])
            rows.append((label, f"{bv:.2f}", f"{cv:.2f}", f"{cv - bv:+.2f}"))

    bd_b = [
        float(x)
        for x in baseline.get(
            "behavior_descriptor_mean", baseline.get("bd_mean", [0.0, 0.0, 0.0, 0.0])
        )
    ]
    bd_c = [
        float(x)
        for x in candidate.get(
            "behavior_descriptor_mean", candidate.get("bd_mean", [0.0, 0.0, 0.0, 0.0])
        )
    ]
    bd_l2 = _l2_distance(bd_c, bd_b)
    bd_delta = [c - b for b, c in zip(bd_b, bd_c, strict=True)]

    lines = [
        f"### 전략 비교 — {candidate_name} vs {baseline_name}",
        "",
        f"| 지표 | {baseline_name} | {candidate_name} | Δ ({candidate_name} − {baseline_name}) |",
        "|---|---|---|---|",
    ]
    for label, b_str, c_str, d_str in rows:
        lines.append(f"| {label} | {b_str} | {c_str} | {d_str} |")
    b_vec = "[" + ", ".join(f"{x:.2f}" for x in bd_b) + "]"
    c_vec = "[" + ", ".join(f"{x:.2f}" for x in bd_c) + "]"
    d_vec = "[" + ", ".join(f"{x:+.2f}" for x in bd_delta) + "]"
    lines.append(
        f"| BD 평균 (확장·군사·벌목·탐험) | {b_vec} | {c_vec} | {d_vec} · L2 {bd_l2:.3f} |"
    )
    lines.append("")
    lines.append("- 공개 행동 기록 요약만 비교 (금지 키 0건)")
    return "\n".join(lines) + "\n"


def build_strategy_diff_markdown(
    baseline_summary: Mapping[str, Any],
    candidate_summary: Mapping[str, Any],
    *,
    baseline_name: str = "baseline",
    candidate_name: str = "candidate",
) -> str:
    """Render a strategy comparison card from two `summarize_traces` JSON dicts.

    Delegates to `sim.replay_inspector.compare_summary_cards` + `format_comparison_card`
    (S18) when available, and falls back to an equivalent read-only stdlib renderer otherwise.
    """
    _validate_strategy_summary(baseline_summary, "baseline")
    _validate_strategy_summary(candidate_summary, "candidate")
    try:
        from sim import replay_inspector

        compare_fn = getattr(replay_inspector, "compare_summary_cards", None)
        format_fn = getattr(replay_inspector, "format_comparison_card", None)
    except ImportError:
        compare_fn = None
        format_fn = None

    if callable(compare_fn) and callable(format_fn):
        diff = compare_fn(
            baseline_summary,
            candidate_summary,
            baseline_name=baseline_name,
            candidate_name=candidate_name,
        )
        return str(format_fn(diff))

    return _fallback_strategy_diff_markdown(
        baseline_summary,
        candidate_summary,
        baseline_name=baseline_name,
        candidate_name=candidate_name,
    )


def wilson_ci95(successes: int, trials: int) -> tuple[float, float]:
    """Return 95% Wilson score confidence interval (lower, upper) in [0, 1]."""
    if trials <= 0:
        return (0.0, 1.0)
    z = 1.959963984540054
    p = successes / trials
    denom = 1.0 + (z * z) / trials
    center = (p + (z * z) / (2.0 * trials)) / denom
    margin = (
        z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * trials)) / trials)
    ) / denom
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
    win_rate_diff: float = 0.0
    win_rate_diff_ci95: tuple[float, float] = (0.0, 0.0)
    win_rate_p_value: float = 1.0


def _payload_official_status(payload: Mapping[str, Any]) -> tuple[str, bool]:
    """Return normalized (difficulty, is_official) for an eval_compare payload.

    P0-2 (H75): payloads missing explicit `difficulty`, `environment`, or `official=True`
    are treated conservatively as diagnostic-only (`is_official=False`) so incomplete
    metadata can never slip into L3 briefing approval.
    """
    raw_diff = payload.get("difficulty")
    raw_env = payload.get("environment")
    raw_official = payload.get("official")
    difficulty = str(raw_diff).strip().lower() if raw_diff else "unknown"
    env_name = str(raw_env).strip() if raw_env else "unknown"
    is_official = (
        raw_official is True and difficulty == "deity" and env_name == "Civ6EraEnv"
    )
    return difficulty, is_official


def analyze_eval_compare(
    payload: Mapping[str, Any],
    *,
    reference: str = "VIC-Classic",
    min_divergence_l2: float = 0.25,
    alpha: float = 0.05,
    min_seeds_for_pass: int = 30,
    min_seeds_for_l3: int = 30,
    n_bootstrap: int = 4000,
    seed: int = 2026,
) -> list[CandidateDiscoveryVerdict]:
    """Analyze all non-baseline policies in an `rl/eval_compare.py` JSON payload.

    P0-2 (H75): Uses `eval.ab_verifier.compare_strategies` as the single source of truth
    for statistical status so `ab_verifier` and `discovery_report` can never disagree.
    """
    outcomes_map = payload.get("outcomes", {})
    summary_map = payload.get("summary", {})
    if reference not in outcomes_map:
        raise ValueError(
            f"Reference policy '{reference}' not found in payload['outcomes']"
        )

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
            min_seeds_for_pass=min_seeds_for_pass,
            alpha=alpha,
            seed=seed,
        )
        wins = sum(1 for o in cand_outcomes if o.won)
        win_rate = wins / n
        win_ci = wilson_ci95(wins, n)
        score_mean = sum(o.score for o in cand_outcomes) / n
        wr_p = report.win_rate_p_value if report.win_rate_p_value is not None else 1.0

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

        ab_status = report.status
        competitive = report.score_diff_ci95[0] >= -0.05 and ab_status != STATUS_FAIL
        divergent = bd_l2 >= min_divergence_l2
        wr_note = (
            f"승률 차 {report.win_rate_diff * 100:+.1f}%p "
            f"[{report.win_rate_diff_ci95[0] * 100:+.1f}, {report.win_rate_diff_ci95[1] * 100:+.1f}] "
            f"(p={wr_p:.4f})"
        )

        if wins == 0 and payload.get("stage") in ("classical", "medieval"):
            verdict = STATUS_UNOBSERVED
            eligible = False
            rationale = (
                f"수도 정복 0/{n} (Wilson 95% 상한 {win_ci[1] * 100:.1f}%): "
                f"{reference} 대비 피트니스 차 {report.score_diff_mean:+.3f}, "
                f"{wr_note}, 행동 L2 편차 {bd_l2:.3f}"
            )
        elif report.n_paired_seeds < min_seeds_for_pass:
            verdict = STATUS_CHECK
            eligible = False
            rationale = (
                f"최소 표본 수 미달({report.n_paired_seeds}/{min_seeds_for_pass}판): "
                f"{reference} 대비 피트니스 {report.score_diff_mean:+.3f} "
                f"(p={report.score_p_value:.4f}), {wr_note}"
            )
        elif ab_status == STATUS_PASS and divergent:
            verdict = STATUS_PASS
            eligible = True
            rationale = (
                f"파격 고승률 후보! {reference} 대비 피트니스 {report.score_diff_mean:+.3f} "
                f"(p={report.score_p_value:.4f}, 95% CI [{report.score_diff_ci95[0]:+.3f}, "
                f"{report.score_diff_ci95[1]:+.3f}]), {wr_note} & 행동 편차 L2={bd_l2:.3f}"
            )
        elif ab_status == STATUS_PASS:
            verdict = STATUS_PASS
            eligible = True
            rationale = (
                f"{reference} 대비 피트니스 통계적 우위({report.score_diff_mean:+.3f}, "
                f"p={report.score_p_value:.4f}), {wr_note}, 행동 편차 L2={bd_l2:.3f} (정석 근접)"
            )
        elif ab_status == STATUS_FAIL:
            verdict = STATUS_FAIL
            eligible = False
            rationale = (
                f"{reference} 대비 통계적 열위(피트니스 {report.score_diff_mean:+.3f}, "
                f"p={report.score_p_value:.4f}), {wr_note}"
            )
        elif competitive and divergent:
            verdict = STATUS_CHECK
            eligible = False
            rationale = (
                f"행동 편차(L2={bd_l2:.3f})가 크고 {reference}와 대등하나 "
                f"통계적 우위 미확정(피트니스 p={report.score_p_value:.4f}, {wr_note}) — 표본 확대 권장"
            )
        else:
            verdict = STATUS_CHECK
            eligible = False
            rationale = (
                f"{reference} 대비 유의 차이 미확정(피트니스 {report.score_diff_mean:+.3f}, "
                f"p={report.score_p_value:.4f}, {wr_note})"
            )

        if eligible and report.n_paired_seeds < min_seeds_for_l3:
            eligible = False
            rationale = (
                f"[L3 표본 부족: {report.n_paired_seeds}/{min_seeds_for_l3}판 · 최종 검증 1,000판 권장] "
                f"{rationale}"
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
                win_rate_diff=report.win_rate_diff,
                win_rate_diff_ci95=report.win_rate_diff_ci95,
                win_rate_p_value=wr_p,
            )
        )

    return verdicts


def render_discovery_markdown(
    payload: Mapping[str, Any],
    verdicts: Sequence[CandidateDiscoveryVerdict],
    *,
    reference: str = "VIC-Classic",
    strategy_card_md: str | None = None,
    strategy_diff_md: str | None = None,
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
        "| 후보 정책 | 승률 (Wilson 95% CI) | 승률 차 [95% CI] (p) | 생존율 | 피트니스 평균 | 피트니스 차 [95% CI] (p) | 행동 L2 편차 | 판정 | L3 브리핑 |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for v in verdicts:
        surv_str = (
            f"{v.survival_rate * 100:.1f}%" if v.survival_rate is not None else "—"
        )
        win_str = f"{v.win_rate * 100:.1f}% [{v.win_ci95[0] * 100:.1f}, {v.win_ci95[1] * 100:.1f}]"
        wr_diff_str = (
            f"{v.win_rate_diff * 100:+.1f}%p "
            f"[{v.win_rate_diff_ci95[0] * 100:+.1f}, {v.win_rate_diff_ci95[1] * 100:+.1f}] "
            f"({v.win_rate_p_value:.4f})"
        )
        diff_str = (
            f"{v.score_diff_vs_classic:+.3f} "
            f"[{v.score_diff_ci95[0]:+.3f}, {v.score_diff_ci95[1]:+.3f}] "
            f"({v.score_p_value:.4f})"
        )
        l3_str = "승인" if v.l3_briefing_eligible else "보류"
        lines.append(
            f"| `{v.name}` | {win_str} | {wr_diff_str} | {surv_str} | {v.score_mean:+.3f} | "
            f"{diff_str} | {v.bd_l2_vs_classic:.3f} | {v.verdict} | {l3_str} |"
        )

    lines.append("")
    lines.append("## 후보별 상세 해석")
    lines.append("")
    for v in verdicts:
        bd_txt = ", ".join(f"{x:.3f}" for x in v.bd_mean)
        lines.append(
            f"- **`{v.name}`** ({v.verdict}): {v.rationale} · BD(확장,군사,벌목,탐험)=`({bd_txt})`"
        )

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
        lines.append(
            "## 대표 리플레이 전략 카드 (`sim/replay_inspector.py` 공개 행동 기록)"
        )
        lines.append("")
        lines.append(strategy_card_md.strip())

    if strategy_diff_md:
        lines.append("")
        lines.append("## 전략 비교 카드 (`sim/replay_inspector.py` 기준선 vs 후보)")
        lines.append("")
        lines.append(strategy_diff_md.strip())

    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate vic666reg strategy discovery report."
    )
    parser.add_argument(
        "compare_json", type=Path, help="Output JSON from rl/eval_compare.py"
    )
    parser.add_argument("--reference", default="VIC-Classic")
    parser.add_argument("--min-divergence", type=float, default=0.25)
    parser.add_argument("--min-seeds-for-pass", type=int, default=30)
    parser.add_argument("--min-seeds-for-l3", type=int, default=30)
    parser.add_argument(
        "--strategy-card",
        type=Path,
        default=None,
        help="Optional Markdown card from sim/replay_inspector.py",
    )
    parser.add_argument(
        "--strategy-diff",
        nargs=2,
        type=Path,
        metavar=("BASE_JSON", "CAND_JSON"),
        default=None,
        help="Optional pair of summarize_traces JSON files (baseline, candidate) to embed a strategy comparison card.",
    )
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
        min_seeds_for_pass=args.min_seeds_for_pass,
        min_seeds_for_l3=args.min_seeds_for_l3,
    )
    card_md = (
        args.strategy_card.read_text(encoding="utf-8")
        if args.strategy_card is not None
        else None
    )
    diff_md: str | None = None
    if args.strategy_diff is not None:
        base_path, cand_path = args.strategy_diff
        base_summary = json.loads(base_path.read_text(encoding="utf-8"))
        cand_summary = json.loads(cand_path.read_text(encoding="utf-8"))
        diff_md = build_strategy_diff_markdown(
            base_summary,
            cand_summary,
            baseline_name=_summary_display_name(base_summary, base_path.stem),
            candidate_name=_summary_display_name(cand_summary, cand_path.stem),
        )
    md = render_discovery_markdown(
        payload,
        verdicts,
        reference=args.reference,
        strategy_card_md=card_md,
        strategy_diff_md=diff_md,
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    else:
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
