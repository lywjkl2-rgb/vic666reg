"""L2 Sim-to-Real Calibration Harness (bridge/l2_calibrator.py).

Compares simulator `l2_turn_summary` trajectories against real `vic666idle`
game observation summaries to detect rule bugs before large-scale RL training.

Uses the five standardized judgment labels from `AGENTS.md`:
- ✅ 통과
- ❌ 실패
- ⚠️ 확인 필요
- ⬜ 미관측
- 🔄 의도된 변경
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from bridge.idle_importer import L2_TURN_SUMMARY_FIELDS, normalize_turn_summaries

STATUS_PASS = "✅ 통과"
STATUS_FAIL = "❌ 실패"
STATUS_CHECK = "⚠️ 확인 필요"
STATUS_UNOBSERVED = "⬜ 미관측"
STATUS_INTENDED = "🔄 의도된 변경"

NON_NEGATIVE_FIELDS: frozenset[str] = frozenset(
    {
        "cities_count",
        "total_pop",
        "gold",
        "science_pt",
        "culture_pt",
        "faith",
        "faith_pt",
        "era_score",
        "explored_tiles",
        "known_civs",
        "known_city_states",
        "barb_camps_seen",
        "techs_completed",
        "civics_completed",
        "military_strength",
    }
)


@dataclass(frozen=True)
class MetricTolerance:
    """Pass/check MAE thresholds for a single L2 metric on Online/Deity/Rome."""

    pass_mae: float
    check_mae: float


DEFAULT_STAGE1_TOLERANCES: dict[str, MetricTolerance] = {
    "cities_count": MetricTolerance(pass_mae=0.5, check_mae=1.0),
    "total_pop": MetricTolerance(pass_mae=1.0, check_mae=2.5),
    "gold": MetricTolerance(pass_mae=25.0, check_mae=60.0),
    "gold_pt": MetricTolerance(pass_mae=3.0, check_mae=7.0),
    "science_pt": MetricTolerance(pass_mae=1.5, check_mae=3.5),
    "culture_pt": MetricTolerance(pass_mae=1.5, check_mae=3.5),
    "faith": MetricTolerance(pass_mae=10.0, check_mae=25.0),
    "faith_pt": MetricTolerance(pass_mae=1.5, check_mae=4.0),
    "era_score": MetricTolerance(pass_mae=4.0, check_mae=8.0),
    "explored_tiles": MetricTolerance(pass_mae=20.0, check_mae=45.0),
    "known_civs": MetricTolerance(pass_mae=1.0, check_mae=2.0),
    "known_city_states": MetricTolerance(pass_mae=1.5, check_mae=3.0),
    "barb_camps_seen": MetricTolerance(pass_mae=1.0, check_mae=2.0),
    "techs_completed": MetricTolerance(pass_mae=1.0, check_mae=2.0),
    "civics_completed": MetricTolerance(pass_mae=1.0, check_mae=2.0),
    "military_strength": MetricTolerance(pass_mae=25.0, check_mae=60.0),
}


@dataclass(frozen=True)
class MetricCalibrationResult:
    metric: str
    n_observed: int
    mae: float | None
    max_abs_err: float | None
    mean_signed_bias: float | None
    status: str
    note: str = ""


@dataclass(frozen=True)
class InvariantCheckResult:
    name: str
    status: str
    detail: str


@dataclass
class L2CalibrationReport:
    aligned_turns: list[int]
    metrics: list[MetricCalibrationResult]
    invariants: list[InvariantCheckResult] = field(default_factory=list)
    overall_status: str = STATUS_CHECK

    def to_dict(self) -> dict[str, Any]:
        return {
            "aligned_turns": self.aligned_turns,
            "overall_status": self.overall_status,
            "metrics": [
                {
                    "metric": m.metric,
                    "n_observed": m.n_observed,
                    "mae": m.mae,
                    "max_abs_err": m.max_abs_err,
                    "mean_signed_bias": m.mean_signed_bias,
                    "status": m.status,
                    "note": m.note,
                }
                for m in self.metrics
            ],
            "invariants": [
                {"name": inv.name, "status": inv.status, "detail": inv.detail}
                for inv in self.invariants
            ],
        }

    def to_markdown(self) -> str:
        lines = [
            "# L2 Sim-to-Real Calibration Report",
            "",
            f"- **정렬된 비교 턴 수**: {len(self.aligned_turns)}"
            + (
                f" (`T{self.aligned_turns[0]}..T{self.aligned_turns[-1]}`)"
                if self.aligned_turns
                else " (없음)"
            ),
            f"- **종합 판정**: {self.overall_status}",
            "",
            "## 1. 지표별 오차 대조",
            "",
            "| 지표 | 관측 턴 수 | MAE | 최대 절대 오차 | 평균 편향(Sim-Real) | 판정 | 비고 |",
            "|---|---:|---:|---:|---:|---|---|",
        ]
        for m in self.metrics:
            mae_s = f"{m.mae:.2f}" if m.mae is not None else "-"
            max_s = f"{m.max_abs_err:.2f}" if m.max_abs_err is not None else "-"
            bias_s = f"{m.mean_signed_bias:+.2f}" if m.mean_signed_bias is not None else "-"
            lines.append(
                f"| `{m.metric}` | {m.n_observed} | {mae_s} | {max_s} | {bias_s} | {m.status} | {m.note} |"
            )

        lines.extend(
            [
                "",
                "## 2. 규칙 불변식 검사",
                "",
                "| 검사 항목 | 판정 | 상세 |",
                "|---|---|---|",
            ]
        )
        for inv in self.invariants:
            lines.append(f"| {inv.name} | {inv.status} | {inv.detail} |")
        return "\n".join(lines) + "\n"


def _check_sim_invariants(
    sim_records: Sequence[Mapping[str, Any]],
    *,
    check_rome_monument: bool,
) -> list[InvariantCheckResult]:
    results: list[InvariantCheckResult] = []

    # 1) Non-negative numeric fields
    neg_violations: list[str] = []
    for rec in sim_records:
        turn = rec["turn"]
        for key in NON_NEGATIVE_FIELDS:
            val = rec.get(key)
            if val is not None and val < 0:
                neg_violations.append(f"T{turn}:{key}={val}")
    if neg_violations:
        results.append(
            InvariantCheckResult(
                name="시뮬레이터 비음수 자원/지표 불변식",
                status=STATUS_FAIL,
                detail="음수 값 검출: " + ", ".join(neg_violations[:5]),
            )
        )
    else:
        results.append(
            InvariantCheckResult(
                name="시뮬레이터 비음수 자원/지표 불변식",
                status=STATUS_PASS,
                detail="검사 대상 전 턴 음수 위반 0건",
            )
        )

    # 2) Rome (Trajan) free Monument sanity check:
    # Once cities_count >= 1, Trajan's Column gives a free Monument (+2 Culture/city)
    # on top of palace/population culture, so culture_pt >= 2.0 * cities_count.
    if check_rome_monument:
        monument_checked = 0
        monument_violations: list[str] = []
        for rec in sim_records:
            cities = rec.get("cities_count")
            cul = rec.get("culture_pt")
            if cities is not None and cities >= 1 and cul is not None:
                monument_checked += 1
                expected_floor = 2.0 * cities
                if cul + 1e-6 < expected_floor:
                    monument_violations.append(
                        f"T{rec['turn']}(cities={cities}, culture_pt={cul:.2f} < {expected_floor:.2f})"
                    )
        if monument_checked == 0:
            results.append(
                InvariantCheckResult(
                    name="로마(트라야누스) 무료 기념비 문화 하한 검증",
                    status=STATUS_UNOBSERVED,
                    detail="도시 보유 상태의 culture_pt 관측 없음",
                )
            )
        elif monument_violations:
            results.append(
                InvariantCheckResult(
                    name="로마(트라야누스) 무료 기념비 문화 하한 검증",
                    status=STATUS_FAIL,
                    detail="기념비 +2 문화 누락 의심: " + ", ".join(monument_violations[:5]),
                )
            )
        else:
            results.append(
                InvariantCheckResult(
                    name="로마(트라야누스) 무료 기념비 문화 하한 검증",
                    status=STATUS_PASS,
                    detail=f"{monument_checked}개 턴 모두 culture_pt >= 2.0 * cities_count 충족",
                )
            )

    return results


def calibrate_trajectories(
    sim_summaries: Sequence[Mapping[str, Any]],
    real_summaries: Sequence[Mapping[str, Any]],
    *,
    tolerances: Mapping[str, MetricTolerance] | None = None,
    intended_changes: Mapping[str, str] | None = None,
    check_rome_monument: bool = True,
) -> L2CalibrationReport:
    """Compare simulator vs real vic666idle turn summaries and produce L2 report."""
    sim_norm = normalize_turn_summaries(sim_summaries)
    real_norm = normalize_turn_summaries(real_summaries)
    tol_map = dict(DEFAULT_STAGE1_TOLERANCES)
    if tolerances:
        tol_map.update(tolerances)
    intended_map = dict(intended_changes or {})

    sim_by_turn = {r["turn"]: r for r in sim_norm}
    real_by_turn = {r["turn"]: r for r in real_norm}
    aligned_turns = sorted(set(sim_by_turn) & set(real_by_turn))

    metric_results: list[MetricCalibrationResult] = []
    for metric in L2_TURN_SUMMARY_FIELDS:
        if metric == "turn":
            continue
        diffs: list[float] = []
        for t in aligned_turns:
            s_val = sim_by_turn[t].get(metric)
            r_val = real_by_turn[t].get(metric)
            if s_val is not None and r_val is not None:
                diffs.append(float(s_val) - float(r_val))

        if not diffs:
            metric_results.append(
                MetricCalibrationResult(
                    metric=metric,
                    n_observed=0,
                    mae=None,
                    max_abs_err=None,
                    mean_signed_bias=None,
                    status=STATUS_UNOBSERVED,
                    note="정렬 턴 내 동시 관측값 없음",
                )
            )
            continue

        abs_diffs = [abs(d) for d in diffs]
        mae = sum(abs_diffs) / len(abs_diffs)
        max_abs = max(abs_diffs)
        bias = sum(diffs) / len(diffs)
        tol = tol_map.get(metric, MetricTolerance(pass_mae=1.0, check_mae=2.0))

        if metric in intended_map:
            status = STATUS_INTENDED
            note = intended_map[metric]
        elif mae <= tol.pass_mae:
            status = STATUS_PASS
            note = f"허용 MAE <= {tol.pass_mae}"
        elif mae <= tol.check_mae:
            status = STATUS_CHECK
            note = f"경계 구간 ({tol.pass_mae} < MAE <= {tol.check_mae})"
        else:
            status = STATUS_FAIL
            note = f"허용치 초과 (MAE > {tol.check_mae})"

        metric_results.append(
            MetricCalibrationResult(
                metric=metric,
                n_observed=len(diffs),
                mae=mae,
                max_abs_err=max_abs,
                mean_signed_bias=bias,
                status=status,
                note=note,
            )
        )

    invariants = _check_sim_invariants(sim_norm, check_rome_monument=check_rome_monument)

    all_statuses = [m.status for m in metric_results] + [i.status for i in invariants]
    observed_metrics = [m for m in metric_results if m.n_observed > 0]
    if STATUS_FAIL in all_statuses:
        overall = STATUS_FAIL
    elif not observed_metrics:
        overall = STATUS_UNOBSERVED
    elif STATUS_CHECK in all_statuses:
        overall = STATUS_CHECK
    else:
        overall = STATUS_PASS

    return L2CalibrationReport(
        aligned_turns=aligned_turns,
        metrics=metric_results,
        invariants=invariants,
        overall_status=overall,
    )
