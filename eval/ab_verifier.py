"""Statistical A/B Verification & Human-Bias Audit (eval/ab_verifier.py).

Provides paired unseen-seed hypothesis testing (paired bootstrap 95% CI,
Wilson win-rate intervals, paired sign-flip permutation p-value, and 4D
behavior-descriptor divergence) plus anti-bias auditing of rewards and masks.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from bridge.l2_calibrator import STATUS_CHECK, STATUS_FAIL, STATUS_PASS


@dataclass(frozen=True)
class EpisodeOutcome:
    """Single-seed evaluation record for one policy."""

    seed: int
    won: bool
    score: float
    failed_runtime: bool = False
    behavior_descriptor: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class ABComparisonReport:
    candidate_name: str
    baseline_name: str
    n_paired_seeds: int
    candidate_win_rate: float
    candidate_win_ci95: tuple[float, float]
    baseline_win_rate: float
    baseline_win_ci95: tuple[float, float]
    win_rate_diff: float
    win_rate_diff_ci95: tuple[float, float]
    score_diff_mean: float
    score_diff_ci95: tuple[float, float]
    score_p_value: float
    candidate_failure_rate: float
    baseline_failure_rate: float
    bd_mean_distance: float | None
    status: str
    metadata: dict[str, Any] = field(default_factory=dict)
    win_rate_p_value: float | None = None

    def to_markdown(self) -> str:
        c_lo, c_hi = self.candidate_win_ci95
        b_lo, b_hi = self.baseline_win_ci95
        d_lo, d_hi = self.win_rate_diff_ci95
        s_lo, s_hi = self.score_diff_ci95
        bd_str = (
            f"{self.bd_mean_distance:.3f}"
            if self.bd_mean_distance is not None
            else "미관측"
        )

        lines = [
            f"# A/B 전략 통계 검증 보고서 — `{self.candidate_name}` vs `{self.baseline_name}`",
            "",
            "| 항목 | 결과 |",
            "|---|---|",
            f"| 후보 전략 | `{self.candidate_name}` |",
            f"| 대조 기준선 | `{self.baseline_name}` |",
            f"| 동일 미학습 시드 표본 수 | {self.n_paired_seeds}판 |",
            f"| 기준선 승률 (95% Wilson CI) | {self.baseline_win_rate * 100:.1f}% ({b_lo * 100:.1f}% ~ {b_hi * 100:.1f}%) |",
            f"| 후보 전략 승률 (95% Wilson CI) | {self.candidate_win_rate * 100:.1f}% ({c_lo * 100:.1f}% ~ {c_hi * 100:.1f}%) |",
            f"| 승률 차이 (후보 - 기준선, 95% CI) | {self.win_rate_diff * 100:+.1f}%p ({d_lo * 100:+.1f}%p ~ {d_hi * 100:+.1f}%p) |",
            *(
                [f"| 승률 쌍대 순열 검정 p-value | {self.win_rate_p_value:.4f} |"]
                if self.win_rate_p_value is not None
                else []
            ),
            f"| 점수(피트니스) 평균 차이 (95% Bootstrap CI) | {self.score_diff_mean:+.3f} ({s_lo:+.3f} ~ {s_hi:+.3f}) |",
            f"| 점수(피트니스) 쌍대 순열 검정 p-value | {self.score_p_value:.4f} |",
            f"| 실행 실패율 (후보 / 기준선) | {self.candidate_failure_rate * 100:.2f}% / {self.baseline_failure_rate * 100:.2f}% |",
            f"| 행동 특성(BD) L2 이격도 | {bd_str} |",
            f"| 종합 판정 | {self.status} |",
        ]
        for k, v in self.metadata.items():
            lines.append(f"| {k} | {v} |")
        return "\n".join(lines) + "\n"


def wilson_interval(
    wins: int, n: int, z: float = 1.959963984540054
) -> tuple[float, float]:
    """Compute exact Wilson score confidence interval for a binomial proportion."""
    if n <= 0:
        return (0.0, 0.0)
    p = wins / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def paired_bootstrap_ci(
    values_a: Sequence[float],
    values_b: Sequence[float],
    *,
    n_resamples: int = 5000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, tuple[float, float], float]:
    """Compute mean(A - B), percentile bootstrap CI, and two-sided sign-flip p-value."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise ValueError(
            "values_a and values_b must be non-empty 1D sequences of equal length"
        )

    diffs = a - b
    observed_mean = float(np.mean(diffs))
    rng = np.random.default_rng(seed)

    # Paired bootstrap CI
    indices = rng.integers(0, diffs.size, size=(n_resamples, diffs.size))
    boot_means = np.mean(diffs[indices], axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))

    # Two-sided paired sign-flip permutation test
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_resamples, diffs.size))
    perm_means = np.mean(signs * diffs[None, :], axis=1)
    extreme = int(np.sum(np.abs(perm_means) >= abs(observed_mean) - 1e-12))
    p_value = (extreme + 1.0) / (n_resamples + 1.0)
    return observed_mean, (lo, hi), float(p_value)


def compare_strategies(
    candidate_name: str,
    candidate_outcomes: Sequence[EpisodeOutcome],
    baseline_name: str,
    baseline_outcomes: Sequence[EpisodeOutcome],
    *,
    n_resamples: int = 5000,
    min_seeds_for_pass: int = 30,
    alpha: float = 0.05,
    seed: int = 0,
    metadata: Mapping[str, Any] | None = None,
) -> ABComparisonReport:
    """Align candidate vs baseline outcomes on identical unseen seeds and test significance."""
    cand_map = {o.seed: o for o in candidate_outcomes}
    base_map = {o.seed: o for o in baseline_outcomes}
    shared_seeds = sorted(set(cand_map) & set(base_map))
    if not shared_seeds:
        raise ValueError("No overlapping seeds between candidate and baseline outcomes")

    c_list = [cand_map[s] for s in shared_seeds]
    b_list = [base_map[s] for s in shared_seeds]
    n = len(shared_seeds)

    c_wins = sum(1 for o in c_list if o.won and not o.failed_runtime)
    b_wins = sum(1 for o in b_list if o.won and not o.failed_runtime)
    c_wr = c_wins / n
    b_wr = b_wins / n

    c_wr_arr = [1.0 if (o.won and not o.failed_runtime) else 0.0 for o in c_list]
    b_wr_arr = [1.0 if (o.won and not o.failed_runtime) else 0.0 for o in b_list]
    wr_diff, wr_diff_ci, wr_p_val = paired_bootstrap_ci(
        c_wr_arr, b_wr_arr, n_resamples=n_resamples, alpha=alpha, seed=seed
    )

    c_scores = [o.score for o in c_list]
    b_scores = [o.score for o in b_list]
    score_diff, score_ci, p_val = paired_bootstrap_ci(
        c_scores, b_scores, n_resamples=n_resamples, alpha=alpha, seed=seed + 1
    )

    c_fail_rate = sum(1 for o in c_list if o.failed_runtime) / n
    b_fail_rate = sum(1 for o in b_list if o.failed_runtime) / n

    bd_pairs = [
        (
            np.asarray(c.behavior_descriptor, dtype=np.float64),
            np.asarray(b.behavior_descriptor, dtype=np.float64),
        )
        for c, b in zip(c_list, b_list)
        if c.behavior_descriptor is not None and b.behavior_descriptor is not None
    ]
    bd_dist: float | None = None
    if bd_pairs:
        bd_dist = float(np.mean([np.linalg.norm(ca - cb) for ca, cb in bd_pairs]))

    # Conservative scientific status decision (single source of truth for discovery_report too)
    if c_fail_rate > 0.05:
        status = STATUS_FAIL
    elif n < min_seeds_for_pass:
        status = STATUS_CHECK
    elif score_ci[0] > 0.0 and p_val < alpha:
        status = STATUS_PASS
    elif score_ci[1] < 0.0 and p_val < alpha:
        status = STATUS_FAIL
    else:
        status = STATUS_CHECK

    return ABComparisonReport(
        candidate_name=candidate_name,
        baseline_name=baseline_name,
        n_paired_seeds=n,
        candidate_win_rate=c_wr,
        candidate_win_ci95=wilson_interval(c_wins, n),
        baseline_win_rate=b_wr,
        baseline_win_ci95=wilson_interval(b_wins, n),
        win_rate_diff=wr_diff,
        win_rate_diff_ci95=wr_diff_ci,
        score_diff_mean=score_diff,
        score_diff_ci95=score_ci,
        score_p_value=p_val,
        candidate_failure_rate=c_fail_rate,
        baseline_failure_rate=b_fail_rate,
        bd_mean_distance=bd_dist,
        status=status,
        metadata=dict(metadata or {}),
        win_rate_p_value=wr_p_val,
    )


@dataclass(frozen=True)
class BiasAuditResult:
    status: str
    findings: list[str]


def audit_anti_bias(
    intermediate_rewards: Sequence[float],
    *,
    reward_mode: str,
    t1_settler_mask: np.ndarray | None = None,
    builder_on_forest_mask: np.ndarray | None = None,
) -> BiasAuditResult:
    """Audit reward trajectories and masks for accidental human-strategy bias.

    Checks:
    1. In `sparse` or `stage1_neutral_end` mode, intermediate (non-terminal)
       rewards must all be strictly 0.0 (no hardcoded build-order shaping).
    2. On Turn 1 with a Settler, both settling (25) and moving (at least one of
       1..6) should be legal unless terrain physically blocks movement.
    3. When a Builder stands on an improvable Woods tile, both Improve (26) and
       Chop (27) should be independently selectable (if tech unlocked).
    """
    findings: list[str] = []

    if reward_mode in ("sparse", "stage1_neutral_end"):
        nonzero = [r for r in intermediate_rewards if abs(float(r)) > 1e-9]
        if nonzero:
            findings.append(
                f"보상 편향 위험: reward_mode='{reward_mode}'에서 비종료 스텝 보상 0 아님 ({len(nonzero)}건)"
            )

    if t1_settler_mask is not None:
        m = np.asarray(t1_settler_mask, dtype=bool)
        if m.shape == (96,) and bool(m[25]) and not bool(m[1:7].any()):
            findings.append(
                "행동 편향 의심: 1턴 개척자 정착(25)만 허용되고 이동(1..6)이 전면 차단됨"
            )

    if builder_on_forest_mask is not None:
        m = np.asarray(builder_on_forest_mask, dtype=bool)
        if m.shape == (96,) and bool(m[26]) and not bool(m[27]):
            findings.append(
                "행동 편향 의심: 건설자 숲 타일에서 시설 건설(26)만 열리고 벌목(27)이 차단됨"
            )

    status = STATUS_FAIL if findings else STATUS_PASS
    return BiasAuditResult(status=status, findings=findings)
