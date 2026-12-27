"""Automated CONTRACT v0.1 compliance auditor (eval/contract_checker.py).

Used by Gemini (`H02+`) to cross-verify Claude's simulator (`sim/env.py`) and
6.3 Astra's mock environment (`rl/mock_env.py`) against `docs/CONTRACT_v0.1.md`
without modifying either AI's code.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from bridge.idle_importer import L2_TURN_SUMMARY_FIELDS, validate_no_forbidden_keys
from bridge.l2_calibrator import STATUS_FAIL, STATUS_PASS

EXPECTED_OBS_SPEC: dict[str, tuple[tuple[int, ...], np.dtype]] = {
    "global": ((32,), np.dtype(np.float32)),
    "local_map": ((17, 17, 14), np.dtype(np.float32)),
    "cities": ((8, 16), np.dtype(np.float32)),
    "cities_mask": ((8,), np.dtype(np.bool_)),
    "units": ((24, 16), np.dtype(np.float32)),
    "units_mask": ((24,), np.dtype(np.bool_)),
    "tech_civic": ((32,), np.dtype(np.float32)),
    "action_mask": ((96,), np.dtype(np.bool_)),
}

REQUIRED_EPISODE_METRIC_KEYS: frozenset[str] = frozenset(
    {
        "survived",
        "ended_turn",
        "cities_count",
        "total_pop",
        "cumulative_science",
        "cumulative_culture",
        "cumulative_production",
        "cumulative_gold",
        "military_strength",
        "units_lost",
        "enemies_killed",
        "camps_cleared",
        "era_score",
        "golden_age_achieved",
        "dark_age_triggered",
        "captured_enemy_cities",
    }
)


@dataclass(frozen=True)
class ContractCheckItem:
    name: str
    status: str
    detail: str


@dataclass
class ContractAuditReport:
    target_name: str
    checks: list[ContractCheckItem] = field(default_factory=list)
    steps_tested: int = 0

    @property
    def overall_status(self) -> str:
        return (
            STATUS_FAIL
            if any(c.status == STATUS_FAIL for c in self.checks)
            else STATUS_PASS
        )

    def to_markdown(self) -> str:
        lines = [
            f"# CONTRACT v0.1 Compliance Audit — `{self.target_name}`",
            "",
            f"- **종합 판정**: {self.overall_status}",
            f"- **검증 스텝 수**: {self.steps_tested}",
            "",
            "| 검사 항목 | 판정 | 상세 |",
            "|---|---|---|",
        ]
        for c in self.checks:
            lines.append(f"| {c.name} | {c.status} | {c.detail} |")
        return "\n".join(lines) + "\n"


def validate_observation(
    obs: Mapping[str, np.ndarray],
    *,
    expect_non_empty_mask: bool = True,
    contract_version: str = "0.1",
    cities_columns: int = 16,
    units_columns: int = 16,
) -> list[str]:
    """Return a list of violation messages (empty list means 100% compliant)."""
    errors: list[str] = []
    if not isinstance(obs, Mapping):
        return [f"obs must be a Mapping, got {type(obs).__name__}"]

    if cities_columns not in (16, 20):
        return [f"Unsupported cities_columns={cities_columns!r} (expected 16 or 20)"]
    if units_columns not in (16, 18):
        return [f"Unsupported units_columns={units_columns!r} (expected 16 or 18)"]
    expected_spec = dict(EXPECTED_OBS_SPEC)
    expected_spec["cities"] = ((8, cities_columns), np.dtype(np.float32))
    expected_spec["units"] = ((24, units_columns), np.dtype(np.float32))

    missing = set(expected_spec) - set(obs)
    if missing:
        errors.append(f"Missing obs keys: {sorted(missing)}")
        return errors

    for key, (exp_shape, exp_dtype) in expected_spec.items():
        arr = obs[key]
        if not isinstance(arr, np.ndarray):
            errors.append(f"obs['{key}'] must be np.ndarray, got {type(arr).__name__}")
            continue
        if arr.shape != exp_shape:
            errors.append(f"obs['{key}'] shape {arr.shape} != expected {exp_shape}")
        if arr.dtype != exp_dtype:
            errors.append(f"obs['{key}'] dtype {arr.dtype} != expected {exp_dtype}")
        if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
            errors.append(f"obs['{key}'] contains NaN or Inf")

    if errors:
        return errors

    # Fog of War invariant: unexplored tiles (ch 0 == 0) must have ch 1..13 strictly 0.0
    local_map = obs["local_map"]
    unexplored = local_map[:, :, 0] < 0.5
    if np.any(unexplored):
        hidden_channels = local_map[unexplored, 1:]
        if np.any(np.abs(hidden_channels) > 1e-6):
            errors.append(
                "Fog of War leak: unexplored local_map tiles contain non-zero values in channels 1..13"
            )

    # Fog of War invariant: foreign cities never expose private cols 16..18 (loyalty/amenity)
    if cities_columns == 20:
        cities = obs["cities"]
        cmask = obs["cities_mask"]
        foreign = cmask & (cities[:, 1] < 0.5)
        if np.any(foreign) and np.any(np.abs(cities[foreign, 16:19]) > 1e-6):
            errors.append(
                "Fog of War leak: foreign city rows contain non-zero values in columns 16..18"
            )
        own = cmask & (cities[:, 1] >= 0.5)
        if np.any(own) and np.any(np.abs(cities[own, 18]) > 2.0 + 1e-6):
            errors.append(
                "obs['cities'] own amenity_surplus (column 18) outside [-2.0, 2.0]"
            )
        if np.any(own) and (
            np.any(cities[own, 19] < -1e-6) or np.any(cities[own, 19] > 2.0 + 1e-6)
        ):
            errors.append(
                "obs['cities'] own war_weariness (column 19) outside [0.0, 2.0]"
            )

    # Fog of War & diplomacy invariants for opt-in 18-column units (CONTRACT v0.7)
    if units_columns == 18:
        units = obs["units"]
        umask = obs["units_mask"]
        if np.any(~umask) and np.any(np.abs(units[~umask, 16:18]) > 1e-6):
            errors.append(
                "obs['units'] padding rows contain non-zero values in columns 16..17"
            )
        if np.any(umask):
            cs_vals = units[umask, 16]
            valid_cs = (np.abs(cs_vals) <= 1e-6) | (np.abs(cs_vals - 1.0) <= 1e-6)
            if not np.all(valid_cs):
                errors.append(
                    "obs['units'] is_city_state (column 16) must be 0.0 or 1.0"
                )
            own_or_barb = umask & ((units[:, 1] > 0.5) | (units[:, 1] < -0.75))
            if np.any(own_or_barb) and np.any(np.abs(units[own_or_barb, 16:18]) > 1e-6):
                errors.append(
                    "obs['units'] own/barb rows must have 0.0 in columns 16..17"
                )
            cs_rows = umask & (units[:, 16] > 0.5)
            if np.any(cs_rows) and np.any(np.abs(units[cs_rows, 17]) > 1e-6):
                errors.append(
                    "obs['units'] city-state rows must have 0.0 in diplo (column 17)"
                )
            major_rows = (
                umask
                & (units[:, 1] < -0.25)
                & (units[:, 1] > -0.75)
                & (units[:, 16] < 0.5)
            )
            if np.any(major_rows):
                diplo = units[major_rows, 17]
                valid_diplo = (np.abs(diplo - 1.0) <= 1e-6) | (
                    (diplo >= -2.0 - 1e-6) & (diplo <= 1e-6)
                )
                if not np.all(valid_diplo):
                    errors.append(
                        "obs['units'] major-civ diplo (column 17) must be 1.0 (war) or in [-2.0, 0.0]"
                    )

    # Action mask invariants
    mask = obs["action_mask"]
    if expect_non_empty_mask and not bool(mask.any()):
        errors.append("action_mask has zero legal actions on a non-terminal state")
    if contract_version.startswith("0.1") and bool(mask[92:96].any()):
        errors.append("Reserved action slots 92..95 must be False in CONTRACT v0.1")

    return errors


V02_EXTRA_EPISODE_METRIC_KEYS: frozenset[str] = frozenset(
    {
        "captured_ai_capitals",
        "wars_declared_by_player",
        "legions_trained",
    }
)


def validate_info(
    info: Mapping[str, Any],
    *,
    episode_done: bool = False,
    contract_version: str = "0.1",
) -> list[str]:
    """Validate step/reset `info` dictionary against CONTRACT v0.1 / v0.2."""
    errors: list[str] = []
    try:
        validate_no_forbidden_keys(info, path="info")
    except ValueError as exc:
        errors.append(str(exc))

    for req_key in ("turn", "decision_phase", "turn_ended"):
        if req_key not in info:
            errors.append(f"info missing required key '{req_key}'")

    if info.get("turn_ended"):
        summary = info.get("l2_turn_summary")
        if not isinstance(summary, Mapping):
            errors.append(
                "turn_ended is True but info['l2_turn_summary'] is missing/invalid"
            )
        else:
            missing_l2 = [f for f in L2_TURN_SUMMARY_FIELDS if f not in summary]
            if missing_l2:
                errors.append(f"l2_turn_summary missing fields: {missing_l2}")

    if episode_done:
        metrics = info.get("episode_metrics")
        if not isinstance(metrics, Mapping):
            errors.append("Episode ended but info['episode_metrics'] is missing")
        else:
            req_keys = set(REQUIRED_EPISODE_METRIC_KEYS)
            if contract_version.startswith(("0.2", "0.3", "0.4", "0.6", "0.7")):
                req_keys |= V02_EXTRA_EPISODE_METRIC_KEYS
            missing_m = sorted(req_keys - set(metrics))
            if missing_m:
                errors.append(f"episode_metrics missing keys: {missing_m}")

        bd = info.get("behavior_descriptor")
        if not isinstance(bd, (list, tuple, np.ndarray)) or len(bd) != 4:
            errors.append(
                "Episode ended but info['behavior_descriptor'] is not length-4"
            )
        else:
            for idx, val in enumerate(bd):
                fval = float(val)
                if not np.isfinite(fval) or not (0.0 <= fval <= 1.0):
                    errors.append(
                        f"behavior_descriptor[{idx}]={fval} outside [0.0, 1.0]"
                    )

    return errors


def verify_env_contract(
    env_factory: Callable[[], Any],
    *,
    target_name: str = "Civ6EraEnv",
    seed: int = 42,
    max_steps: int = 500,
    contract_version: str = "0.1",
    cities_columns: int = 16,
    units_columns: int = 16,
) -> ContractAuditReport:
    """Run full L1 CONTRACT v0.1..v0.7 compliance checks against an environment factory."""
    report = ContractAuditReport(target_name=target_name)
    rng = np.random.default_rng(seed)

    env1 = env_factory()
    obs, info = env1.reset(seed=seed)

    obs_errors: list[str] = validate_observation(
        obs,
        expect_non_empty_mask=True,
        contract_version=contract_version,
        cities_columns=cities_columns,
        units_columns=units_columns,
    )
    info_errors: list[str] = validate_info(
        info, episode_done=False, contract_version=contract_version
    )
    actions_taken: list[int] = []
    snapshot_before_mid: dict[str, Any] | None = None
    hash_before_mid: str | None = None
    mid_step_idx = 5

    terminated = False
    truncated = False
    steps = 0

    # Illegal action check on initial state
    illegal_indices = np.flatnonzero(~obs["action_mask"])
    if len(illegal_indices) > 0:
        illegal_act = int(illegal_indices[0])
        try:
            env1.step(illegal_act)
            report.checks.append(
                ContractCheckItem(
                    name="불법 행동 ValueError 차단",
                    status=STATUS_FAIL,
                    detail=f"불법 행동 {illegal_act} 입력 시 ValueError 미발생",
                )
            )
        except ValueError:
            report.checks.append(
                ContractCheckItem(
                    name="불법 행동 ValueError 차단",
                    status=STATUS_PASS,
                    detail=f"불법 행동 {illegal_act} 입력 시 정상적으로 ValueError 발생",
                )
            )
        # Re-reset cleanly after probing illegal action
        obs, info = env1.reset(seed=seed)
    else:
        report.checks.append(
            ContractCheckItem(
                name="불법 행동 ValueError 차단",
                status=STATUS_FAIL,
                detail="초기 action_mask에 False 슬롯이 없어 검증 불가 (예약 슬롯 92..95 위반 의심)",
            )
        )

    while not (terminated or truncated) and steps < max_steps:
        if steps == mid_step_idx and hasattr(env1, "export_snapshot"):
            snapshot_before_mid = env1.export_snapshot()
            hash_before_mid = env1.state_hash()

        legal = np.flatnonzero(obs["action_mask"])
        action = int(rng.choice(legal))
        actions_taken.append(action)
        obs, reward, terminated, truncated, info = env1.step(action)
        steps += 1

        if not np.isfinite(float(reward)):
            obs_errors.append(f"Step {steps}: non-finite reward {reward!r}")

        done = bool(terminated or truncated)
        obs_errors.extend(
            validate_observation(
                obs,
                expect_non_empty_mask=not done,
                contract_version=contract_version,
                cities_columns=cities_columns,
                units_columns=units_columns,
            )
        )
        info_errors.extend(
            validate_info(info, episode_done=done, contract_version=contract_version)
        )
        if len(obs_errors) > 5 or len(info_errors) > 5:
            break

    report.steps_tested = steps
    hash_run1 = env1.state_hash() if hasattr(env1, "state_hash") else None

    report.checks.append(
        ContractCheckItem(
            name="관측 스키마·FoW·마스크 무결성",
            status=STATUS_PASS if not obs_errors else STATUS_FAIL,
            detail="위반 0건" if not obs_errors else "; ".join(obs_errors[:3]),
        )
    )
    report.checks.append(
        ContractCheckItem(
            name="info·L2요약·BD·비공개키 차단",
            status=STATUS_PASS if not info_errors else STATUS_FAIL,
            detail="위반 0건" if not info_errors else "; ".join(info_errors[:3]),
        )
    )

    # Determinism check: replay exact same seed + action list
    env2 = env_factory()
    env2.reset(seed=seed)
    for act in actions_taken:
        env2.step(act)
    hash_run2 = env2.state_hash() if hasattr(env2, "state_hash") else None
    det_ok = hash_run1 is not None and hash_run1 == hash_run2
    report.checks.append(
        ContractCheckItem(
            name="결정론적 시드 재현성 (state_hash)",
            status=STATUS_PASS if det_ok else STATUS_FAIL,
            detail=(
                f"2회 실행 해시 일치 ({hash_run1[:12]}...)"
                if det_ok
                else f"해시 불일치: run1={hash_run1}, run2={hash_run2}"
            ),
        )
    )

    # Snapshot roundtrip check
    if snapshot_before_mid is not None and hash_before_mid is not None:
        env3 = env_factory()
        env3.reset(seed=seed + 999, options={"snapshot": snapshot_before_mid})
        restored_hash = env3.state_hash()
        snap_ok = restored_hash == hash_before_mid
        report.checks.append(
            ContractCheckItem(
                name="스냅샷 저장/복원 정합성",
                status=STATUS_PASS if snap_ok else STATUS_FAIL,
                detail=(
                    f"복원 해시 일치 ({restored_hash[:12]}...)"
                    if snap_ok
                    else f"복원 해시 불일치: orig={hash_before_mid}, restored={restored_hash}"
                ),
            )
        )

    return report
