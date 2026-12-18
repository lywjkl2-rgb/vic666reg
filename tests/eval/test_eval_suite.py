"""L1 unit tests for eval.contract_checker and eval.ab_verifier."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import pytest

from bridge.l2_calibrator import STATUS_CHECK, STATUS_FAIL, STATUS_PASS
from eval.ab_verifier import (
    EpisodeOutcome,
    audit_anti_bias,
    compare_strategies,
    paired_bootstrap_ci,
    wilson_interval,
)
from eval.contract_checker import (
    validate_observation,
    verify_env_contract,
)


class _CompliantStubEnv:
    """Minimal CONTRACT v0.1 compliant test double for verifying contract_checker."""

    def __init__(self, *, leak_fow: bool = False, non_deterministic: bool = False) -> None:
        self.leak_fow = leak_fow
        self.non_deterministic = non_deterministic
        self._turn = 1
        self._step_in_turn = 0
        self._gold = 0.0
        self._rng = np.random.default_rng(0)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        if options and options.get("snapshot") is not None:
            snap = options["snapshot"]
            self._turn = int(snap["turn"])
            self._step_in_turn = int(snap["step_in_turn"])
            self._gold = float(snap["gold"])
            self._rng = np.random.default_rng(int(snap["rng_seed"]))
        else:
            s = int(seed or 0)
            if self.non_deterministic:
                s = int(np.random.SeedSequence().entropy % (2**31))
            self._rng = np.random.default_rng(s)
            self._turn = 1
            self._step_in_turn = 0
            self._gold = 0.0
        return self._obs(), self._info(turn_ended=False, done=False)

    def step(
        self, action: int
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        obs_now = self._obs()
        if not (0 <= action < 96) or not bool(obs_now["action_mask"][action]):
            raise ValueError(f"Illegal action: {action}")
        self._gold += float(action % 5) + float(self._rng.integers(0, 3))
        self._step_in_turn += 1
        turn_ended = self._step_in_turn >= 2
        if turn_ended:
            self._turn += 1
            self._step_in_turn = 0
        truncated = self._turn > 4
        return (
            self._obs(),
            0.0,
            False,
            truncated,
            self._info(turn_ended=turn_ended, done=truncated),
        )

    def export_snapshot(self) -> dict[str, Any]:
        return {
            "turn": self._turn,
            "step_in_turn": self._step_in_turn,
            "gold": self._gold,
            "rng_seed": 12345,
        }

    def state_hash(self) -> str:
        payload = json.dumps(
            {"turn": self._turn, "step": self._step_in_turn, "gold": self._gold},
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def _obs(self) -> dict[str, np.ndarray]:
        g = np.zeros((32,), dtype=np.float32)
        g[0] = self._turn / 30.0
        g[11 + (4 if self._step_in_turn == 0 else 5)] = 1.0
        lmap = np.zeros((17, 17, 14), dtype=np.float32)
        lmap[7:10, 7:10, 0] = 1.0  # explored
        lmap[8, 8, 1] = 1.0        # visible
        if self.leak_fow:
            lmap[0, 0, 13] = 1.0   # barb camp leaked on unexplored tile!
        mask = np.zeros((96,), dtype=np.bool_)
        mask[0] = True
        mask[1:4] = True
        return {
            "global": g,
            "local_map": lmap,
            "cities": np.zeros((8, 16), dtype=np.float32),
            "cities_mask": np.zeros((8,), dtype=np.bool_),
            "units": np.zeros((24, 16), dtype=np.float32),
            "units_mask": np.zeros((24,), dtype=np.bool_),
            "tech_civic": np.zeros((32,), dtype=np.float32),
            "action_mask": mask,
        }

    def _info(self, *, turn_ended: bool, done: bool) -> dict[str, Any]:
        l2 = (
            {
                "turn": self._turn,
                "cities_count": 1,
                "total_pop": 1,
                "gold": self._gold,
                "gold_pt": 5.0,
                "science_pt": 2.5,
                "culture_pt": 2.3,
                "faith": 0.0,
                "faith_pt": 0.0,
                "era_score": 2,
                "explored_tiles": 9,
                "known_civs": 0,
                "known_city_states": 0,
                "barb_camps_seen": 0,
                "techs_completed": 0,
                "civics_completed": 0,
                "military_strength": 20,
            }
            if turn_ended
            else None
        )
        metrics = (
            {
                "survived": True,
                "ended_turn": self._turn,
                "cities_count": 1,
                "total_pop": 2,
                "cumulative_science": 10.0,
                "cumulative_culture": 9.2,
                "cumulative_production": 20.0,
                "cumulative_gold": self._gold,
                "military_strength": 20,
                "units_lost": 0,
                "enemies_killed": 0,
                "camps_cleared": 0,
                "era_score": 4,
                "golden_age_achieved": False,
                "dark_age_triggered": False,
                "captured_enemy_cities": 0,
            }
            if done
            else None
        )
        return {
            "turn": self._turn,
            "decision_phase": 4 if self._step_in_turn == 0 else 5,
            "turn_ended": turn_ended,
            "l2_turn_summary": l2,
            "episode_metrics": metrics,
            "behavior_descriptor": [0.25, 0.5, 0.0, 0.1] if done else None,
        }


def test_contract_checker_passes_compliant_env_and_catches_fow_leak() -> None:
    report = verify_env_contract(lambda: _CompliantStubEnv(), target_name="StubOK", seed=7)
    assert report.overall_status == STATUS_PASS
    assert report.steps_tested > 0
    assert "CONTRACT v0.1 Compliance Audit" in report.to_markdown()

    leaking_env = _CompliantStubEnv(leak_fow=True)
    obs, _ = leaking_env.reset(seed=7)
    errors = validate_observation(obs)
    assert any("Fog of War leak" in e for e in errors)

    report_leak = verify_env_contract(
        lambda: _CompliantStubEnv(leak_fow=True), target_name="StubLeak", seed=7
    )
    assert report_leak.overall_status == STATUS_FAIL


def test_ab_verifier_detects_significant_gain_and_insufficient_samples() -> None:
    lo, hi = wilson_interval(68, 100)
    assert 0.58 < lo < 0.68 < hi < 0.77

    rng = np.random.default_rng(123)
    cand = [
        EpisodeOutcome(
            seed=s,
            won=bool(rng.random() < 0.75),
            score=float(1.2 + rng.normal(0, 0.25)),
            behavior_descriptor=(0.15, 0.85, 0.70, 0.40),
        )
        for s in range(60)
    ]
    base = [
        EpisodeOutcome(
            seed=s,
            won=bool(rng.random() < 0.45),
            score=float(0.6 + rng.normal(0, 0.25)),
            behavior_descriptor=(0.75, 0.35, 0.15, 0.70),
        )
        for s in range(60)
    ]
    rep = compare_strategies("VIC-Zero", cand, "VIC-Classic", base, n_resamples=1000, seed=42)
    assert rep.status == STATUS_PASS
    assert rep.score_diff_mean > 0.4
    assert rep.score_p_value < 0.01
    assert rep.bd_mean_distance is not None and rep.bd_mean_distance > 0.5
    assert "A/B 전략 통계 검증 보고서" in rep.to_markdown()

    # Too few seeds -> STATUS_CHECK even with positive diff
    rep_small = compare_strategies(
        "VIC-Zero", cand[:10], "VIC-Classic", base[:10], n_resamples=500, min_seeds_for_pass=30
    )
    assert rep_small.status == STATUS_CHECK

    # Paired bootstrap sanity check
    mean_d, (ci_lo, ci_hi), pval = paired_bootstrap_ci([2.0] * 20, [1.0] * 20, n_resamples=500)
    assert mean_d == pytest.approx(1.0)
    assert ci_lo == pytest.approx(1.0) and ci_hi == pytest.approx(1.0)
    assert pval < 0.01


def test_audit_anti_bias_flags_shaping_and_forced_settle() -> None:
    mask_ok = np.zeros((96,), dtype=np.bool_)
    mask_ok[25] = True
    mask_ok[1] = True
    mask_builder_ok = np.zeros((96,), dtype=np.bool_)
    mask_builder_ok[26] = True
    mask_builder_ok[27] = True

    res_ok = audit_anti_bias(
        [0.0, 0.0, 0.0],
        reward_mode="sparse",
        t1_settler_mask=mask_ok,
        builder_on_forest_mask=mask_builder_ok,
    )
    assert res_ok.status == STATUS_PASS
    assert not res_ok.findings

    # Violations: non-zero intermediate reward + settler move blocked + chop blocked
    mask_forced_settle = np.zeros((96,), dtype=np.bool_)
    mask_forced_settle[25] = True
    mask_no_chop = np.zeros((96,), dtype=np.bool_)
    mask_no_chop[26] = True

    res_bad = audit_anti_bias(
        [0.0, 0.2, 0.0],
        reward_mode="sparse",
        t1_settler_mask=mask_forced_settle,
        builder_on_forest_mask=mask_no_chop,
    )
    assert res_bad.status == STATUS_FAIL
    assert len(res_bad.findings) == 3
