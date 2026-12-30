"""Unit tests for eval.gh_merge (AGENTS.md §1.3 & §2 ownership, CI checks, ordering, merge)."""

from __future__ import annotations

import subprocess
from unittest import mock

import pytest

from eval import gh_merge


def test_audit_pr_files_enforces_role_ownership_and_blocks_secrets() -> None:
    s_ok = gh_merge.audit_pr_files(
        "S53: Open v0.6 rules in L2 runner",
        [
            "sim/l2_runner.py",
            "data/units.json",
            "tests/sim/test_s53_l2_v06_runner.py",
            "docs/submissions/S53.md",
        ],
    )
    assert s_ok.ok and s_ok.role == "S" and s_ok.task_id == "S53"

    a_ok = gh_merge.audit_pr_files(
        "A53: Add medieval T120 gate",
        ["rl/run_gate.py", "tests/rl/test_a53_gate_t120.py", "docs/submissions/A53.md"],
    )
    assert a_ok.ok and a_ok.role == "A" and a_ok.task_id == "A53"

    h_ok = gh_merge.audit_pr_files(
        "H59: Automate GitHub PR merge and Kaggle runner",
        [
            ".github/workflows/ci.yml",
            "AGENTS.md",
            "README.md",
            "eval/gh_merge.py",
            "tests/eval/test_gh_merge.py",
            "docs/HANDOFF.md",
            "docs/submissions/H59.md",
        ],
    )
    assert h_ok.ok and h_ok.role == "H"

    # Cross-boundary edits must be blocked
    s_cross = gh_merge.audit_pr_files(
        "S53: Touch rl illegally",
        ["sim/env.py", "rl/ppo.py"],
    )
    assert not s_cross.ok
    assert any("outside S* owned" in v for v in s_cross.violations)

    a_cross = gh_merge.audit_pr_files(
        "A53: Touch contract illegally",
        ["rl/run_gate.py", "docs/CONTRACT_v0.6.md"],
    )
    assert not a_cross.ok

    # Forbidden files (AGENTS.md §1.3) must be blocked even in owned directories
    for bad in (
        "eval/best_ppo.pt",
        "docs/kaggle.json",
        "sim/Civ6Debug.sqlite",
        "docs/save.Civ6Save",
        "eval/output.tar.gz",
    ):
        res = gh_merge.audit_pr_files("H59: Bad asset", [bad])
        assert not res.ok, f"expected {bad} to fail"


def test_order_prs_puts_feature_prs_before_h_integration() -> None:
    prs = [
        {"number": 168, "title": "H58: Stage 54 audit"},
        {"number": 170, "title": "A53: Gate T120"},
        {"number": 169, "title": "S53: L2 v0.6"},
    ]
    ordered = gh_merge.order_prs_for_merge(prs)
    assert [p["number"] for p in ordered] == [169, 170, 168]


def test_evaluate_pr_readiness_and_ci_rollup() -> None:
    base_pr = {
        "number": 169,
        "title": "S53: Open v0.6 rules",
        "state": "OPEN",
        "isDraft": False,
        "mergeable": "MERGEABLE",
        "headRefName": "s53-branch",
        "baseRefName": "main",
        "files": [{"path": "sim/l2_runner.py"}, {"path": "docs/submissions/S53.md"}],
        "statusCheckRollup": [
            {"name": "Simulator L1", "status": "COMPLETED", "conclusion": "SUCCESS"}
        ],
    }
    ok, verdict, _ = gh_merge.evaluate_pr_readiness(base_pr, require_ci=True)
    assert ok and verdict == "✅ 통과"

    pending_pr = {
        **base_pr,
        "statusCheckRollup": [
            {"name": "Simulator L1", "status": "IN_PROGRESS", "conclusion": ""}
        ],
    }
    ok_p, verdict_p, _ = gh_merge.evaluate_pr_readiness(pending_pr)
    assert not ok_p and verdict_p == "⚠️ 확인 필요"

    failed_pr = {
        **base_pr,
        "statusCheckRollup": [
            {"name": "Ruff", "status": "COMPLETED", "conclusion": "FAILURE"}
        ],
    }
    ok_f, verdict_f, _ = gh_merge.evaluate_pr_readiness(
        failed_pr, allow_pending_ci=True
    )
    assert not ok_f and verdict_f == "❌ 실패"


def test_cli_check_files_and_dry_run_merge(capsys: pytest.CaptureFixture[str]) -> None:
    assert (
        gh_merge.main(
            [
                "check-files",
                "--title",
                "A53: Add gate_t120",
                "rl/run_gate.py",
                "docs/submissions/A53.md",
            ]
        )
        == 0
    )
    assert (
        gh_merge.main(
            [
                "check-files",
                "--title",
                "A53: Illegal edit",
                "sim/env.py",
            ]
        )
        == 1
    )

    fake_prs = [
        {
            "number": 171,
            "title": "H59: Automation",
            "state": "OPEN",
            "isDraft": False,
            "mergeable": "MERGEABLE",
            "headRefName": "h59",
            "baseRefName": "main",
            "files": [{"path": "eval/gh_merge.py"}],
            "statusCheckRollup": [],
        },
        {
            "number": 169,
            "title": "S53: L2 v0.6",
            "state": "OPEN",
            "isDraft": False,
            "mergeable": "MERGEABLE",
            "headRefName": "s53",
            "baseRefName": "main",
            "files": [{"path": "sim/l2_runner.py"}],
            "statusCheckRollup": [],
        },
    ]
    with (
        mock.patch.object(gh_merge, "fetch_pr_details", return_value=fake_prs),
        mock.patch.object(
            subprocess,
            "run",
            side_effect=AssertionError("subprocess.run must not execute on --dry-run"),
        ),
    ):
        rc = gh_merge.main(["merge", "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert out.index("gh pr merge 169") < out.index("gh pr merge 171")


def test_ship_and_intake_dry_run_enforce_ownership(
    tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    body = tmp_path / "H66.md"
    body.write_text("# H66\n", encoding="utf-8")
    with mock.patch.object(
        subprocess,
        "run",
        side_effect=AssertionError("subprocess.run must not execute on --dry-run"),
    ):
        rc_ok = gh_merge.main(
            [
                "ship",
                "--branch",
                "h66-test",
                "--title",
                "H66: Ship test",
                "--body-file",
                str(body),
                "--merge-pr",
                "195",
                "--merge-pr",
                "196",
                "--sync-checkpoints",
                "b10_t1=runs/b10.pt",
                "--sync-release-tag",
                "ckpt-b10",
                "--kaggle-track",
                "b9",
                "--dry-run",
                "eval/gh_merge.py",
                "docs/HANDOFF.md",
            ]
        )
        assert rc_ok == 0
        rc_bad = gh_merge.main(
            [
                "ship",
                "--branch",
                "h66-test",
                "--title",
                "H66: Bad cross edit",
                "--body-file",
                str(body),
                "--dry-run",
                "sim/env.py",
            ]
        )
        assert rc_bad == 1
        rc_in = gh_merge.main(
            [
                "intake",
                "--kaggle-track",
                "b9",
                "--pull-complete",
                "--fetch",
                "--dry-run",
            ]
        )
        assert rc_in == 0
    out = capsys.readouterr().out
    assert "[DRY-RUN] ship H66" in out
    assert "[DRY-RUN] intake:" in out


def test_p03_require_ci_blocks_missing_checks_and_waits_until_registered() -> None:
    """P0-3 (H75): Empty CI rollup is blocked under require_ci=True, and wait_for_pr_ci polls until checks appear."""
    unregistered_pr = {
        "number": 220,
        "title": "H75: CI enforcement",
        "state": "OPEN",
        "isDraft": False,
        "mergeable": "MERGEABLE",
        "headRefName": "h75-ci",
        "baseRefName": "main",
        "files": [{"path": "eval/gh_merge.py"}],
        "statusCheckRollup": [],
    }
    ok_none, verdict_none, notes_none = gh_merge.evaluate_pr_readiness(
        unregistered_pr, require_ci=True
    )
    assert not ok_none and verdict_none == "⚠️ 확인 필요"
    assert any("no CI checks" in n for n in notes_none)

    passed_pr = {
        **unregistered_pr,
        "statusCheckRollup": [
            {"name": "Ruff & Eval L1", "status": "COMPLETED", "conclusion": "SUCCESS"}
        ],
    }
    calls = [unregistered_pr, passed_pr]
    with (
        mock.patch.object(
            gh_merge, "fetch_pr_details", side_effect=lambda repo, nums: [calls.pop(0)]
        ),
        mock.patch.object(gh_merge.time, "sleep", return_value=None),
    ):
        final_pr = gh_merge.wait_for_pr_ci(
            "owner/repo", 220, poll_seconds=1, timeout_seconds=10, require_ci=True
        )
    ok_fin, verdict_fin, _ = gh_merge.evaluate_pr_readiness(final_pr, require_ci=True)
    assert ok_fin and verdict_fin == "✅ 통과"


def test_ci_workflow_yaml_parses_cleanly() -> None:
    """Prevent invalid GitHub Actions YAML from silently yielding 0 CI checks."""
    from pathlib import Path

    yaml = pytest.importorskip("yaml")
    wf_path = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "ci.yml"
    parsed = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    assert isinstance(parsed, dict)
    assert {"detect-changes", "lint-and-eval", "sim-l1", "rl-l1"} <= set(
        parsed.get("jobs", {})
    )
