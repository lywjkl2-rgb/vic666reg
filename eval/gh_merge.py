"""Automated GitHub PR ownership audit, CI verification, sequential merge, and local main sync.

Eliminates manual GitHub browser PR merges while strictly enforcing AGENTS.md:
- §1.3 forbidden asset/secret/checkpoint suffixes and sensitive filename tokens
- §2 directory ownership boundaries across Claude (`S*`), Astra (`A*`), and Gemini (`H*`)
- §4 deterministic merge ordering (`A*` / `S*` feature PRs before `H*` integration PRs)
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from eval.sync_ckpts import DEFAULT_REPO, FORBIDDEN_NAME_TOKENS

TASK_TITLE_RE = re.compile(r"^(?P<role>[SAH])(?P<num>\d+)\s*:\s+\S+")

# AGENTS.md §1.3: files that must never enter the public git repository via any PR.
FORBIDDEN_GIT_SUFFIXES = frozenset(
    {
        ".pt",
        ".pth",
        ".ckpt",
        ".onnx",
        ".safetensors",
        ".sqlite",
        ".sqlite3",
        ".db",
        ".civ6save",
        ".xml",
        ".dll",
        ".env",
        ".log",
        ".png",
        ".jpg",
        ".jpeg",
        ".key",
        ".pem",
        ".tar",
        ".gz",
        ".zip",
    }
)

ROLE_ALLOWED_PREFIXES: dict[str, tuple[str, ...]] = {
    "S": ("sim/", "data/", "tests/sim/"),
    "A": ("rl/", "tests/rl/"),
    "H": ("docs/", "bridge/", "eval/", "tests/eval/", ".github/"),
}

ROLE_ALLOWED_EXACT: dict[str, frozenset[str]] = {
    "S": frozenset(),
    "A": frozenset(),
    "H": frozenset({"AGENTS.md", "README.md", ".gitignore"}),
}

ROLE_MERGE_RANK: dict[str, int] = {
    "A": 0,
    "S": 0,
    "H": 1,
}


@dataclass(frozen=True)
class AuditFinding:
    ok: bool
    role: str | None
    task_id: str | None
    violations: tuple[str, ...]


def parse_task_prefix(title: str) -> tuple[str, str] | None:
    """Return `(role, task_id)` such as `('S', 'S53')` from `'S53: ...'`, or `None`."""
    m = TASK_TITLE_RE.match(title.strip())
    if not m:
        return None
    role = m.group("role")
    return role, f"{role}{m.group('num')}"


def _is_forbidden_git_path(norm_path: str) -> str | None:
    p = Path(norm_path)
    lower_name = p.name.lower()
    if lower_name == "kaggle.json" or lower_name.endswith(".local.json"):
        return f"forbidden credential/local file {norm_path!r} (AGENTS.md §1.3)"
    for suffix in p.suffixes:
        if suffix.lower() in FORBIDDEN_GIT_SUFFIXES:
            return f"forbidden file suffix {suffix!r} in {norm_path!r} (AGENTS.md §1.3)"
    stem_lower = p.stem.lower()
    for tok in FORBIDDEN_NAME_TOKENS:
        if tok in (
            "token",
            "secret",
            "password",
            "credential",
        ) and norm_path.startswith(
            ("sim/", "rl/", "eval/", "bridge/", "tests/", "docs/")
        ):
            # Source/test filenames like test_token_budget.py are legitimate code; only block credential files.
            continue
        if tok in lower_name and not lower_name.endswith(
            (".py", ".md", ".yml", ".yaml")
        ):
            return f"sensitive filename token {tok!r} in {norm_path!r} (AGENTS.md §1.3)"
    if stem_lower in ("kaggle_api", "kaggle_key", "id_rsa"):
        return f"sensitive filename {norm_path!r} (AGENTS.md §1.3)"
    return None


def audit_pr_files(
    title: str,
    files: list[str] | tuple[str, ...],
    *,
    strict_ownership: bool = True,
) -> AuditFinding:
    """Validate PR title convention, AGENTS.md §1.3 safety, and §2 directory ownership."""
    violations: list[str] = []
    parsed = parse_task_prefix(title)
    if parsed is None:
        violations.append(
            f"PR title {title!r} must start with '<TaskID>: <summary>' (e.g. 'S53: ...')"
        )
        role: str | None = None
        task_id: str | None = None
    else:
        role, task_id = parsed

    if not files:
        violations.append("PR contains 0 changed files")

    for raw in files:
        norm = raw.replace("\\", "/").strip()
        while norm.startswith("./"):
            norm = norm[2:]
        norm = norm.lstrip("/")
        bad = _is_forbidden_git_path(norm)
        if bad:
            violations.append(bad)
            continue
        if not strict_ownership or role is None:
            continue
        # Role-specific submission report allowlist for S* and A*
        if role in ("S", "A") and re.fullmatch(
            rf"docs/submissions/{role}\d+[A-Za-z0-9_-]*\.md", norm
        ):
            continue
        if norm in ROLE_ALLOWED_EXACT[role]:
            continue
        if any(norm.startswith(prefix) for prefix in ROLE_ALLOWED_PREFIXES[role]):
            continue
        violations.append(
            f"path {norm!r} is outside {role}* owned directories (AGENTS.md §2)"
        )

    return AuditFinding(
        ok=(len(violations) == 0),
        role=role,
        task_id=task_id,
        violations=tuple(violations),
    )


def summarize_ci_checks(rollup: list[dict[str, Any]] | None) -> tuple[str, list[str]]:
    """Classify GitHub `statusCheckRollup` into `('pass'|'pending'|'fail'|'none', details)`."""
    if not rollup:
        return "none", []
    failed: list[str] = []
    pending: list[str] = []
    passed = 0
    for item in rollup:
        name = str(item.get("name") or item.get("context") or "check")
        status = str(item.get("status") or item.get("state") or "").upper()
        conclusion = str(item.get("conclusion") or "").upper()
        if conclusion in ("SUCCESS", "NEUTRAL", "SKIPPED") or status == "SUCCESS":
            passed += 1
        elif conclusion in (
            "FAILURE",
            "ERROR",
            "CANCELLED",
            "TIMED_OUT",
            "ACTION_REQUIRED",
        ) or status in ("FAILURE", "ERROR"):
            failed.append(f"{name}={conclusion or status}")
        else:
            pending.append(f"{name}={status or 'PENDING'}")
    if failed:
        return "fail", failed
    if pending:
        return "pending", pending
    return ("pass" if passed > 0 else "none"), []


def order_prs_for_merge(prs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort `A*` / `S*` PRs before `H*` PRs, breaking ties by ascending PR number."""

    def sort_key(pr: dict[str, Any]) -> tuple[int, int]:
        parsed = parse_task_prefix(str(pr.get("title", "")))
        rank = ROLE_MERGE_RANK.get(parsed[0], 2) if parsed else 2
        return (rank, int(pr["number"]))

    return sorted(prs, key=sort_key)


def _run_cmd(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=check,
    )


def fetch_pr_details(
    repo: str, numbers: list[int] | None = None
) -> list[dict[str, Any]]:
    fields = "number,title,state,isDraft,mergeable,headRefName,baseRefName,files,statusCheckRollup,url"
    if not numbers:
        res = _run_cmd(
            [
                "gh",
                "pr",
                "list",
                "--repo",
                repo,
                "--state",
                "open",
                "--base",
                "main",
                "--json",
                fields,
            ],
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"gh pr list failed: {res.stderr.strip()}")
        return list(json.loads(res.stdout or "[]"))

    out: list[dict[str, Any]] = []
    for num in numbers:
        res = _run_cmd(
            ["gh", "pr", "view", str(num), "--repo", repo, "--json", fields],
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"gh pr view #{num} failed: {res.stderr.strip()}")
        out.append(json.loads(res.stdout))
    return out


def evaluate_pr_readiness(
    pr: dict[str, Any],
    *,
    strict_ownership: bool = True,
    require_ci: bool = False,
    allow_pending_ci: bool = False,
) -> tuple[bool, str, list[str]]:
    """Return `(ready, verdict_label, notes)` using AGENTS.md §3 5-verdict terms."""
    notes: list[str] = []
    if str(pr.get("state", "")).upper() != "OPEN":
        return False, "❌ 실패", [f"state={pr.get('state')}"]
    if bool(pr.get("isDraft", False)):
        return False, "⚠️ 확인 필요", ["draft PR"]
    if str(pr.get("baseRefName", "main")) != "main":
        return False, "⚠️ 확인 필요", [f"base={pr.get('baseRefName')} (!= main)"]

    mergeable = str(pr.get("mergeable", "")).upper()
    if mergeable == "CONFLICTING":
        return False, "❌ 실패", ["merge conflict with main"]
    if mergeable not in ("MERGEABLE", ""):
        # GitHub sometimes returns UNKNOWN briefly right after push.
        notes.append(f"mergeable={mergeable}")

    files = [str(f.get("path", "")) for f in (pr.get("files") or []) if f.get("path")]
    finding = audit_pr_files(
        str(pr.get("title", "")), files, strict_ownership=strict_ownership
    )
    if not finding.ok:
        return False, "❌ 실패", list(finding.violations)

    ci_state, ci_details = summarize_ci_checks(pr.get("statusCheckRollup"))
    if ci_state == "fail":
        return False, "❌ 실패", [f"CI failed: {', '.join(ci_details)}"]
    if ci_state == "pending" and not allow_pending_ci:
        return False, "⚠️ 확인 필요", [f"CI pending: {', '.join(ci_details)}"]
    if ci_state == "none" and require_ci:
        return False, "⚠️ 확인 필요", ["no CI checks reported yet"]

    notes.append(f"files={len(files)}, ci={ci_state}")
    return True, "✅ 통과", notes


def format_audit_markdown(
    prs: list[dict[str, Any]],
    *,
    strict_ownership: bool = True,
    require_ci: bool = False,
    allow_pending_ci: bool = False,
) -> str:
    lines = [
        "| PR | 제목 | 브랜치 | 판정 | 비고 |",
        "|---:|---|---|---|---|",
    ]
    for pr in order_prs_for_merge(prs):
        _, verdict, notes = evaluate_pr_readiness(
            pr,
            strict_ownership=strict_ownership,
            require_ci=require_ci,
            allow_pending_ci=allow_pending_ci,
        )
        lines.append(
            f"| #{pr['number']} | {pr.get('title', '')} | `{pr.get('headRefName', '')}` "
            f"| {verdict} | {'; '.join(notes)} |"
        )
    return "\n".join(lines)


def wait_for_pr_ci(
    repo: str,
    number: int,
    *,
    poll_seconds: int = 15,
    timeout_seconds: int = 1800,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_seconds
    while True:
        pr = fetch_pr_details(repo, [number])[0]
        ci_state, _ = summarize_ci_checks(pr.get("statusCheckRollup"))
        mergeable = str(pr.get("mergeable", "")).upper()
        if ci_state != "pending" and mergeable != "UNKNOWN":
            return pr
        if time.monotonic() >= deadline:
            return pr
        time.sleep(max(1, poll_seconds))


def sync_local_main() -> None:
    status = _run_cmd(["git", "status", "--porcelain"], check=False)
    if status.returncode != 0:
        raise RuntimeError(f"git status failed: {status.stderr.strip()}")
    if status.stdout.strip():
        print(
            "[SYNC SKIPPED] Local working tree has uncommitted changes; skipped git checkout main.",
            flush=True,
        )
        return
    co = _run_cmd(["git", "checkout", "main"], check=False)
    if co.returncode != 0:
        raise RuntimeError(f"git checkout main failed: {co.stderr.strip()}")
    pull = _run_cmd(["git", "pull", "--ff-only", "origin", "main"], check=False)
    if pull.returncode != 0:
        raise RuntimeError(
            f"git pull --ff-only origin main failed: {pull.stderr.strip()}"
        )
    head = _run_cmd(["git", "rev-parse", "--short", "HEAD"], check=False)
    print(f"[LOCAL SYNCED] main @ {head.stdout.strip()}", flush=True)


def cmd_check_files(args: argparse.Namespace) -> int:
    finding = audit_pr_files(
        args.title,
        args.files,
        strict_ownership=not args.no_strict_ownership,
    )
    if finding.ok:
        print(
            f"[OK] {finding.task_id}: {len(args.files)} files pass AGENTS.md §1.3 & §2"
        )
        return 0
    for v in finding.violations:
        print(f"[VIOLATION] {v}", file=sys.stderr)
    return 1


def cmd_audit(args: argparse.Namespace) -> int:
    prs = fetch_pr_details(args.repo, args.numbers or None)
    if not prs:
        print("[AUDIT] No matching open PRs.")
        return 0
    print(
        format_audit_markdown(
            prs,
            strict_ownership=not args.no_strict_ownership,
            require_ci=args.require_ci,
            allow_pending_ci=args.allow_pending_ci,
        )
    )
    all_ok = all(
        evaluate_pr_readiness(
            pr,
            strict_ownership=not args.no_strict_ownership,
            require_ci=args.require_ci,
            allow_pending_ci=args.allow_pending_ci,
        )[0]
        for pr in prs
    )
    return 0 if all_ok else 1


def cmd_merge(args: argparse.Namespace) -> int:
    prs = fetch_pr_details(args.repo, args.numbers or None)
    if not prs:
        print("[MERGE] No open PRs to merge.")
        return 0
    ordered = order_prs_for_merge(prs)
    print(
        format_audit_markdown(
            ordered,
            strict_ownership=not args.no_strict_ownership,
            require_ci=args.require_ci,
            allow_pending_ci=args.allow_pending_ci or args.wait_ci,
        ),
        flush=True,
    )
    for item in ordered:
        num = int(item["number"])
        pr = (
            wait_for_pr_ci(
                args.repo,
                num,
                poll_seconds=args.poll_seconds,
                timeout_seconds=args.timeout_seconds,
            )
            if (args.wait_ci and not args.dry_run)
            else fetch_pr_details(args.repo, [num])[0]
            if not args.dry_run
            else item
        )
        ready, verdict, notes = evaluate_pr_readiness(
            pr,
            strict_ownership=not args.no_strict_ownership,
            require_ci=args.require_ci,
            allow_pending_ci=args.allow_pending_ci,
        )
        if not ready:
            print(
                f"[BLOCKED] PR #{num} ({verdict}): {'; '.join(notes)}",
                file=sys.stderr,
            )
            return 1
        merge_cmd = [
            "gh",
            "pr",
            "merge",
            str(num),
            "--repo",
            args.repo,
            "--merge",
        ]
        if not args.keep_branch:
            merge_cmd.append("--delete-branch")
        if args.dry_run:
            print(f"[DRY-RUN] {' '.join(merge_cmd)}")
            continue
        res = _run_cmd(merge_cmd, check=False)
        if res.returncode != 0:
            print(
                f"[MERGE FAILED] PR #{num}: {res.stderr.strip()}",
                file=sys.stderr,
            )
            return res.returncode or 1
        print(f"[MERGED] PR #{num}: {pr.get('title', '')}", flush=True)

    if not args.dry_run and not args.no_sync_local:
        sync_local_main()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.gh_merge",
        description="Audit, verify CI, and sequentially merge vic666reg PRs into main.",
    )
    sub = parser.add_subparsers(dest="subcmd", required=True)

    p_files = sub.add_parser(
        "check-files",
        help="Offline check of PR title & touched file paths (used in CI)",
    )
    p_files.add_argument("--title", required=True)
    p_files.add_argument("--no-strict-ownership", action="store_true")
    p_files.add_argument("files", nargs="+")
    p_files.set_defaults(func=cmd_check_files)

    for name, fn, help_text in (
        (
            "audit",
            cmd_audit,
            "Audit open or specified PRs and print Markdown verdict table",
        ),
        (
            "merge",
            cmd_merge,
            "Audit and sequentially merge open or specified PRs into main",
        ),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("numbers", nargs="*", type=int, help="Optional PR numbers")
        p.add_argument("--repo", default=DEFAULT_REPO)
        p.add_argument("--no-strict-ownership", action="store_true")
        p.add_argument(
            "--require-ci",
            action="store_true",
            help="Require >=1 passing CI status check before merging",
        )
        p.add_argument(
            "--allow-pending-ci",
            action="store_true",
            help="Allow merging while non-failing CI checks are still pending",
        )
        if name == "merge":
            p.add_argument(
                "--wait-ci",
                action="store_true",
                help="Wait for pending CI checks before merging each PR",
            )
            p.add_argument("--poll-seconds", type=int, default=15)
            p.add_argument("--timeout-seconds", type=int, default=1800)
            p.add_argument("--keep-branch", action="store_true")
            p.add_argument("--no-sync-local", action="store_true")
            p.add_argument("--dry-run", action="store_true")
        p.set_defaults(func=fn)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
