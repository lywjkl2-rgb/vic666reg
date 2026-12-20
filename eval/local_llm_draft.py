"""Local-only Ollama draft helper for vic666reg (zero external API calls).

Restricts requests to loopback HTTP endpoints (127.0.0.1 / localhost / ::1),
rejects Ollama `:cloud` tags and forbidden raw game/secret inputs, and preserves
verbatim ground-truth summaries so draft hallucinations are easy to catch.
"""

from __future__ import annotations

import argparse
import datetime as dt
import ipaddress
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_ENDPOINT = "http://127.0.0.1:11434"
DEFAULT_DOCS_MODEL = "vic-docs"
DEFAULT_CODER_MODEL = "vic-coder"
DEFAULT_DOCS_NUM_CTX = 4096
DEFAULT_CODER_NUM_CTX = 8192
MAX_NUM_CTX = 16384
DEFAULT_MAX_CHARS = 10000
DEFAULT_TIMEOUT = 120

FORBIDDEN_SUFFIXES = frozenset(
    {".sqlite", ".sqlite3", ".db", ".civ6save", ".xml", ".dll", ".env"}
)
FORBIDDEN_NAME_TOKENS = ("credentials", "id_rsa", "api_key", "apikey", "secret")

TASK_ID_RE = re.compile(r"^([sah]\d+)(?:[-_]|$)", re.IGNORECASE)
LAST_LOG_KEYS = (
    "iteration",
    "fitness",
    "best_ppo_fitness",
    "survival_rate",
    "sil_eviction",
    "sil_min_score",
    "sil_pass_frac",
    "sil_pending_dropped_steps",
)
OWNERSHIP_DEFAULTS: dict[str, dict[str, str]] = {
    "claude": {
        "allowed": "sim/, data/, tests/sim/",
        "forbidden": "rl/, tests/rl/, bridge/, eval/, tests/eval/, docs/CONTRACT_v*.md",
        "files": "AGENTS.md, docs/HANDOFF.md",
        "verify": "pytest -q tests/sim",
    },
    "astra": {
        "allowed": "rl/, tests/rl/",
        "forbidden": "sim/, data/, tests/sim/, bridge/, eval/, tests/eval/, docs/CONTRACT_v*.md",
        "files": "AGENTS.md, docs/HANDOFF.md",
        "verify": "pytest -q tests/rl",
    },
    "gemini": {
        "allowed": "docs/, bridge/, eval/, tests/eval/",
        "forbidden": "sim/, data/, tests/sim/, rl/, tests/rl/",
        "files": "AGENTS.md, docs/HANDOFF.md",
        "verify": "pytest -q tests/eval",
    },
}

DRAFT_BANNER = (
    "> ⚠️ 확인 필요 — 로컬 LLM 자동 초안입니다. "
    "수치·커밋 해시·판정 용어(`✅/❌/⚠️/⬜/🔄`)는 반드시 원본 로그 및 "
    "`pytest`/`ruff` 결과와 대조 후 사용하세요.\n\n"
)


def validate_local_endpoint(endpoint: str) -> str:
    """Allow only loopback HTTP endpoints so no data leaves the local machine."""
    parsed = urllib.parse.urlparse(endpoint.strip())
    if parsed.scheme != "http":
        raise ValueError(f"Only http:// loopback endpoints are allowed: {endpoint!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(f"Credentials are not allowed in endpoint URL: {endpoint!r}")
    host = parsed.hostname
    if not host:
        raise ValueError(f"Endpoint host is missing: {endpoint!r}")
    lowered = host.lower()
    if lowered != "localhost":
        try:
            addr = ipaddress.ip_address(lowered)
        except ValueError as exc:
            raise ValueError(f"Non-loopback endpoint rejected: {endpoint!r}") from exc
        if not addr.is_loopback:
            raise ValueError(f"Non-loopback endpoint rejected: {endpoint!r}")
    if parsed.query or parsed.fragment:
        raise ValueError(f"Query/fragment not allowed in endpoint URL: {endpoint!r}")
    return endpoint.rstrip("/")


def validate_local_model(model: str) -> str:
    """Reject empty names and Ollama cloud-routed tags."""
    cleaned = model.strip()
    if not cleaned:
        raise ValueError("Model name cannot be empty.")
    lowered = cleaned.lower()
    if lowered.endswith((":cloud", "-cloud")) or ":cloud-" in lowered:
        raise ValueError(f"Cloud-routed model tags are disallowed: {model!r}")
    return cleaned


def validate_num_ctx(num_ctx: int) -> int:
    """Keep context within a safe ceiling for 4 GB VRAM laptops."""
    if num_ctx < 512 or num_ctx > MAX_NUM_CTX:
        raise ValueError(
            f"num_ctx must be between 512 and {MAX_NUM_CTX}, got {num_ctx}"
        )
    return num_ctx


def validate_input_path(path: Path) -> Path:
    """Block raw game files and obvious secret filenames (AGENTS.md §1.3)."""
    name_lower = path.name.lower()
    if path.suffix.lower() in FORBIDDEN_SUFFIXES or name_lower == ".env":
        raise ValueError(f"Forbidden input file type (AGENTS.md §1.3): {path}")
    if any(token in name_lower for token in FORBIDDEN_NAME_TOKENS):
        raise ValueError(f"Potentially sensitive filename blocked: {path}")
    return path


def truncate_text(text: str, max_chars: int) -> str:
    """Bound prompt size so inputs fit comfortably inside 4K-8K local context."""
    if max_chars <= 0:
        raise ValueError("max_chars must be positive.")
    if len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    return f"{text[:max_chars]}\n\n[TRUNCATED: {omitted} chars omitted]"


def _http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama HTTP {exc.code} from {url}: {body[:300]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Ollama endpoint unreachable ({url}): {exc.reason}. "
            "Start Ollama or run `ollama serve` first."
        ) from exc
    except TimeoutError as exc:
        raise RuntimeError(f"Ollama request timed out after {timeout}s: {url}") from exc
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise TypeError(
            f"Unexpected JSON response type from {url}: {type(parsed).__name__}"
        )
    return parsed


def build_chat_payload(
    model: str,
    system_prompt: str,
    user_prompt: str,
    num_ctx: int,
    temperature: float = 0.2,
) -> dict[str, Any]:
    return {
        "model": validate_local_model(model),
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "options": {
            "num_ctx": validate_num_ctx(num_ctx),
            "temperature": temperature,
        },
    }


def call_ollama_chat(
    endpoint: str,
    payload: dict[str, Any],
    timeout: int = DEFAULT_TIMEOUT,
) -> str:
    base = validate_local_endpoint(endpoint)
    result = _http_json(f"{base}/api/chat", payload=payload, timeout=timeout)
    message = result.get("message")
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise TypeError("Ollama /api/chat response missing message.content")
    return message["content"].strip()


def _run_subprocess(cmd: list[str], label: str) -> str:
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"{label} failed (exit {proc.returncode}): {detail[:400]}")
    return proc.stdout


def load_log_summary_text(
    log_file: Path | None,
    run_dir: Path | None,
    archive: Path | None,
) -> str:
    if (log_file is None) == (run_dir is None):
        raise ValueError("Specify exactly one of --log-file or --run-dir.")
    target = validate_input_path(
        log_file if log_file is not None else run_dir / "train.jsonl"
    )
    if not target.exists():
        raise FileNotFoundError(f"Log file not found: {target}")
    if target.suffix.lower() == ".jsonl":
        cmd = [sys.executable, "-m", "rl.log_summary", str(target)]
        if archive is not None:
            validate_input_path(archive)
            cmd.extend(["--archive", str(archive)])
        return _run_subprocess(cmd, "rl.log_summary").strip()
    return target.read_text(encoding="utf-8", errors="replace").strip()


def collect_git_diff(diff_file: Path | None, base_ref: str | None) -> str:
    if diff_file is not None:
        validate_input_path(diff_file)
        return diff_file.read_text(encoding="utf-8", errors="replace").strip()
    target = base_ref if base_ref else "HEAD"
    stat = _run_subprocess(["git", "diff", "--stat", target], "git diff --stat")
    patch = _run_subprocess(["git", "diff", "--unified=3", target], "git diff")
    combined = f"### git diff --stat {target}\n{stat.strip()}\n\n### git diff {target}\n{patch.strip()}"
    return combined.strip()


def render_status(endpoint: str, timeout: int) -> str:
    base = validate_local_endpoint(endpoint)
    tags = _http_json(f"{base}/api/tags", timeout=timeout)
    ps = _http_json(f"{base}/api/ps", timeout=timeout)
    models = tags.get("models") or []
    running = ps.get("models") or []
    lines = [
        f"Ollama endpoint: {base}",
        f"Installed models: {len(models)}",
    ]
    for item in models:
        name = item.get("name", "?")
        size_gb = item.get("size", 0) / (1024**3)
        lines.append(f"  - {name} ({size_gb:.2f} GiB)")
    lines.append(f"Loaded in memory: {len(running)}")
    if running:
        lines.append(
            "WARNING: GPU PPO 학습(rl.run_gate) 실행 전 `ollama stop <모델>`로 VRAM을 회수하세요."
        )
        for item in running:
            name = item.get("name", "?")
            vram_mib = item.get("size_vram", 0) / (1024**2)
            lines.append(f"  - {name} (size_vram: {vram_mib:.1f} MiB)")
    else:
        lines.append("OK: 현재 적재된 모델이 없습니다 (RTX 3050 PPO 학습 가능).")
    return "\n".join(lines) + "\n"


def _build_log_summary_prompt(
    summary_text: str, label: str, max_chars: int
) -> tuple[str, str]:
    system_prompt = (
        "너는 vic666reg 프로젝트의 한국어 실험 요약 도우미다. "
        "입력 표에 없는 수치·원인·커밋 해시를 절대 지어내지 말고, "
        "판정 용어는 ✅ 통과 / ❌ 실패 / ⚠️ 확인 필요 / ⬜ 미관측 / 🔄 의도된 변경 5종만 써라."
    )
    bounded = truncate_text(summary_text, max_chars)
    user_prompt = (
        f"아래 `{label}`의 원본 요약 표를 바탕으로 제출 보고서(`docs/submissions/H*.md`)용 "
        "짧은 한국어 초안을 작성해라.\n"
        "- 핵심 수치 3~5개를 정확히 인용\n"
        "- 판정 기준(오판 금지): `cuda_peak_reserved` ≤ 2560 MiB(2.5 GB) 및 "
        "`rss_bytes` ≤ 4096 MiB(4.0 GB)는 `✅ 통과`, `worker_torch=false`는 정상(`✅ 통과`), "
        "`zero_city_rate=0`은 도시 전멸 0회로 정상(`✅ 통과`), "
        "`overfit_gap = train_conq_rate - best_fitness`(최고/최종 fitness 차이와 구분), "
        "`sil_unique_seeds=0`이면 SIL 비활성(`--sil-coef 0`)이므로 `sil_eviction=score`는 정상\n"
        "- 이상 징후 확인 항목(`sil_pending_dropped_steps`, `sil_pass_frac`, `sil_min_score`, "
        "`overfit_gap`, `worker_torch`, RAM/VRAM 피크) 점검\n"
        "- 원인이 불명확하면 추측하지 말고 `⚠️ 확인 필요`로 표기\n\n"
        f"```markdown\n{bounded}\n```"
    )
    return system_prompt, user_prompt


def _build_pr_draft_prompt(
    task_id: str, diff_text: str, max_chars: int
) -> tuple[str, str]:
    system_prompt = (
        "너는 vic666reg PR 작성 보조다. "
        "diff에 보이는 변경 사항만 한국어로 간결하게 정리하고, 없는 테스트 결과나 수치를 지어내지 마라."
    )
    bounded = truncate_text(diff_text, max_chars)
    user_prompt = (
        f"과제 ID `{task_id}`의 PR 제목(반드시 `{task_id}: ...`로 시작)과 본문 초안을 작성해라.\n"
        "- 변경 파일 및 핵심 요약\n"
        "- 검증 항목 체크리스트(미실행 항목은 `⬜ 미관측`으로 표기)\n"
        "- 계약/보호 경로 변경 여부 메모\n\n"
        f"```diff\n{bounded}\n```"
    )
    return system_prompt, user_prompt


def _build_handoff_prompt(args: argparse.Namespace) -> tuple[str, str]:
    context = args.context or ""
    if args.context_file is not None:
        validate_input_path(args.context_file)
        context = args.context_file.read_text(
            encoding="utf-8", errors="replace"
        ).strip()
    system_prompt = (
        "너는 vic666reg 인수인계 프롬프트 작성 보조다. "
        "AGENTS.md §4.5의 5항목만 간결하게(15~25줄 이내) 정리하고, 제공되지 않은 사실은 만들지 마라."
    )
    user_prompt = (
        "아래 정보로 새 채팅창용 `[인수인계 프롬프트]` 블록을 한국어로 작성해라. "
        "반드시 1) 역할·범위 2) 절대 원칙·제약 3) 직전 맥락 요약 4) 필독 최소 파일 목록 5) 완료·제출 규칙 5항목만 포함해라.\n\n"
        f"- 과제 ID: {args.task_id}\n"
        f"- 담당: {args.owner}\n"
        f"- 작업 브랜치: {args.branch}\n"
        f"- 기준 ref/커밋: {args.base_ref}\n"
        f"- 수정 허용: {args.allowed}\n"
        f"- 수정 금지: {args.forbidden}\n"
        f"- 직전 맥락: {truncate_text(context, args.max_chars)}\n"
        f"- 필독 최소 파일: {args.files}\n"
        f"- 검증 명령: {args.verify}\n"
    )
    return system_prompt, user_prompt


def _emit_output(text: str, out_path: Path | None) -> None:
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
        return
    try:
        print(text, end="" if text.endswith("\n") else "\n")
    except UnicodeEncodeError:
        safe = text.encode(sys.stdout.encoding or "utf-8", errors="replace").decode(
            sys.stdout.encoding or "utf-8", errors="replace"
        )
        print(safe, end="" if safe.endswith("\n") else "\n")


def _add_common_llm_args(
    parser: argparse.ArgumentParser,
    default_model: str,
    default_num_ctx: int,
) -> None:
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--model", default=default_model)
    parser.add_argument("--num-ctx", type=int, default=default_num_ctx)
    parser.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS)
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-banner", action="store_true")
    parser.add_argument("--out", type=Path)


def _run_git(*args: str) -> str:
    """Return stripped git stdout, or empty string when git is unavailable."""
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    try:
        proc = subprocess.run(
            ["git", *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            check=False,
        )
    except OSError:
        return ""
    if proc.returncode != 0:
        return ""
    return proc.stdout.strip()


def detect_latest_log(runs_dir: str | Path = "runs") -> Path | None:
    """Return the most recently modified train.jsonl under runs_dir."""
    root = Path(runs_dir)
    if not root.exists():
        return None
    candidates = [p for p in root.rglob("train.jsonl") if p.is_file()]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def detect_branch() -> str:
    """Return current lowercase git branch name, falling back to 'main'."""
    branch = _run_git("rev-parse", "--abbrev-ref", "HEAD")
    return branch.lower() if branch and branch != "HEAD" else "main"


def detect_task_id(branch: str | None = None) -> str:
    """Extract uppercase task ID (e.g. A33, S34, H39) from branch name."""
    raw = (branch if branch is not None else detect_branch()).strip()
    match = TASK_ID_RE.match(raw)
    if match:
        return match.group(1).upper()
    return raw.upper() if raw else "TASK"


def detect_owner(task_id: str | None = None) -> str:
    """Map task ID prefix (S/A/H) to AGENTS.md §2 owner."""
    prefix = (task_id or "").strip().upper()[:1]
    if prefix == "S":
        return "claude"
    if prefix == "A":
        return "astra"
    return "gemini"


def detect_base_ref(default_branch: str = "main") -> str:
    """Return short merge-base SHA against main (or origin/main), else HEAD~1."""
    for target in (default_branch, f"origin/{default_branch}"):
        merge_base = _run_git("merge-base", "HEAD", target)
        if merge_base:
            return merge_base[:12]
    return "HEAD~1"


def detect_changed_files(base_ref: str) -> str:
    """Return comma-separated changed file paths against base_ref or worktree."""
    diff_out = _run_git("diff", "--name-only", base_ref)
    if diff_out:
        return ", ".join(line.strip() for line in diff_out.splitlines() if line.strip())
    status_out = _run_git("status", "--porcelain")
    files = [line[3:].strip() for line in status_out.splitlines() if len(line) > 3]
    return ", ".join(files)


def detect_last_log_summary(log_file: Path | None) -> str:
    """Summarize the last JSONL row of train.jsonl using vic666reg metric keys."""
    if log_file is None or not log_file.exists():
        return "직전 로그 없음"
    lines = [
        ln.strip()
        for ln in log_file.read_text(encoding="utf-8", errors="replace").splitlines()
        if ln.strip()
    ]
    if not lines:
        return f"{log_file.parent.name}: 로그 비어 있음"
    last = lines[-1]
    try:
        data = json.loads(last)
    except json.JSONDecodeError:
        return f"{log_file.parent.name}: {last[:160]}"
    if not isinstance(data, dict):
        return f"{log_file.parent.name}: {last[:160]}"
    picked = [f"{key}={data[key]}" for key in LAST_LOG_KEYS if key in data]
    if picked:
        return f"{log_file.parent.name}: " + ", ".join(picked)
    return f"{log_file.parent.name}: {last[:160]}"


def default_out_path(prefix: str, runs_dir: str | Path = "runs") -> Path:
    """Return runs/<prefix>_YYYYMMDD_HHMMSS.md."""
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path(runs_dir) / f"{prefix}_{stamp}.md"


def resolve_defaults(args: argparse.Namespace) -> argparse.Namespace:
    """Fill omitted CLI arguments from local git state and latest train.jsonl."""
    if args.command == "log-summary":
        if args.log_file is None and args.run_dir is None:
            latest = detect_latest_log()
            if latest is None:
                raise FileNotFoundError(
                    "runs/ 하위에서 train.jsonl을 찾지 못했습니다. --log-file을 지정하세요."
                )
            args.log_file = latest
        if not args.dry_run and args.out is None:
            args.out = default_out_path("log_summary")
    elif args.command == "pr-draft":
        branch = detect_branch()
        args.task_id = args.task_id or detect_task_id(branch)
        args.base_ref = args.base_ref or detect_base_ref()
        if not args.dry_run and args.out is None:
            args.out = default_out_path("pr_draft")
    elif args.command == "handoff-draft":
        args.branch = (args.branch or detect_branch()).lower()
        args.task_id = args.task_id or detect_task_id(args.branch)
        args.owner = args.owner or detect_owner(args.task_id)
        ownership = OWNERSHIP_DEFAULTS[args.owner]
        args.base_ref = args.base_ref or detect_base_ref()
        args.allowed = args.allowed or ownership["allowed"]
        args.forbidden = args.forbidden or ownership["forbidden"]
        args.files = args.files or ownership["files"]
        args.verify = args.verify or ownership["verify"]
        if not args.context and args.context_file is None:
            args.context = detect_last_log_summary(detect_latest_log())
        if not args.dry_run and args.out is None:
            args.out = default_out_path("handoff")
    return args


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_status = sub.add_parser(
        "status", help="Check local Ollama health and loaded VRAM models."
    )
    p_status.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    p_status.add_argument("--timeout", type=int, default=15)

    p_log = sub.add_parser(
        "log-summary", help="Draft a Korean report section from log summary."
    )
    p_log.add_argument(
        "--log-file", type=Path, help="Path to train.jsonl or summary text file."
    )
    p_log.add_argument(
        "--run-dir", type=Path, help="Run directory containing train.jsonl."
    )
    p_log.add_argument("--archive", type=Path, help="Optional MAP-Elites archive.json.")
    _add_common_llm_args(p_log, DEFAULT_DOCS_MODEL, DEFAULT_DOCS_NUM_CTX)

    p_pr = sub.add_parser("pr-draft", help="Draft a PR title and body from git diff.")
    p_pr.add_argument(
        "--task-id",
        default=None,
        help="Task ID prefix such as H37 or A33 (auto-detected from branch if omitted).",
    )
    p_pr.add_argument(
        "--base-ref",
        default=None,
        help="Git ref passed to git diff (auto-detected merge-base if omitted).",
    )
    p_pr.add_argument(
        "--diff-file", type=Path, help="Optional pre-saved diff text file."
    )
    _add_common_llm_args(p_pr, DEFAULT_CODER_MODEL, DEFAULT_CODER_NUM_CTX)

    p_handoff = sub.add_parser(
        "handoff-draft", help="Draft an AGENTS.md §4.5 handoff block."
    )
    p_handoff.add_argument("--task-id", default=None)
    p_handoff.add_argument(
        "--owner", default=None, choices=("claude", "astra", "gemini")
    )
    p_handoff.add_argument("--branch", default=None)
    p_handoff.add_argument("--base-ref", default=None)
    p_handoff.add_argument("--allowed", default=None)
    p_handoff.add_argument("--forbidden", default=None)
    p_handoff.add_argument("--context", default="")
    p_handoff.add_argument("--context-file", type=Path)
    p_handoff.add_argument("--files", default=None)
    p_handoff.add_argument("--verify", default=None)
    _add_common_llm_args(p_handoff, DEFAULT_DOCS_MODEL, DEFAULT_DOCS_NUM_CTX)

    p_ask = sub.add_parser("ask", help="Send one bounded prompt to local Ollama.")
    p_ask.add_argument("--prompt", default="")
    p_ask.add_argument("--prompt-file", type=Path)
    p_ask.add_argument("--system", default="한국어로 간결하고 정확하게 답해라.")
    _add_common_llm_args(p_ask, DEFAULT_CODER_MODEL, DEFAULT_CODER_NUM_CTX)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "status":
            _emit_output(render_status(args.endpoint, args.timeout), None)
            return 0

        args = resolve_defaults(args)
        verbatim_section = ""
        if args.command == "log-summary":
            summary_text = load_log_summary_text(
                args.log_file, args.run_dir, args.archive
            )
            label = str(args.log_file or (args.run_dir / "train.jsonl"))
            system_prompt, user_prompt = _build_log_summary_prompt(
                summary_text, label, args.max_chars
            )
            verbatim_section = (
                "\n\n---\n\n### 원본 요약 표 (검증용 무편집 첨부)\n\n"
                f"{summary_text.strip()}\n"
            )
        elif args.command == "pr-draft":
            diff_text = collect_git_diff(args.diff_file, args.base_ref)
            system_prompt, user_prompt = _build_pr_draft_prompt(
                args.task_id, diff_text, args.max_chars
            )
        elif args.command == "handoff-draft":
            system_prompt, user_prompt = _build_handoff_prompt(args)
        elif args.command == "ask":
            if bool(args.prompt) == (args.prompt_file is not None):
                raise ValueError("Specify exactly one of --prompt or --prompt-file.")
            prompt_text = args.prompt
            if args.prompt_file is not None:
                validate_input_path(args.prompt_file)
                prompt_text = args.prompt_file.read_text(
                    encoding="utf-8", errors="replace"
                )
            system_prompt = args.system
            user_prompt = truncate_text(prompt_text.strip(), args.max_chars)
        else:
            raise ValueError(f"Unsupported command: {args.command}")

        payload = build_chat_payload(
            model=args.model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            num_ctx=args.num_ctx,
        )
        validate_local_endpoint(args.endpoint)
        if args.dry_run:
            _emit_output(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n", args.out
            )
            return 0

        reply = call_ollama_chat(args.endpoint, payload, timeout=args.timeout)
        prefix = "" if args.no_banner else DRAFT_BANNER
        _emit_output(f"{prefix}{reply}{verbatim_section}\n", args.out)
        return 0
    except (ValueError, TypeError, FileNotFoundError, RuntimeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
