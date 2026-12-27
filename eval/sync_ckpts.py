"""Automated checkpoint sync between local runs and cloud notebooks via GitHub Releases.

Uploads only whitelisted trained `.pt` weights + a sanitized `manifest.json` to a
rolling GitHub Release tag (default `ckpt-latest`) using the locally authenticated
`gh` CLI, and pulls + SHA-256-verifies them on Kaggle/cloud with pure Python stdlib
(zero extra tokens or manual Dataset uploads).

Strictly enforces AGENTS.md §1.3: blocks raw game files, logs, databases, images,
keys, and strips local host paths from `manifest.json`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_REPO = "lywjkl2-rgb/vic666reg"
DEFAULT_RELEASE_TAG = "ckpt-latest"
MANIFEST_SCHEMA = "vic666-ckpt-manifest/v1"
MAX_CKPT_BYTES = 64 * 1024 * 1024  # 64 MiB safety cap (v7 best_ppo.pt is ~2.4 MiB)

ALLOWED_SUFFIXES = frozenset({".pt"})
FORBIDDEN_SUFFIXES = frozenset(
    {
        ".sqlite",
        ".sqlite3",
        ".db",
        ".civ6save",
        ".xml",
        ".dll",
        ".env",
        ".json",
        ".jsonl",
        ".log",
        ".png",
        ".jpg",
        ".jpeg",
        ".key",
        ".pem",
    }
)
FORBIDDEN_NAME_TOKENS = (
    "kaggle_api",
    "kaggle_key",
    "credential",
    "id_rsa",
    "api_key",
    "apikey",
    "secret",
    "token",
    "password",
)

STAGE_ORDER = ("k1", "k2", "k4", "k8", "hp150", "assembly", "contact")
RUN_DIR_RE = re.compile(
    r"^(?P<prefix>[a-z]\d+(?:_s\d+_v\d+)?)_"
    r"(?P<stage>k1|k2|k4|k8|hp150|assembly|contact)_"
    r"(?P<tag>.+)$"
)
ALIAS_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,47}$")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_alias(alias: str) -> str:
    if not ALIAS_RE.match(alias):
        raise ValueError(
            f"Invalid checkpoint alias {alias!r}: expected 1..48 chars of [A-Za-z0-9_-]"
        )
    lower = alias.lower()
    for tok in FORBIDDEN_NAME_TOKENS:
        if tok in lower:
            raise ValueError(f"Forbidden token {tok!r} in alias {alias!r}")
    return alias


def validate_checkpoint_path(path: Path) -> Path:
    """Enforce AGENTS.md §1.3: allow only regular, non-empty, safe `.pt` files."""
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    if path.is_symlink():
        raise ValueError(f"Refusing symlink checkpoint: {path}")
    suffix = path.suffix.lower()
    if suffix in FORBIDDEN_SUFFIXES or suffix not in ALLOWED_SUFFIXES:
        raise ValueError(
            f"Refusing non-checkpoint file {path.name!r} (only .pt allowed per AGENTS.md §1.3)"
        )
    lower_name = path.name.lower()
    for tok in FORBIDDEN_NAME_TOKENS:
        if tok in lower_name:
            raise ValueError(
                f"Refusing file with sensitive name token {tok!r}: {path.name}"
            )
    size = path.stat().st_size
    if size <= 0:
        raise ValueError(f"Refusing empty checkpoint file: {path}")
    if size > MAX_CKPT_BYTES:
        raise ValueError(
            f"Checkpoint exceeds {MAX_CKPT_BYTES // (1024 * 1024)} MiB safety cap: {path} ({size} B)"
        )
    return path


def read_safe_run_summary(run_dir: Path) -> dict[str, Any]:
    """Extract only public training scalars from sibling train.jsonl (never raw logs/paths)."""
    log_path = run_dir / "train.jsonl"
    if not log_path.is_file():
        return {}
    last_line = ""
    with log_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                last_line = stripped
    if not last_line:
        return {}
    try:
        row = json.loads(last_line)
    except json.JSONDecodeError:
        return {}
    summary: dict[str, Any] = {}
    for key in (
        "arch",
        "obs_units_layout",
        "obs_cities_layout",
        "obs_units_columns",
        "obs_cities_columns",
        "rollout_temperature",
        "best_iteration",
        "best_ppo_fitness",
        "iteration",
        "conquest_rate",
    ):
        if key in row and row[key] is not None:
            summary[key] = row[key]
    return summary


def discover_latest_checkpoints(
    runs_dir: Path,
    *,
    run_tag: str | None = None,
    checkpoint_name: str = "best_ppo.pt",
    stages: tuple[str, ...] | None = None,
) -> tuple[str, list[tuple[str, str, Path]]]:
    """Find `(run_tag, [(alias, stage, path), ...])` for the newest (or given) run tag."""
    if not runs_dir.is_dir():
        raise FileNotFoundError(f"Runs directory not found: {runs_dir}")
    by_tag: dict[str, list[tuple[str, Path, float]]] = {}
    for entry in runs_dir.iterdir():
        if not entry.is_dir():
            continue
        m = RUN_DIR_RE.match(entry.name)
        if not m:
            continue
        ckpt = entry / checkpoint_name
        if not ckpt.is_file() or ckpt.is_symlink():
            continue
        tag = m.group("tag")
        stage = m.group("stage")
        by_tag.setdefault(tag, []).append((stage, ckpt, ckpt.stat().st_mtime))
    if not by_tag:
        raise FileNotFoundError(
            f"No Gate run directories with {checkpoint_name} found under {runs_dir}"
        )
    if run_tag is None:
        run_tag = max(
            by_tag,
            key=lambda t: max(item[2] for item in by_tag[t]),
        )
    elif run_tag not in by_tag:
        raise FileNotFoundError(
            f"No run directories matching tag {run_tag!r} with {checkpoint_name} under {runs_dir}"
        )
    stage_rank = {name: i for i, name in enumerate(STAGE_ORDER)}
    wanted = set(stages) if stages else None
    # Deduplicate by stage keeping newest mtime if multiple prefixes exist.
    per_stage: dict[str, tuple[Path, float]] = {}
    for stage, ckpt, mtime in by_tag[run_tag]:
        if wanted is not None and stage not in wanted:
            continue
        if stage not in per_stage or mtime > per_stage[stage][1]:
            per_stage[stage] = (ckpt, mtime)
    if not per_stage:
        raise FileNotFoundError(
            f"No checkpoints for tag {run_tag!r} matched stages {stages}"
        )
    ordered = sorted(per_stage, key=lambda s: stage_rank.get(s, 999))
    result = [(validate_alias(s), s, per_stage[s][0]) for s in ordered]
    return run_tag, result


def parse_extra_specs(spec: str | None) -> list[tuple[str, str, Path]]:
    """Parse `alias=path[,alias=path...]` into `[(alias, 'custom', Path), ...]`."""
    if not spec:
        return []
    out: list[tuple[str, str, Path]] = []
    for raw in spec.split(","):
        item = raw.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Expected ALIAS=PATH, got {item!r}")
        alias, path_str = item.split("=", 1)
        out.append((validate_alias(alias.strip()), "custom", Path(path_str.strip())))
    return out


def build_manifest(
    items: list[tuple[str, str, Path]],
    *,
    repo: str = DEFAULT_REPO,
    release_tag: str = DEFAULT_RELEASE_TAG,
    run_tag: str | None = None,
) -> dict[str, Any]:
    """Validate all `.pt` files and build a sanitized, host-path-free manifest."""
    if not items:
        raise ValueError("No checkpoints selected to upload")
    seen_aliases: set[str] = set()
    entries: list[dict[str, Any]] = []
    for alias, stage, raw_path in items:
        alias = validate_alias(alias)
        if alias in seen_aliases:
            raise ValueError(f"Duplicate checkpoint alias: {alias!r}")
        seen_aliases.add(alias)
        path = validate_checkpoint_path(raw_path)
        entry: dict[str, Any] = {
            "alias": alias,
            "asset": f"{alias}.pt",
            "stage": stage,
            "run_dir": path.parent.name,
            "sha256": sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
        entry.update(read_safe_run_summary(path.parent))
        entries.append(entry)
    return {
        "schema": MANIFEST_SCHEMA,
        "repo": repo,
        "release_tag": release_tag,
        "updated_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_tag": run_tag or "manual",
        "checkpoints": entries,
    }


def _run_gh(args: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["gh", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=check,
    )


def ensure_release(repo: str, release_tag: str, notes: str) -> None:
    view = _run_gh(["release", "view", release_tag, "--repo", repo], check=False)
    if view.returncode == 0:
        return
    created = _run_gh(
        [
            "release",
            "create",
            release_tag,
            "--repo",
            repo,
            "--prerelease",
            "--title",
            "Latest trained checkpoints (auto-sync)",
            "--notes",
            notes,
        ],
        check=False,
    )
    if created.returncode != 0:
        raise RuntimeError(
            f"gh release create failed ({created.returncode}): {created.stderr.strip()}"
        )


def push_checkpoints(
    items: list[tuple[str, str, Path]],
    *,
    repo: str = DEFAULT_REPO,
    release_tag: str = DEFAULT_RELEASE_TAG,
    run_tag: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    manifest = build_manifest(
        items, repo=repo, release_tag=release_tag, run_tag=run_tag
    )
    asset_map = {validate_alias(alias): path for alias, _, path in items}
    if dry_run:
        return manifest
    notes = (
        f"Auto-synced trained `.pt` weights (`{manifest['run_tag']}`, "
        f"{manifest['updated_utc']}). Trained simulator weights only; "
        "zero raw game files or secrets (AGENTS.md §1.3)."
    )
    ensure_release(repo, release_tag, notes)
    with tempfile.TemporaryDirectory(prefix="vic666_sync_") as tmp:
        stage_dir = Path(tmp)
        upload_paths: list[str] = []
        for entry in manifest["checkpoints"]:
            src = asset_map[entry["alias"]]
            dst = stage_dir / entry["asset"]
            shutil.copy2(src, dst)
            upload_paths.append(str(dst))
        manifest_path = stage_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        upload_paths.append(str(manifest_path))
        res = _run_gh(
            [
                "release",
                "upload",
                release_tag,
                *upload_paths,
                "--repo",
                repo,
                "--clobber",
            ],
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"gh release upload failed ({res.returncode}): {res.stderr.strip()}"
            )
    return manifest


def release_asset_url(repo: str, release_tag: str, asset: str) -> str:
    return f"https://github.com/{repo}/releases/download/{release_tag}/{asset}"


def _download_file(url: str, dst: Path, timeout: int = 120) -> None:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "vic666reg-sync-ckpts/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".part")
        with tmp.open("wb") as out:
            shutil.copyfileobj(resp, out)
        tmp.replace(dst)


def pull_checkpoints(
    dest: Path,
    *,
    repo: str = DEFAULT_REPO,
    release_tag: str = DEFAULT_RELEASE_TAG,
    aliases: list[str] | None = None,
    timeout: int = 120,
) -> tuple[dict[str, Any], list[tuple[str, Path]]]:
    """Download manifest + listed `.pt` weights from GitHub Release and verify SHA-256."""
    dest.mkdir(parents=True, exist_ok=True)
    manifest_path = dest / "manifest.json"
    _download_file(
        release_asset_url(repo, release_tag, "manifest.json"),
        manifest_path,
        timeout=timeout,
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise ValueError(f"Unsupported manifest schema: {manifest.get('schema')!r}")
    wanted = set(aliases) if aliases else None
    pulled: list[tuple[str, Path]] = []
    for entry in manifest.get("checkpoints", []):
        alias = validate_alias(str(entry["alias"]))
        if wanted is not None and alias not in wanted:
            continue
        asset = Path(str(entry["asset"])).name
        if not asset.endswith(".pt"):
            raise ValueError(f"Refusing non-.pt asset in manifest: {asset!r}")
        expected_sha = str(entry["sha256"]).lower()
        target = dest / asset
        if not target.is_file() or sha256_file(target) != expected_sha:
            _download_file(
                release_asset_url(repo, release_tag, asset),
                target,
                timeout=timeout,
            )
            actual_sha = sha256_file(target)
            if actual_sha != expected_sha:
                target.unlink(missing_ok=True)
                raise ValueError(
                    f"SHA-256 mismatch for {asset}: expected {expected_sha}, got {actual_sha}"
                )
        pulled.append((alias, target))
    if not pulled:
        raise ValueError("No matching checkpoints found in remote manifest")
    return manifest, pulled


def format_extra_checkpoints(pulled: list[tuple[str, Path]]) -> str:
    return ",".join(f"{alias}={path}" for alias, path in pulled)


def cmd_push(args: argparse.Namespace) -> int:
    items: list[tuple[str, str, Path]] = []
    run_tag = args.run_tag
    if args.checkpoints:
        items.extend(parse_extra_specs(args.checkpoints))
    else:
        stages = (
            tuple(s.strip() for s in args.stages.split(",") if s.strip())
            if args.stages
            else None
        )
        run_tag, discovered = discover_latest_checkpoints(
            args.runs_dir,
            run_tag=args.run_tag,
            checkpoint_name=args.checkpoint_name,
            stages=stages,
        )
        items.extend(discovered)
    if args.include:
        items.extend(parse_extra_specs(args.include))
    manifest = push_checkpoints(
        items,
        repo=args.repo,
        release_tag=args.release_tag,
        run_tag=run_tag,
        dry_run=args.dry_run,
    )
    prefix = "[DRY-RUN] " if args.dry_run else "[UPLOADED] "
    print(
        f"{prefix}{manifest['repo']}@{manifest['release_tag']} "
        f"(run_tag={manifest['run_tag']}, count={len(manifest['checkpoints'])})"
    )
    for e in manifest["checkpoints"]:
        fit = e.get("best_ppo_fitness")
        it = e.get("best_iteration")
        print(
            f"  - {e['alias']:14s} -> {e['asset']:16s} "
            f"({e['size_bytes'] / (1024 * 1024):.2f} MiB, sha={e['sha256'][:10]}, "
            f"iter={it}, best={fit})"
        )
    return 0


def cmd_pull(args: argparse.Namespace) -> int:
    aliases = (
        [a.strip() for a in args.aliases.split(",") if a.strip()]
        if args.aliases
        else None
    )
    manifest, pulled = pull_checkpoints(
        args.dest,
        repo=args.repo,
        release_tag=args.release_tag,
        aliases=aliases,
        timeout=args.timeout,
    )
    spec = format_extra_checkpoints(pulled)
    print(
        f"[PULLED] {manifest['repo']}@{manifest['release_tag']} "
        f"(run_tag={manifest['run_tag']}, updated={manifest['updated_utc']})"
    )
    for alias, path in pulled:
        print(f"  - {alias}: {path}")
    print(f"EXTRA_CHECKPOINTS={spec}")
    return 0


def cmd_kaggle_eval(args: argparse.Namespace) -> int:
    aliases = (
        [a.strip() for a in args.aliases.split(",") if a.strip()]
        if args.aliases
        else None
    )
    manifest, pulled = pull_checkpoints(
        args.dest,
        repo=args.repo,
        release_tag=args.release_tag,
        aliases=aliases,
        timeout=args.timeout,
    )
    spec = format_extra_checkpoints(pulled)
    print(
        f"[SYNCED] run_tag={manifest['run_tag']} updated={manifest['updated_utc']} "
        f"checkpoints={spec}",
        flush=True,
    )
    out_json = Path(args.output)
    out_md = Path(args.report_out) if args.report_out else out_json.with_suffix(".md")
    eval_cmd = [
        sys.executable,
        "-m",
        "rl.eval_compare",
        "--extra-checkpoints",
        spec,
        "--env",
        "sim",
        "--stage",
        args.stage,
        "--difficulty",
        args.difficulty,
        "--seed-start",
        str(args.seed_start),
        "--episodes",
        str(args.episodes),
        "--eval-policy",
        args.eval_policy,
        "--jobs",
        str(args.jobs),
        "--output",
        str(out_json),
    ]
    for flag in (
        "ai_noncapital_walls",
        "continue_after_capital",
        "conquest_edge_fixes",
        "rome_capture_effects",
        "peace_treaty",
        "loyalty",
        "amenities",
        "war_weariness",
    ):
        if getattr(args, flag, False):
            eval_cmd.append("--" + flag.replace("_", "-"))
    if getattr(args, "victory_capitals", None) is not None:
        eval_cmd.extend(["--victory-capitals", str(args.victory_capitals)])
    if getattr(args, "timeout_reward_mode", None) is not None:
        eval_cmd.extend(["--timeout-reward-mode", str(args.timeout_reward_mode)])
    if getattr(args, "max_turns", None) is not None:
        eval_cmd.extend(["--max-turns", str(args.max_turns)])
    if getattr(args, "obs_units_columns", 16) != 16:
        eval_cmd.extend(["--obs-units-columns", str(args.obs_units_columns)])
    if getattr(args, "obs_cities_columns", 16) != 16:
        eval_cmd.extend(["--obs-cities-columns", str(args.obs_cities_columns)])
    print("RUN:", " ".join(eval_cmd), flush=True)
    if args.dry_run:
        return 0
    r1 = subprocess.run(eval_cmd, check=False)
    if r1.returncode != 0:
        return r1.returncode
    rep_cmd = [
        sys.executable,
        "-m",
        "eval.discovery_report",
        str(out_json),
        "--out",
        str(out_md),
    ]
    print("RUN:", " ".join(rep_cmd), flush=True)
    r2 = subprocess.run(rep_cmd, check=False)
    if r2.returncode == 0 and out_md.is_file():
        print("\n" + out_md.read_text(encoding="utf-8"))
    return r2.returncode


def import_tar_checkpoints(
    tar_path: Path,
    dest: Path,
    *,
    checkpoint_names: tuple[str, ...] = ("best_ppo.pt",),
    overwrite: bool = False,
) -> list[tuple[str, Path]]:
    """Safely extract whitelisted `.pt` checkpoints from a Kaggle output `.tar.gz`.

    Enforces AGENTS.md §1.3: rejects symlinks/hardlinks/path traversal, extracts only
    selected regular `.pt` files within `MAX_CKPT_BYTES` and without sensitive name tokens.
    """
    if not tar_path.is_file():
        raise FileNotFoundError(f"Archive not found: {tar_path}")
    wanted = frozenset(checkpoint_names)
    dest.mkdir(parents=True, exist_ok=True)
    extracted: list[tuple[str, Path]] = []
    seen_targets: set[Path] = set()
    with tarfile.open(tar_path, mode="r:*") as tf:
        for member in tf.getmembers():
            if not member.isfile() or member.issym() or member.islnk():
                continue
            norm_name = member.name.replace("\\", "/")
            if norm_name.startswith("/") or re.match(r"^[A-Za-z]:", norm_name):
                raise ValueError(
                    f"Refusing unsafe archive member path: {member.name!r}"
                )
            raw_parts = Path(norm_name).parts
            if not raw_parts or ".." in raw_parts:
                raise ValueError(
                    f"Refusing unsafe archive member path: {member.name!r}"
                )
            parts = tuple(p for p in raw_parts if p not in ("", "."))
            if not parts:
                continue
            name = parts[-1]
            if Path(name).suffix.lower() != ".pt" or name not in wanted:
                continue
            lower_name = name.lower()
            for tok in FORBIDDEN_NAME_TOKENS:
                if tok in lower_name:
                    raise ValueError(
                        f"Refusing sensitive filename in archive: {member.name!r}"
                    )
            if member.size <= 0:
                raise ValueError(
                    f"Refusing empty checkpoint in archive: {member.name!r}"
                )
            if member.size > MAX_CKPT_BYTES:
                raise ValueError(
                    f"Checkpoint exceeds {MAX_CKPT_BYTES // (1024 * 1024)} MiB safety cap: "
                    f"{member.name!r} ({member.size} B)"
                )
            run_dir = parts[-2] if len(parts) >= 2 else "imported"
            if (
                run_dir in ("", ".", "..", "/", "\\")
                or "/" in run_dir
                or "\\" in run_dir
                or ":" in run_dir
            ):
                raise ValueError(
                    f"Refusing unsafe run directory in archive: {member.name!r}"
                )
            m = RUN_DIR_RE.match(run_dir)
            alias = validate_alias(m.group("stage") if m else run_dir[:48])
            out_dir = (dest / run_dir).resolve()
            dest_resolved = dest.resolve()
            if dest_resolved not in out_dir.parents and out_dir != dest_resolved:
                raise ValueError(f"Refusing path escape in archive: {member.name!r}")
            target = out_dir / name
            if target in seen_targets:
                raise ValueError(
                    f"Duplicate checkpoint destination in archive: {target}"
                )
            seen_targets.add(target)
            if target.exists() and not overwrite:
                extracted.append((alias, target))
                continue
            src = tf.extractfile(member)
            if src is None:
                continue
            out_dir.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(target.suffix + ".part")
            with src, tmp.open("wb") as out:
                shutil.copyfileobj(src, out)
            tmp.replace(target)
            validate_checkpoint_path(target)
            extracted.append((alias, target))
    if not extracted:
        raise ValueError(
            f"No matching checkpoints ({', '.join(sorted(wanted))}) found in {tar_path}"
        )
    return extracted


def cmd_import_tar(args: argparse.Namespace) -> int:
    names = tuple(n.strip() for n in args.checkpoint_names.split(",") if n.strip()) or (
        "best_ppo.pt",
    )
    extracted = import_tar_checkpoints(
        args.archive,
        args.dest,
        checkpoint_names=names,
        overwrite=args.overwrite,
    )
    print(f"[IMPORTED] {args.archive.name} -> {args.dest} (count={len(extracted)})")
    for alias, path in extracted:
        print(
            f"  - {alias:14s} -> {path} "
            f"({path.stat().st_size / (1024 * 1024):.2f} MiB, sha={sha256_file(path)[:10]})"
        )
    if args.push:
        items = [(alias, alias, path) for alias, path in extracted]
        manifest = push_checkpoints(
            items,
            repo=args.repo,
            release_tag=args.release_tag,
            run_tag=args.run_tag or args.archive.stem,
            dry_run=args.dry_run,
        )
        prefix = "[DRY-RUN] " if args.dry_run else "[UPLOADED] "
        print(
            f"{prefix}{manifest['repo']}@{manifest['release_tag']} "
            f"(run_tag={manifest['run_tag']}, count={len(manifest['checkpoints'])})"
        )
    return 0


def cmd_run_and_push(args: argparse.Namespace) -> int:
    cmd = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        raise ValueError("Provide a training command after `--`")
    print("RUN:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, check=False)
    print(f"[TRAIN FINISHED] exit_code={proc.returncode}", flush=True)
    try:
        push_args = argparse.Namespace(
            runs_dir=args.runs_dir,
            run_tag=args.run_tag,
            checkpoint_name=args.checkpoint_name,
            stages=args.stages,
            checkpoints=None,
            include=args.include,
            repo=args.repo,
            release_tag=args.release_tag,
            dry_run=args.dry_run,
        )
        cmd_push(push_args)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"[AUTO-SYNC FAILED] {exc}", file=sys.stderr)
        return proc.returncode or 1
    return proc.returncode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.sync_ckpts",
        description="Auto-sync trained .pt checkpoints via GitHub Releases for Kaggle/cloud.",
    )
    sub = parser.add_subparsers(dest="subcmd", required=True)

    def add_common_release(p: argparse.ArgumentParser) -> None:
        p.add_argument("--repo", default=DEFAULT_REPO)
        p.add_argument("--release-tag", default=DEFAULT_RELEASE_TAG)

    p_push = sub.add_parser("push", help="Upload latest or named .pt checkpoints")
    add_common_release(p_push)
    p_push.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p_push.add_argument(
        "--run-tag",
        help="Gate run tag to upload (default: auto-detect newest best_ppo.pt)",
    )
    p_push.add_argument("--checkpoint-name", default="best_ppo.pt")
    p_push.add_argument(
        "--stages",
        help="Optional comma-separated stage filter (e.g. k8,assembly,contact)",
    )
    p_push.add_argument(
        "--checkpoints",
        help="Explicit ALIAS=PATH[,ALIAS=PATH...] instead of auto-discovery",
    )
    p_push.add_argument(
        "--include",
        help="Additional reference ALIAS=PATH[,ALIAS=PATH...] appended to discovered set",
    )
    p_push.add_argument("--dry-run", action="store_true")
    p_push.set_defaults(func=cmd_push)

    p_pull = sub.add_parser(
        "pull", help="Download and SHA-256-verify latest checkpoints"
    )
    add_common_release(p_pull)
    p_pull.add_argument("--dest", type=Path, default=Path("runs/synced_ckpts"))
    p_pull.add_argument("--aliases", help="Optional comma-separated aliases to pull")
    p_pull.add_argument("--timeout", type=int, default=120)
    p_pull.set_defaults(func=cmd_pull)

    p_kag = sub.add_parser(
        "kaggle-eval", help="Pull latest checkpoints and run rl.eval_compare + report"
    )
    add_common_release(p_kag)
    p_kag.add_argument("--dest", type=Path, default=Path("runs/synced_ckpts"))
    p_kag.add_argument("--aliases", help="Optional comma-separated aliases to evaluate")
    p_kag.add_argument("--timeout", type=int, default=120)
    p_kag.add_argument("--stage", default="medieval")
    p_kag.add_argument("--difficulty", default="prince")
    p_kag.add_argument("--seed-start", type=int, default=276000)
    p_kag.add_argument("--episodes", type=int, default=200)
    p_kag.add_argument("--eval-policy", default="greedy")
    p_kag.add_argument("--jobs", type=int, default=4)
    p_kag.add_argument("--output", default="/kaggle/working/ab_latest.json")
    p_kag.add_argument("--report-out")
    p_kag.add_argument("--ai-noncapital-walls", action="store_true")
    p_kag.add_argument("--continue-after-capital", action="store_true")
    p_kag.add_argument("--victory-capitals", choices=("all", *map(str, range(1, 8))))
    p_kag.add_argument("--timeout-reward-mode", choices=("sparse", "yield_gap"))
    p_kag.add_argument(
        "--conquest-edge-fixes",
        action="store_true",
        help="Opt-in S47 b1 flag (forwarded to rl.eval_compare)",
    )
    p_kag.add_argument(
        "--rome-capture-effects",
        action="store_true",
        help="Opt-in S47 b1 flag (forwarded to rl.eval_compare)",
    )
    p_kag.add_argument(
        "--peace-treaty",
        action="store_true",
        help="Opt-in S48 b2 flag (forwarded to rl.eval_compare)",
    )
    p_kag.add_argument(
        "--loyalty",
        action="store_true",
        help="Opt-in S49 b3 flag (forwarded to rl.eval_compare; requires A50)",
    )
    p_kag.add_argument(
        "--amenities",
        action="store_true",
        help="Opt-in S50 b4 flag (forwarded to rl.eval_compare; requires A51)",
    )
    p_kag.add_argument(
        "--war-weariness",
        action="store_true",
        help="Opt-in S51 b5 flag (forwarded to rl.eval_compare; requires --amenities and A52)",
    )
    p_kag.add_argument(
        "--max-turns",
        type=int,
        choices=(120,),
        help="Optional explicit medieval T120 horizon (forwarded to rl.eval_compare; requires A52)",
    )
    p_kag.add_argument(
        "--obs-units-columns",
        type=int,
        choices=(16, 18),
        default=16,
        help="Unit observation width (16 default omitted; 18 forwarded to rl.eval_compare)",
    )
    p_kag.add_argument(
        "--obs-cities-columns",
        type=int,
        choices=(16, 20),
        default=16,
        help="City observation width (16 default omitted; 20 forwarded to rl.eval_compare)",
    )
    p_kag.add_argument("--dry-run", action="store_true")
    p_kag.set_defaults(func=cmd_kaggle_eval)

    p_imp = sub.add_parser(
        "import-tar",
        help="Safely extract .pt checkpoints from a Kaggle .tar.gz output archive",
    )
    add_common_release(p_imp)
    p_imp.add_argument("archive", type=Path, help="Path to downloaded .tar.gz archive")
    p_imp.add_argument("--dest", type=Path, default=Path("runs/imported_ckpts"))
    p_imp.add_argument(
        "--checkpoint-names",
        default="best_ppo.pt",
        help="Comma-separated .pt filenames to extract (default: best_ppo.pt)",
    )
    p_imp.add_argument("--overwrite", action="store_true")
    p_imp.add_argument(
        "--push",
        action="store_true",
        help="Also upload extracted .pt checkpoints to the rolling GitHub Release",
    )
    p_imp.add_argument("--run-tag", help="Manifest run_tag when used with --push")
    p_imp.add_argument("--dry-run", action="store_true")
    p_imp.set_defaults(func=cmd_import_tar)

    p_run = sub.add_parser(
        "run-and-push",
        help="Run a local training command, then automatically upload its checkpoints",
    )
    add_common_release(p_run)
    p_run.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p_run.add_argument("--run-tag", help="Run tag to upload after training finishes")
    p_run.add_argument("--checkpoint-name", default="best_ppo.pt")
    p_run.add_argument("--stages", help="Optional comma-separated stage filter")
    p_run.add_argument("--include", help="Additional reference ALIAS=PATH checkpoints")
    p_run.add_argument("--dry-run", action="store_true")
    p_run.add_argument("command", nargs=argparse.REMAINDER)
    p_run.set_defaults(func=cmd_run_and_push)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
