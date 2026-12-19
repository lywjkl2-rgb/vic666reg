"""Run local relay / PPO steps with checkpoint-aware promotion gates."""

import argparse
import ctypes
import json
import math
import os
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from .log_summary import number, pool_totals, read_log

PASS, FAIL, UNSEEN = "✅ 통과", "❌ 실패", "⬜ 미관측"


@contextmanager
def keep_awake(enabled=True):
    if not enabled or sys.platform != "win32":
        yield
        return
    state = ctypes.windll.kernel32.SetThreadExecutionState
    if not state(0x80000001):
        raise OSError("SetThreadExecutionState failed")
    try:
        yield
    finally:
        state(0x80000000)


def gate_f():
    common = ["--stage", "medieval", "--difficulty", "prince"]
    steps = []
    for split, n, seed in [("tr", 32, 3700000), ("va", 16, 3800000)]:
        name = f"f18_{split}_hp125"
        steps.append(
            {
                "name": name,
                "module": "relay",
                "args": common
                + [
                    "--target",
                    "siege_contact",
                    "--policies",
                    "conquest",
                    "--max-known-hp",
                    "125",
                    "--size",
                    str(n),
                    "--seed-start",
                    str(seed),
                    "--output",
                    f"runs/{name}.jsonl",
                ],
            }
        )
    opts = common + [
        "--env",
        "sim",
        "--profile",
        "local_rtx3050",
        "--workers",
        "6",
        "--envs-per-worker",
        "2",
        "--steps",
        "512",
        "--mode",
        "sparse",
        "--sil-coef",
        "0.1",
        "--sil-capacity",
        "8192",
        "--sil-updates",
        "2",
        "--amp",
        "--lr",
        "1e-4",
        "--lr-schedule",
        "adaptive",
        "--target-kl",
        "0.02",
        "--eval-jobs",
        "4",
        "--eval-interval",
        "5",
        "--eval-seeds",
        "16",
        "--compact-log",
        "--updates",
        "35",
        "--relay-pool-weights",
        "0.80,0.20",
    ]
    previous = "c15_hp75"
    for i, hp in enumerate((100, 125, 150)):
        name = f"f18_hp{hp}"
        prefix = "f18" if hp == 125 else "c15"
        review = "f18" if hp == 150 else "c15"
        steps.append(
            {
                "name": name,
                "module": "ppo",
                "min_pool0_conquests": 25,
                "min_best_fitness": 0.25,
                "args": opts
                + [
                    "--env-seed-start",
                    str(50000000 + i * 1000000),
                    "--relay-pool",
                    f"runs/{prefix}_tr_hp{hp}.jsonl,runs/{review}_tr_hp{hp - 25}.jsonl",
                    "--eval-relay-pool",
                    f"runs/{prefix}_va_hp{hp}.jsonl",
                    "--relay-max-turns",
                    str(14 + i * 4),
                    "--init-weights",
                    f"runs/{previous}/best_ppo.pt",
                    "--out",
                    f"runs/{name}",
                ],
            }
        )
        previous = name
    return steps


def option(args, key):
    if args.count(key) != 1 or args.index(key) + 1 >= len(args):
        raise ValueError(f"Expected one {key} value")
    return args[args.index(key) + 1]


def metrics(rows):
    best = max(
        (r["best_ppo_fitness"] for r in rows if r.get("best_ppo_fitness") is not None),
        default=None,
    )
    return {
        "best": best,
        **{
            k: pool_totals(rows, k)
            for k in ("conquests", "burst_conquests", "sustained_conquests")
        },
    }


def table(steps, results):
    lines = [
        "| 단계 | pool_conq | burst | sustained | best | 판정 |",
        "|---|---|---|---|---:|---|",
    ]
    for step, (status, data) in zip(steps, results, strict=True):
        cols = [step["name"]]
        cols.extend(
            json.dumps(data[key], sort_keys=True) if key in data else "—"
            for key in ("conquests", "burst_conquests", "sustained_conquests")
        )
        cols.extend([number(data.get("best")), status])
        lines.append("| " + " | ".join(cols) + " |")
    return "\n".join(lines)


def run_child(cmd, emit):
    with subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    ) as proc:
        for line in proc.stdout:
            emit(line.rstrip())
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, cmd)


def backup(target, stamp):
    # Never delete prior runs. Only move a recognized run or a JSONL output.
    if target.is_symlink() or not (
        (target.is_dir() and (target / "train.jsonl").is_file())
        or (target.is_file() and target.suffix == ".jsonl")
    ):
        raise ValueError(f"Cannot back up unrecognized output {target}")
    target.rename(target.with_name(target.name + ".bak-" + stamp))


def execute(steps, opts, emit, stamp):
    results = [(UNSEEN, {}) for _ in steps]
    try:
        for index, step in enumerate(steps):
            name = step["name"]
            module = step["module"]
            args = list(step["args"])
            train = module == "ppo"
            target = Path(option(args, "--out" if train else "--output"))
            log = target / "train.jsonl"
            cmd = [sys.executable, "-m", "rl." + module]
            skip = False
            if train:
                total = int(option(args, "--updates"))
                if total < 1 or "--resume" in args:
                    raise ValueError(
                        "Use positive target --updates and let run_gate manage --resume"
                    )
                rows = list(read_log(log)) if log.is_file() and not opts.force else []
                completed = rows[-1]["iteration"] if rows else 0
                skip = completed >= total
                if completed and not skip:
                    args[args.index("--updates") + 1] = str(total - completed)
                    if "--init-weights" in args:
                        pos = args.index("--init-weights")
                        del args[pos : pos + 2]
                    args.append("--resume")
                if opts.sil_balance_pools and "--sil-balance-pools" not in args:
                    args.append("--sil-balance-pools")
                if opts.shaping_coef is not None:
                    if "--shaping-coef" in args:
                        args[args.index("--shaping-coef") + 1] = str(opts.shaping_coef)
                    else:
                        args.extend(["--shaping-coef", str(opts.shaping_coef)])
                minimum = step.get("min_pool0_conquests", 0)
                fitness = step.get("min_best_fitness")
                emit(
                    f"{name} gate pool_conq[0] >= {minimum} AND best >= {fitness if fitness is not None else 'off'}"
                )
            else:
                skip = target.is_file() and not opts.force
            emit(f"{'SKIP' if skip else 'RUN'} {subprocess.list2cmdline(cmd + args)}")
            if opts.dry_run:
                continue
            results[index] = (FAIL, {})
            if not skip:
                if opts.force and target.exists():
                    backup(target, stamp)
                run_child(cmd + args, emit)
            if not train:
                if not target.is_file() or not target.stat().st_size:
                    raise ValueError(f"Missing relay output {target}")
                results[index] = (PASS, {})
                continue
            if not skip:
                rows = list(read_log(log))
            if not rows or rows[-1]["iteration"] < total:
                raise ValueError(f"Incomplete training log {log}")
            data = metrics(rows)
            wins = data["conquests"].get("0", 0)
            best = data["best"]
            if wins < minimum or (
                fitness is not None
                and (best is None or not math.isfinite(best) or best < fitness)
            ):
                emit(
                    f"STOP {name} · pool_conq[0]={wins} (min {minimum}), best={best} (min {fitness})"
                )
                results[index] = (FAIL, data)
                break
            results[index] = (PASS, data)
    finally:
        emit(table(steps, results))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--preset", choices=["gate_f"])
    src.add_argument("--config", type=Path)
    parser.add_argument("--log-dir", type=Path, default=Path("runs/gate_logs"))
    parser.add_argument("--sil-balance-pools", action="store_true")
    parser.add_argument("--shaping-coef", type=float)
    for flag in ("--force", "--dry-run", "--no-keep-awake"):
        parser.add_argument(flag, action="store_true")
    opts = parser.parse_args(argv)
    steps = (
        gate_f()
        if opts.preset
        else json.loads(opts.config.read_text(encoding="utf-8-sig"))["steps"]
    )
    if not steps or any(
        s["module"] not in ("ppo", "relay") or not isinstance(s["args"], list)
        for s in steps
    ):
        parser.error("Expected steps with module relay or ppo and an args list")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    if opts.dry_run:
        execute(steps, opts, print, stamp)
        return
    opts.log_dir.mkdir(parents=True, exist_ok=True)
    with (opts.log_dir / f"gate-{stamp}.log").open("x", encoding="utf-8") as log:

        def emit(line):
            print(line, file=log, flush=True)
            print(line, flush=True)

        with keep_awake(not opts.no_keep_awake):
            execute(steps, opts, emit, stamp)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
