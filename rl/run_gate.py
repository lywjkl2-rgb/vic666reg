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


def training_args(common):
    return common + [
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
    ]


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
    opts = training_args(common) + [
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


def gate_g():
    return countdown_gate(
        "g20",
        "prince",
        4100000,
        60000000,
        [
            ("k1", 4, 0.50),
            ("k2", 6, 0.50),
            ("k4", 10, 0.45),
            ("k8", 16, 0.40),
            ("assembly", 22, 0.25),
            ("contact", 30, 0.1875),
        ],
    )


def gate_h(init_weights=None):
    return countdown_gate(
        "h21",
        "king",
        5100000,
        70000000,
        [
            ("k1", 4, 0.50),
            ("k2", 6, 0.50),
            ("k4", 10, 0.48),
            ("k8", 16, 0.47),
            ("hp150", 18, 0.20),
            ("assembly", 22, 0.17),
            ("contact", 30, 0.13),
        ],
        init_weights,
    )


def countdown_gate(tag, difficulty, seed_start, env_start, stages, init_weights=None):
    common = ["--stage", "medieval", "--difficulty", difficulty]
    king = difficulty == "king"
    contact_tag = tag if king else "c15"
    steps = []
    for split, n, seed in [("tr", 32, seed_start), ("va", 16, seed_start + 100000)]:
        pools = [
            (
                f"{tag}_{split}_cd",
                "capture_countdown",
                ["--turns-before-capture", "1,2,4,8"],
            )
        ]
        if king:
            pools.append(
                (f"{tag}_{split}_hp150", "siege_contact", ["--max-known-hp", "150"])
            )
        pools.extend(
            [
                (
                    f"{tag}_{split}_assembly",
                    "siege_contact",
                    ["--min-units", "4", "--max-dist", "2"],
                ),
                (
                    f"{contact_tag}_{split}_contact",
                    "siege_contact",
                    ["--min-units", "2", "--max-dist", "3"] if king else [],
                ),
            ]
        )
        for i, (name, target, flags) in enumerate(pools):
            if king:
                flags += ["--max-seeds", str(max(n * 20, 600))]
            output = (
                ["--output-prefix", f"runs/{name}"]
                if target == "capture_countdown"
                else ["--output", f"runs/{name}.jsonl"]
            )
            steps.append(
                {
                    "name": name,
                    "module": "relay",
                    "args": common
                    + [
                        "--target",
                        target,
                        "--policies",
                        "conquest",
                        "--size",
                        str(n),
                        "--seed-start",
                        str(seed + i * 10000),
                    ]
                    + flags
                    + output,
                }
            )

    previous = None
    for i, (label, limit, threshold) in enumerate(stages):
        name = f"{tag}_{label}"
        prefix = contact_tag if label == "contact" else tag
        suffix = "cd_" + label if label.startswith("k") else label
        pool = f"runs/{prefix}_tr_{suffix}.jsonl"
        args = training_args(common) + [
            "--env-seed-start",
            str(env_start + i * 1000000),
            "--out",
            f"runs/{name}",
            "--relay-max-turns",
            str(limit),
            "--eval-relay-pool",
            f"runs/{prefix}_va_{suffix}.jsonl",
        ]
        if previous:
            prior_name, prior_pool = previous
            args += [
                "--relay-pool",
                f"{pool},{prior_pool}",
                "--relay-pool-weights",
                "0.80,0.20",
                "--init-weights",
                f"runs/{prior_name}/best_ppo.pt",
            ]
        else:
            args += ["--relay-pool", pool]
            if init_weights:
                args += ["--init-weights", str(init_weights)]
        steps.append(
            {
                "name": name,
                "module": "ppo",
                "args": args,
                "min_pool0_conquests": 25 if i == 0 else 0,
                "min_best_fitness": threshold,
            }
        )
        previous = name, pool
    return steps


def option(args, key):
    if args.count(key) != 1 or args.index(key) + 1 >= len(args):
        raise ValueError(f"Expected one {key} value")
    return args[args.index(key) + 1]


def relay_outputs(args, force):
    if "--output-prefix" not in args:
        return [Path(option(args, "--output"))]
    from .relay import countdown_keys

    prefix = option(args, "--output-prefix")
    flag = "--turns-before-capture"
    keys = countdown_keys(option(args, flag) if flag in args else "1,2,4,8")
    paths = {k: Path(f"{prefix}_k{k}.jsonl") for k in keys}
    pending = [str(k) for k, p in paths.items() if not p.is_file()]
    if not force and pending and len(pending) < len(paths):
        if flag in args:
            args[args.index(flag) + 1] = ",".join(pending)
        else:
            args.extend([flag, ",".join(pending)])
    return list(paths.values())


POOL_METRICS = ("conquests", "burst_conquests", "sustained_conquests", "hp_delta_count")


def metrics(rows):
    best = max(
        (r["best_ppo_fitness"] for r in rows if r.get("best_ppo_fitness") is not None),
        default=None,
    )
    return {
        "best": best,
        **{k: pool_totals(rows, k) for k in POOL_METRICS},
    }


def table(steps, results):
    lines = [
        "| 단계 | pool_conq | burst | sustained | hp_delta_count | best | 판정 |",
        "|---|---|---|---|---|---:|---|",
    ]
    for step, (status, data) in zip(steps, results, strict=True):
        cols = [step["name"]]
        cols.extend(
            json.dumps(data[key], sort_keys=True) if key in data else "—"
            for key in POOL_METRICS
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


def finished(rows, total):
    return bool(rows) and (
        rows[-1]["iteration"] >= total or rows[-1].get("stopped_on_gate_pass") is True
    )


def execute(steps, opts, emit, stamp):
    results = [(UNSEEN, {}) for _ in steps]
    try:
        for index, step in enumerate(steps):
            name = step["name"]
            module = step["module"]
            args = list(step["args"])
            train = module == "ppo"
            targets = (
                [Path(option(args, "--out"))]
                if train
                else relay_outputs(args, opts.force)
            )
            cmd = [sys.executable, "-m", "rl." + module]
            skip = False
            if train:
                log = targets[0] / "train.jsonl"
                total = int(option(args, "--updates"))
                if total < 1 or "--resume" in args:
                    raise ValueError(
                        "Use positive target --updates and let run_gate manage --resume"
                    )
                rows = list(read_log(log)) if log.is_file() and not opts.force else []
                completed = rows[-1]["iteration"] if rows else 0
                skip = finished(rows, total)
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
                if opts.stop_on_gate_pass:
                    if fitness is not None:
                        args += ["--stop-best-fitness", str(fitness)]
                    if minimum:
                        args += ["--stop-min-pool0-conquests", str(minimum)]
                emit(
                    f"{name} gate pool_conq[0] >= {minimum} AND best >= {fitness if fitness is not None else 'off'}"
                )
            else:
                skip = all(t.is_file() for t in targets) and not opts.force
            emit(f"{'SKIP' if skip else 'RUN'} {subprocess.list2cmdline(cmd + args)}")
            if opts.dry_run:
                continue
            results[index] = (FAIL, {})
            if not skip:
                for target in targets:
                    if opts.force and target.exists():
                        backup(target, stamp)
                run_child(cmd + args, emit)
            if not train:
                for target in targets:
                    if not target.is_file() or not target.stat().st_size:
                        raise ValueError(f"Missing relay output {target}")
                results[index] = (PASS, {})
                continue
            if not skip:
                rows = list(read_log(log))
            if not finished(rows, total):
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
    src.add_argument("--preset", choices=["gate_f", "gate_g", "gate_h"])
    src.add_argument("--config", type=Path)
    parser.add_argument("--log-dir", type=Path, default=Path("runs/gate_logs"))
    parser.add_argument(
        "--init-weights", type=Path, help="Optional Gate-G weights for Gate-H k1"
    )
    parser.add_argument("--stop-on-gate-pass", action="store_true")
    parser.add_argument("--sil-balance-pools", action="store_true")
    parser.add_argument("--shaping-coef", type=float)
    for flag in ("--force", "--dry-run", "--no-keep-awake"):
        parser.add_argument(flag, action="store_true")
    opts = parser.parse_args(argv)
    if opts.init_weights and opts.preset != "gate_h":
        parser.error("--init-weights requires --preset gate_h")
    if opts.preset == "gate_h":
        steps = gate_h(opts.init_weights)
    elif opts.preset:
        steps = {"gate_f": gate_f, "gate_g": gate_g}[opts.preset]()
    else:
        steps = json.loads(opts.config.read_text(encoding="utf-8-sig"))["steps"]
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
