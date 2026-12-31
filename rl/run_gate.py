"""Run local relay / PPO steps with checkpoint-aware promotion gates."""

import argparse
import ctypes
import json
import math
import os
import re
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from .cli import positive_int
from .log_summary import number, pool_totals, read_log
from .obs_layout import OBS_CITIES_LAYOUTS, OBS_UNITS_LAYOUTS
from .relay import (
    COUNTDOWNS,
    DIFFICULTIES,
    HORIZONS,
    REAR_SEEDS_PER_START,
    add_rear_args,
    countdown_paths,
    parse_sim_args,
    rear_fraction,
    v06_overrides,
)
from .rewards import (
    default_bootstrap,
    validate_draw_penalty,
    validate_eval_score_mode,
    validate_resume_objective,
)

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


def training_args(common, val_size):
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
        str(val_size),
        "--compact-log",
        "--updates",
        "35",
    ]


def size_tag(tag, train_size, val_size):
    if train_size < 1 or not 1 <= val_size <= 100000:
        raise ValueError(
            "Expected positive --train-size and --val-size (at most 100000 validation games)"
        )
    if (train_size, val_size) == (32, 16):
        return tag
    return f"{tag}_s{train_size}_v{val_size}"


def pool_step(common, name, size, seed, flags, *, target="siege_contact", budget=None):
    output = (
        ["--output-prefix", f"runs/{name}"]
        if target in COUNTDOWNS
        else ["--output", f"runs/{name}.jsonl"]
    )
    args = common + ["--target", target, "--policies", "conquest"]
    search = ["--size", str(size), "--seed-start", str(seed)]
    # Keep the existing Gate-F command line order for saved dry-run plans.
    args.extend(
        flags + search
        if flags[:1] == ["--max-known-hp"] and budget is None
        else search + flags
    )
    if budget is not None:
        args += ["--max-seeds", str(budget)]
    return {"name": name, "module": "relay", "args": args + output}


def _wall_tag(base, enabled):
    return f"{base}_wall_ovf" if enabled else base


def gate_f(train_size=32, val_size=16, *, ai_capital_wall_overflow_cap=False):
    common = ["--stage", "medieval", "--difficulty", "prince"]
    tag = size_tag(_wall_tag("f18", ai_capital_wall_overflow_cap), train_size, val_size)
    scaled = tag != "f18"
    if train_size * 10 > 100000:
        raise ValueError("Training seed budget overlaps validation seeds")
    steps = []
    for split, n, seed in [("tr", train_size, 3700000), ("va", val_size, 3800000)]:
        # Legacy Gate-F uses existing C15 pools. Scaled runs need their own copies.
        levels = (75, 100, 125, 150) if scaled else (125,)
        for hp in levels:
            if split == "va" and hp == 75:
                continue
            steps.append(
                pool_step(
                    common,
                    f"{tag}_{split}_hp{hp}",
                    n,
                    seed,
                    ["--max-known-hp", str(hp)],
                    budget=10 * n if scaled else None,
                )
            )
    opts = training_args(common, val_size) + ["--relay-pool-weights", "0.80,0.20"]
    previous = "c15_hp75"
    for i, hp in enumerate((100, 125, 150)):
        name = f"{tag}_hp{hp}"
        prefix = tag if scaled or hp == 125 else "c15"
        review = tag if scaled or hp == 150 else "c15"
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


def gate_g(
    train_size=32, val_size=16, init_weights=None, *, ai_capital_wall_overflow_cap=False
):
    return countdown_gate(
        _wall_tag("g20", ai_capital_wall_overflow_cap),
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
        train_size,
        val_size,
        init_weights,
    )


def gate_h(
    init_weights=None, train_size=32, val_size=16, *, ai_capital_wall_overflow_cap=False
):
    return countdown_gate(
        _wall_tag("h21", ai_capital_wall_overflow_cap),
        "king",
        5100000,
        70000000,
        [
            ("k1", 4, 0.50),
            ("k2", 6, 0.50),
            ("k4", 10, 0.48),
            ("k8", 16, 0.47),
            ("hp150", 18, 0.20),
            ("assembly", 22, 0.14),
            ("contact", 30, 0.08),
        ],
        train_size,
        val_size,
        init_weights,
    )


def gate_i(
    init_weights=None, train_size=32, val_size=16, *, ai_capital_wall_overflow_cap=False
):
    return countdown_gate(
        _wall_tag("i22", ai_capital_wall_overflow_cap),
        "emperor",
        6100000,
        80000000,
        [
            ("k1", 4, 0.50),
            ("k2", 6, 0.50),
            ("k4", 10, 0.50),
            ("k8", 16, 0.37),
            ("hp150", 18, 0.17),
        ],
        train_size,
        val_size,
        init_weights,
    )


T120_STAGES = (
    ("k8", 16, 0.50),
    ("k16", 32, 0.45),
    ("k24", 48, 0.35),
    ("k36", 72, 0.25),
    ("k48", 96, 0.15),
)


def gate_t120(
    init_weights=None,
    train_size=32,
    val_size=16,
    *,
    difficulty="prince",
    ai_capital_walls=False,
    siege_no_move_and_fire=False,
    ai_capital_wall_overflow_cap=False,
    require_walled_target=False,
    min_rear_unit_dist=None,
    min_rear_unit_frac=None,
    include_close_siege=False,
    include_k48=False,
    include_t1=False,
    t1_relay_ratio=None,
    t1_relay_ratio_end=None,
    t1_pre_war_k=None,
    t1_pw0_weight=None,
):
    if t1_pw0_weight is not None:
        if not 0 < t1_pw0_weight < 1 or t1_pre_war_k not in (None, 0):
            raise ValueError("--t1-pw0-weight requires (0, 1) and pre-war k=0")
        t1_pre_war_k = 0
    if include_t1 and not include_k48:
        raise ValueError("include_t1 requires include_k48")
    if t1_relay_ratio_end is not None and (
        not include_t1 or t1_relay_ratio == 0 or not 0 <= t1_relay_ratio_end <= 1
    ):
        raise ValueError(
            "--t1-relay-ratio-end requires --include-t1, a positive starting ratio and a value in [0, 1]"
        )
    if t1_pre_war_k is not None and (
        not include_t1
        or t1_relay_ratio == 0
        or type(t1_pre_war_k) is not int
        or not 0 <= t1_pre_war_k < 120
    ):
        raise ValueError(
            "--t1-pre-war-k requires --include-t1, positive relay ratio and k in 0..119"
        )
    if difficulty not in DIFFICULTIES:
        raise ValueError("Unknown difficulty")
    # Keep pools and checkpoints separate when switching difficulty.
    base = "t120" if difficulty == "prince" else f"t120_{difficulty}"
    if ai_capital_walls:
        base += "_capital_walls"
    if siege_no_move_and_fire:
        base += "_siege_nmf"
    base = _wall_tag(base, ai_capital_wall_overflow_cap)
    if require_walled_target:
        base += "_walled"
    fraction = rear_fraction(min_rear_unit_dist, min_rear_unit_frac)
    rear_flags = []
    if fraction is not None:
        base += f"_rear{min_rear_unit_dist}_f{fraction}"
        rear_flags = [
            "--min-rear-unit-dist",
            str(min_rear_unit_dist),
            "--min-rear-unit-frac",
            str(fraction),
        ]
    if include_close_siege:
        # A completed single-pool k8 must not skip the new entry stage.
        base += "_siege"
    steps = countdown_gate(
        base,
        difficulty,
        4700000,
        72000000,
        T120_STAGES if include_k48 else T120_STAGES[:-1],
        train_size,
        val_size,
        init_weights,
        close_siege=include_close_siege,
        require_walled_target=require_walled_target,
        rear_flags=rear_flags,
    )
    if include_t1:
        # Only training uses relay pools. T1 evaluation stays fresh.
        k48 = steps[-1]
        tag = size_tag(base, train_size, val_size)
        name = f"{tag}_t1"
        args = k48["args"].copy()
        pos = args.index("--eval-relay-pool")
        del args[pos : pos + 2]
        for flag, value in (
            ("--env-seed-start", str(int(option(args, "--env-seed-start")) + 1000000)),
            ("--out", f"runs/{name}"),
            ("--relay-max-turns", "120"),
            (
                "--relay-ratio",
                "0.50" if t1_relay_ratio is None else str(t1_relay_ratio),
            ),
            ("--init-weights", f"runs/{k48['name']}/best_ppo.pt"),
        ):
            args[args.index(flag) + 1] = value
        override_option(args, "--relay-ratio-end", t1_relay_ratio_end)
        if t1_pre_war_k is not None:
            # Reserve a separate training band below k36/k48 (4700000) and
            # validation (4800000). Keep the existing T1 checkpoint separate.
            prefix = f"{tag}_tr_war"
            war_flags = ["--turns-before-war", str(t1_pre_war_k), *rear_flags]
            if rear_flags and require_walled_target:
                war_flags.append("--require-walled-target")
            # Defer this search until k48 has passed.
            steps.append(
                pool_step(
                    ["--stage", "medieval", "--difficulty", difficulty],
                    prefix,
                    train_size,
                    4600000,
                    war_flags,
                    target="pre_war_countdown",
                    budget=min(
                        100000,
                        max(
                            1000,
                            train_size * (REAR_SEEDS_PER_START if rear_flags else 100),
                        ),
                    ),
                ),
            )
            output = f"runs/{name}_pw{t1_pre_war_k}"
            capture = f"runs/{tag}_tr_cd_k36.jsonl"
            weights = "0.60,0.40"
            if t1_pw0_weight is not None:
                capture = option(k48["args"], "--relay-pool").split(",")[0]
                weights = f"{t1_pw0_weight},{1 - t1_pw0_weight}"
                output += f"_k48_w{t1_pw0_weight}"
            override_option(args, "--out", output)
            override_option(
                args,
                "--relay-pool",
                f"runs/{prefix}_pw{t1_pre_war_k}.jsonl,{capture}",
            )
            override_option(args, "--relay-pool-weights", weights)
        elif t1_relay_ratio == 0:
            for flag in ("--relay-pool", "--relay-pool-weights", "--relay-max-turns"):
                pos = args.index(flag)
                del args[pos : pos + 2]
        steps.append({**k48, "name": name, "args": args, "min_best_fitness": 0.05})
    # Preserve --start-from-step t120_k* / t120_t1 across difficulties.
    for step in steps:
        step["name"] = step["name"].replace(base, "t120", 1)
    return steps


def countdown_gate(
    base,
    difficulty,
    seed_start,
    env_start,
    stages,
    train_size,
    val_size,
    init_weights=None,
    *,
    close_siege=False,
    require_walled_target=False,
    rear_flags=(),
):
    common = ["--stage", "medieval", "--difficulty", difficulty]
    tag = size_tag(base, train_size, val_size)
    scaled = tag != base
    contact_tag = "c15" if tag == "g20" else tag
    keys = [label[1:] for label, _, _ in stages if label.startswith("k")]
    countdown_only = len(keys) == len(stages)
    # B-14b uses the extra offsets only for training.
    review = {"k8": "4", "k16": "12"} if close_siege else {}
    steps = []
    for split, n, seed in [
        ("tr", train_size, seed_start),
        ("va", val_size, seed_start + 100000),
    ]:
        # Keep the seed bands separate even if a large search exhausts its budget.
        king = difficulty == "king"
        emperor = difficulty == "emperor"
        if countdown_only:
            cd_budget = max(1500, n * 30) if "48" in keys else max(1000, n * 20)
            if difficulty != "prince":
                # S60 §3.1 recommends at least 3200 attempts for 128 king starts.
                cd_budget = max(3840, n * 30)
            if rear_flags:
                cd_budget = max(cd_budget, min(100000, n * REAR_SEEDS_PER_START))
            elif require_walled_target:
                cd_budget = max(cd_budget, n * 100)
            contact_budget = None
        elif emperor:
            cd_budget, contact_budget = max(n * 130, 4200), max(n * 30, 1000)
        elif king:
            cd_budget = contact_budget = max(n * 20, 600)
        elif scaled:
            cd_budget = max(200, math.ceil(200 * n / (32 if split == "tr" else 16)))
            contact_budget = 10 * n
        else:
            cd_budget = contact_budget = None
        offsets = keys
        if split == "tr" and review:
            offsets = sorted([*keys, *review.values()], key=int)
        cd_flags = ["--turns-before-capture", ",".join(offsets)]
        if require_walled_target:
            cd_flags.append("--require-walled-target")
        cd_flags.extend(rear_flags)
        pools = [(f"{tag}_{split}_cd", cd_flags)]
        if not countdown_only and (king or emperor):
            pools.append((f"{tag}_{split}_hp150", ["--max-known-hp", "150"]))
        if not countdown_only and (not emperor or split == "va"):
            pools.extend(
                [
                    (
                        f"{tag}_{split}_assembly",
                        ["--min-units", "4", "--max-dist", "2"],
                    ),
                    (
                        f"{contact_tag}_{split}_contact",
                        ["--min-units", "2", "--max-dist", "3"]
                        if king or emperor
                        else [],
                    ),
                ]
            )
        for i, (name, flags) in enumerate(pools):
            budget = cd_budget if i == 0 else contact_budget
            offset = i * max(10000, cd_budget or 0, contact_budget or 0)
            if split == "tr" and budget and offset + budget > 100000:
                raise ValueError("Training seed budget overlaps validation seeds")
            steps.append(
                pool_step(
                    common,
                    name,
                    n,
                    seed + offset,
                    flags,
                    target="capture_countdown" if i == 0 else "siege_contact",
                    budget=budget,
                )
            )

    prior_name = prior_pool = None
    for i, (label, limit, threshold) in enumerate(stages):
        if close_siege and label == "k8":
            limit = 24
        name = f"{tag}_{label}"
        prefix = contact_tag if label == "contact" else tag
        suffix = "cd_" + label if label.startswith("k") else label
        pool = f"runs/{prefix}_tr_{suffix}.jsonl"
        args = training_args(common, val_size) + [
            "--env-seed-start",
            str(env_start + i * 1000000),
            "--out",
            f"runs/{name}",
            "--relay-max-turns",
            str(limit),
            "--eval-relay-pool",
            f"runs/{prefix}_va_{suffix}.jsonl",
        ]
        if countdown_only:
            args += ["--relay-ratio", "1.0"]
        if label in review:
            args += [
                "--relay-pool",
                f"{pool},runs/{tag}_tr_cd_k{review[label]}.jsonl",
                "--relay-pool-weights",
                "0.70,0.30",
            ]
        elif prior_pool:
            args += [
                "--relay-pool",
                f"{pool},{prior_pool}",
                "--relay-pool-weights",
                "0.80,0.20",
            ]
        else:
            args += ["--relay-pool", pool]
        if prior_name:
            args += ["--init-weights", f"runs/{prior_name}/best_ppo.pt"]
        elif init_weights:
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
        prior_name, prior_pool = name, pool
    return steps


def override_option(args, flag, value):
    if value is None:
        return
    if flag in args:
        option(args, flag)  # Validate custom flags before overriding.
        args[args.index(flag) + 1] = str(value)
    else:
        args.extend([flag, str(value)])


def configure_selection(args, opts):
    """Reject incompatible scoring before launching any relay jobs."""
    override_option(args, "--mode", opts.mode)
    override_option(args, "--draw-penalty", opts.draw_penalty)
    if opts.eval_score_mode != "sparse":
        override_option(args, "--eval-score-mode", opts.eval_score_mode)
    if opts.save_best_conquest and "--save-best-conquest" not in args:
        args.append("--save-best-conquest")

    mode, scoring, penalty = selection_options(args)
    if mode == "conquest_draw_penalty" and (
        opts.v06.get("timeout_reward_mode") == "yield_gap"
        or "--timeout-reward-mode=yield_gap" in args
        or (
            "--timeout-reward-mode" in args
            and option(args, "--timeout-reward-mode") == "yield_gap"
        )
    ):
        raise ValueError("--timeout-reward-mode yield_gap requires --mode sparse")
    validate_eval_score_mode(mode, scoring)
    validate_draw_penalty(penalty)


def selection_options(args):
    return (
        option(args, "--mode") if "--mode" in args else None,
        option(args, "--eval-score-mode") if "--eval-score-mode" in args else "sparse",
        float(option(args, "--draw-penalty")) if "--draw-penalty" in args else -0.25,
    )


def configure_objective(args, opts, rows):
    flags = {"--bootstrap-on-truncation": True, "--no-bootstrap-on-truncation": False}
    bootstrap = opts.bootstrap_on_truncation
    if bootstrap is not None:
        args[:] = [arg for arg in args if arg not in flags]
        args.append(
            "--bootstrap-on-truncation" if bootstrap else "--no-bootstrap-on-truncation"
        )
    entropy = opts.entropy_coef
    if entropy is None and "--entropy-coef" in args:
        entropy = float(option(args, "--entropy-coef"))
    if entropy is not None and (not math.isfinite(entropy) or entropy < 0):
        raise ValueError("--entropy-coef must be finite and nonnegative")
    if rows:
        stage = option(args, "--stage") if "--stage" in args else "ancient"
        mode, scoring, penalty = selection_options(args)
        if rows[-1].get("eval_score_mode", "sparse") != scoring:
            raise ValueError("Resume requires matching eval_score_mode")
        if (
            mode == "conquest_draw_penalty"
            and rows[-1].get("draw_penalty", -0.25) != penalty
        ):
            raise ValueError("Resume requires matching draw_penalty")
        bootstrap = next(
            (flags[arg] for arg in reversed(args) if arg in flags),
            default_bootstrap(stage, mode),
        )
        for key, requested in (
            ("logit_l2_coef", opts.logit_l2_coef),
            ("logit_mean_l2_coef", opts.logit_mean_l2_coef),
        ):
            flag = "--" + key.replace("_", "-")
            coef = requested or (float(option(args, flag)) if flag in args else 0.0)
            if rows[-1].get(key, 0.0) != coef:
                raise ValueError(f"Resume requires matching {key}")
        validate_resume_objective(rows[-1], stage, mode, bootstrap, entropy)


def option(args, key):
    if args.count(key) != 1 or args.index(key) + 1 >= len(args):
        raise ValueError(f"Expected one {key} value")
    return args[args.index(key) + 1]


def relay_outputs(args, force):
    if "--output-prefix" not in args:
        return [Path(option(args, "--output"))]
    prefix = option(args, "--output-prefix")
    target = (
        "pre_war_countdown"
        if "--target" in args and option(args, "--target") == "pre_war_countdown"
        else "capture_countdown"
    )
    flag = "--" + COUNTDOWNS[target][0].replace("_", "-")
    paths = countdown_paths(
        prefix, target, option(args, flag) if flag in args else None
    )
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


def finished(rows, total, min_stage_updates=0):
    return bool(rows) and (
        rows[-1]["iteration"] >= total
        or (
            rows[-1]["iteration"] >= min_stage_updates
            and rows[-1].get("stopped_on_gate_pass") is True
        )
    )


def post_eval(step, opts, emit):
    """Compare the last promoted PPO policy, never a failed successor."""
    if step is None:
        emit("SKIP post-eval (no passed PPO step)")
        return
    args = step["args"]
    run = Path(option(args, "--out"))
    checkpoint = run / "best_ppo.pt"
    if not opts.dry_run and not checkpoint.is_file():
        emit(f"SKIP post-eval (missing {checkpoint})")
        return
    tag = run.name
    diff = option(args, "--difficulty") if "--difficulty" in args else "deity"
    common = ["--stage", "medieval", "--difficulty", diff]
    comparison = opts.log_dir / f"{tag}_eval_compare.json"
    summary = opts.log_dir / f"{tag}_summary.json"
    report = opts.log_dir / f"{tag}_discovery_report.md"
    base = Path("runs") / f"base_{diff}_classic_30.json"

    def invoke(module, *params):
        cmd = [sys.executable, "-m", module, *map(str, params)]
        emit(f"RUN {subprocess.list2cmdline(cmd)}")
        if not opts.dry_run:
            run_child(cmd, emit)

    if opts.dry_run:
        emit("POST-EVAL preview assumes all remaining PPO gates pass")
    invoke(
        "rl.eval_compare",
        *opts.sim_flags,
        run,
        "--env",
        "sim",
        *common,
        "--ppo-checkpoint",
        "best_ppo.pt",
        "--eval-policy",
        "greedy",
        "--output",
        comparison,
    )
    if opts.sim_flags:
        emit(
            "SKIP discovery report (summary and baseline require default simulator rules)"
        )
        return
    invoke(
        "rl.export_summary",
        checkpoint,
        *common,
        "--seeds",
        "0:30",
        "--policy-name",
        f"VIC-Zero-{tag}",
        "--eval-policy",
        "greedy",
        "--out",
        summary,
    )
    if not base.is_file():
        if not opts.dry_run:
            base.parent.mkdir(parents=True, exist_ok=True)
        invoke(
            "sim.replay_inspector",
            *common,
            "--policy",
            "classic",
            "--seeds",
            "0:30",
            "--json",
            base,
        )
    invoke(
        "eval.discovery_report",
        comparison,
        "--strategy-diff",
        base,
        summary,
        "--out",
        report,
    )
    emit(f"POST-EVAL {tag} ({diff}) | {comparison} | {summary} | {base} | {report}")


def execute(steps, opts, emit, stamp):
    last_passed = None
    results = [(UNSEEN, {}) for _ in steps]
    try:
        for index, step in enumerate(steps):
            name = step["name"]
            module = step["module"]
            args = [*step["args"], *opts.sim_flags]
            train = module == "ppo"
            if not train and opts.relay_jobs is not None:
                args.extend(["--jobs", str(opts.relay_jobs)])
            if opts.v06:
                from sim.env import Civ6EraEnv

                stage = (
                    option(args, "--stage")
                    if "--stage" in args
                    else ("ancient" if train else "classical")
                )
                Civ6EraEnv({"stage": stage, "reward_mode": "sparse", **opts.v06})
            targets = (
                [Path(option(args, "--out"))]
                if train
                else relay_outputs(args, opts.force)
            )
            cmd = [sys.executable, "-m", "rl." + module]
            skip = False
            if train:
                log = targets[0] / "train.jsonl"
                total = (
                    opts.updates
                    if opts.updates is not None
                    else int(option(args, "--updates"))
                )
                if total < 1 or "--resume" in args:
                    raise ValueError(
                        "Use positive target --updates and let run_gate manage --resume"
                    )
                rows = list(read_log(log)) if log.is_file() and not opts.force else []
                if rows and "--stage" in args and option(args, "--stage") == "medieval":
                    default = HORIZONS["medieval"]
                    limit = (
                        int(option(args, "--max-turns"))
                        if "--max-turns" in args
                        else default
                    )
                    if rows[-1].get("max_turns", default) != limit:
                        raise ValueError(
                            "Resume requires matching max_turns. Use a new --run-tag"
                        )
                # Even completed stages can supply weights to the next seed run.
                if (
                    rows
                    and opts.seed is not None
                    and rows[-1].get("seed", 42) != opts.seed
                ):
                    raise ValueError(
                        "Resume requires matching seed. Use a new --run-tag"
                    )
                if rows and rows[-1].get("v06", {}) != opts.v06:
                    raise ValueError(
                        "Resume requires matching v06. Use a new --run-tag"
                    )
                columns = (
                    int(option(args, "--obs-cities-columns"))
                    if "--obs-cities-columns" in args
                    else 16
                )
                if rows and rows[-1].get("obs_cities_columns", 16) != columns:
                    raise ValueError(
                        "Resume requires matching obs_cities_columns. Use a new --run-tag"
                    )
                configure_objective(args, opts, rows)
                for flag, override, default in (
                    ("--rollout-temperature-end", opts.rollout_temperature_end, None),
                    ("--relay-ratio-end", opts.relay_ratio_end, None),
                    ("--obs-units-columns", None, 16),
                    ("--rollout-temperature", opts.rollout_temperature, 1.0),
                    ("--gamma-mode", opts.gamma_mode, "step"),
                    ("--gamma", opts.gamma, 0.999),
                    ("--gae-lambda-mode", opts.gae_lambda_mode, "step"),
                    ("--gae-lambda", opts.gae_lambda, 0.995),
                    ("--sil-eviction", opts.sil_eviction, "score"),
                    ("--sil-max-per-episode", opts.sil_max_per_episode, 64),
                ):
                    key = flag[2:].replace("-", "_")
                    requested = override
                    if requested is None:
                        requested = (
                            (float if default is None else type(default))(
                                option(args, flag)
                            )
                            if flag in args
                            else default
                        )
                    if rows and rows[-1].get(key, default) != requested:
                        raise ValueError(
                            f"Resume requires matching {key}. Use a new --run-tag"
                        )
                completed = rows[-1]["iteration"] if rows else 0
                expected_arch = opts.arch or (
                    option(args, "--arch") if "--arch" in args else None
                )
                if (
                    "--obs-units-columns" in args
                    and option(args, "--obs-units-columns") == "18"
                    and expected_arch in ("v1", "v2")
                ):
                    raise ValueError("obs_units_columns=18 requires v3 or later")
                if columns == 20 and expected_arch in ("v1", "v2"):
                    raise ValueError("obs_cities_columns=20 requires v3 or later")
                if (
                    rows
                    and expected_arch
                    and rows[-1].get("arch", "v1") != expected_arch
                ):
                    raise ValueError(
                        f"{targets[0]} contains another architecture. Use a new --run-tag"
                    )
                if (
                    rows
                    and opts.eval_policy is not None
                    and rows[-1].get("eval_policy", opts.eval_policy)
                    != opts.eval_policy
                ):
                    raise ValueError(
                        f"{targets[0]} contains another eval_policy. Use a new --run-tag"
                    )
                skip = finished(rows, total, opts.min_stage_updates)
                layouts = {}
                for key in ("obs_units_layout", "obs_cities_layout"):
                    flag = "--" + key.replace("_", "-")
                    layout = getattr(opts, key)
                    if layout is None and flag in args:
                        layout = option(args, flag)
                    if (
                        rows
                        and layout is not None
                        and rows[-1].get(key, "legacy") != layout
                    ):
                        raise ValueError(
                            f"{targets[0]} contains another {key}. Use a new --run-tag"
                        )
                    if layout is None and completed and not skip:
                        layout = rows[-1].get(key)
                    if layout is not None:
                        layouts[flag] = layout
                if opts.updates is not None:
                    emit(f"{name} updates completed={completed} target={total}")
                # Gate budgets are absolute. The PPO child accepts additional updates.
                child_updates = total
                if completed and not skip:
                    child_updates -= completed
                    if "--init-weights" in args:
                        pos = args.index("--init-weights")
                        del args[pos : pos + 2]
                    args.append("--resume")
                if opts.sil_balance_pools and "--sil-balance-pools" not in args:
                    args.append("--sil-balance-pools")
                if opts.no_amp and "--amp" in args:
                    args.remove("--amp")
                for flag, value in (
                    ("--workers", opts.workers),
                    ("--envs-per-worker", opts.envs_per_worker),
                    ("--eval-jobs", opts.eval_jobs),
                    ("--eval-interval", opts.eval_interval),
                    ("--seed", opts.seed),
                    ("--updates", child_updates),
                    ("--rollout-temperature-end", opts.rollout_temperature_end),
                    ("--relay-ratio-end", opts.relay_ratio_end),
                    ("--steps", opts.steps),
                    ("--min-stage-updates", opts.min_stage_updates or None),
                    ("--arch", opts.arch),
                    ("--eval-policy", opts.eval_policy),
                    *layouts.items(),
                    ("--critic-warmup-updates", opts.critic_warmup_updates),
                    ("--sil-max-adv", opts.sil_max_adv),
                    ("--sil-coef", opts.sil_coef),
                    ("--sil-eviction", opts.sil_eviction),
                    ("--sil-max-per-episode", opts.sil_max_per_episode),
                    ("--shaping-coef", opts.shaping_coef),
                    ("--sil-max-per-seed", opts.sil_max_per_seed),
                    ("--weight-decay", opts.weight_decay),
                    ("--lr", opts.lr),
                    ("--lr-max", opts.lr_max),
                    (
                        "--gamma-mode",
                        opts.gamma_mode
                        if opts.gamma_mode != "step" or "--gamma-mode" in args
                        else None,
                    ),
                    ("--gamma", opts.gamma),
                    (
                        "--gae-lambda-mode",
                        opts.gae_lambda_mode
                        if opts.gae_lambda_mode != "step" or "--gae-lambda-mode" in args
                        else None,
                    ),
                    ("--gae-lambda", opts.gae_lambda),
                    # Preserve legacy commands while recording Gate provenance in new runs.
                    (
                        "--handover-weights",
                        opts.handover_weights
                        if opts.gae_lambda_mode != "step"
                        or opts.gae_lambda is not None
                        or opts.max_turns
                        else None,
                    ),
                    ("--entropy-coef", opts.entropy_coef),
                    (
                        "--rollout-temperature",
                        opts.rollout_temperature
                        if opts.rollout_temperature != 1.0
                        or "--rollout-temperature" in args
                        else None,
                    ),
                    ("--logit-l2-coef", opts.logit_l2_coef or None),
                    ("--logit-mean-l2-coef", opts.logit_mean_l2_coef or None),
                ):
                    override_option(args, flag, value)
                if opts.eval_at_start and "--eval-at-start" not in args:
                    args.append("--eval-at-start")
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
                if train:
                    last_passed = step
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
            if not finished(rows, total, opts.min_stage_updates):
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
            last_passed = step
    finally:
        emit(table(steps, results))
    if opts.post_eval:
        post_eval(last_passed, opts, emit)


def tag_outputs(steps, tag):
    """Keep the pool paths and external inputs, redirect only PPO outputs and their consumers."""
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", tag):
        raise ValueError("--run-tag must use letters, digits, _ or -")
    redirects = {}
    for step in steps:
        if step["module"] != "ppo":
            continue
        args = step["args"]
        original = Path(option(args, "--out"))
        tagged = original.with_name(f"{original.name}_{tag}")
        args[args.index("--out") + 1] = tagged.as_posix()
        if "--init-weights" in args:
            idx = args.index("--init-weights") + 1
            source = Path(args[idx])
            if source.parent in redirects:
                args[idx] = (redirects[source.parent] / source.name).as_posix()
        redirects[original] = tagged


def use_latest_weights(steps):
    """Redirect only checkpoint links between PPO steps in this plan."""
    outputs = set()
    for step in steps:
        if step["module"] != "ppo":
            continue
        args = step["args"]
        if "--init-weights" in args:
            idx = args.index("--init-weights") + 1
            source = Path(args[idx])
            if source.parent in outputs and source.name == "best_ppo.pt":
                args[idx] = source.with_name("latest.pt").as_posix()
        outputs.add(Path(option(args, "--out")))


def start_at(steps, name, init_weights=None, checkpoint="best_ppo.pt"):
    matches = [
        i
        for i, step in enumerate(steps)
        if step["name"] == name
        or re.sub(r"_s[0-9]+_v[0-9]+_", "_", step["name"], count=1) == name
    ]
    if len(matches) != 1:
        raise ValueError(f"Unknown or ambiguous --start-from-step {name!r}")
    index = matches[0]
    current = steps[index]
    prior = next((s for s in reversed(steps[:index]) if s["module"] == "ppo"), None)
    if current["module"] == "ppo" and prior:
        expected = init_weights or Path(option(prior["args"], "--out")) / checkpoint
        if not expected.is_file():
            raise ValueError(
                f"--start-from-step {name} requires previous checkpoint {expected}"
            )
        args = current["args"]
        if "--init-weights" not in args:
            args.extend(["--init-weights", str(expected)])
        elif init_weights:
            args[args.index("--init-weights") + 1] = str(init_weights)
        elif Path(option(args, "--init-weights")) != expected:
            raise ValueError(f"Expected previous checkpoint {expected} for {name}")
    return steps[index:]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 65))
    parser.add_argument("--envs-per-worker", type=positive_int)
    parser.add_argument("--relay-jobs", type=int, choices=range(1, 65))
    parser.add_argument("--max-turns", type=int, choices=[120], default=None)
    parser.add_argument("--eval-jobs", type=positive_int)
    parser.add_argument(
        "--eval-interval", type=positive_int, help="PPO updates between evaluations"
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="PPO training seed only. Use a separate --run-tag per seed",
    )
    parser.add_argument(
        "--no-amp", action="store_true", help="Remove --amp from PPO commands"
    )
    src = parser.add_mutually_exclusive_group(required=True)
    presets = {
        "gate_f": gate_f,
        "gate_g": gate_g,
        "gate_h": gate_h,
        "gate_i": gate_i,
        "gate_t120": gate_t120,
    }
    src.add_argument("--preset", choices=list(presets))
    src.add_argument("--config", type=Path)
    parser.add_argument(
        "--include-close-siege",
        action="store_true",
        help="Start gate_t120 with k8/k4 (24 turns) and k16/k12 training mixes (70/30)",
    )
    parser.add_argument(
        "--include-k48",
        action="store_true",
        help="Extend gate_t120 with k48 after k36 and increase pool search budgets",
    )
    parser.add_argument(
        "--include-t1",
        action="store_true",
        help="After gate_t120 k48, train with fresh starts (default 50%) and evaluate from T1",
    )
    parser.add_argument(
        "--t1-relay-ratio",
        type=float,
        help="Training relay fraction for --include-t1 only (0 to 0.9, default 0.50)",
    )
    parser.add_argument(
        "--t1-pw0-weight",
        type=float,
        help="Fraction of T1 relays from pw0, remainder from k48 (implies --t1-pre-war-k 0)",
    )
    parser.add_argument(
        "--t1-pre-war-k",
        type=int,
        help="For --include-t1, mix pre-war K and capture k36 training pools 60/40",
    )
    parser.add_argument(
        "--train-size", type=int, default=32, help="Training snapshots per preset pool"
    )
    parser.add_argument(
        "--val-size",
        type=int,
        default=16,
        help="Validation snapshots and PPO evaluation episodes",
    )
    parser.add_argument(
        "--start-from-step",
        help="Skip earlier steps and require the preceding PPO checkpoint. "
        "gate_t120 also prepares missing pools for a PPO start unless using --force.",
    )
    parser.add_argument(
        "--eval-policy",
        choices=("stochastic", "greedy"),
        help="Override PPO validation only",
    )
    parser.add_argument(
        "--arch", choices=("v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8")
    )
    parser.add_argument(
        "--handover-weights",
        choices=("best", "latest"),
        default="best",
        help="Checkpoint for inter-stage PPO initialization only (default: best).",
    )
    parser.add_argument("--steps", type=int, help="Override PPO rollout length")
    parser.add_argument(
        "--obs-cities-layout",
        choices=OBS_CITIES_LAYOUTS,
        help="PPO city projection. cap_reserve_1 requires S30. Existing pools are reused.",
    )
    parser.add_argument(
        "--obs-units-layout",
        choices=OBS_UNITS_LAYOUTS,
        help="PPO projection only. nearest_14_10 requires S27. Existing pools are reused.",
    )
    parser.add_argument(
        "--updates",
        type=int,
        help="Target total updates per PPO stage, including completed updates",
    )
    parser.add_argument(
        "--run-tag", help="Suffix for training directories only, keeping shared pools"
    )
    parser.add_argument("--log-dir", type=Path, default=Path("runs/gate_logs"))
    parser.add_argument(
        "--init-weights",
        type=Path,
        help="Initial weights for Gate-G/H/I k1, gate_t120 k8 or the selected PPO start step",
    )
    parser.add_argument(
        "--min-stage-updates",
        type=int,
        default=0,
        help="Defer gate early stopping until this many cumulative stage updates (does not extend --updates)",
    )
    parser.add_argument("--stop-on-gate-pass", action="store_true")
    parser.add_argument("--sil-eviction", choices=("score", "episode_uniform"))
    parser.add_argument("--sil-max-per-episode", type=int)
    parser.add_argument("--sil-balance-pools", action="store_true")
    parser.add_argument(
        "--sil-coef", type=float, help="Override PPO self-imitation coefficient"
    )
    parser.add_argument("--shaping-coef", type=float)
    parser.add_argument("--sil-max-per-seed", type=int)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--lr", type=float, help="Override PPO starting learning rate")
    parser.add_argument(
        "--lr-max",
        type=float,
        help="Clamp PPO learning rate including the first update",
    )
    parser.add_argument(
        "--post-eval",
        action="store_true",
        help="Compare and report on the last passed PPO step",
    )
    for flag in ("--force", "--dry-run", "--no-keep-awake"):
        parser.add_argument(flag, action="store_true")
    parser.add_argument(
        "--bootstrap-on-truncation", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument("--gamma-mode", choices=("step", "turn"), default="step")
    parser.add_argument("--gae-lambda-mode", choices=("step", "turn"), default="step")
    parser.add_argument("--gae-lambda", type=float)
    parser.add_argument("--gamma", type=float)
    parser.add_argument("--rollout-temperature", type=float)
    parser.add_argument("--rollout-temperature-end", type=float)
    ratio_end = parser.add_mutually_exclusive_group()
    ratio_end.add_argument("--relay-ratio-end", type=float)
    ratio_end.add_argument(
        "--t1-relay-ratio-end",
        type=float,
        help="Anneal the training relay fraction in the T1 step only (0 to 1)",
    )
    parser.add_argument("--logit-l2-coef", type=float, default=0.0)
    parser.add_argument("--logit-mean-l2-coef", type=float, default=0.0)
    parser.add_argument("--eval-at-start", action="store_true")
    parser.add_argument(
        "--mode",
        choices=(
            "sparse",
            "stage3_conquest_anneal",
            "conquest_draw_penalty",
            "anneal",
            "stage1_neutral_end",
        ),
    )
    parser.add_argument("--draw-penalty", type=float)
    parser.add_argument(
        "--eval-score-mode", choices=("sparse", "draw_penalty"), default="sparse"
    )
    parser.add_argument("--save-best-conquest", action="store_true")
    parser.add_argument("--entropy-coef", type=float)
    parser.add_argument("--critic-warmup-updates", type=int)
    parser.add_argument("--sil-max-adv", type=float)
    parser.add_argument(
        "--difficulty", choices=DIFFICULTIES, help="gate_t120 only (default prince)"
    )
    parser.add_argument(
        "--require-walled-target",
        action="store_true",
        help="Filter gate_t120 countdown pools by remaining public target walls",
    )
    add_rear_args(parser)
    opts = parse_sim_args(parser, argv)
    if opts.preset != "gate_t120" and (
        opts.min_rear_unit_dist is not None or opts.min_rear_unit_frac is not None
    ):
        parser.error("--min-rear-unit-dist requires --preset gate_t120")
    if opts.require_walled_target and opts.preset != "gate_t120":
        parser.error("--require-walled-target requires --preset gate_t120")
    if opts.difficulty is not None and opts.preset != "gate_t120":
        parser.error("--difficulty requires --preset gate_t120")
    if opts.include_close_siege and opts.preset != "gate_t120":
        parser.error("--include-close-siege requires --preset gate_t120")
    opts.v06 = v06_overrides(opts.v06)
    opts.sim_flags = []
    if (
        opts.rollout_temperature_end is not None
        and not 0.1 < opts.rollout_temperature_end <= 2
    ):
        parser.error("--rollout-temperature-end must be in (0.1, 2.0]")
    if opts.relay_ratio_end is not None and not 0 <= opts.relay_ratio_end <= 1:
        parser.error("--relay-ratio-end must be in [0, 1]")
    if opts.t1_relay_ratio is not None and (
        not opts.include_t1 or not 0 <= opts.t1_relay_ratio <= 0.9
    ):
        parser.error("--t1-relay-ratio requires --include-t1 and a value in [0, 0.9]")
    if opts.t1_relay_ratio_end is not None and not opts.include_t1:
        parser.error("--t1-relay-ratio-end requires --include-t1")
    if opts.include_t1 and (opts.preset != "gate_t120" or not opts.include_k48):
        parser.error("--include-t1 requires --preset gate_t120 --include-k48")
    if opts.t1_pw0_weight is not None:
        if (
            not opts.include_t1
            or opts.t1_pre_war_k not in (None, 0)
            or opts.t1_relay_ratio == 0
            or not 0 < opts.t1_pw0_weight < 1
        ):
            parser.error(
                "--t1-pw0-weight requires --include-t1, positive relay ratio, pre-war k=0 and weight in (0, 1)"
            )
        opts.t1_pre_war_k = 0
    if opts.t1_pre_war_k is not None and not opts.include_t1:
        parser.error("--t1-pre-war-k requires --include-t1")
    if opts.preset == "gate_t120":
        opts.max_turns = 120
    elif opts.include_k48:
        parser.error("--include-k48 requires --preset gate_t120")
    if opts.max_turns is not None:
        opts.sim_flags.extend(["--max-turns", str(opts.max_turns)])
    if (
        opts.rollout_temperature is not None
        and not 0.1 < opts.rollout_temperature <= 2.0
    ):
        parser.error("--rollout-temperature must be in (0.1, 2.0]")
    if opts.obs_units_columns != 16:
        opts.sim_flags.extend(["--obs-units-columns", str(opts.obs_units_columns)])
    if opts.obs_cities_columns != 16:
        opts.sim_flags.extend(["--obs-cities-columns", str(opts.obs_cities_columns)])
    for key, value in opts.v06.items():
        opts.sim_flags.append("--" + key.replace("_", "-"))
        if value is not True:
            opts.sim_flags.append(str(value))
    if opts.min_stage_updates < 0:
        parser.error("--min-stage-updates must be nonnegative")
    if opts.gae_lambda is not None and not 0 <= opts.gae_lambda <= 1:
        parser.error("--gae-lambda must be in [0,1]")
    if opts.gamma is not None and not 0 <= opts.gamma <= 1:
        parser.error("--gamma must be in [0,1]")
    if opts.critic_warmup_updates is not None and opts.critic_warmup_updates < 0:
        parser.error("--critic-warmup-updates must be nonnegative")
    if opts.sil_max_adv is not None and (
        not math.isfinite(opts.sil_max_adv) or opts.sil_max_adv <= 0
    ):
        parser.error("--sil-max-adv must be finite and positive")
    if not math.isfinite(opts.logit_l2_coef) or opts.logit_l2_coef < 0:
        parser.error("--logit-l2-coef must be finite and nonnegative")
    if not math.isfinite(opts.logit_mean_l2_coef) or opts.logit_mean_l2_coef < 0:
        parser.error("--logit-mean-l2-coef must be finite and nonnegative")
    if opts.entropy_coef is not None and (
        not math.isfinite(opts.entropy_coef) or opts.entropy_coef < 0
    ):
        parser.error("--entropy-coef must be finite and nonnegative")
    if opts.updates is not None and opts.updates < 1:
        parser.error("--updates must be positive")
    if opts.steps is not None and opts.steps < 1:
        parser.error("--steps must be positive")
    if opts.sil_max_per_episode is not None and opts.sil_max_per_episode < 2:
        parser.error("--sil-max-per-episode must be >= 2")
    if opts.sil_max_per_seed is not None and opts.sil_max_per_seed < 0:
        parser.error("--sil-max-per-seed must be nonnegative")
    if opts.sil_coef is not None and (
        not math.isfinite(opts.sil_coef) or opts.sil_coef < 0
    ):
        parser.error("--sil-coef must be finite and nonnegative")
    if opts.weight_decay is not None and (
        not math.isfinite(opts.weight_decay) or opts.weight_decay < 0
    ):
        parser.error("--weight-decay must be finite and nonnegative")
    for flag, value in (("--lr", opts.lr), ("--lr-max", opts.lr_max)):
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error(f"{flag} must be finite and positive")
    if opts.init_weights and opts.preset in (None, "gate_f"):
        parser.error(
            "--init-weights requires --preset gate_g, gate_h, gate_i or gate_t120"
        )
    if opts.preset:
        builder = presets[opts.preset]
        kwargs = {"init_weights": opts.init_weights} if opts.init_weights else {}
        if opts.v06.get("ai_capital_wall_overflow_cap"):
            kwargs["ai_capital_wall_overflow_cap"] = True
        if opts.difficulty is not None:
            kwargs["difficulty"] = opts.difficulty
        if opts.preset == "gate_t120":
            kwargs.update(
                ai_capital_walls=opts.v06.get("ai_capital_walls", False),
                siege_no_move_and_fire=opts.v06.get("siege_no_move_and_fire", False),
                require_walled_target=opts.require_walled_target,
                min_rear_unit_dist=opts.min_rear_unit_dist,
                min_rear_unit_frac=opts.min_rear_unit_frac,
                include_close_siege=opts.include_close_siege,
                include_k48=opts.include_k48,
                include_t1=opts.include_t1,
                t1_relay_ratio=opts.t1_relay_ratio,
                t1_relay_ratio_end=opts.t1_relay_ratio_end,
                t1_pre_war_k=opts.t1_pre_war_k,
                t1_pw0_weight=opts.t1_pw0_weight,
            )
        steps = builder(train_size=opts.train_size, val_size=opts.val_size, **kwargs)
    else:
        if (opts.train_size, opts.val_size) != (32, 16):
            parser.error(
                "Use --preset for pool size overrides or specify sizes in the custom config"
            )
        steps = json.loads(opts.config.read_text(encoding="utf-8-sig"))["steps"]
    if not steps or any(
        s["module"] not in ("ppo", "relay") or not isinstance(s["args"], list)
        for s in steps
    ):
        parser.error("Expected steps with module relay or ppo and an args list")
    if opts.max_turns is not None:
        for step in steps:
            args = step["args"]
            if "--stage" not in args or option(args, "--stage") != "medieval":
                raise ValueError("--max-turns requires medieval on every step")
            if any(arg.split("=", 1)[0] == "--max-turns" for arg in args):
                raise ValueError("Specify --max-turns only once, at the gate level")
    if opts.run_tag is not None:
        tag_outputs(steps, opts.run_tag)
    if opts.handover_weights == "latest":
        use_latest_weights(steps)
    if opts.start_from_step is not None:
        checkpoint = "latest.pt" if opts.handover_weights == "latest" else "best_ppo.pt"
        selected = start_at(steps, opts.start_from_step, opts.init_weights, checkpoint)
        if (
            opts.preset == "gate_t120"
            and selected[0]["module"] == "ppo"
            and "--relay-pool" in selected[0]["args"]
            and not opts.force
        ):
            # A standalone checkpoint need not come with T120 pools.
            pools = [s for s in steps if s["module"] == "relay" and s not in selected]
            if opts.include_t1 and selected[0] is steps[-1]:
                # Fresh validation needs no saved games. Prepare only training inputs.
                train = pools[0]["args"]
                if opts.t1_pre_war_k is not None:
                    train[train.index("--turns-before-capture") + 1] = (
                        "48" if opts.t1_pw0_weight is not None else "36"
                    )
                    pools = [pools[0], pools[-1]]
                else:
                    train[train.index("--turns-before-capture") + 1] = "36,48"
                    pools = pools[:1]
            selected = pools + selected
        steps = selected
    if opts.relay_ratio_end is not None and any(
        step["module"] == "ppo" and "--relay-pool" not in step["args"] for step in steps
    ):
        parser.error(
            "--relay-ratio-end requires --relay-pool in each selected PPO step"
        )
    for step in steps:
        if step["module"] == "ppo":
            configure_selection(step["args"], opts)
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
