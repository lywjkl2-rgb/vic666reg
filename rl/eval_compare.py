"""Held-out comparisons only. No baseline is imported by the trainer."""

import argparse
import json
import multiprocessing as mp
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict
from functools import partial
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from bridge.classic_policy import VICClassicConquestPolicy, VICClassicPolicy
from eval.ab_verifier import EpisodeOutcome, compare_strategies
from sim.env import A_DECLARE_WAR, A_FORTIFY, A_MOVE, A_PASS, Civ6EraEnv
from sim.random_agent import VICRandomPolicy

from .cli import positive_int
from .map_elites import Archive
from .mock_env import MockEnv
from .obs_layout import OBS_CITIES_LAYOUTS, OBS_UNITS_LAYOUTS, with_layouts
from .ppo import PPO
from .relay import DIFFICULTIES, HORIZONS, env_config, parse_sim_args, v06_overrides
from .rewards import conquest_won, episode_metrics, terminal

PPO_CHECKPOINTS = ("latest.pt", "best_ppo.pt", "best_conquest.pt")
WAR_WINS = ("player_declared_war_win", "ai_declared_war_win", "peaceful_win")


class T1DiagnosticsEnv:
    """Count sightings only on decision frames. A lost capital can change owners at termination."""

    def __init__(self, factory, config):
        self.env = factory(config)

    def observe(self, obs):
        self.met |= bool(obs["global"][19] > 0)
        if not self.capital:
            for row in obs["cities"][obs["cities_mask"]]:
                if row[1] < 0.5 and row[2] < 0.5:
                    self.city = True
                    if row[3] >= 0.5:
                        self.capital = True
                        break

    def reset(self, *, seed):
        self.met = self.city = self.capital = False
        self.actions = Counter()
        obs, info = self.env.reset(seed=seed)
        self.observe(obs)
        self.wars = obs["global"][24]
        self.initiator = "peaceful"
        return obs, info

    def step(self, action):
        obs, reward, term, trunc, info = self.env.step(action)
        self.actions[action] += 1
        # A capture may end the war on this step. Retain the last public declaration.
        wars = obs["global"][24]
        if action == A_DECLARE_WAR:
            self.initiator = "player_declared_war"
        elif wars > self.wars:
            self.initiator = "ai_declared_war"
        self.wars = wars
        if not (term or trunc):
            self.observe(obs)
        if term or trunc:
            a = self.actions
            metrics = episode_metrics(info) or {}
            if self.initiator == "peaceful" and metrics.get(
                "wars_declared_by_player", 0
            ):
                self.initiator = "player_declared_war"
            won = conquest_won(metrics)
            events = {
                **{key: won and key == f"{self.initiator}_win" for key in WAR_WINS},
                "met": self.met,
                "enemy_city_sighted": self.city,
                "enemy_capital_sighted": self.capital,
                "declare_war": a[A_DECLARE_WAR] > 0,
                "decisions": a.total(),
                "move": sum(a[i] for i in range(A_MOVE, A_MOVE + 6)),
                "fortify": a[A_FORTIFY],
                "pass": a[A_PASS],
            }
            info = dict(info, t1_diagnostics=events)
        return obs, reward, term, trunc, info


def t1_summary(games):
    """Pool action shares over decisions and event rates over games."""
    totals = Counter()
    for game in games:
        totals.update(game["t1_diagnostics"])
    rates = {
        f"{key}_rate": totals[key] / len(games) for key in ("win", "loss", "timeout")
    }
    rates["fitness"] = rates["win_rate"] - rates["loss_rate"]
    for key in ("met", "enemy_city_sighted", "enemy_capital_sighted", "declare_war"):
        rates[f"{key}_rate"] = totals[key] / len(games)
    for key in ("move", "fortify", "pass"):
        rates[f"{key}_rate"] = totals[key] / totals["decisions"]
    for key in WAR_WINS:
        rates[f"{key}_count"] = totals[key]
        rates[f"{key}_rate"] = totals[key] / len(games)
    return rates


def baseline(seed, name, config, factory):
    env = factory(config)
    policies = {
        "VIC-Classic": VICClassicPolicy,
        "VIC-Classic-Conquest": VICClassicConquestPolicy,
        "VIC-Random": partial(VICRandomPolicy, seed),
    }
    policy = policies[name]()
    obs, _ = env.reset(seed=seed)
    while True:
        obs, _, term, trunc, info = env.step(policy.select_action(obs))
        if term or trunc:
            return info


def outcome(seed, info, classical):
    m = episode_metrics(info)
    return EpisodeOutcome(
        seed=seed,
        won=conquest_won(m) if classical else m["survived"],
        score=terminal(m, "sparse"),
        behavior_descriptor=tuple(info["behavior_descriptor"]),
    )


def summarize(infos, rows, classical):
    """Percentile intervals on whole games, using identical draws across policies."""
    metrics = [info["episode_metrics"] for info in infos]
    keys = ["cities_count", "total_pop", "era_score", "cumulative_science"]
    if classical:
        keys.extend(
            ["captured_enemy_cities", "legions_trained", "wars_declared_by_player"]
        )
    samples = {
        "score": [r.score for r in rows],
        "survival_rate": [m["survived"] for m in metrics],
        "conquest_rate": [classical and r.won for r in rows],
        "zero_city_rate": [m["cities_count"] == 0 for m in metrics],
        **{k: [m[k] for m in metrics] for k in keys},
    }
    indices = np.random.default_rng(0).integers(len(rows), size=(5000, len(rows)))
    intervals = {}
    for key, values in samples.items():
        means = np.asarray(values, dtype=float)[indices].mean(axis=1)
        intervals[key] = np.quantile(means, [0.025, 0.975]).tolist()
    return {
        "survivors": sum(samples["survival_rate"]),
        "conquests": sum(samples["conquest_rate"]),
        "zero_city": sum(samples["zero_city_rate"]),
        "surviving_zero_city": sum(
            m["cities_count"] == 0 and m["survived"] for m in metrics
        ),
        **{key: float(np.mean(values)) for key, values in samples.items()},
        "ci95": intervals,
    }


def evaluate_group(
    task, *, factory, config, seeds, temperature, record=False, record_policy=None
):
    name, path, policy = task
    record = record and (record_policy is None or name == record_policy)
    if config.get("stage") != "ancient":
        factory = partial(T1DiagnosticsEnv, factory)
    torch.set_num_threads(1)
    if path is None:
        return [baseline(s, name, config, factory) for s in seeds]
    agent = PPO()
    agent.restore(
        path,
        weights_only=True,
        requested_columns=config.get("obs_cities_columns", 16),
        requested_units_columns=config.get("obs_units_columns", 16),
        allow_expansion=False,
    )
    config = with_layouts(config, agent.obs_units_layout, agent.obs_cities_layout)
    traces = [[] for _ in seeds] if record else None
    infos = agent.episodes(
        factory,
        config,
        seeds,
        greedy=policy == "greedy",
        temperature=temperature,
        action_traces=traces,
    )
    for info in infos:
        info["arch"] = agent.arch
        info["obs_units_layout"] = agent.obs_units_layout
        info["obs_cities_layout"] = agent.obs_cities_layout
    if record:
        for info, actions in zip(infos, traces, strict=True):
            info["actions"] = actions
    return infos


def replay(config, name, seed, info):
    from sim.replay_inspector import record_episode_trace

    config = with_layouts(
        config,
        info.get("obs_units_layout", "legacy"),
        info.get("obs_cities_layout", "legacy"),
    )
    actions = iter(info["actions"])
    try:
        trace = record_episode_trace(
            Civ6EraEnv(config), lambda obs: next(actions), seed, policy_name=name
        )
    except StopIteration as exc:
        raise ValueError(f"Replay ran out of actions for seed {seed}") from exc
    if next(actions, None) is not None or not np.array_equal(
        trace["outcome"]["behavior_descriptor"], info["behavior_descriptor"]
    ):
        raise ValueError("Replay diverged from the evaluated episode")
    return trace


def write_card(path, config, name, seed, info):
    return write_panel(path, config, name, [(seed, info)])


def panel_metrics(traces, games):
    """Count completed production and public war wins on the replayed seeds only."""
    units = (
        ("WARRIOR", "전사"),
        ("CATAPULT", "투석기"),
        ("ARCHER", "궁수"),
        ("SLINGER", "투석병"),
    )
    produced = Counter()
    for trace in traces:
        produced.update(trace["units_produced"])
    counts = " · ".join(
        f"{label} {produced[key]}기 ({produced[key] / len(traces):.2f})"
        for key, label in units
    )
    diagnostics = [info.get("t1_diagnostics") for _, info in games]
    if None in diagnostics:
        # Ancient evaluations have no war attribution.
        wins = "pWarW · aWarW ⬜ 미관측"
    else:
        player = sum(d["player_declared_war_win"] for d in diagnostics)
        ai = sum(d["ai_declared_war_win"] for d in diagnostics)
        wins = f"직접 선포 승(pWarW) {player} · AI 선포 승(aWarW) {ai}"
    return f"| 생산 합계 (판당 평균, 구매 제외) | {counts} |\n| 개전별 승수 | {wins} |"


def write_panel(path, config, name, games, *, include_metrics=True):
    from sim.replay_inspector import (
        format_multi_seed_card,
        format_strategy_card,
        summarize_traces,
    )

    traces = [replay(config, name, seed, info) for seed, info in games]
    if len(traces) == 1:
        markdown = format_strategy_card(traces[0])
        metadata = {"seed": traces[0]["seed"]}
    else:
        summary = summarize_traces(traces)
        markdown = format_multi_seed_card(summary)
        if include_metrics:
            table, _, notes = markdown.rpartition("\n\n")
            markdown = f"{table}\n{panel_metrics(traces, games)}\n\n{notes}"
        metadata = {"seeds": summary["seeds"], "episodes": summary["episodes"]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(markdown, encoding="utf-8")
    return {"policy": name, **metadata, "path": str(path)}


BD_AXES = (
    "bd_expansion",
    "bd_military_share",
    "bd_chop_aggression",
    "bd_exploration_ratio",
)


def behavior_summary(rows, classic):
    """Population statistics and two distinct distances on the same seed panel."""
    if [r.seed for r in rows] != [r.seed for r in classic]:
        raise ValueError("Behavior comparison requires aligned seeds")
    values = np.asarray([r.behavior_descriptor for r in rows], dtype=float)
    reference = np.asarray([r.behavior_descriptor for r in classic], dtype=float)
    for matrix in (values, reference):
        if (
            matrix.shape != (len(rows), 4)
            or not len(rows)
            or not np.isfinite(matrix).all()
        ):
            raise ValueError("Expected finite four-axis descriptors")
    mean = values.mean(axis=0)
    return {
        "bd_mean": mean.tolist(),
        "bd_std": values.std(axis=0).tolist(),
        "bd_l2_vs_classic": float(np.linalg.norm(mean - reference.mean(axis=0))),
        "bd_paired_l2_vs_classic": float(
            np.linalg.norm(values - reference, axis=1).mean()
        ),
    }


def parse_checkpoints(spec):
    """Parse aliases without splitting '=' characters in checkpoint paths."""
    checkpoints = {}
    for entry in spec.split(","):
        name, _, raw_path = entry.partition("=")
        name, raw_path = name.strip(), raw_path.strip()
        if (
            not name
            or not raw_path
            or any(c in name for c in "|/\\")
            or not name.isprintable()
        ):
            raise ValueError(
                "Expected NAME=PATH[,NAME=PATH...] with plain policy names"
            )
        if name in checkpoints or name in (
            "VIC-Random",
            "VIC-Classic",
            "VIC-Classic-Conquest",
        ):
            raise ValueError(f"Duplicate or reserved checkpoint name: {name}")
        path = Path(raw_path)
        if not path.is_file():
            raise ValueError(f"Checkpoint not found: {path}")
        checkpoints[name] = path
    return checkpoints


def compare(
    runs,
    stage="ancient",
    eval_policy="greedy",
    temperature=1.0,
    seed_start=200000,
    factory=Civ6EraEnv,
    jobs=1,
    strategy_card_out=None,
    card_seeds=None,
    difficulty="deity",
    ppo_checkpoint="latest.pt",
    extra_checkpoints=None,
    episodes=30,
    v06=None,
    obs_cities_columns=16,
    max_turns=None,
    obs_units_columns=16,
    strategy_card_policy=None,
    baseline_units_layout=None,
    baseline_cities_layout=None,
):
    if ppo_checkpoint not in PPO_CHECKPOINTS:
        raise ValueError("Invalid PPO checkpoint")
    if strategy_card_policy is not None and not strategy_card_out:
        raise ValueError("--strategy-card-policy requires --strategy-card-out")
    if strategy_card_out and factory is not Civ6EraEnv:
        raise ValueError("Strategy cards require --env sim")
    candidate = None
    if episodes < 1 or jobs < 1:
        raise ValueError("episodes and jobs must be positive")
    seeds = range(seed_start, seed_start + episodes)
    if card_seeds is None:
        card_seeds = min(8, episodes)
    if not 1 <= card_seeds <= len(seeds):
        raise ValueError(f"card_seeds must be in [1, {episodes}]")
    if seed_start < 200000 or seeds.stop > 300000:
        raise ValueError("Expected held-out seeds in [200000, 300000)")
    classical = stage != "ancient"
    v06 = v06_overrides(v06)
    config = env_config(
        factory,
        stage,
        difficulty,
        v06=v06,
        obs_cities_columns=obs_cities_columns,
        obs_units_columns=obs_units_columns,
        max_turns=max_turns,
    )
    # evaluate_group replaces both layouts for learned policies, including
    # legacy checkpoints. Only baselines retain this projection.
    if baseline_units_layout is not None or baseline_cities_layout is not None:
        config = with_layouts(
            config,
            "legacy" if baseline_units_layout is None else baseline_units_layout,
            "legacy" if baseline_cities_layout is None else baseline_cities_layout,
        )
    # Preserve the CLI overrides in v06 and also report the simulator's
    # normalized rule values (e.g. integer victory_capitals) as in t1_anatomy.
    v06_options = {}
    if v06:
        validated = factory(config).config
        v06_options = {k: validated[k] for k in v06 if k in validated}

    groups = {}
    summaries = {}
    details = {}
    comparisons = []
    baselines = ("VIC-Random", "VIC-Classic")
    if classical:
        baselines += ("VIC-Classic-Conquest",)
    tasks = [(name, None, None) for name in baselines]
    policies = ["greedy", "stochastic"] if eval_policy == "both" else [eval_policy]
    for run in runs:
        best = Archive.load(run / "archive.json").best()
        for label, path in [
            ("VIC-Zero", run / ppo_checkpoint),
            ("VIC-Diversity", best["checkpoint"]),
        ]:
            tasks.extend(
                (f"{label}/{run.name}/{policy}", path, policy) for policy in policies
            )
    checkpoint_tasks = []
    if extra_checkpoints is not None:
        for alias, path in parse_checkpoints(extra_checkpoints).items():
            for policy in policies:
                name = f"{alias}/{policy}" if eval_policy == "both" else alias
                checkpoint_tasks.append((name, path, policy))
        tasks.extend(checkpoint_tasks)
    if len({name for name, _, _ in tasks}) != len(tasks):
        raise ValueError("Run directory names must be unique")
    if strategy_card_policy is not None:
        learned = [name for name, path, _ in tasks if path is not None]
        if strategy_card_policy not in learned:
            raise ValueError(
                f"Unknown --strategy-card-policy {strategy_card_policy!r}. "
                f"Choose a learned policy from {learned}"
            )
    evaluate = partial(
        evaluate_group,
        factory=factory,
        config=config,
        seeds=seeds,
        record=strategy_card_out is not None,
        record_policy=strategy_card_policy,
        temperature=temperature,
    )
    # Keep complete policy batches together for reproducible stochastic actions.
    context = (
        ProcessPoolExecutor(min(jobs, len(tasks)), mp_context=mp.get_context("spawn"))
        if jobs > 1
        else nullcontext()
    )
    with context as pool:
        results = pool.map(evaluate, tasks) if pool else map(evaluate, tasks)
        for (name, _, _), infos in zip(tasks, results, strict=True):
            rows = [
                outcome(seed, info, classical)
                for seed, info in zip(seeds, infos, strict=True)
            ]
            groups[name] = rows
            if classical:
                details[name] = [
                    {
                        "seed": seed,
                        "t1_diagnostics": {
                            **info["t1_diagnostics"],
                            "win": row.score == 1,
                            "loss": row.score == -1,
                            "timeout": row.score == 0,
                        },
                        **{
                            key: info["episode_metrics"][key]
                            for key in (
                                "survived",
                                "cities_count",
                                "captured_ai_capitals",
                                "captured_enemy_cities",
                                "legions_trained",
                                "wars_declared_by_player",
                            )
                        },
                    }
                    for seed, info, row in zip(seeds, infos, rows, strict=True)
                ]
            summaries[name] = summarize(infos, rows, classical)
            if classical:
                summaries[name]["t1_diagnostics"] = t1_summary(details[name])

            if name in baselines:
                for key in ("obs_units_layout", "obs_cities_layout"):
                    summaries[name][key] = config.get(key, "legacy")
            else:
                summaries[name]["arch"] = infos[0]["arch"]
                summaries[name]["obs_units_layout"] = infos[0]["obs_units_layout"]
                summaries[name]["obs_cities_layout"] = infos[0]["obs_cities_layout"]
                if strategy_card_out and strategy_card_policy in (None, name):
                    # Rank on all outcomes. Keep the multi-seed panel independent of scores.
                    mean = summaries[name]["score"]
                    rank = (mean, summaries[name]["survival_rate"])
                    if candidate is None or rank > candidate[0]:
                        indices = range(card_seeds)
                        if card_seeds == 1:
                            indices = [
                                min(
                                    range(len(rows)),
                                    key=lambda i: abs(rows[i].score - mean),
                                )
                            ]
                        candidate = (
                            rank,
                            name,
                            [(seeds[i], infos[i]) for i in indices],
                        )
                for ref in baselines:
                    comparisons.append(
                        asdict(compare_strategies(name, rows, ref, groups[ref]))
                    )
    for name, rows in groups.items():
        summaries[name].update(behavior_summary(rows, groups["VIC-Classic"]))
        print(name, summaries[name], flush=True)
    if v06_options.get("ai_capital_wall_overflow_cap"):
        print("ai_capital_wall_overflow_cap=True")
    print("Policy", "obs_units_layout", "obs_cities_layout", sep=" | ")
    for name, summary in summaries.items():
        print(
            name, summary["obs_units_layout"], summary["obs_cities_layout"], sep=" | "
        )
    if classical:
        print("T1 policy", *summaries["VIC-Classic"]["t1_diagnostics"], sep=" | ")
        for name, summary in summaries.items():
            values = summary["t1_diagnostics"].values()
            print(name, *(f"{v:.4f}" for v in values), sep=" | ")
    if len(runs) == 2:
        for label in ("VIC-Zero", "VIC-Diversity"):
            for policy in policies:
                a, b = [f"{label}/{run.name}/{policy}" for run in runs]
                comparisons.append(
                    asdict(compare_strategies(a, groups[a], b, groups[b]))
                )
    # Pair added checkpoints with one another and with runs under the same
    # action-selection policy. Preserve the original run-vs-run comparisons.
    if checkpoint_tasks:
        added = {name for name, _, _ in checkpoint_tasks}
        for policy in policies:
            names = [name for name, _, mode in tasks if mode == policy]
            for a, b in combinations(names, 2):
                if a in added or b in added:
                    comparisons.append(
                        asdict(compare_strategies(a, groups[a], b, groups[b]))
                    )
    extra = {"v06": v06} if v06 else {}
    if max_turns is not None:
        extra["max_turns"] = max_turns
    if obs_units_columns != 16:
        extra["obs_units_columns"] = obs_units_columns
    if obs_cities_columns != 16:
        extra["obs_cities_columns"] = obs_cities_columns
    if strategy_card_out:
        if candidate is None:
            raise ValueError("Strategy cards require a learned policy")
        extra["strategy_card"] = write_panel(
            strategy_card_out,
            config,
            *candidate[1:],
            include_metrics=classical or strategy_card_policy is not None,
        )
    return {
        **extra,
        "v06_options": v06_options,
        "eval_jobs": jobs,
        "metrics": details,
        "ppo_checkpoint": ppo_checkpoint,
        "stage": stage,
        "difficulty": difficulty,
        "official": difficulty == "deity" and factory is Civ6EraEnv,
        "environment": factory.__name__,
        "temperature": temperature,
        "bd_axes": BD_AXES,
        "summary": summaries,
        "comparisons": comparisons,
        "outcomes": {k: [asdict(r) for r in rows] for k, rows in groups.items()},
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ppo-checkpoint",
        choices=PPO_CHECKPOINTS,
        default="latest.pt",
        help="VIC-Zero weights selected before held-out evaluation",
    )
    parser.add_argument("--difficulty", choices=DIFFICULTIES, default="deity")
    parser.add_argument(
        "--baseline-units-layout",
        choices=OBS_UNITS_LAYOUTS,
        help="Unit rows for random and classic baselines only (default legacy)",
    )
    parser.add_argument(
        "--baseline-cities-layout",
        choices=OBS_CITIES_LAYOUTS,
        help="City rows for random and classic baselines only (default legacy)",
    )
    parser.add_argument("runs", nargs="*", type=Path)
    parser.add_argument(
        "--extra-checkpoints",
        metavar="NAME=PATH[,NAME=PATH...]",
        help="Evaluate named checkpoints with or without run directories on the same seeds",
    )

    parser.add_argument(
        "--card-seeds",
        type=int,
        help="Replay first N held-out games (default up to 8), or 1 for the representative game",
    )
    parser.add_argument("--strategy-card-out", type=Path)
    parser.add_argument(
        "--strategy-card-policy",
        help="Exact learned policy name (e.g. NAME/greedy with --eval-policy both). "
        "Defaults to the best score, breaking ties by survival.",
    )
    parser.add_argument("--output", type=Path, default=Path("runs/comparison.json"))
    parser.add_argument("--env", choices=["mock", "sim"], default="sim")
    parser.add_argument("--max-turns", type=int, choices=[120])
    parser.add_argument("--stage", choices=HORIZONS, default="ancient")
    parser.add_argument(
        "--eval-policy", choices=["greedy", "stochastic", "both"], default="greedy"
    )
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed-start", type=int, default=200000)
    parser.add_argument("--episodes", type=positive_int, default=30)
    parser.add_argument(
        "--jobs", type=positive_int, default=1, help="Parallel policy groups"
    )
    args = parse_sim_args(parser, argv)
    if not args.runs and not args.extra_checkpoints:
        parser.error("Provide run directories or --extra-checkpoints")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            compare(
                args.runs,
                args.stage,
                args.eval_policy,
                args.temperature,
                args.seed_start,
                MockEnv if args.env == "mock" else Civ6EraEnv,
                jobs=args.jobs,
                episodes=args.episodes,
                strategy_card_out=args.strategy_card_out,
                strategy_card_policy=args.strategy_card_policy,
                card_seeds=args.card_seeds,
                difficulty=args.difficulty,
                v06=args.v06,
                max_turns=args.max_turns,
                obs_cities_columns=args.obs_cities_columns,
                obs_units_columns=args.obs_units_columns,
                baseline_units_layout=args.baseline_units_layout,
                baseline_cities_layout=args.baseline_cities_layout,
                ppo_checkpoint=args.ppo_checkpoint,
                extra_checkpoints=args.extra_checkpoints,
            ),
            allow_nan=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
