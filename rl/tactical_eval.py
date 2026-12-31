"""Read-only S35 Gate diagnostics for paired PPO checkpoints and classic policies."""

import argparse
import json
import multiprocessing as mp
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from sim import siege_anatomy as siege
from sim.env import A_DECLARE_WAR, A_FORTIFY, A_MOVE, A_PASS, V06_DEFAULTS, Civ6EraEnv
from sim.replay_inspector import forbidden_keys_in
from sim.snapshot_pool import (
    _player_ai_capitals,
    play_to_capture_countdown,
    play_to_siege_contact,
)

from .cli import add_wall_overflow_arg
from .obs_layout import OBS_CITIES_COLUMNS, OBS_UNITS_COLUMNS, with_layouts
from .relay import (
    DIFFICULTIES,
    add_rear_args,
    check_pool_rules,
    checkpoint_policy,
    env_config,
    load_pool,
    play_to_pre_war_countdown,
    rear_fraction,
    rear_siege_start,
    rear_start,
    validate_rear_siege_dist,
    walled_target,
)
from .run_gate import T120_STAGES

T120 = {label: (limit, threshold) for label, limit, threshold in T120_STAGES}


def _stage_spec(pool, difficulty, stage):
    if pool["snaps"][0]["config"]["max_turns"] == 120:
        if stage == "pw0":
            return T120["k16"][0], None  # Paired diagnostic only, no Gate threshold.
        return T120[stage]
    ref = _reference(difficulty)
    return siege.gate_stage_limit(ref, stage), siege.gate_thresholds(ref)[stage]


def _config(snap, difficulty, columns=16, units_columns=16):
    # Use only the simulation settings. In particular, never load a data path
    # from a pool. load_snapshot checks every start against the same rules.
    cfg = snap["config"]
    return env_config(
        Civ6EraEnv,
        "medieval",
        difficulty,
        max_turns=cfg["max_turns"],
        obs_cities_columns=columns,
        obs_units_columns=units_columns,
        v06={k: cfg[k] for k in V06_DEFAULTS if k in cfg},
    )


def _pool_env(pool, difficulty, layout="legacy"):
    cfg = _config(
        pool["snaps"][0],
        difficulty,
        pool.get("obs_cities_columns", 16),
        pool.get("obs_units_columns", 16),
    )
    if layout == "bundle":
        cfg["obs_units_layout"], cfg["obs_cities_layout"] = siege.BUNDLE_LAYOUTS
    elif layout != "legacy":
        raise ValueError(f"Unknown layout {layout}")
    return Civ6EraEnv(cfg)


def _reference(difficulty):
    # Deity has no Gate ladder. Use Gate-I deadlines and contact headroom
    # only as diagnostic references, never to select the simulation rules.
    return "emperor" if difficulty == "deity" else difficulty


def _deity_pool(stage, n):
    kind = "cd" if stage.startswith("k") else stage
    options = {
        "difficulty": "deity",
        "n": n,
        "seed_start": siege.gate_pool_seed("emperor", "va", kind, n),
        "max_seeds": siege.gate_pool_budget("emperor", "va", kind, n),
    }
    if kind == "cd":
        snaps, cids = siege.collect_countdown_snapshots(ks=(int(stage[1:]),), **options)
        return {"snaps": snaps[stage], "cids": cids[stage]}
    units, dist, hp = siege.GATE_POOL_FLAGS[stage]
    point = None if hp is None else int(hp)
    snaps = siege.collect_cliff_snapshots(
        points=(point,), min_units=units, max_dist=dist, **options
    )
    return _contact_pool(snaps[siege.cliff_label(point)], "deity", stage)


def _capital_walls_pool(
    difficulty,
    stage,
    n,
    *,
    ai_capital_walls=True,
    siege_no_move_and_fire=False,
    ai_capital_wall_overflow_cap=False,
):
    """Use the Gate validation band with the requested siege rules."""
    ref = _reference(difficulty)
    kind = "cd" if stage.startswith("k") else stage
    start = siege.gate_pool_seed(ref, "va", kind, n)
    budget = siege.gate_pool_budget(ref, "va", kind, n)
    rules = {
        "ai_capital_walls": ai_capital_walls,
        "siege_no_move_and_fire": siege_no_move_and_fire,
        "ai_capital_wall_overflow_cap": ai_capital_wall_overflow_cap,
    }
    env = Civ6EraEnv(env_config(Civ6EraEnv, "medieval", difficulty, v06=rules))
    snaps, cids = [], []
    for seed in range(start, start + budget):
        policy = siege.countdown_policy("conquest", env)
        if kind == "cd":
            k = int(stage[1:])
            info = {}
            snap = play_to_capture_countdown(
                env, policy, seed, turns_before_capture=[k], max_turn=79, info=info
            )[k]
            if snap is not None:
                cids.append(info["city_id"])
        else:
            units, dist, hp = siege.GATE_POOL_FLAGS[stage]
            snap = play_to_siege_contact(
                env,
                policy,
                seed,
                min_units=units,
                max_dist=dist,
                max_known_hp=hp,
                max_turn=79,
            )
        if snap is not None:
            snaps.append(snap)
            if len(snaps) == n:
                break
    if not snaps:
        raise ValueError("No matching starts in Gate validation band")
    if kind == "cd":
        return {"snaps": snaps, "cids": cids}
    return _contact_pool(snaps, difficulty, stage)


def _contact_pool(snaps, difficulty, stage):
    cids = []
    env = Civ6EraEnv(_config(snaps[0], difficulty)) if snaps else None
    units, dist, hp = siege.GATE_POOL_FLAGS[stage]
    for snap in snaps:
        # Resolve the legacy S35 target in the simulator without playing a turn.
        hit = siege.cliff_rollout(
            env, snap, lambda _: A_PASS, hp, horizon=0, min_units=units, max_dist=dist
        )
        if hit is None:
            raise ValueError(f"Missing {stage} contact")
        cids.append(hit["city_id"])
    return {"snaps": snaps, "cids": cids}


def saved_pool(
    path,
    difficulty,
    stage,
    *,
    max_turns=None,
    ai_capital_walls=False,
    siege_no_move_and_fire=False,
    ai_capital_wall_overflow_cap=False,
    obs_cities_columns=16,
    obs_units_columns=16,
    jobs: int = 1,
    pool_greedy_checkpoint=None,
):
    if stage == "pw0" or (stage in T120 and stage != "k8"):
        max_turns = 120
    snaps = load_pool(
        path, "medieval", difficulty, relay_mode="siege_contact", max_turns=max_turns
    ).snaps
    check_pool_rules(
        snaps, ai_capital_walls, siege_no_move_and_fire, ai_capital_wall_overflow_cap
    )
    k = int(stage[1:]) if stage.startswith("k") else None
    if any(snap.get("turns_before_capture") != k for snap in snaps):
        raise ValueError(f"Pool does not match {stage}")
    if stage == "pw0" and any(s.get("turns_before_war") != 0 for s in snaps):
        raise ValueError("Pool does not match pw0")
    if k is None and stage != "pw0":
        if pool_greedy_checkpoint:
            raise ValueError("Checkpoint replay requires a countdown pool")
        pool = _contact_pool(snaps, difficulty, stage)
    else:
        target = partial(
            countdown_target,
            columns=obs_cities_columns,
            units_columns=obs_units_columns,
        )
        if pool_greedy_checkpoint:
            # Restore once. Keep torch and the policy in the parent.
            source = checkpoint_policy(
                pool_greedy_checkpoint,
                obs_cities_columns,
                obs_units_columns,
                eval_policy="greedy",
            )
            cids = [target(s, source=source) for s in snaps]
        elif jobs > 1 and len(snaps) > 3:
            with ProcessPoolExecutor(
                min(jobs, len(snaps)), mp_context=mp.get_context("spawn")
            ) as workers:
                cids = list(workers.map(target, snaps))
        else:
            cids = list(map(target, snaps))
        pool = {"snaps": snaps, "cids": cids}
    if obs_units_columns != 16:
        pool["obs_units_columns"] = obs_units_columns
    if obs_cities_columns != 16:
        pool["obs_cities_columns"] = obs_cities_columns
    return pool


def countdown_target(snap, *, columns=16, units_columns=16, source=None):
    # The JSONL omits the captured city. Replay the generator from T1,
    # keeping the target strictly in diagnostics, outside policy inputs.
    seed = snap["seed"]
    config = _config(snap, snap["config"]["difficulty"].lower(), columns, units_columns)
    if source:
        config = with_layouts(config, *source.layouts)
    env = Civ6EraEnv(config)
    env.load_snapshot(snap)
    expected = env.state_hash()
    act = source(seed) if source else siege.countdown_policy("conquest", env)
    if snap.get("turns_before_war") == 0:
        start = play_to_pre_war_countdown(env, act, seed, [0]).get(0)
        captured = _player_ai_capitals(env.world)
        cid = next(iter(captured)) if len(captured) == 1 else None
    else:
        k = snap["turns_before_capture"]
        info = {}
        start = play_to_capture_countdown(
            env,
            act,
            seed,
            turns_before_capture=[k],
            max_turn=snap["turn"] + k,
            info=info,
        )[k]
        cid = info.get("city_id")
    if start is None or cid is None:
        raise ValueError("Cannot reproduce countdown capture")
    env.load_snapshot(start)
    if env.state_hash() != expected:
        raise ValueError("Countdown start differs from generator replay")
    return cid


def _tracked_rollout(rollout, env, snap, act, cid, limit):
    """Freeze the two public start flags before the first action, even if obs is reused."""
    groups = None
    actions = Counter()

    def tracked(obs):
        nonlocal groups
        if groups is None:
            g = obs["global"]
            groups = (
                "post_contact" if g[19] > 0.0 else "pre_contact",
                "at_war" if g[24] > 0.0 else "pre_war",
            )
        action = int(act(obs))
        actions[action] += 1
        return action

    walled = walled_target(snap, cid)
    row = rollout(env, snap, tracked, cid, limit)
    if row is None or groups is None:
        raise ValueError("Invalid Gate start")
    row["walled"] = walled
    row["groups"] = groups
    row["activity"] = {
        "n": 1,
        "won": int(row["won"]),
        "declared_war": int(actions[A_DECLARE_WAR] > 0),
        "decisions": sum(actions.values()),
        "move": sum(actions[a] for a in range(A_MOVE, A_MOVE + 6)),
        "fortify": actions[A_FORTIFY],
        "pass": actions[A_PASS],
    }
    return row


def summarize_subgroups(rows):
    """Wins and declarations per episode, action shares pooled over all decisions."""
    totals = {
        key: Counter() for key in ("pre_contact", "post_contact", "pre_war", "at_war")
    }
    for row in rows:
        for group in row["groups"]:
            totals[group].update(row["activity"])
    result = {}
    for group, counts in totals.items():
        n, decisions = counts["n"], counts["decisions"]
        result[group] = {
            "n": n,
            "won": counts["won"],
            "win_rate": round(counts["won"] / n, 4) if n else None,
            "declared_war": counts["declared_war"],
            "declare_war_rate": round(counts["declared_war"] / n, 4) if n else None,
            "decisions": decisions,
            **{
                f"{a}_rate": round(counts[a] / decisions, 4) if decisions else None
                for a in ("move", "fortify", "pass")
            },
        }
    return result


def greedy_shard(pipe, config, limit, contact=False):
    """Run diagnostics in Torch-free workers. Only public observations go to inference."""
    import sys

    def act(obs):
        pipe.send(obs)
        return pipe.recv()

    with pipe:
        if "torch" in sys.modules:
            raise RuntimeError("Torch imported by tactical worker")
        env = Civ6EraEnv(config)
        rollout = siege.contact_rollout if contact else siege.split_rollout
        try:
            while (pair := pipe.recv()) is not None:
                index, (snap, cid) = pair
                row = _tracked_rollout(rollout, env, snap, act, cid, limit)
                if "torch" in sys.modules:
                    raise RuntimeError("Torch imported during tactical rollout")
                if contact:
                    pipe.send((index, {**row, "start": index, "rep": 0}))
                else:
                    keys = ("won", "tactics", "split", "groups", "activity", "walled")
                    pipe.send((index, {key: row[key] for key in keys}))
        except EOFError:
            return
        except Exception as exc:  # noqa: BLE001 - propagate simulator failures
            pipe.send(exc)


def batched_runs(agent, pairs, difficulty, limit, jobs, *, contact=False):
    """Batch public observations, restoring pool order after dynamic scheduling."""
    from contextlib import ExitStack

    import torch

    from .ppo import tensors
    from .vec_env import stack

    config = {
        **_config(
            pairs[0][0], difficulty, agent.obs_cities_columns, agent.obs_units_columns
        ),
        "obs_units_layout": agent.obs_units_layout,
        "obs_cities_layout": agent.obs_cities_layout,
    }
    ctx = mp.get_context("spawn")
    pending = enumerate(pairs)
    pipes = []
    rows = [None] * len(pairs)
    with ExitStack() as cleanup, torch.inference_mode():
        for _ in range(min(len(pairs), jobs)):
            parent, child = ctx.Pipe()
            proc = ctx.Process(
                target=greedy_shard,
                args=(child, config, limit, contact),
                daemon=True,
            )
            proc.start()
            child.close()
            cleanup.callback(proc.join)
            cleanup.callback(parent.close)
            parent.send(next(pending))
            pipes.append(parent)
        while pipes:
            batch = {}
            for pipe in pipes:
                # Assign the next start to whichever simulator finishes first.
                msg = pipe.recv()
                while isinstance(msg, tuple):
                    index, rows_item = msg
                    rows[index] = rows_item
                    pair = next(pending, None)
                    pipe.send(pair)
                    if pair is None:
                        break
                    msg = pipe.recv()
                else:
                    if isinstance(msg, Exception):
                        raise msg
                    batch[pipe] = msg
            pipes = list(batch)
            if pipes:
                logits = agent.forward(
                    tensors(stack(list(batch.values())), agent.device)
                )[0]
                for pipe, action in zip(pipes, logits.argmax(-1).tolist(), strict=True):
                    pipe.send(action)
    return rows


def batched_tactics(agent, pairs, difficulty, limit, jobs, rear=None, rear_siege=None):
    rows = batched_runs(agent, pairs, difficulty, limit, jobs)
    return _tactics_summary(rows, rear, rear_siege)


def _walled_summary(rows, rear=None, rear_siege=None):
    """Count episodes, including each stochastic repeat as in overall win_rate."""
    groups = {"walled": [r for r in rows if r.get("walled")]}
    if rear is not None:
        # Batched output is in pool order. Serial repeats share a start index.
        groups["rear"] = [r for i, r in enumerate(rows) if rear[r.get("start", i)]]
        groups["walled_rear"] = [r for r in groups["rear"] if r["walled"]]
    if rear_siege is not None:
        groups["rear_siege"] = []
        groups["non_rear_siege"] = []
        for i, row in enumerate(rows):
            key = "rear_siege" if rear_siege[row.get("start", i)] else "non_rear_siege"
            groups[key].append(row)
    result = {}
    for key, group in groups.items():
        wins = sum(int(r["won"]) for r in group)
        result[f"{key}_starts"] = len(group)
        result[f"{key}_conquests"] = wins
        result[f"{key}_win_rate"] = round(wins / len(group), 4) if group else None
    return result


def _tactics_summary(rows, rear=None, rear_siege=None):
    won = sum(int(row["won"]) for row in rows)
    return {
        "runs": len(rows),
        **_walled_summary(rows, rear, rear_siege),
        "won": won,
        "win_rate": round(won / len(rows), 4) if rows else None,
        **siege.summarize_tactics([row["tactics"] for row in rows]),
        "split": siege.summarize_split(rows),
        "subgroups": summarize_subgroups(rows),
    }


def policy_factory(agent, mode, seeds):
    import torch

    from .ppo import tensors

    seeds = iter(seeds)

    def factory(env, rep):
        # S35 creates one dedicated env per call. Pin both axes before
        # load_snapshot even for checkpoints with only one layout upgraded.
        env.obs_units_layout = env.config["obs_units_layout"] = agent.obs_units_layout
        env.obs_cities_layout = env.config["obs_cities_layout"] = (
            agent.obs_cities_layout
        )
        if agent.obs_units_columns != 16:
            env.obs_units_columns = agent.obs_units_columns
        env.obs_cities_columns = agent.obs_cities_columns
        rng = np.random.default_rng([7, next(seeds)])

        @torch.inference_mode()
        def act(obs):
            batch = tensors(
                {key: value[None] for key, value in obs.items()}, agent.device
            )
            logits = agent.forward(batch)[0][0]
            if mode == "greedy":
                return int(logits.argmax())
            probs = logits.masked_fill(~batch["action_mask"][0], -torch.inf).softmax(-1)
            cdf = probs.cpu().numpy().cumsum(dtype=np.float64)
            return int(np.searchsorted(cdf, rng.random() * cdf[-1], side="right"))

        return act

    return factory


def _serial_runs(
    env, pairs, limit, policies, extra=None, random_repeats=4, *, contact=False
):
    """Match S37/S39 policy creation and repeat order, recording actions in one pass."""
    rollout = siege.contact_rollout if contact else siege.split_rollout
    factories = {
        name: (
            lambda e, rep, name=name: siege.countdown_policy(name, e, rep),
            random_repeats if name in siege.STOCHASTIC_POLICIES else 1,
        )
        for name in policies
    }
    factories.update({name: (factory, 1) for name, factory in (extra or {}).items()})
    runs = {name: [] for name in factories}
    for i, (snap, cid) in enumerate(pairs):
        for name, (factory, repeats) in factories.items():
            for rep in range(repeats):
                row = _tracked_rollout(
                    rollout, env, snap, factory(env, rep), cid, limit
                )
                runs[name].append({**row, "start": i, "rep": rep})
    return runs


def serial_tactics(
    pool,
    stage,
    *,
    difficulty="prince",
    policies=siege.TACTICS_POLICIES,
    random_repeats=4,
    layout="legacy",
    limit=None,
    extra=None,
):
    if limit is None:
        limit, _ = _stage_spec(pool, difficulty, stage)
    pairs = zip(pool["snaps"], pool["cids"], strict=True)
    env = _pool_env(pool, difficulty, layout)
    runs = _serial_runs(env, pairs, limit, policies, extra, random_repeats)
    return {
        "schema": siege.TACTICS_SCHEMA,
        "difficulty": difficulty,
        "stage": stage,
        "limit": limit,
        "layout": layout,
        "starts": len(pool["snaps"]),
        "policies": {
            name: _tactics_summary(rows, pool.get("rear"), pool.get("rear_siege"))
            for name, rows in runs.items()
        },
    }


def _assembly_failures(pool, stage, difficulty, baselines, limit):
    # S35's built-in collector always constructs a default-rule environment.
    config = pool["snaps"][0]["config"]
    if not (
        config.get("ai_capital_walls")
        or config.get("siege_no_move_and_fire")
        or config.get("ai_capital_wall_overflow_cap")
    ):
        return siege.run_assembly_failures(
            pool, stage, difficulty=difficulty, policies=baselines, limit=limit
        )
    env = _pool_env(pool, difficulty)
    arms = {}
    for name in baselines:
        runs = [
            siege.assembly_failure_rollout(
                env,
                snap,
                siege.countdown_policy(name, env, rep),
                cid,
                limit,
            )
            for snap, cid in zip(pool["snaps"], pool["cids"], strict=True)
            for rep in range(4 if name in siege.STOCHASTIC_POLICIES else 1)
        ]
        arms[f"{name}/none"] = siege.summarize_failures(runs)
    return {
        "schema": siege.ASSEMBLY_FAIL_SCHEMA,
        "difficulty": difficulty,
        "stage": stage,
        "limit": limit,
        "starts": len(pool["snaps"]),
        "arms": arms,
    }


def evaluate(
    pool,
    difficulty,
    stage,
    checkpoints,
    baselines,
    mode,
    device,
    failures,
    jobs=1,
    contact_anatomy=False,
    min_rear_unit_dist=None,
    min_rear_unit_frac=None,
    min_rear_siege_dist=None,
):
    if (
        not pool["snaps"]
        or len(pool["snaps"]) != len(pool["cids"])
        or None in pool["cids"]
    ):
        raise ValueError("Expected nonempty pool with a target for each start")
    fraction = rear_fraction(min_rear_unit_dist, min_rear_unit_frac)
    validate_rear_siege_dist(min_rear_siege_dist)
    if fraction is not None or min_rear_siege_dist is not None:
        env = _pool_env(pool, difficulty)
        env.load_snapshot(pool["snaps"][0])
        # All starts share static unit rules. Read positions from each start only.
        pool = pool.copy()
        if fraction is not None:
            pool["rear"] = [
                rear_start(snap, cid, env.world, min_rear_unit_dist, fraction)
                for snap, cid in zip(pool["snaps"], pool["cids"], strict=True)
            ]
        if min_rear_siege_dist is not None:
            pool["rear_siege"] = [
                rear_siege_start(snap, cid, env.world, min_rear_siege_dist)
                for snap, cid in zip(pool["snaps"], pool["cids"], strict=True)
            ]
    args = {"difficulty": difficulty, "policies": baselines}
    if difficulty == "deity":
        args["limit"] = siege.gate_stage_limit("emperor", stage)
    if contact_anatomy:
        if failures or (jobs > 1 and mode != "greedy"):
            raise ValueError("Incompatible contact diagnostics")
        result = contact_report(
            pool, stage, difficulty, checkpoints, baselines, mode, device, jobs
        )
    elif jobs > 1:
        # S35 baselines run independently while the parent loads PPO and
        # batches public observations. Keep at most six simulator workers.
        with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as executor:
            baseline = executor.submit(serial_tactics, pool, stage, **args)
            rows = checkpoint_rows(
                checkpoints, pool, difficulty, stage, device, mode, jobs
            )
            result = baseline.result()
    else:
        result = serial_tactics(pool, stage, **args)
        if failures:
            result["failures"] = _assembly_failures(
                pool, stage, difficulty, baselines, result["limit"]
            )
        rows = checkpoint_rows(
            checkpoints,
            pool,
            difficulty,
            stage,
            device,
            mode,
            jobs,
            result.get("failures"),
        )
    if not contact_anatomy:
        result["policies"].update(rows)
    result["baseline_layout"] = result.pop("layout")
    result["eval_policy"] = mode
    result["official"] = False
    if min_rear_siege_dist is not None:
        result["min_rear_siege_dist"] = min_rear_siege_dist
    for key in ("siege_no_move_and_fire", "ai_capital_wall_overflow_cap"):
        if pool["snaps"][0].get("config", {}).get(key):
            result[key] = True
    if difficulty == "deity":
        result["gate_reference"] = "emperor"
    if forbidden_keys_in(result):
        raise ValueError("Forbidden keys in diagnostics")
    return result


def _checkpoint_agents(checkpoints, pool, device):
    from .ppo import PPO

    agent = PPO(device=device)
    for name, path in checkpoints.items():
        agent.restore(
            path,
            weights_only=True,
            requested_columns=pool.get("obs_cities_columns", 16),
            requested_units_columns=pool.get("obs_units_columns", 16),
            allow_expansion=False,
        )
        agent.model.eval()
        yield name, agent


def contact_report(pool, stage, difficulty, checkpoints, baselines, mode, device, jobs):
    # S39 computes contact_start_physics once per start. Keep it out of the
    # worker payload and pair every policy with the same ordered snapshots.
    limit, theta = _stage_spec(pool, difficulty, stage)
    env = _pool_env(pool, difficulty)
    starts = [st for *_, st in siege._contact_starts(env, pool, limit)]
    # S39's physics helper assumes an 80-turn horizon.
    for start in starts:
        start["turns_left"] = env.max_turns - start["turn"] + 1
        start["horizon_short"] = start["turns_left"] < limit
    if len(starts) != len(pool["snaps"]):
        raise ValueError("Invalid contact start")
    pairs = list(zip(pool["snaps"], pool["cids"], strict=True))
    runs = _serial_runs(env, pairs, limit, baselines, contact=True)
    seeds = [snap["seed"] for snap, _ in pairs]
    metadata = {}
    for name, agent in _checkpoint_agents(checkpoints, pool, device):
        metadata[name] = {
            "arch": agent.arch,
            "obs_units_layout": agent.obs_units_layout,
            "obs_cities_layout": agent.obs_cities_layout,
        }
        if jobs > 1:
            runs[name] = batched_runs(
                agent, pairs, difficulty, limit, jobs, contact=True
            )
        else:
            factory = policy_factory(agent, mode, seeds)
            runs.update(
                _serial_runs(env, pairs, limit, (), {name: factory}, contact=True)
            )

    policies = {}
    for name, records in runs.items():
        if len({r["start"] for r in records}) != len(starts):
            raise ValueError(f"Incomplete contact evaluation for {name}")
        summary = siege.summarize_contact(starts, records, theta)
        summary.update(
            _walled_summary(records, pool.get("rear"), pool.get("rear_siege"))
        )
        summary["subgroups"] = summarize_subgroups(records)
        summary.update(metadata.get(name, {}))
        summary["front_peak"] = float(
            np.mean([r["split"]["front_peak"] for r in records])
        )
        policies[name] = summary
    return {
        "schema": "contact_anatomy",
        "stage": stage,
        "difficulty": difficulty,
        "layout": "legacy",
        "limit": limit,
        "policies": policies,
        "start_table": siege.start_table(starts, runs, seeds),
    }


def checkpoint_rows(
    checkpoints, pool, difficulty, stage, device, mode, jobs, failures=None
):
    limit, _ = _stage_spec(pool, difficulty, stage)
    pairs = list(zip(pool["snaps"], pool["cids"], strict=True))

    seeds = [s["seed"] for s, _ in pairs]
    rows = {}
    for name, agent in _checkpoint_agents(checkpoints, pool, device):
        layout = (
            "bundle"
            if (agent.obs_units_layout, agent.obs_cities_layout) == siege.BUNDLE_LAYOUTS
            else "legacy"
        )
        if jobs > 1:
            row = batched_tactics(
                agent,
                pairs,
                difficulty,
                limit,
                jobs,
                pool.get("rear"),
                pool.get("rear_siege"),
            )
        else:
            run = serial_tactics(
                pool,
                stage,
                difficulty=difficulty,
                limit=limit,
                layout=layout,
                policies=(),
                extra={name: policy_factory(agent, mode, seeds)},
            )
            row = run["policies"][name]
        if row["runs"] != len(pairs):
            raise ValueError(f"Incomplete tactical evaluation for {name}")
        row.update(
            arch=agent.arch,
            obs_units_layout=agent.obs_units_layout,
            obs_cities_layout=agent.obs_cities_layout,
        )
        rows[name] = row
        if failures:
            # run_assembly_failures accepts built-ins only. Use the same
            # ledger and reducer, restarting each stochastic action stream.
            env = _pool_env(pool, difficulty, layout)
            factory = policy_factory(agent, mode, seeds)
            runs = [
                siege.assembly_failure_rollout(env, snap, factory(env, 0), cid, limit)
                for snap, cid in pairs
            ]
            failures["arms"][f"{name}/none"] = siege.summarize_failures(runs)
    return rows


def _subgroup_table(result, pct):
    extra = []
    for key in ("rear", "walled_rear", "rear_siege", "non_rear_siege"):
        if any(f"{key}_starts" in r for r in result["policies"].values()):
            extra.extend(
                [
                    "",
                    f"| policy | {key}_starts | {key}_conquests | {key}_win_rate |",
                    "|---|---:|---:|---:|",
                ]
            )
            for name, row in result["policies"].items():
                extra.append(
                    f"| {name} | {row[key + '_starts']} | {row[key + '_conquests']} | {pct(row[key + '_win_rate'])} |"
                )
    lines = [
        "| policy | walled_starts | walled_conquests | walled_win_rate |",
        "|---|---:|---:|---:|",
        *[
            f"| {name} | {r['walled_starts']} | {r['walled_conquests']} | {pct(r['walled_win_rate'])} |"
            for name, r in result["policies"].items()
        ],
        *extra,
        "",
        "### subgroups",
        "",
        "| policy | subgroup | n | won | win_rate | declare_war% | move% | fortify% | pass% |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in result["policies"].items():
        for group, cell in row["subgroups"].items():
            lines.append(
                f"| {name} | {group} | {cell['n']} | {cell['won']} | "
                f"{pct(cell['win_rate'])} | {pct(cell['declare_war_rate'])} | "
                f"{pct(cell['move_rate'])} | {pct(cell['fortify_rate'])} | {pct(cell['pass_rate'])} |"
            )
    return lines


def contact_markdown(result, pct):
    lines = [
        f"### {result['difficulty']} {result['stage']} · S39 (official=false)",
        "",
        "| policy | won | win_rate | h | full | short | front_peak | ranged ATK | ≥9 closer | ① | ② | won_starts |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name, row in result["policies"].items():
        horizon = row["strata"]["horizon"]
        counts = [
            f"{cell['won']}/{cell['runs']}" if cell else "—"
            for cell in (row, horizon.get("full"), horizon.get("short"))
        ]
        flags = row["split"]["flags"]
        tactics = row["tactics"]
        lines.append(
            f"| {name} | {counts[0]} | {pct(row['win_rate'])} | {row['h']} | "
            f"{counts[1]} | {counts[2]} | {row['front_peak']:.2f} | "
            f"{pct(tactics['ranged_atk_rate'])} | {pct(tactics['march_by_dist']['>=9']['closer_of_moves'])} | "
            f"{pct(flags['vanguard_burn'])} | {pct(flags['followup_fail'])} | {row['won_starts']} |"
        )
    lines.extend(["", *_subgroup_table(result, pct), "", "#### start_table", ""])
    keys = [k for k in result["start_table"][0] if k != "wins"]
    columns = [*keys, *result["policies"]]
    lines.extend(["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)])
    for start in result["start_table"]:
        values = [str(start[k]) for k in keys]
        values.extend(f"{w}/{n}" for w, n in start["wins"].values())
        lines.append("| " + " | ".join(values) + " |")
    for name, row in result["policies"].items():
        lines.extend(
            [
                "",
                f"<details><summary>{name} · S39</summary>",
                "",
                "```json",
                json.dumps(row, ensure_ascii=False, indent=2),
                "```",
                "",
                "</details>",
            ]
        )
    return "\n".join(lines)


def markdown(result):
    def pct(x):
        return "—" if x is None else f"{x:.1%}"

    if "start_table" in result:
        return contact_markdown(result, pct)

    lines = [
        "| policy | melee_adj.MOVE_AWAY | dist 4..8 closer_of_moves |",
        "|---|---:|---:|",
    ]
    for name, row in result["policies"].items():
        away = row["melee_adj"]["MOVE_AWAY"]
        closer = row["march_by_dist"]["4..8"]["closer_of_moves"]
        lines.append(f"| {name} | {pct(away)} | {pct(closer)} |")
    label = result["stage"]
    lines.extend(["", siege.format_tactics_table({label: result})])
    lines.extend(
        [
            "### 실패 분해 · ① 선봉 소모 / ② 후속 미합류 / ③ 접촉 유지·함락 실패",
            "",
            siege.format_split_table({label: result}),
        ]
    )
    if "failures" in result:
        lines.append(siege.format_failure_table({label: result["failures"]}))
    lines.extend(["", *_subgroup_table(result, pct)])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", required=True)
    parser.add_argument("--baselines", default="conquest")
    parser.add_argument("--pool-file", type=Path)
    parser.add_argument(
        "--pool-greedy-checkpoint",
        type=Path,
        help="Replay a greedy checkpoint countdown pool instead of conquest",
    )
    parser.add_argument("--ai-capital-walls", action="store_true")
    parser.add_argument("--siege-no-move-and-fire", action="store_true")
    add_wall_overflow_arg(parser)
    add_rear_args(parser, siege=True)
    parser.add_argument("--difficulty", choices=DIFFICULTIES, default="prince")
    parser.add_argument("--stage", default="k8")
    parser.add_argument(
        "--max-turns",
        type=int,
        choices=[120],
        help="Use a saved gate_t120 pool (implicit for k16 through k48)",
    )
    parser.add_argument(
        "--obs-units-columns", type=int, choices=OBS_UNITS_COLUMNS, default=16
    )
    parser.add_argument(
        "--obs-cities-columns", type=int, choices=OBS_CITIES_COLUMNS, default=16
    )
    parser.add_argument(
        "--n",
        type=int,
        default=32,
        help="Validation starts to collect without --pool-file",
    )
    parser.add_argument("--assembly-failures", action="store_true")
    parser.add_argument(
        "--contact-anatomy",
        action="store_true",
        help="Report S39 start physics, tactics and failure strata",
    )
    parser.add_argument(
        "--eval-policy", choices=("greedy", "stochastic"), default="greedy"
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--jobs",
        type=int,
        choices=range(1, 6),
        default=1,
        help="Batch greedy tactical inference across simulator workers",
    )
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    try:
        rear_fraction(args.min_rear_unit_dist, args.min_rear_unit_frac)
        validate_rear_siege_dist(args.min_rear_siege_dist)
    except ValueError as exc:
        parser.error(str(exc))
    if args.contact_anatomy and args.assembly_failures:
        parser.error("--contact-anatomy already includes S35 failure diagnostics")
    if args.jobs > 1 and (args.eval_policy != "greedy" or args.assembly_failures):
        parser.error("--jobs > 1 supports greedy geometry only")
    diff, stage = args.difficulty, args.stage
    if args.pool_greedy_checkpoint and not args.pool_file:
        parser.error("--pool-greedy-checkpoint requires --pool-file")
    if stage == "pw0":
        if (
            not args.pool_file
            or args.assembly_failures
            or args.contact_anatomy
            or diff == "deity"
        ):
            parser.error(
                "pw0 requires a saved non-deity T120 pool and standard diagnostics"
            )
    elif args.max_turns or (stage in T120 and stage != "k8"):
        if stage not in T120 or not args.pool_file:
            parser.error("gate_t120 requires a countdown --pool-file")
        if args.assembly_failures:
            parser.error("Use --contact-anatomy for gate_t120 failure diagnostics")
    elif stage not in siege.gate_thresholds(_reference(diff)):
        parser.error("Invalid Gate stage or sample size")
    if args.n < 1:
        parser.error("Invalid Gate stage or sample size")
    import torch

    from .eval_compare import parse_checkpoints

    checkpoints = parse_checkpoints(args.checkpoints)
    baselines = [x.strip() for x in args.baselines.split(",") if x.strip()]
    if set(baselines) - set(siege.GATE_POLICIES) or set(checkpoints).intersection(
        baselines
    ):
        parser.error("Unknown baseline or conflicting checkpoint name")
    if args.json and args.json.resolve() in {
        p.resolve()
        for p in [args.pool_file, args.pool_greedy_checkpoint, *checkpoints.values()]
        if p
    }:
        parser.error("Output would overwrite an input")
    torch.set_num_threads(1)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.pool_file:
        pool = saved_pool(
            args.pool_file,
            diff,
            stage,
            max_turns=args.max_turns,
            ai_capital_walls=args.ai_capital_walls,
            siege_no_move_and_fire=args.siege_no_move_and_fire,
            ai_capital_wall_overflow_cap=args.ai_capital_wall_overflow_cap,
            obs_cities_columns=args.obs_cities_columns,
            obs_units_columns=args.obs_units_columns,
            jobs=args.jobs,
            pool_greedy_checkpoint=args.pool_greedy_checkpoint,
        )
    elif (
        args.ai_capital_walls
        or args.siege_no_move_and_fire
        or args.ai_capital_wall_overflow_cap
    ):
        pool = _capital_walls_pool(
            diff,
            stage,
            args.n,
            ai_capital_walls=args.ai_capital_walls,
            siege_no_move_and_fire=args.siege_no_move_and_fire,
            ai_capital_wall_overflow_cap=args.ai_capital_wall_overflow_cap,
        )
    elif diff == "deity":
        pool = _deity_pool(stage, args.n)
    else:
        kind = "cd" if stage.startswith("k") else stage
        pool = siege.collect_gate_pool(diff, "va", kind, args.n)[stage]
    if not args.pool_file and args.obs_units_columns != 16:
        pool = {**pool, "obs_units_columns": args.obs_units_columns}
    if not args.pool_file and args.obs_cities_columns != 16:
        pool = {**pool, "obs_cities_columns": args.obs_cities_columns}
    result = evaluate(
        pool,
        diff,
        stage,
        checkpoints,
        baselines,
        args.eval_policy,
        device,
        args.assembly_failures,
        args.jobs,
        contact_anatomy=args.contact_anatomy,
        min_rear_unit_dist=args.min_rear_unit_dist,
        min_rear_unit_frac=args.min_rear_unit_frac,
        min_rear_siege_dist=args.min_rear_siege_dist,
    )
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(result, allow_nan=False, indent=2), encoding="utf-8"
        )
    if diff == "deity":
        print("Deity diagnostics use emperor reference limits and thresholds.")
    print(markdown(result))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
