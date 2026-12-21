"""Read-only S35 Gate diagnostics for paired PPO checkpoints and classic policies."""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

from sim import siege_anatomy as siege
from sim.replay_inspector import forbidden_keys_in
from sim.snapshot_pool import _player_ai_capitals, siege_contact

from .relay import load_pool


def saved_pool(path, difficulty, stage):
    snaps = load_pool(path, "medieval", difficulty, relay_mode="siege_contact").snaps
    cids = []
    k = int(stage[1:]) if stage.startswith("k") else None
    if any(snap.get("turns_before_capture") != k for snap in snaps):
        raise ValueError(f"Pool does not match {stage}")
    if k is not None:
        if len(snaps) > 3:
            with ProcessPoolExecutor(4, mp_context=mp.get_context("spawn")) as workers:
                cids = list(workers.map(countdown_target, snaps))
        else:
            cids = list(map(countdown_target, snaps))
    else:
        env = siege.relay_env(difficulty=difficulty)
        for snap in snaps:
            env.load_snapshot(snap)
            hit = siege_contact(env.world, *siege.GATE_POOL_FLAGS[stage])
            if hit is None:
                raise ValueError(f"Missing {stage} contact")
            cids.append(hit["city_id"])
    return {"snaps": snaps, "cids": cids}


def countdown_target(snap):
    env = siege.relay_env(difficulty=snap["config"]["difficulty"].lower())
    env.load_snapshot(snap)
    k = snap["turns_before_capture"]
    # Countdown JSONL omits the captured city. Reproduce only accepted
    # seeds from T1 because conquest carries production history.
    expected = env.state_hash()
    # We know the requested start turn, so no ring buffer or per-turn
    # snapshot compression is needed. Verify the exact start before using it.
    act = siege.countdown_policy("conquest", env)
    obs, _ = env.reset(seed=snap["seed"])
    while not env.done and env.world.turn < snap["turn"]:
        obs, *_ = env.step(act(obs))
    if env.done or env.state_hash() != expected:
        raise ValueError("Countdown start differs from conquest replay")
    w = env.world
    held = _player_ai_capitals(w)
    before = w.p["captured_ai_capitals"]
    deadline = snap["turn"] + k
    while not env.done and w.turn <= deadline:
        turn = w.turn
        obs, *_ = env.step(act(obs))
        if w.p["captured_ai_capitals"] > before:
            captured = _player_ai_capitals(w) - held
            if turn == deadline and captured:
                return min(captured)
            break
    raise ValueError("Cannot reproduce countdown capture")


def greedy_shard(pipe, config, limit):
    """Run S35 in Torch-free workers. Only public observations go to inference."""
    import sys

    from sim.env import Civ6EraEnv

    def act(obs):
        pipe.send(obs)
        return pipe.recv()

    with pipe:
        if "torch" in sys.modules:
            raise RuntimeError("Torch imported by tactical worker")
        env = Civ6EraEnv(config)
        try:
            while (pair := pipe.recv()) is not None:
                snap, cid = pair
                row = siege.split_rollout(env, snap, act, cid, limit)
                if row is None:
                    raise ValueError("Invalid Gate start")
                pipe.send((row["won"], row["tactics"], row["split"]))
        except EOFError:
            return
        except Exception as exc:  # noqa: BLE001 - propagate simulator failures
            pipe.send(exc)


def batched_tactics(agent, pairs, difficulty, limit, jobs):
    """Batch the same split_rollout calls across independent starts."""
    from contextlib import ExitStack

    import torch

    from .ppo import tensors
    from .vec_env import stack

    config = {
        "stage": "medieval",
        "difficulty": difficulty,
        "max_turns": 80,
        "reward_mode": "sparse",
        "obs_units_layout": agent.obs_units_layout,
        "obs_cities_layout": agent.obs_cities_layout,
    }
    ctx = mp.get_context("spawn")
    pending = iter(pairs)
    pipes = []
    rows = []
    with ExitStack() as cleanup, torch.inference_mode():
        for _ in range(min(len(pairs), jobs)):
            parent, child = ctx.Pipe()
            proc = ctx.Process(
                target=greedy_shard,
                args=(child, config, limit),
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
                if isinstance(msg, tuple):
                    rows.append(msg)
                    pair = next(pending, None)
                    pipe.send(pair)
                    if pair is None:
                        continue
                    msg = pipe.recv()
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
    won = sum(int(win) for win, _, _ in rows)
    return {
        "runs": len(rows),
        "won": won,
        "win_rate": round(won / len(rows), 4) if rows else None,
        **siege.summarize_tactics([counts for _, counts, _ in rows]),
        "split": siege.summarize_split([{"split": split} for _, _, split in rows]),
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


def serial_tactics(pool, stage, **kwargs):
    """Keep the S35 output contract, adding only the pooled S37 diagnostics."""
    result = siege.run_failure_split(pool, stage, **kwargs)
    result["schema"] = result.pop("tactics_schema")
    for row in result["policies"].values():
        del row["failed_starts"]
    return result


def evaluate(
    pool, difficulty, stage, checkpoints, baselines, mode, device, failures, jobs=1
):
    if (
        not pool["snaps"]
        or len(pool["snaps"]) != len(pool["cids"])
        or None in pool["cids"]
    ):
        raise ValueError("Expected nonempty pool with a target for each start")
    args = {"difficulty": difficulty, "policies": baselines}
    if jobs > 1:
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
            result["failures"] = siege.run_assembly_failures(pool, stage, **args)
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
    result["policies"].update(rows)
    result["baseline_layout"] = result.pop("layout")
    result["eval_policy"] = mode
    result["official"] = False
    if forbidden_keys_in(result):
        raise ValueError("Forbidden keys in diagnostics")
    return result


def checkpoint_rows(
    checkpoints, pool, difficulty, stage, device, mode, jobs, failures=None
):
    from .ppo import PPO

    limit = siege.gate_stage_limit(difficulty, stage)
    pairs = list(zip(pool["snaps"], pool["cids"], strict=True))

    seeds = [s["seed"] for s, _ in pairs]
    rows = {}
    agent = PPO(device=device)
    for name, path in checkpoints.items():
        agent.restore(path, weights_only=True)
        agent.model.eval()
        layout = (
            "bundle"
            if (agent.obs_units_layout, agent.obs_cities_layout) == siege.BUNDLE_LAYOUTS
            else "legacy"
        )
        if jobs > 1:
            row = batched_tactics(agent, pairs, difficulty, limit, jobs)
        else:
            run = serial_tactics(
                pool,
                stage,
                difficulty=difficulty,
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
            env = siege.relay_env(layout, difficulty=difficulty)
            factory = policy_factory(agent, mode, seeds)
            runs = [
                siege.assembly_failure_rollout(env, snap, factory(env, 0), cid, limit)
                for snap, cid in pairs
            ]
            failures["arms"][f"{name}/none"] = siege.summarize_failures(runs)
    return rows


def markdown(result):
    def pct(x):
        return "—" if x is None else f"{x:.1%}"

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
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", required=True)
    parser.add_argument("--baselines", default="conquest")
    parser.add_argument("--pool-file", type=Path)
    parser.add_argument("--difficulty", choices=("prince", "king"), default="prince")
    parser.add_argument("--stage", default="k8")
    parser.add_argument(
        "--n",
        type=int,
        default=32,
        help="Validation starts to collect without --pool-file",
    )
    parser.add_argument("--assembly-failures", action="store_true")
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
    if args.jobs > 1 and (args.eval_policy != "greedy" or args.assembly_failures):
        parser.error("--jobs > 1 supports greedy geometry only")
    diff, stage = args.difficulty, args.stage
    if stage not in siege.gate_thresholds(diff) or args.n < 1:
        parser.error("Invalid Gate stage or sample size")
    # Overlap Torch startup with the independent, Torch-free JSONL replay.
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = (
            executor.submit(saved_pool, args.pool_file, diff, stage)
            if args.pool_file
            else None
        )
        import torch

        from .eval_compare import parse_checkpoints

        checkpoints = parse_checkpoints(args.checkpoints)
        baselines = [x.strip() for x in args.baselines.split(",") if x.strip()]
        if set(baselines) - set(siege.GATE_POLICIES) or set(checkpoints).intersection(
            baselines
        ):
            parser.error("Unknown baseline or conflicting checkpoint name")
        if args.json and args.json.resolve() in {
            p.resolve() for p in [args.pool_file, *checkpoints.values()] if p
        }:
            parser.error("Output would overwrite an input")
        torch.set_num_threads(1)
        device = args.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if pending:
            pool = pending.result()
        else:
            kind = "cd" if stage.startswith("k") else stage
            pool = siege.collect_gate_pool(diff, "va", kind, args.n)[stage]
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
    )
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(result, allow_nan=False, indent=2), encoding="utf-8"
        )
    print(markdown(result))


if __name__ == "__main__":
    main()
