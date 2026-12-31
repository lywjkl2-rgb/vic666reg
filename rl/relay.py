"""Generate and validate training-only era starts. No policy actions are saved."""

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
from collections import deque
from contextlib import ExitStack, closing, nullcontext
from itertools import pairwise
from pathlib import Path

from sim.snapshot_pool import SnapshotPool, play_to_era_relay

from .cli import add_wall_overflow_arg
from .obs_layout import (
    OBS_CITIES_COLUMNS,
    OBS_UNITS_COLUMNS,
    validate_cities_columns,
    validate_units_columns,
    with_layouts,
)
from .rewards import conquest_won, episode_metrics

DIFFICULTIES = ("prince", "king", "emperor", "deity")
TRAIN_SEED_MIN = 1_000_000
REAR_SEEDS_PER_START = 400  # A65 saw just one joint hit per 256 seeds in several bands.
HORIZONS = {"ancient": 30, "classical": 55, "medieval": 80}
# Both countdowns use the simulator's existing siege_contact wire format.
COUNTDOWNS = {
    "capture_countdown": ("turns_before_capture", "1,2,4,8", "k"),
    "pre_war_countdown": ("turns_before_war", "1,4,8", "pw"),
}


def parse_sim_args(parser, argv=None):
    """Share simulator defaults across relay, training, evaluation and gates."""
    from sim.env import TIMEOUT_REWARD_MODES, V06_DEFAULTS

    group = parser.add_argument_group("v0.6 simulator options")
    parser.add_argument(
        "--obs-cities-columns", type=int, choices=OBS_CITIES_COLUMNS, default=16
    )
    parser.add_argument(
        "--obs-units-columns", type=int, choices=OBS_UNITS_COLUMNS, default=16
    )
    group.add_argument("--war-weariness", action="store_true")
    group.add_argument("--amenities", action="store_true")
    group.add_argument("--loyalty", action="store_true")
    group.add_argument("--peace-treaty", action="store_true")
    group.add_argument("--conquest-edge-fixes", action="store_true")
    group.add_argument("--rome-capture-effects", action="store_true")
    group.add_argument("--ai-noncapital-walls", action="store_true")
    group.add_argument("--ai-capital-walls", action="store_true")
    group.add_argument("--siege-no-move-and-fire", action="store_true")
    group.add_argument("--continue-after-capital", action="store_true")
    group.add_argument("--victory-capitals", choices=("all", *map(str, range(1, 8))))
    group.add_argument("--timeout-reward-mode", choices=TIMEOUT_REWARD_MODES)
    add_wall_overflow_arg(group)
    parser.set_defaults(**V06_DEFAULTS)
    args = parser.parse_args(argv)
    if args.war_weariness:
        if getattr(args, "stage", None) == "ancient":
            raise ValueError("--war-weariness requires classical or medieval")
        if not args.amenities:
            raise ValueError("--war-weariness requires --amenities")
    args.v06 = {key: vars(args).pop(key) for key in V06_DEFAULTS}
    return args


def horizon(stage, max_turns):
    if max_turns is None or max_turns == HORIZONS[stage]:
        return HORIZONS[stage]
    if stage == "medieval" and max_turns == 120:
        return 120
    raise ValueError("Only medieval supports a 120-turn extension")


def env_config(
    factory,
    stage,
    difficulty,
    *,
    v06=None,
    obs_cities_columns=16,
    obs_units_columns=16,
    max_turns=None,
):
    from sim.env import Civ6EraEnv

    if difficulty not in DIFFICULTIES:
        raise ValueError("Unknown difficulty")
    config = {
        "stage": stage,
        "reward_mode": "sparse",
        "max_turns": horizon(stage, max_turns),
        "difficulty": difficulty,
    }
    if factory is Civ6EraEnv:
        from sim.rules import normalize_difficulty

        config.update(obs_units_layout="legacy", obs_cities_layout="legacy")
        try:
            normalize_difficulty(difficulty)
        except ValueError as exc:
            raise ValueError(
                f"Simulator does not support difficulty {difficulty!r}. Update sim (king requires S12) or use --env mock for PPO tests."
            ) from exc
    overrides = v06_overrides(v06)
    if overrides and factory is not Civ6EraEnv:
        from .mock_env import MockEnv

        if factory is MockEnv:
            raise ValueError("v0.6a options require --env sim")
    if validate_units_columns(obs_units_columns) != 16:
        config["obs_units_columns"] = obs_units_columns
    if validate_cities_columns(obs_cities_columns) != 16:
        config["obs_cities_columns"] = obs_cities_columns
    config.update(overrides)
    return config


def v06_overrides(options):
    from sim.env import V06_DEFAULTS

    return {k: v for k, v in (options or {}).items() if v != V06_DEFAULTS[k]}


def check_capital_walls(pool, expected):
    """Keep the A63 walls-only check for callers without a siege setting."""
    check_pool_rules(pool, expected, None, None)


def check_pool_rules(
    pool, ai_capital_walls, siege_no_move_and_fire, ai_capital_wall_overflow_cap=False
):
    for snap in pool:
        for key, expected in (
            ("ai_capital_walls", ai_capital_walls),
            ("siege_no_move_and_fire", siege_no_move_and_fire),
            ("ai_capital_wall_overflow_cap", ai_capital_wall_overflow_cap),
        ):
            if expected is not None and snap["config"].get(key, False) != expected:
                raise ValueError(f"Relay pool {key} does not match CLI")


def parse_relay_pools(relay_pool):
    """Normalize None, single Path/str, comma-separated str, or sequence into a list of Paths."""
    if relay_pool is None:
        return []
    if isinstance(relay_pool, Path):
        return [relay_pool]
    if isinstance(relay_pool, str):
        parts = [p.strip() for p in relay_pool.split(",")]
        if not parts or any(not p for p in parts):
            raise ValueError("Expected nonempty comma-separated relay_pool paths")
        return [Path(p) for p in parts]
    paths = [Path(p) for p in relay_pool]
    if not paths:
        raise ValueError("Expected nonempty relay_pool sequence")
    return paths


def parse_pool_weights(weights, count):
    """Parse and normalize optional mixture weights for relay pools."""
    if count == 0:
        if weights is not None:
            raise ValueError("relay_pool_weights requires relay_pool")
        return None
    if weights is None:
        return [1.0 / count] * count
    if isinstance(weights, str):
        raw = [float(x.strip()) for x in weights.split(",")]
    else:
        raw = [float(x) for x in weights]
    if (
        len(raw) != count
        or any(not math.isfinite(x) or x < 0 for x in raw)
        or sum(raw) <= 0
    ):
        raise ValueError(
            "relay_pool_weights must match relay_pool count with finite nonnegative values summing > 0"
        )
    total = sum(raw)
    return [x / total for x in raw]


def pool_digest(path):
    if not path:
        return None
    paths = parse_relay_pools(path)
    digests = []
    for p in paths:
        with p.open("rb") as f:
            digests.append(hashlib.file_digest(f, "sha256").hexdigest())
    if len(digests) == 1:
        return digests[0]
    return hashlib.sha256("\n".join(digests).encode("ascii")).hexdigest()


def validate(
    pool, stage, difficulty=None, *, max_turns=None, ai_capital_wall_overflow_cap=None
):
    if stage not in ("classical", "medieval") or not pool:
        raise ValueError("Expected a nonempty classical or medieval relay pool")
    limit = horizon(stage, max_turns)
    turns = set()
    modes = set()
    levels = set()
    pre_war = None
    for snap in pool:
        mode = snap.get("relay_mode", "era")
        modes.add(mode)
        if mode not in ("era", "siege_contact") or len(modes) > 1:
            raise ValueError("Expected a single relay_mode: era or siege_contact")
        if not isinstance(snap["seed"], int) or snap["seed"] < TRAIN_SEED_MIN:
            raise ValueError("Relay snapshots require training seeds >= 1000000")
        cfg = snap["config"]
        # Standalone readers may not know the requested rule. Even then, a
        # single pool must never mix legacy and capped starts.
        capped = cfg.get("ai_capital_wall_overflow_cap", False)
        if ai_capital_wall_overflow_cap is None:
            ai_capital_wall_overflow_cap = capped
        if type(capped) is not bool or capped != ai_capital_wall_overflow_cap:
            raise ValueError("Relay pool ai_capital_wall_overflow_cap mismatch")
        level = cfg.get("difficulty", "deity").lower()
        levels.add(level)
        if (
            len(levels) > 1
            or level not in DIFFICULTIES
            or (difficulty and level != difficulty.lower())
        ):
            raise ValueError("Relay snapshot difficulty mismatch")
        if (
            cfg["stage"] != stage
            or cfg["max_turns"] != limit
            or cfg["reward_mode"] != "sparse"
        ):
            raise ValueError("Incompatible relay snapshot configuration")
        turn = snap["turn"]
        if type(turn) is not int or not 1 <= turn < limit or snap["decision"]["done"]:
            raise ValueError("Expected a live in-horizon snapshot")
        if pre_war is None:
            pre_war = "turns_before_war" in snap
        elif ("turns_before_war" in snap) != pre_war:
            raise ValueError("Separate pre_war_countdown from other relay pools")
        if pre_war:
            if mode != "siege_contact" or "turns_before_capture" in snap:
                raise ValueError("Invalid pre_war_countdown metadata")
            k = snap["turns_before_war"]
            if type(k) is not int or k < 0 or turn + k > limit:
                raise ValueError(
                    "turns_before_war must be a nonnegative in-horizon integer"
                )
        if "turns_before_capture" in snap:
            k = snap["turns_before_capture"]
            if type(k) is not int or k < 1:
                raise ValueError("turns_before_capture must be a positive integer")
        if mode == "siege_contact":
            continue
        turns.add(turn)
        era = {31: 1, 56: 2}.get(turn)
        if era is None or snap["p"]["era"] != era or len(turns) > 1:
            raise ValueError(
                "Expected live snapshots at a single era boundary (T31 or T56)"
            )
    return pool


def load_pool(
    path,
    stage,
    difficulty=None,
    relay_mode=None,
    *,
    max_turns=None,
    ai_capital_wall_overflow_cap=None,
):
    return validate(
        SnapshotPool.load(path, difficulty=difficulty, relay_mode=relay_mode),
        stage,
        difficulty,
        max_turns=max_turns,
        ai_capital_wall_overflow_cap=ai_capital_wall_overflow_cap,
    )


def _metadata(path):
    """Stream only the fields used by validation and overlap checks in the parent."""
    with Path(path).open(encoding="ascii") as source:
        for line in source:
            if line.strip():
                snap = json.loads(line)
                yield {
                    k: snap[k]
                    for k in (
                        "seed",
                        "config",
                        "turn",
                        "relay_mode",
                        "contract_version",
                        "turns_before_capture",
                        "turns_before_war",
                    )
                    if k in snap
                } | {
                    "decision": {"done": snap["decision"]["done"]},
                    "p": {"era": snap.get("p", {}).get("era")},
                }


def load_pools(
    relay_pool,
    stage,
    difficulty=None,
    relay_mode=None,
    *,
    metadata_only=False,
    max_turns=None,
):
    if metadata_only:
        return [
            validate(SnapshotPool(_metadata(p)), stage, difficulty, max_turns=max_turns)
            for p in parse_relay_pools(relay_pool)
        ]

    return [
        load_pool(p, stage, difficulty, relay_mode=relay_mode, max_turns=max_turns)
        for p in parse_relay_pools(relay_pool)
    ]


def checkpoint_policy(
    path,
    obs_cities_columns=16,
    obs_units_columns=16,
    *,
    eval_policy="stochastic",
    temperature=1.0,
):
    """Load once, then give each game its own sampling stream."""
    import torch

    from .ppo import PPO, tensors
    from .vec_env import stack

    if eval_policy not in ("stochastic", "greedy"):
        raise ValueError("Invalid checkpoint evaluation policy")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("checkpoint temperature must be finite and positive")
    torch.set_num_threads(1)
    agent = PPO()
    agent.restore(
        path,
        weights_only=True,
        requested_columns=obs_cities_columns,
        requested_units_columns=obs_units_columns,
        allow_expansion=False,
    )
    agent.model.eval()

    def sample(logits, mask, rng):
        if temperature != 1.0:
            logits = (logits - logits.amax(-1, keepdim=True)) / temperature
            logits.masked_fill_(~torch.as_tensor(mask), -torch.inf)
        return torch.multinomial(logits.softmax(-1), 1, generator=rng).item()

    def for_seed(seed):
        rng = torch.Generator().manual_seed(seed)

        @torch.inference_mode()
        def select(obs):
            logits, _ = agent.forward(tensors(stack([obs]), agent.device))
            if eval_policy == "greedy":
                return logits.argmax(-1).item()
            return sample(logits, obs["action_mask"], rng)

        return select

    relay_logits = getattr(agent.model, "relay_logits", None)

    @torch.inference_mode()
    def batch(observations, generators):
        x = tensors(stack(observations), agent.device)
        logits = relay_logits(x) if relay_logits else agent.forward(x)[0]
        if eval_policy == "stochastic":
            return [
                sample(row.unsqueeze(0), mask, rng)
                for row, mask, rng in zip(
                    logits, x["action_mask"], generators, strict=True
                )
            ]
        actions = logits.argmax(-1)
        if len(observations) > 1:
            # S70: a ~1e-7 gap can flip under batched FP32 kernels. Resolve
            # close decisions using the original one-observation projection.
            best = logits.topk(2, dim=-1).values
            for i in (best[:, 0] - best[:, 1] <= 1e-5).nonzero().flatten().tolist():
                single, _ = agent.forward(
                    tensors(stack([observations[i]]), agent.device)
                )
                action = single.argmax(-1).item()
                batch.rechecked += 1
                batch.changed += int(action != actions[i].item())
                actions[i] = action
        return actions.tolist()

    batch.rechecked = batch.changed = 0
    for_seed.batch = batch
    for_seed.layouts = (agent.obs_units_layout, agent.obs_cities_layout)
    return for_seed


def _parse_bound(token):
    token = token.strip().lower()
    if token in ("", "none"):
        return None
    val = float(token)
    if not math.isfinite(val) or val < 0:
        raise ValueError("HP bounds must be finite and nonnegative")
    return int(val) if val.is_integer() else val


def _parse_ladder_bands(spec):
    bands = []
    for raw in spec.split(","):
        item = raw.strip()
        if not item:
            raise ValueError("Expected nonempty band specification")
        if item.lower() == "none":
            bands.append(None)
            continue
        if ":" not in item:
            raise ValueError("Band items must be 'min:max' or 'none'")
        lo_s, hi_s = item.split(":", 1)
        lo, hi = _parse_bound(lo_s), _parse_bound(hi_s)
        if lo is None and hi is None:
            raise ValueError("Use 'none' instead of 'none:none'")
        if lo is not None and hi is not None and lo >= hi:
            raise ValueError("Band requires min_known_hp < max_known_hp")
        bands.append((lo, hi))
    if not bands or len(set(bands)) != len(bands):
        raise ValueError("Expected distinct valid HP bands")
    intervals = sorted(
        (
            (-math.inf if lo is None else lo, math.inf if hi is None else hi)
            for b in bands
            if isinstance(b, tuple)
            for lo, hi in (b,)
        ),
        key=lambda pair: (pair[0], pair[1]),
    )
    for (_, prev_hi), (curr_lo, _) in pairwise(intervals):
        if prev_hi > curr_lo:
            raise ValueError("Expected disjoint HP bands without overlap")
    return bands


def _band_suffix(spec):
    if spec is None:
        return "contact"
    if isinstance(spec, tuple):
        lo, hi = spec
        lo_s = "none" if lo is None else str(lo)
        hi_s = "none" if hi is None else str(hi)
        return f"b{lo_s}_{hi_s}"
    return f"hp{spec}"


def countdown_keys(spec, flag="--turns-before-capture"):
    minimum = 0 if flag == "--turns-before-war" else 1
    kind = "nonnegative" if minimum == 0 else "positive"
    tokens = [x.strip() for x in spec.split(",")]
    if not all(x.isdecimal() for x in tokens):
        raise ValueError(f"Expected {kind} integers for {flag}")
    keys = list(map(int, tokens))
    if min(keys) < minimum or len(keys) != len(set(keys)):
        raise ValueError(f"Expected distinct {kind} integers for {flag}")
    return keys


def countdown_paths(prefix, target, spec=None):
    field, default, suffix = COUNTDOWNS[target]
    flag = "--" + field.replace("_", "-")
    keys = countdown_keys(default if spec is None else spec, flag)
    return {k: Path(f"{prefix}_{suffix}{k}.jsonl") for k in keys}


def add_rear_args(parser, *, siege=False):
    parser.add_argument(
        "--min-rear-unit-dist",
        type=int,
        help="Minimum hex distance from the remembered target capital",
    )
    parser.add_argument(
        "--min-rear-unit-frac",
        type=float,
        help="Minimum fraction of own non-scout combat units at that distance or farther (default 0.5)",
    )
    if siege:
        parser.add_argument(
            "--min-rear-siege-dist",
            type=int,
            help="Minimum hex distance of at least one living own siege or support unit from the remembered target capital",
        )


def validate_rear_siege_dist(distance):
    if distance is not None and (type(distance) is not int or distance < 1):
        raise ValueError("--min-rear-siege-dist must be a positive integer")


def rear_fraction(distance, fraction):
    if distance is None:
        if fraction is not None:
            raise ValueError("--min-rear-unit-frac requires --min-rear-unit-dist")
        return None
    if type(distance) is not int or distance < 1:
        raise ValueError("--min-rear-unit-dist must be a positive integer")
    if fraction is None:
        return 0.5
    if type(fraction) not in (float, int) or not 0 < fraction <= 1:
        raise ValueError("--min-rear-unit-frac must be in (0, 1]")
    return float(fraction)


def _remembered_capital(snap, cid, world):
    memory = snap.get("known_cities", {})
    city = memory.get(str(cid), memory.get(cid, {}))
    if city.get("capital") and 0 < city.get("owner", 0) < world.n_major:
        return city
    return None


def rear_siege_start(snap, cid, world, distance):
    """Test the selected capital's public memory against living own units only."""
    from sim.hexgrid import dist
    from sim.world import PLAYER

    city = _remembered_capital(snap, cid, world)
    if city is None:
        return False
    kinds = {
        world.r.item_by_key[key]
        for key in ("CATAPULT", "TREBUCHET", "BATTERING_RAM", "SIEGE_TOWER")
    }
    return any(
        unit["owner"] == PLAYER
        and unit["hp"] > 0
        and unit["type"] in kinds
        and dist(unit["r"], unit["c"], city["r"], city["c"]) >= distance
        for unit in snap["units"]
    )


def rear_start(snap, cid, world, distance, fraction):
    """Use only start memory and own units. World supplies static unit rules."""
    from sim.hexgrid import dist
    from sim.rules import UNIT_CLASS_SCOUT
    from sim.world import PLAYER

    city = _remembered_capital(snap, cid, world)
    if city is None:
        return False
    rear = total = 0
    for unit in snap["units"]:
        if unit["owner"] != PLAYER or unit["hp"] <= 0:
            continue
        kind = unit["type"]
        if world.is_combat(kind) and world.it_class[kind] != UNIT_CLASS_SCOUT:
            total += 1
            rear += dist(unit["r"], unit["c"], city["r"], city["c"]) >= distance
    return total > 0 and rear / total >= fraction


def play_to_pre_war_countdown(env, policy, seed, keys, *, accept=None):
    """Keep peaceful turn starts up to and including the declaration turn (pw0)."""
    from sim.env import A_DECLARE_WAR

    history = deque(maxlen=min(max(keys) + 1, env.max_turns))
    candidates = {}
    obs, info = env.reset(seed=seed)
    last_turn = None
    while True:
        turn = info["turn"]
        wars = obs["global"][24]
        if turn != last_turn:
            last_turn = turn
            # Same public major-city test as T1 diagnostics, on this frame only.
            if wars == 0.0 and any(
                row[1] < 0.5 and row[2] < 0.5
                for row in obs["cities"][obs["cities_mask"]]
            ):
                history.append((turn, env.export_snapshot()))

        action = int(policy(obs))
        if accept and action == A_DECLARE_WAR:
            # Public diplomatic change identifies the opponent, never its location.
            majors = range(1, env.world.n_major)
            peaceful = [i for i in majors if not env.world.players[i]["at_war"]]
        obs, _, term, trunc, info = env.step(action)
        now = obs["global"][24]
        if action == A_DECLARE_WAR:
            starts = dict(history)
            candidates = {k: starts[turn - k] for k in keys if turn - k in starts}
            if accept:
                opponents = [i for i in peaceful if env.world.players[i]["at_war"]]
                opponent = opponents[0] if len(opponents) == 1 else None
                candidates = {
                    k: snap
                    for k, snap in candidates.items()
                    if any(
                        city["capital"]
                        and city["owner"] == opponent
                        and accept(snap, cid)
                        for cid, city in snap["known_cities"].items()
                    )
                }
        elif now > wars:
            candidates.clear()  # A later public AI declaration takes precedence.
        if term or trunc:
            # A winning capture can itself return the public war count to zero.
            if not conquest_won(episode_metrics(info) or {}):
                return {}
            return {
                k: dict(snap, relay_mode="siege_contact", turns_before_war=k)
                for k, snap in candidates.items()
            }
        if now == 0.0 and candidates:
            candidates.clear()


def _sources():
    from bridge.classic_policy import VICClassicConquestPolicy, VICClassicPolicy
    from sim.random_agent import VICRandomPolicy

    return {
        "classic": lambda seed: VICClassicPolicy().select_action,
        "conquest": lambda seed: VICClassicConquestPolicy().select_action,
        "random": lambda seed: VICRandomPolicy(seed).select_action,
    }


def walled_target(snap, cid):
    """Check only last-seen memory for the major capital selected by the caller."""
    if cid is None:
        return False
    memory = snap.get("known_cities", {})
    city = memory.get(str(cid), memory.get(cid, {}))
    if not city.get("capital") or not city.get("owner"):
        return False
    if "wall_hp" in city:
        return city["wall_hp"] > 0
    # S63 memory has construction status and *combined* HP. A damaged
    # garrison may hide remaining walls, so require positive public proof.
    return bool(city.get("walls") and city.get("hp", 0) > 200)


def _play(
    env,
    policy,
    seed,
    keys,
    *,
    target,
    target_era,
    ladder,
    min_units,
    max_dist,
    min_known_hp,
    max_known_hp,
    require_walled_target=False,
    min_rear_unit_dist=None,
    min_rear_unit_frac=None,
    min_rear_siege_dist=None,
):
    from sim import snapshot_pool

    filtered = (
        require_walled_target
        or min_rear_unit_dist is not None
        or min_rear_siege_dist is not None
    )

    def accept(snap, cid):
        if require_walled_target and not walled_target(snap, cid):
            return False
        if min_rear_siege_dist is not None and not rear_siege_start(
            snap, cid, env.world, min_rear_siege_dist
        ):
            return False
        return min_rear_unit_dist is None or rear_start(
            snap, cid, env.world, min_rear_unit_dist, min_rear_unit_frac
        )

    if target == "era":
        return {None: play_to_era_relay(env, policy, seed, target_era=target_era)}
    if target == "pre_war_countdown":
        return play_to_pre_war_countdown(
            env, policy, seed, keys, accept=accept if filtered else None
        )
    limit = env.max_turns - 1
    if target == "capture_countdown":
        info = {}
        hits = snapshot_pool.play_to_capture_countdown(
            env,
            policy,
            seed,
            turns_before_capture=list(keys),
            max_turn=limit,
            **({"info": info} if filtered else {}),
        )
        if filtered:
            return {
                k: snap
                for k, snap in hits.items()
                if snap is not None and accept(snap, info.get("city_id"))
            }
        return hits
    kwargs = {"min_units": min_units, "max_dist": max_dist, "max_turn": limit}
    if ladder:
        hits = snapshot_pool.play_to_siege_ladder(
            env, policy, seed, thresholds=list(keys), **kwargs
        )
    else:
        if min_known_hp is not None:
            kwargs["min_known_hp"] = min_known_hp
        hits = {
            keys[0]: snapshot_pool.play_to_siege_contact(
                env, policy, seed, max_known_hp=max_known_hp, **kwargs
            )
        }
    if filtered:
        for key, snap in hits.items():
            if snap is None:
                continue
            lo, hi = min_known_hp, max_known_hp
            if ladder:
                lo, hi = key if isinstance(key, tuple) else (None, key)
            env.load_snapshot(snap)
            contact = snapshot_pool.siege_contact(
                env.world, min_units, max_dist, hi, lo
            )
            if not contact or not accept(snap, contact["city_id"]):
                hits[key] = None
    return hits


def _worker(config, source, seed, keys, options):
    from sim.env import Civ6EraEnv

    hits = _play(Civ6EraEnv(config), _sources()[source](seed), seed, keys, **options)
    return os.getpid(), "torch" in sys.modules, hits


def _relay_worker(pipe, config, layouts, options):
    """Run the existing collectors, requesting checkpoint actions from the parent."""
    from sim.env import Civ6EraEnv

    def select(obs):
        if "torch" in sys.modules:
            raise RuntimeError("Unexpected torch import in relay worker")
        pipe.send(obs)
        return pipe.recv()

    with pipe:
        try:
            env = Civ6EraEnv(with_layouts(config, *layouts))
            pipe.send("torch" in sys.modules)
            while True:
                seed, source, keys = pipe.recv()
                if source == "checkpoint":
                    hits = _play(env, select, seed, keys, **options)
                else:
                    # Mixed countdowns retain the teacher's legacy projection.
                    _, _, hits = _worker(config, source, seed, keys, options)
                pipe.send((hits, "torch" in sys.modules))
        except (EOFError, BrokenPipeError):
            return
        except Exception as exc:  # noqa: BLE001 - surface simulator errors in the parent
            pipe.send(exc)


def _batched_games(config, policy, names, seeds, pools, finished, options, jobs):
    """Refill workers in lockstep and commit only the completed seed prefix."""
    import torch

    ctx = mp.get_context("spawn")
    with ExitStack() as cleanup:
        pipes = []
        for _ in range(jobs):
            parent, child = ctx.Pipe()
            proc = ctx.Process(
                target=_relay_worker,
                args=(child, config, policy.layouts, options),
                daemon=True,
            )
            proc.start()
            child.close()
            cleanup.callback(proc.join)
            cleanup.callback(proc.terminate)
            cleanup.callback(parent.close)
            pipes.append(parent)
        imports = set()
        for pipe in pipes:
            imported = pipe.recv()
            if isinstance(imported, Exception):
                raise imported
            if imported:
                raise RuntimeError("Unexpected torch import in relay worker")
            imports.add(imported)
        print(f"worker_torch={sorted(imports)} workers={len(pipes)}")

        active = {}
        ready = {}
        submit = emit = seeds.start
        retry = None

        def source_for(seed):
            if options["target"] == "era":
                # This rotation advances only after successful starts. Predict
                # pending successes, then check again at ordered commit time.
                index = len(pools[None]) + seed - emit
            else:
                index = seed - seeds.start
            return names[index % len(names)]

        while emit < seeds.stop:
            for pipe in pipes:
                if pipe in active:
                    continue
                if retry is not None:
                    seed, retry = retry, None
                elif submit < min(seeds.stop, emit + 4 * jobs):
                    # Bound speculative work and retained snapshots behind a slow seed.
                    seed = submit
                    submit += 1
                else:
                    break
                source = source_for(seed)
                pipe.send((seed, source, tuple(k for k in pools if k not in finished)))
                active[pipe] = (seed, source, torch.Generator().manual_seed(seed))

            batch = {}
            for pipe, (seed, source, _) in list(active.items()):
                msg = pipe.recv()
                if isinstance(msg, Exception):
                    raise msg
                if isinstance(msg, tuple):
                    hits, imported = msg
                    if imported:
                        raise RuntimeError("Unexpected torch import in relay worker")
                    ready[seed] = (source, hits)
                    del active[pipe]
                else:
                    batch[pipe] = msg
            if batch:
                actions = policy.batch(
                    list(batch.values()), [active[p][2] for p in batch]
                )
                for pipe, action in zip(batch, actions, strict=True):
                    pipe.send(action)
            while emit in ready:
                source, hits = ready.pop(emit)
                if source != source_for(emit):
                    retry = emit
                    break
                yield hits
                emit += 1


def generate(
    output=None,
    size=40,
    seed_start=None,
    stage="classical",
    target_era=1,
    policies=None,
    checkpoint=None,
    difficulty="deity",
    target=None,
    max_known_hp=None,
    min_known_hp=None,
    ladder_hp=None,
    ladder_bands=None,
    output_prefix=None,
    max_seeds=None,
    turns_before_capture=None,
    min_units=2,
    max_dist=3,
    v06=None,
    obs_cities_columns=16,
    max_turns=None,
    jobs=1,
    obs_units_columns=16,
    turns_before_war=None,
    require_walled_target=False,
    min_rear_unit_dist=None,
    min_rear_unit_frac=None,
    checkpoint_eval_policy="stochastic",
    checkpoint_temperature=1.0,
    min_rear_siege_dist=None,
):
    from sim import snapshot_pool
    from sim.env import Civ6EraEnv

    if type(jobs) is not int or not 1 <= jobs <= 64:
        raise ValueError("jobs must be in 1..64")

    if ladder_hp is not None and ladder_bands is not None:
        raise ValueError("Choose --ladder-hp or --ladder-bands, not both")
    ladder = ladder_hp is not None or ladder_bands is not None
    target = target or ("siege_contact" if ladder else "era")
    min_rear_unit_frac = rear_fraction(min_rear_unit_dist, min_rear_unit_frac)
    validate_rear_siege_dist(min_rear_siege_dist)
    if min_rear_siege_dist is not None and target not in (*COUNTDOWNS, "siege_contact"):
        raise ValueError("--min-rear-siege-dist requires countdown or siege_contact")
    if min_rear_unit_dist is not None and target not in (*COUNTDOWNS, "siege_contact"):
        raise ValueError("--min-rear-unit-dist requires countdown or siege_contact")
    if (
        require_walled_target
        and min_rear_unit_dist is None
        and min_rear_siege_dist is None
        and target not in ("capture_countdown", "siege_contact")
    ):
        raise ValueError(
            "--require-walled-target requires capture_countdown or siege_contact"
        )
    countdown = target in COUNTDOWNS
    if turns_before_war is not None and target != "pre_war_countdown":
        raise ValueError("--turns-before-war requires pre_war_countdown")
    if target == "pre_war_countdown" and turns_before_capture is not None:
        raise ValueError("Use --turns-before-war with pre_war_countdown")
    mode = "siege_contact" if countdown else target
    if min_units < 1 or max_dist < 1:
        raise ValueError("Expected positive --min-units and --max-dist")
    if target != "siege_contact" and (min_units, max_dist) != (2, 3):
        raise ValueError("--min-units and --max-dist require siege_contact")
    if countdown:
        if output is not None or not output_prefix or ladder:
            raise ValueError(
                f"{target} requires --output-prefix without HP ladders or --output"
            )
        field = COUNTDOWNS[target][0]
        spec = (
            turns_before_war if target == "pre_war_countdown" else turns_before_capture
        )
        paths = countdown_paths(output_prefix, target, spec)
        if target == "pre_war_countdown" and max(paths) >= horizon(stage, max_turns):
            raise ValueError("--turns-before-war must be below the turn limit")
    elif ladder:
        if (
            output is not None
            or not output_prefix
            or max_known_hp is not None
            or min_known_hp is not None
            or target != "siege_contact"
        ):
            raise ValueError(
                "--ladder-hp/--ladder-bands require --output-prefix and siege_contact without --min/max-known-hp"
            )
        if ladder_hp is not None:
            thresholds = [
                None if x.strip().lower() == "none" else int(x)
                for x in ladder_hp.split(",")
            ]
            if len(set(thresholds)) != len(thresholds) or any(
                t is not None and t < 0 for t in thresholds
            ):
                raise ValueError("Expected distinct nonnegative HP thresholds or none")
        else:
            thresholds = _parse_ladder_bands(ladder_bands)
        paths = {
            t: Path(f"{output_prefix}_{_band_suffix(t)}.jsonl") for t in thresholds
        }
    else:
        if not output or output_prefix is not None:
            raise ValueError(
                "Use --output for single pools or --ladder-hp/--ladder-bands with --output-prefix"
            )
        key = (min_known_hp, max_known_hp) if min_known_hp is not None else max_known_hp
        paths = {key: Path(output)}
    if max_known_hp is not None and (
        target != "siege_contact" or not math.isfinite(max_known_hp) or max_known_hp < 0
    ):
        raise ValueError(
            "max_known_hp requires siege_contact and a finite nonnegative threshold"
        )
    if min_known_hp is not None:
        if (
            target != "siege_contact"
            or not math.isfinite(min_known_hp)
            or min_known_hp < 0
        ):
            raise ValueError(
                "min_known_hp requires siege_contact and a finite nonnegative threshold"
            )
        if max_known_hp is not None and min_known_hp >= max_known_hp:
            raise ValueError("min_known_hp must be strictly less than max_known_hp")
    if mode not in ("era", "siege_contact"):
        raise ValueError("Unknown relay target")
    contact = getattr(snapshot_pool, "play_to_siege_contact", None)
    if not ladder and target == "siege_contact" and contact is None:
        raise RuntimeError(
            "siege_contact generation requires S13 sim.snapshot_pool.play_to_siege_contact"
        )
    if seed_start is None:
        seed_start = 1_200_000 if target_era == 2 else 1_100_000
    if seed_start < TRAIN_SEED_MIN or size < 1:
        raise ValueError("Use positive size and training seeds >= 1000000")
    if target == "era" and target_era == 2 and stage != "medieval":
        raise ValueError("T56 requires medieval stage")
    for path in paths.values():
        if path.exists():
            raise FileExistsError(path)
    sources = _sources()
    if policies is None:
        names = (
            []
            if checkpoint
            else (["conquest"] if mode == "siege_contact" else ["classic", "random"])
        )
    else:
        names = [name.strip() for name in policies.split(",")]
        if set(names) - sources.keys() or len(names) != len(set(names)):
            raise ValueError("Expected unique policies from classic,conquest,random")
    if checkpoint:
        names.append("checkpoint")
        sources["checkpoint"] = checkpoint_policy(
            checkpoint,
            obs_cities_columns,
            obs_units_columns,
            eval_policy=checkpoint_eval_policy,
            temperature=checkpoint_temperature,
        )
    if len(names) > size and (policies is not None or checkpoint):
        raise ValueError("Pool too small to include every requested policy")
    config = env_config(
        Civ6EraEnv,
        stage,
        difficulty,
        v06=v06,
        max_turns=max_turns,
        obs_cities_columns=obs_cities_columns,
        obs_units_columns=obs_units_columns,
    )
    env = Civ6EraEnv(config)
    # The simulator omits projections from snapshots. Keep the original
    # legacy config for all teacher episodes, including spawned workers.
    # A single mixed era rotation has only one checkpoint slot. Keep the
    # A68 teacher prefetch and one-at-a-time projection for that case.
    single_rotation = target == "era" and len(names) > 1 and size == len(names)
    batched = bool(checkpoint) and jobs > 1 and not single_rotation
    if checkpoint and not batched:
        checkpoint_env = Civ6EraEnv(
            with_layouts(config, *sources["checkpoint"].layouts)
        )
    pools = {hp: SnapshotPool() for hp in paths}
    last_seed = {}
    if max_seeds is not None:
        if type(max_seeds) is not int or max_seeds < size:
            raise ValueError("max_seeds must be an integer >= size")
        attempts = max_seeds
    elif min_rear_unit_dist is not None or min_rear_siege_dist is not None:
        attempts = max(size * REAR_SEEDS_PER_START, 1000)
    elif target == "pre_war_countdown" or require_walled_target:
        # Known pre-war targets and publicly confirmed walls are both rare.
        attempts = max(size * 100, 1000)
    elif countdown:
        attempts = max(size * 6, 200)
    elif target == "siege_contact" and difficulty == "king":
        # S15 §7.2: king (0, 25] hit rate is ~7.3%; search generously to reach target size.
        attempts = max((100 if ladder else 20) * size, 600)
    else:
        # S14 measured only 12 HP25 hits per 200 king starts. Keep the legacy single-pool budget.
        attempts = (100 if ladder else 10) * size
    options = {
        "target": target,
        "target_era": target_era,
        "require_walled_target": require_walled_target,
        "min_rear_unit_dist": min_rear_unit_dist,
        "min_rear_unit_frac": min_rear_unit_frac,
        "min_rear_siege_dist": min_rear_siege_dist,
        "ladder": ladder,
        "min_units": min_units,
        "max_dist": max_dist,
        "min_known_hp": min_known_hp,
        "max_known_hp": max_known_hp,
    }
    # Torch inference stays in the parent, including mixed policy rotations.
    workers = min(jobs, attempts)
    worker_torch = {}
    if batched:
        policy = sources["checkpoint"]
        context = closing(
            _batched_games(
                config,
                policy,
                names,
                range(seed_start, seed_start + attempts),
                pools,
                last_seed,
                options,
                workers,
            )
        )
    else:
        context = (
            mp.get_context("spawn").Pool(workers) if workers > 1 else nullcontext()
        )
    with context as pool:
        pending = deque()
        seeds = iter(range(seed_start, seed_start + attempts))
        for seed in range(seed_start, seed_start + attempts):
            index = len(pools[None]) if target == "era" else seed - seed_start
            source = names[index % len(names)]
            keys = tuple(k for k in paths if k not in last_seed)
            if batched:
                hits = next(pool)
            elif pool is None:
                game = checkpoint_env if source == "checkpoint" else env
                hits = _play(game, sources[source](seed), seed, keys, **options)
            else:
                # Predict successful era starts. A miss changes the next policy,
                # so replay any stale prediction before accepting its result.
                while len(pending) < 2 * workers:
                    future_seed = next(seeds, None)
                    if future_seed is None:
                        break
                    predicted = names[(index + len(pending)) % len(names)]
                    result = None
                    if predicted != "checkpoint":
                        result = pool.apply_async(
                            _worker, (config, predicted, future_seed, keys, options)
                        )
                    pending.append((predicted, result))
                predicted, result = pending.popleft()
                if predicted != source and source != "checkpoint":
                    result = pool.apply_async(
                        _worker, (config, source, seed, keys, options)
                    )
                if source == "checkpoint":
                    hits = _play(
                        checkpoint_env, sources[source](seed), seed, keys, **options
                    )
                else:
                    pid, imported, hits = result.get()
                    worker_torch[pid] = imported
                    if imported:
                        raise RuntimeError("Unexpected torch import in relay worker")
            for hp, snap in hits.items():
                if (
                    hp in last_seed
                    or snap is None
                    or snap["decision"]["done"]
                    or snap["turn"] >= env.max_turns
                ):
                    continue
                if countdown and snap.get(field) != hp:
                    raise ValueError("Countdown snapshot does not match requested k")
                if snap.get("relay_mode", "era") != mode:
                    raise ValueError("Unexpected generated relay_mode")
                pools[hp].add(snap)
                if len(pools[hp]) == size:
                    last_seed[hp] = seed
            if len(last_seed) == len(paths):
                break
        if batched and checkpoint_eval_policy == "greedy":
            print(
                f"greedy_rechecks={policy.batch.rechecked} changed={policy.batch.changed}"
            )
        if len(last_seed) != len(paths):
            raise RuntimeError("Not enough games reached the requested relay target")
    for pool in pools.values():
        validate(
            pool,
            stage,
            difficulty,
            max_turns=max_turns,
            ai_capital_wall_overflow_cap=config.get(
                "ai_capital_wall_overflow_cap", False
            ),
        )
    if worker_torch:
        print(f"worker_torch={list(worker_torch.values())}")
    print("Policy rotation:", ",".join(names))
    for hp, path in paths.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        pools[hp].save(path)
        turns = [s["turn"] for s in pools[hp]]
        band_desc = (
            f"band={hp[0]}..{hp[1]}" if isinstance(hp, tuple) else f"max_known_hp={hp}"
        )
        if countdown:
            band_desc = f"{field}={hp}"
        elif target == "siege_contact":
            band_desc += f" min_units={min_units} max_dist={max_dist}"
        print(
            f"target={target} difficulty={difficulty} {band_desc} turns={min(turns)}..{max(turns)}"
        )
        print(f"Saved {size} snapshots, seeds {seed_start}..{last_seed[hp]}, to {path}")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-known-hp", type=float)
    parser.add_argument(
        "--min-known-hp",
        type=float,
        help="Exclusive public HP lower bound for siege_contact (S15)",
    )
    parser.add_argument(
        "--require-walled-target",
        action="store_true",
        help="Keep capture_countdown or siege_contact starts with public evidence of remaining target walls",
    )
    parser.add_argument("--target", choices=("era", "siege_contact", *COUNTDOWNS))
    parser.add_argument(
        "--turns-before-capture",
        help="Distinct positive offsets for capture_countdown (default 1,2,4,8)",
    )
    parser.add_argument(
        "--turns-before-war",
        help="Distinct nonnegative offsets for pre_war_countdown (default 1,4,8; 0 = declaration turn start). Writes <prefix>_pwK.jsonl",
    )
    parser.add_argument("--min-units", type=int, default=2)
    parser.add_argument("--max-dist", type=int, default=3)
    parser.add_argument("--difficulty", choices=DIFFICULTIES, default="deity")
    parser.add_argument(
        "--policies",
        help="Comma-separated classic,conquest,random (default classic,random without checkpoint)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Use VIC-Zero alone or append it to explicit --policies",
    )
    parser.add_argument(
        "--checkpoint-eval-policy",
        choices=("stochastic", "greedy"),
        default="stochastic",
    )
    parser.add_argument("--checkpoint-temperature", type=float, default=1.0)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--ladder-hp", help="Comma-separated public HP thresholds, e.g. 25,50,100,none"
    )
    parser.add_argument(
        "--ladder-bands",
        help="Comma-separated disjoint public HP bands, e.g. 0:25,25:50,50:100,none. Plain contact (none) can share seeds with HP bands.",
    )
    parser.add_argument("--output-prefix", type=Path)
    parser.add_argument("--jobs", type=int, choices=range(1, 65), default=1)
    parser.add_argument("--size", type=int, default=40)
    parser.add_argument(
        "--max-seeds",
        type=int,
        help="Maximum training seeds to search before aborting (default generous for king/ladder)",
    )
    parser.add_argument(
        "--seed-start", type=int, help="Default T31 1100000, T56 1200000"
    )
    parser.add_argument("--stage", choices=HORIZONS, default="classical")
    parser.add_argument(
        "--max-turns",
        type=int,
        choices=[120],
        help="Extend medieval to T120 (must match PPO)",
    )
    parser.add_argument("--target-era", choices=[1, 2], type=int, default=1)
    add_rear_args(parser, siege=True)
    args = parse_sim_args(parser, argv)
    if args.stage == "ancient":
        parser.error("relay requires classical or medieval")
    generate(**vars(args))


if __name__ == "__main__":
    main()
