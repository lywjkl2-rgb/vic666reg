"""Simulator L2 trajectory runner for vic666idle sim-to-real calibration (sim/l2_runner.py, S10).

Plays one episode (stage / policy / seed) and writes the per-turn ``l2_turn_summary`` trajectory the env already
emits at every turn end (CONTRACT v0.1 §4 fields) as one JSON file. ``bridge/l2_calibrator.calibrate_trajectories``
takes its ``l2_turn_summaries`` list directly as ``sim_summaries``.

Public information only: the summaries are the player's own public counters (cities, pop, yields, era score,
explored tiles, met civs / city-states, camps seen, techs / civics, military strength). The payload is checked
against both the simulator's ``FORBIDDEN_KEYS`` and the bridge's ``FORBIDDEN_PRIVATE_KEYS`` before it is written.

Usage::

    python -m sim.l2_runner --stage classical --policy classic --seed 0 --out runs/sim_l2.json
    python -m sim.l2_runner --stage ancient --policy classic --seed 0 --out runs/sim_l2.json --real idle_log.txt
    python -m sim.l2_runner --stage medieval --difficulty king --policy conquest --seed 0 \
        --obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1      # S34: CONTRACT v0.4 bundle (opt-in)

``--real`` (a vic666idle JSON summary list / ``{"l2_turn_summaries": [...]}`` file, or a sanitized ``VIC666*|``
stream log) also prints the L2 calibration report (✅ / ❌ / ⚠️ / ⬜ / 🔄) for the two trajectories.

S34: ``--obs-units-layout`` / ``--obs-cities-layout`` (default ``"legacy"`` both: S33 L2 continuity)
open the v0.4 bundle as an opt-in. With both at ``"legacy"`` the output is byte-identical to the pre-S34 CLI; any
other choice adds the two top-level keys ``obs_units_layout`` / ``obs_cities_layout`` (layout names, public).

S53: the CONTRACT v0.6 rules (v0.6a, b1 ~ b5) are opt-in flags too, and ``--obs-cities-columns 20``::

    python -m sim.l2_runner --stage medieval --difficulty prince --max-turns 120 --policy conquest --seed 0 \\
        --continue-after-capital --victory-capitals 1 --conquest-edge-fixes --rome-capture-effects --peace-treaty \\
        --loyalty --amenities --war-weariness --obs-cities-columns 20 --out runs/sim_l2_v06.json

``--max-turns N`` stops after turn N's summary as before, with one exception: ``--stage medieval --max-turns 120``
plays the game with the T120 horizon (like ``rl.relay`` / ``rl.ppo``; before S53 it was a no-op beyond T80). With a
rule switched on, the payload gets ``v06_options`` and ``l2_v06`` (:class:`V06Checklist`: what the player's own city
and report screens show, for the L2 checklist of docs/submissions/S52.md §6). The ``yield_gap`` reward is not
exported: it is computed from the yields of the AI civs, which the player cannot see.

S57: ``--obs-units-columns 18`` is one more display opt-in (city-state / diplomacy columns of the visible units).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from sim.env import (
    DEFAULT_OBS_CITIES_COLUMNS,
    DEFAULT_OBS_UNITS_COLUMNS,
    OBS_CITIES_COLUMNS,
    OBS_UNITS_COLUMNS,
    TIMEOUT_REWARD_MODES,
    V06_DEFAULTS,
    Civ6EraEnv,
)
from sim.hexgrid import dist
from sim.replay_inspector import (
    POLICIES,
    add_layout_args,
    builtin_policy,
    forbidden_keys_in,
    layout_config,
    layout_tag,
)
from sim.rules import DIFFICULTY_CHOICES
from sim.world import PLAYER, World

L2_SCHEMA = "vic666reg.sim_l2_trajectory/1"
OUTCOME_FIELDS = (
    "survived",
    "won",
    "ended_turn",
    "cities_count",
    "techs_completed",
    "civics_completed",
    "era_score",
)

EXTENDED_HORIZON = 120  # S53: the one --max-turns value that sets the horizon (stage medieval) instead of a cut

PolicyFn = Callable[[Mapping[str, np.ndarray]], int]


def check_public(payload: Any) -> None:
    """Raise ValueError if ``payload`` carries a hidden / AI-private key (simulator or bridge list)."""
    bad = forbidden_keys_in(payload)
    if bad:
        raise ValueError(f"forbidden keys in L2 payload: {bad}")
    try:
        from bridge.idle_importer import validate_no_forbidden_keys
    except ImportError:  # pragma: no cover - bridge is part of the repository
        return
    validate_no_forbidden_keys(payload)


def _count(table: dict[str, Any], *keys: Any) -> None:
    """``table[k1][k2].. += 1`` with string keys (JSON)."""
    for k in keys[:-1]:
        table = table.setdefault(str(k), {})
    table[str(keys[-1])] = table.get(str(keys[-1]), 0) + 1


class V06Checklist:
    """S53: public numbers for the L2 checklist S52 §6 (#1 ~ #9) of a game with CONTRACT v0.6 rules.

    :meth:`sample` reads the state at the start of a turn, i.e. what the player's own city screens show then. Only
    the player's own cities, wars and combats are read. City ids are not written (they count the cities of every
    civ). A section exists only while its rule is on. Read-only: no state, no random draw.
    """

    def __init__(self, w: World) -> None:
        self.w = w
        self.turns = 0
        self.by_pop: dict[str, Any] = {}  # #1
        self.by_level: dict[str, Any] = {}  # #2
        self.weary: dict[str, Any] = {}  # #3, #4, #9
        self.ties = {
            "pairs": 0,
            "nearer_first": 0,
            "farther_first": 0,
            "same_distance": 0,
        }  # #5
        self.trace: list[dict[str, Any]] = []  # #6, #7, #8
        self.loyalty: dict[str, Any] = {}

    @staticmethod
    def origin(city: Mapping[str, Any]) -> str:
        """How the player got the city. ``occupied`` exists with ``loyalty`` only; without it nothing defects."""
        if city["orig_owner"] == PLAYER:
            return "founded"
        return "conquered" if city.get("occupied", True) else "joined_by_loyalty"

    def _wars(self) -> int:
        """Majors the player knows to be at war with (one eliminated out of sight still counts)."""
        w = self.w
        return sum(
            bool(pl["at_war"]) and w._publicly_alive(pl)
            for pl in w.players[1 : w.n_major]
        )

    def sample(self) -> None:
        w = self.w
        self.turns += 1
        own = [w.cities[cid] for cid in w.owner_alive_cities(PLAYER)]
        wars = self._wars()
        if w.amenities:
            surplus, per = w.amenity_surplus(), w.player_yields()["per"]
            for ct in own:
                a = surplus[ct["id"]]
                row = self.by_pop.setdefault(
                    str(ct["pop"]), {"need": w._amenity_need(ct), "surplus": {}}
                )
                _count(row["surplus"], a)
                lv = w._amenity_level(a)
                key = "lowest" if lv["min"] is None else f">={lv['min']}"
                lrow = self.by_level.setdefault(
                    key,
                    {
                        "city_turns": 0,
                        "food_sum": 0.0,
                        "pop_sum": 0,
                        "food_multiplier": lv["food"],
                        "other_yields_multiplier": lv["yields"],
                        "growth_multiplier": lv["growth"],
                    },
                )
                lrow["city_turns"] += 1
                lrow["food_sum"] += float(per[ct["id"]]["food"])
                lrow["pop_sum"] += int(ct["pop"])
        if w.war_weariness:
            self._sample_weariness(own, wars)
        if w.loyalty:
            pressure = w._loyalty_pressure()
            for ct in own:
                row = self.loyalty.setdefault(
                    self.origin(ct), {"city_turns": 0, "min": 100.0, "falling": 0}
                )
                row["city_turns"] += 1
                row["min"] = round(min(row["min"], float(ct["loyalty"])), 4)
                row["falling"] += (
                    w.loyalty_change(ct, pressure) < 0 and ct["loyalty"] < 100.0
                )

    def _sample_weariness(self, own: list[dict[str, Any]], wars: int) -> None:
        w = self.w
        points = sorted(
            (
                int(pl["weariness"])
                for pl in w.players[1 : w.n_major]
                if pl["weariness"] > 0
            ),
            reverse=True,
        )
        lost = w.city_weariness()
        mult, at = int(w.C["war_weariness"]["occupied_cap_mult"]), w.p.get("weary_at")
        if wars:
            for ct in own:
                need = w._amenity_need(ct)
                row = self.weary.setdefault(self.origin(ct), {}).setdefault(
                    str(ct["pop"]),
                    {
                        "limit": need * (1 if ct["orig_owner"] == PLAYER else mult),
                        "lost": {},
                    },
                )
                _count(row["lost"], lost.get(ct["id"], 0))
        if at:
            for i, a in enumerate(own):
                for b in own[i + 1 :]:
                    if a["pop"] != b["pop"] or (a["orig_owner"] == PLAYER) != (
                        b["orig_owner"] == PLAYER
                    ):
                        continue
                    diff = lost.get(a["id"], 0) - lost.get(b["id"], 0)
                    if diff == 0:
                        continue
                    near = dist(b["r"], b["c"], *at) - dist(a["r"], a["c"], *at)
                    self.ties["pairs"] += 1
                    self.ties[
                        "same_distance"
                        if near == 0
                        else "nearer_first"
                        if (near > 0) == (diff > 0)
                        else "farther_first"
                    ] += 1
        if points or (
            self.trace and self.trace[-1]["points"]
        ):  # the last row is the return to 0
            place = None
            if at:
                place = (
                    "own_city"
                    if any([ct["r"], ct["c"]] == at for ct in own)
                    else "own_territory"
                    if w.tile_owner[at[0], at[1]] == PLAYER
                    else "elsewhere"
                )
            self.trace.append(
                {
                    "turn": int(w.turn),
                    "wars": wars,
                    "points": sum(points),
                    "points_by_opponent": points,
                    "amenities_before_limits": w.weariness_amenities(),
                    "amenities_lost": sum(lost.values()),
                    "latest_combat_place": place,
                }
            )

    def result(self) -> dict[str, Any]:
        w, p = self.w, self.w.p
        out: dict[str, Any] = {
            "sampled_turns": self.turns,
            "counts": {
                k: int(p[k])
                for k in (
                    "wars_declared",
                    "captured_cities",
                    "captured_ai_capitals",
                    "peace_count",
                    "peace_refusals",
                    "war_turns",
                    "loyalty_cities_gained",
                    "loyalty_cities_lost",
                )
                if k in p
            },
        }
        if w.amenities:
            levels = {}
            for key, row in self.by_level.items():
                levels[key] = {k: v for k, v in row.items() if not k.endswith("_sum")}
                for k in ("food", "pop"):
                    mean = row[f"{k}_sum"] / row["city_turns"]
                    levels[key][f"{k}_mean"] = round(mean, 4)
            out["amenities"] = {"by_pop": self.by_pop, "by_level": levels}
        if w.war_weariness:
            out["war_weariness"] = {
                "at_war_by_origin_and_pop": self.weary,
                "equal_pop_pairs": self.ties,
                "trace": self.trace,
            }
        if w.loyalty:
            out["loyalty"] = self.loyalty
        return out


def run_l2_trajectory(
    env: Civ6EraEnv,
    policy_fn: PolicyFn,
    seed: int,
    *,
    policy_name: str = "",
    max_turns: int | None = None,
) -> dict[str, Any]:
    """Play from ``env.reset(seed=seed)`` and collect every turn-end ``l2_turn_summary``.

    Stops at the end of the episode, or once the summary of turn ``max_turns`` has been recorded. Read-only: the
    runner only calls ``reset`` / ``step`` with the policy's actions and reads ``info``.

    S53: with a CONTRACT v0.6 rule on, ``v06_options`` and ``l2_v06`` (:class:`V06Checklist`) are added, with 20 city
    columns ``obs_cities_columns``, with 18 unit columns ``obs_units_columns`` (S57). Otherwise the payload is the
    pre-S53 one.
    """
    obs, info = env.reset(seed=seed)
    summaries: list[dict[str, Any]] = [
        dict(s) for s in info.get("l2_turn_summaries") or []
    ]
    done = False
    steps = 0
    options = {
        k: env.config[k] for k in V06_DEFAULTS if k in env.config
    }  # only what differs from the default
    checklist = V06Checklist(env.world) if options and env.world is not None else None
    if checklist is not None:
        checklist.sample()
    while not done:
        if max_turns is not None and summaries and summaries[-1]["turn"] >= max_turns:
            break
        obs, _r, term, trunc, info = env.step(int(policy_fn(obs)))
        steps += 1
        summaries.extend(dict(s) for s in info["l2_turn_summaries"])
        done = bool(term or trunc)
        if checklist is not None and info["l2_turn_summaries"] and not done:
            checklist.sample()
    if max_turns is not None:
        summaries = [s for s in summaries if s["turn"] <= max_turns]
    metrics = info["episode_metrics"] if done else env.episode_metrics()
    payload: dict[str, Any] = {
        "schema": L2_SCHEMA,
        "source": "vic666reg-sim",
        "stage": env.stage,
        "difficulty": str(env.config["difficulty"]).lower(),
        "policy": policy_name,
        "seed": int(seed),
        "max_turns": int(env.max_turns),
        "turn_limit": None if max_turns is None else int(max_turns),
        "complete": done,
        "steps": steps,
        "fields": list(summaries[0]) if summaries else [],
        "l2_turn_summaries": summaries,
        "outcome": {
            k: (bool(metrics[k]) if k in ("survived", "won") else int(metrics[k]))
            for k in OUTCOME_FIELDS
        },
    }
    if checklist is not None:
        payload.update(v06_options=options, l2_v06=checklist.result())
    if env.obs_cities_columns != DEFAULT_OBS_CITIES_COLUMNS:
        payload["obs_cities_columns"] = env.obs_cities_columns
    if env.obs_units_columns != DEFAULT_OBS_UNITS_COLUMNS:
        payload["obs_units_columns"] = env.obs_units_columns
    check_public(payload)
    return payload


def load_real_summaries(path: str | Path) -> list[dict[str, Any]]:
    """Real vic666idle summaries: a JSON list, a JSON object with ``l2_turn_summaries`` / ``turn_summaries``,
    or a sanitized ``VIC666*|`` stream log (parsed by ``bridge.idle_importer.parse_idle_stream_lines``)."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        from bridge.idle_importer import parse_idle_stream_lines

        return parse_idle_stream_lines(text.splitlines())
    if isinstance(data, Mapping):
        for key in ("l2_turn_summaries", "turn_summaries"):
            if key in data:
                return list(data[key])
        raise ValueError(
            f"{path}: JSON object without 'l2_turn_summaries' / 'turn_summaries'"
        )
    if isinstance(data, list):
        return list(data)
    raise ValueError(f"{path}: unsupported JSON payload")


def calibrate(
    payload: Mapping[str, Any], real_summaries: Sequence[Mapping[str, Any]]
) -> Any:
    """``bridge.l2_calibrator.calibrate_trajectories(sim, real)`` for a runner payload."""
    from bridge.l2_calibrator import calibrate_trajectories

    return calibrate_trajectories(payload["l2_turn_summaries"], real_summaries)


def add_v06_args(ap: argparse.ArgumentParser) -> None:
    """S53: the CONTRACT v0.6 opt-in flags, named as in ``rl.relay`` / ``rl.ppo``; every default is off."""
    for key, default in V06_DEFAULTS.items():
        if isinstance(default, bool):
            ap.add_argument(
                f"--{key.replace('_', '-')}",
                action="store_true",
                help="CONTRACT v0.6 opt-in rule (classical / medieval)",
            )
    ap.add_argument(
        "--victory-capitals",
        default=V06_DEFAULTS["victory_capitals"],
        type=str.lower,
        choices=("all", *map(str, range(1, 8))),
        help="original AI capitals to hold; a number needs --continue-after-capital",
    )
    ap.add_argument(
        "--timeout-reward-mode",
        default=V06_DEFAULTS["timeout_reward_mode"],
        choices=TIMEOUT_REWARD_MODES,
        help="time-out reward of the env (its value is not exported)",
    )
    ap.add_argument(
        "--obs-cities-columns",
        type=int,
        default=DEFAULT_OBS_CITIES_COLUMNS,
        choices=OBS_CITIES_COLUMNS,
        help="obs['cities'] columns (CONTRACT v0.6 §3)",
    )
    ap.add_argument(
        "--obs-units-columns",
        type=int,
        default=DEFAULT_OBS_UNITS_COLUMNS,
        choices=OBS_UNITS_COLUMNS,
        help="obs['units'] columns; 18 adds is_city_state and diplo (S57)",
    )


def v06_config(args: argparse.Namespace) -> dict[str, Any]:
    """The env config of the :func:`add_v06_args` flags. ``ValueError`` for a rule in stage ancient; the env itself
    refuses the other illegal combinations."""
    rules = {k: getattr(args, k) for k in V06_DEFAULTS}
    on = [k for k, v in rules.items() if v != V06_DEFAULTS[k]]
    if on and args.stage == "ancient":
        raise ValueError(
            f"{', '.join(on)}: CONTRACT v0.6 rules need --stage classical or medieval"
        )
    return {
        **rules,
        "obs_cities_columns": args.obs_cities_columns,
        "obs_units_columns": args.obs_units_columns,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Export the simulator's per-turn L2 summary trajectory (JSON)."
    )
    ap.add_argument(
        "--stage", default="classical", choices=("ancient", "classical", "medieval")
    )
    ap.add_argument("--policy", default="classic", choices=POLICIES)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--max-turns",
        type=int,
        default=None,
        help="stop after this turn's summary; 120 with --stage medieval: play with the T120 horizon",
    )
    ap.add_argument(
        "--out",
        default=None,
        help="JSON output path (parent folders are created); default stdout",
    )
    ap.add_argument(
        "--real",
        default=None,
        help="vic666idle summaries (JSON or VIC666 stream log) to calibrate",
    )
    ap.add_argument(
        "--difficulty",
        default="deity",
        type=str.lower,
        choices=DIFFICULTY_CHOICES,
        help="S11 curriculum difficulty (CONTRACT v0.3.2 §5.3); default deity",
    )
    add_layout_args(ap)
    add_v06_args(ap)
    args = ap.parse_args(argv)
    # S33: L2 (vic666idle) continuity -- the CLI keeps the pre-v0.4 "legacy" observation layouts explicitly.
    # S34: the v0.4 bundle is an opt-in (--obs-units-layout / --obs-cities-layout); the default stays legacy.
    # S53: likewise the v0.6 rules; at their defaults they leave no trace in env.config.
    extended = args.stage == "medieval" and args.max_turns == EXTENDED_HORIZON
    try:
        env = Civ6EraEnv(
            {
                "stage": args.stage,
                "difficulty": args.difficulty,
                **layout_config(args),
                **v06_config(args),
                **({"max_turns": EXTENDED_HORIZON} if extended else {}),
            }
        )
    except ValueError as e:
        ap.error(str(e))
    payload = run_l2_trajectory(
        env,
        builtin_policy(args.policy, args.seed),
        args.seed,
        policy_name=args.policy,
        max_turns=None if extended else args.max_turns,
    )
    tag = layout_tag(args)
    if tag:
        payload.update(tag)
        check_public(payload)
    text = json.dumps(payload, ensure_ascii=False, indent=1, sort_keys=True)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
        sys.stderr.write(
            f"wrote {len(payload['l2_turn_summaries'])} turn summaries "
            f"(T{payload['l2_turn_summaries'][0]['turn'] if payload['l2_turn_summaries'] else '-'}"
            f"~T{payload['l2_turn_summaries'][-1]['turn'] if payload['l2_turn_summaries'] else '-'})"
            f" -> {out}\n"
        )
    elif not args.real:
        sys.stdout.write(text + "\n")
    if args.real:
        report = calibrate(payload, load_real_summaries(args.real))
        sys.stdout.write(report.to_markdown())
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
