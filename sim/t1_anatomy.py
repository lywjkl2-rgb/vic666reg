"""S58: read-only anatomy of full T1 -> T120 games (CONTRACT v0.7), the S56 numbers as a reusable tool.

Plays games from turn 1 with a built-in policy or an ``rl.ppo`` checkpoint and answers: where do the games stop, who
started the wars that were won, do the troops reach the front, how often does the policy face friend / foe ambiguity,
and what do the CONTRACT v0.6 rules b2 ~ b5 cost::

    python -m sim.t1_anatomy --policy conquest --v06-preset b5 --obs-units-columns 18 --obs-cities-columns 20 \\
        --seed-start 200000 --episodes 32 --jobs 4 --json-out runs/t1_b5.json
    python -m sim.t1_anatomy --policy checkpoint --checkpoint runs/b9/best_ppo.pt --v06-preset b1 --jobs 4
    python -m sim.t1_anatomy --render-from runs/t1_b9.json runs/t1_b9b.json      # side by side, no game is played

S59: a column is headed by ``--label``, else by the checkpoint name, with its folder when the name says nothing
(``b9/best_ppo.pt``). ``--render-from`` takes one ``--label`` per file and tells equal headers apart by the file name.

``--v06-preset b1`` / ``b5`` are the rules of the Kaggle tracks (``eval/kaggle_runner.py`` B5_COMMON / B5B_COMMON), so
``ai_noncapital_walls`` belongs to ``b5``. ``--rules-on`` / ``--rules-off`` switch single rules on top of the preset
(factor ablation).

S67: ``--obs-units-layout`` / ``--obs-cities-layout`` choose the row layouts a built-in policy sees. The scripted
policies read those rows, so the layout changes their games: compare with ``rl.eval_compare`` (its baselines see
``legacy``) only with the same layouts. A checkpoint always plays with its own; another one is refused.

Public information: the policy receives ``obs`` and nothing else. The simulator state is read only to score the game
after the fact; it is never written, no random number is drawn (``state_hash()`` with and without the collector is the
same, see tests/sim/test_s58_t1_anatomy.py). The JSON holds counts, turns and rates, no positions and no ids of civs.
With ``loyalty`` the collector also looks right before and after ``World._loyalty_turn``: the garrison of a city that
changes sides is thrown out in that call (S59). Only the player's own cities are described.

S60 ``summary.pre_war``: how often the policy could have started a war (action 93) in peace, how often its troops
already stood at a known city of a major (``READY_UNITS`` within ``READY_RADIUS``), and what a checkpoint's
probability of 93 was then. "Ready" is a yardstick for the report, nothing the policy sees or is rewarded for.

S62 ``summary.siege``: military units produced / bought, the hits on walled capitals of majors by unit with the wall
HP each hit took off, and the games in which the player's hits brought such a wall to 0. ``summary.war_start``: the
player's combat units within ``FRONT_RADIUS`` of one city of the enemy at the moment a war was declared; a game counts
once per side that declared, with its largest value. Both are measured in the calls that complete an item, damage a
city and start a war (the same kind of read-only wrapper as the loyalty one).

S65 ``summary.march.wait`` / ``summary.march.reach`` (S64 §3.3 / §3.1 as a tool; the older keys of ``march`` are
unchanged). ``wait``: decisions of combat units in a war while a capital of an enemy is remembered (``known_cities``)
and one of the six move actions is legal and brings the unit closer to the nearest one; the share in which the policy
fortified or passed, by distance. ``reach``: units that lived through a war by the smallest distance they had to such
a capital (``unknown``: none was remembered at any time) and the share that never left the tile it appeared on. A
unit counts as the type it appeared as.

S68 ``summary.march.siege_diag``: why do CATAPULT / TREBUCHET / BATTERING_RAM / SIEGE_TOWER not arrive? Every decision
of such a unit in a war is counted by its distance to the nearest remembered capital of an enemy, by the way there and
by the action. The way (``DIAG_WAYS``): ``open`` = a move that brings the unit closer is legal; ``own_blocked`` = none
is, and at least one closer tile would be legal without the player's own unit on it; ``low_mp`` = none is, a closer
tile costs more than the movement left; ``closed`` = terrain, borders, foreign units or cities. Rates over the
approach use the decisions at 3 hexes or more. ``summary.ai_capital_walls``: the turns in which the original capitals
of the major AIs start and finish Ancient Walls. That is hidden from the player; it only describes the rule and is
never part of ``obs``.

S70 ``--pool-file`` (S69 §2.2 as a tool): the same tables from the starts of a relay pool instead of turn 1::

    python -m sim.t1_anatomy --pool-file runs/k16.jsonl --pool-max-turns 32 --policy checkpoint \\
        --checkpoint runs/synced_ckpts/b17_s1.pt --jobs 4

Every snapshot is one game: rules, difficulty and ``max_turns`` are its own (so ``--v06-preset``, ``--difficulty``,
``--rules-on`` / ``--rules-off`` and ``--seed-start`` are refused), and it stops after ``--pool-max-turns`` turns.
``--episodes N`` plays the first N. All numbers count from the snapshot: "never moved" or "first builds" mean since
then, and a game that was cut is a timeout. ``summary.pool`` adds the share of every unit in the damage to walled
capitals and the wins in wars that were already on. ``ai_capital_walls`` is ``None``: most walls stand at the start.
Two pool reports are paired start by start only when the pool file is the same.

``torch`` / ``rl`` are imported only for ``--policy checkpoint``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from math import comb, fsum, sqrt
from pathlib import Path
from typing import Any

import numpy as np

from sim.env import (
    A_BUY,
    A_DECLARE_WAR,
    A_FORTIFY,
    A_MOVE,
    A_PASS,
    A_PRODUCE,
    A_RANGED,
    DEFAULT_OBS_CITIES_COLUMNS,
    DEFAULT_OBS_CITIES_LAYOUT,
    DEFAULT_OBS_UNITS_COLUMNS,
    DEFAULT_OBS_UNITS_LAYOUT,
    OBS_CITIES_COLUMNS,
    OBS_CITIES_LAYOUTS,
    OBS_UNITS_COLUMNS,
    OBS_UNITS_LAYOUTS,
    PH_CITY,
    PH_UNIT,
    V06_DEFAULTS,
    Civ6EraEnv,
)
from sim.hexgrid import DIRS, RANGED_OFFSETS, dist
from sim.l2_runner import check_public
from sim.replay_inspector import POLICIES, builtin_policy
from sim.rules import DIFFICULTY_CHOICES, UNIT_CLASS_SCOUT
from sim.snapshot_pool import SnapshotPool, snapshot_relay_mode
from sim.world import (
    MK_ATTACK_CITY,
    MK_ATTACK_UNIT,
    MK_CAPTURE_CITY,
    MK_CAPTURE_CIV,
    MK_ILLEGAL,
    MK_MOVE,
    PLAYER,
    World,
)

SCHEMA = "vic666reg.t1_anatomy/1"
HORIZON = 120
FRONT_RADIUS = 3  # S56 §2.1
READY_UNITS, READY_RADIUS = 4, 5  # S60: combat units (no scouts) around one known city
FAR, NEAR = 9, 3  # S56 §3.1: hexes to the nearest known city of a war enemy
# S65, name -> smallest distance to the nearest remembered capital of a war enemy, farthest first
WAIT_BANDS = (("16+", 16), ("9..15", 9), ("5..8", 5), ("3..4", 3))
REACH_BANDS = (("9+", 9), ("5..8", 5), ("3..4", 3), ("0..2", 0))
REACH_ORDER = (*(name for name, _ in reversed(REACH_BANDS)), "unknown")
WAIT_UNITS = ("ALL", "WARRIOR", "CATAPULT", "TREBUCHET")  # ALL: every combat unit
REACH_UNITS = ("WARRIOR", "CATAPULT", "TREBUCHET", "BATTERING_RAM", "SIEGE_TOWER")
SIEGE_RANGED = "CATAPULT+TREBUCHET"  # the "catapults" of S64
# S68
DIAG_UNITS = ("CATAPULT", "TREBUCHET", "BATTERING_RAM", "SIEGE_TOWER")
DIAG_BANDS = (*WAIT_BANDS, ("0..2", 0))
DIAG_WAYS = ("open", "own_blocked", "low_mp", "closed")
DIAG_ACTIONS = (
    "MOVE_TOWARD",
    "MOVE_SAME",
    "MOVE_AWAY",
    "ATTACK",
    "FORTIFY",
    "PASS",
    "OTHER",
)
NO_TARGET = "no_target"  # no capital of an enemy is remembered: a move has no direction
NEVER_MOVED = ("could_approach", "own_blocked", NO_TARGET, "no_decision", "other")
FRONT_BAND = 4  # hexes to the capital: the unit had arrived at the front

# the opt-in rules of the Kaggle tracks: B-5 .. B-9 (b1) and B-5b .. B-7b (b1 ~ b5)
_B1: dict[str, Any] = {
    "continue_after_capital": True,
    "victory_capitals": 1,
    "timeout_reward_mode": "yield_gap",
    "conquest_edge_fixes": True,
    "rome_capture_effects": True,
}
PRESETS: dict[str, dict[str, Any]] = {
    "b1": _B1,
    "b5": {
        **_B1,
        "peace_treaty": True,
        "loyalty": True,
        "amenities": True,
        "war_weariness": True,
        "ai_noncapital_walls": True,
    },
}
ABLATION_RULES = (
    "peace_treaty",
    "loyalty",
    "amenities",
    "war_weariness",
    "ai_noncapital_walls",
    "ai_capital_walls",
    "siege_no_move_and_fire",
    "ai_capital_wall_overflow_cap",
)
SIEGE_UNITS = (  # S62: always listed, also with 0 units
    "CATAPULT",
    "BATTERING_RAM",
    "TREBUCHET",
    "SIEGE_TOWER",
    "ARCHER",
    "SLINGER",
)
STAGES = (  # S56 §3.1: where a game that ran out of time stopped (exclusive, in this order)
    "no_enemy_city",
    "no_war",
    "no_city_attack",
    "no_capture",
    "noncapital_only",
)

# S59: how the player had got a city that it lost to loyalty (exclusive)
LOSS_ORIGINS = (
    "captured_noncapital",
    "captured_capital",  # original capital of a major AI
    "captured_city_state",
    "own_settled",  # founded by the player, also if it was taken back in between
    "joined",  # had joined the player by loyalty
)
# S70: what a snapshot decides about the env it is loaded into (never its data path)
POOL_CONFIG = (
    "stage",
    "max_turns",
    "reward_mode",
    "difficulty",
    "map_size",
    "game_speed",
    *V06_DEFAULTS,
)
POOL_MAX_TURNS = 32  # the k16 deadline of rl.tactical_eval
BEFORE_START = (
    "before_start"  # a war that was on in the snapshot: nobody saw who declared it
)
GENERIC_NAMES = ("best_ppo", "best_conquest", "best", "latest", "last", "final")


def _band(d: int, bands: Sequence[tuple[str, int]]) -> str | None:
    return next((name for name, low in bands if d >= low), None)


PolicyFn = Callable[[Mapping[str, np.ndarray]], int]


class GreedyPolicy:
    """The most likely action; ``probability`` answers for the last observation it was called with."""

    def __init__(self, logits: Callable[[Mapping[str, np.ndarray]], np.ndarray]):
        self._logits = logits
        self._last: np.ndarray | None = None

    def __call__(self, obs: Mapping[str, np.ndarray]) -> int:
        self._last = self._logits(obs)
        return int(self._last.argmax())

    def probability(self, action: int) -> float:
        assert self._last is not None
        x = self._last.astype(np.float64)
        p = np.exp(x - x.max())
        return float(p[action] / p.sum())


class T1Collector:
    """Counters of one game. ``observe`` on every decision frame, ``before`` / ``after`` around every ``step``.

    The frame after the last step is never observed: a capital lost there would count as a sighted enemy city.
    """

    def __init__(self, env: Civ6EraEnv) -> None:
        self.env = env
        w = env.world
        assert w is not None
        self.w: World = w
        self.first: dict[str, int] = {}  # event -> first turn
        self.war_by: dict[int, str] = {}  # major -> who started the latest war with it
        self.wars: Counter[str] = Counter()
        self.first_war_by: str | None = None
        self.front = 0
        self.combat_max = 0
        self.c: Counter[str] = Counter()  # friend / foe, march and city attack counters
        self.built: list[str] = []
        self.gold_scouts = 0
        self.pre_war: Counter[str] = Counter()
        self.war_prob: dict[str, list[float]] = {"legal": [], "ready": []}
        self.produced: Counter[str] = Counter()
        self.bought: Counter[str] = Counter()
        self.hits: dict[str, Counter[str]] = {}  # unit -> hits on walled capitals
        self.walls_broken = 0
        self.war_start: dict[str, list[int]] = {"player": [], "ai": []}
        self._target = -1  # the major an action 93 will hit
        self._buying = False
        self._attacker: str | None = None  # the unit whose action is being played
        self.wait: dict[str, Counter[str]] = {u: Counter() for u in WAIT_UNITS}
        self.troops: dict[int, dict[str, Any]] = {}  # unit -> what ``reach`` needs
        self._capitals: list[tuple[int, int]] = []
        self.diag: dict[str, dict[str, Counter[str]]] = {}
        self.ai_walls: dict[int, dict[str, float]] = {}  # AI capital -> turns
        self._watch_siege()
        self._watch_ai_walls()
        # a key exists while its rule is on, also in a game that never founds a city
        self.turns: Counter[str] = Counter(turns=0)
        if w.amenities:
            self.turns.update(
                city_turns=0, amenity_deficit_turns=0, amenity_deficit_city_turns=0
            )
        if w.war_weariness:
            self.turns.update(weariness_turns=0)
        if w.loyalty:
            self.turns.update(loyalty_falling_turns=0)
            self.losses: list[dict[str, Any]] = []
            self.own_since: dict[int, int] = {}  # own city -> turn the player got it
            self.joined: set[int] = set()
            self._watch_loyalty_turn()
        self.at_war = self._at_war()
        # S70: a snapshot brings wars and totals along; from turn 1 all of this is empty / 0
        self.war_by.update(dict.fromkeys(self.at_war, BEFORE_START))
        if self.at_war:
            self._mark("any_war")
        self._totals = {
            k: int(w.p.get(k, 0))
            for k in (
                "captured_cities",
                "wars_declared",
                "loyalty_cities_lost",
                "peace_count",
                "peace_refusals",
            )
        }
        self.held = set(w.held_ai_capitals())
        self.win_war: str | None = None
        self._sample_turn()

    # ------------------------------------------------------------ helpers
    def _at_war(self) -> set[int]:
        w = self.w
        return {pid for pid in range(1, w.n_major) if w.players[pid]["at_war"]}

    def _mark(self, event: str) -> None:
        self.first.setdefault(event, int(self.w.turn))

    def _combat_units(self) -> list[dict[str, Any]]:
        w = self.w
        return [
            u
            for u in w.units_of(PLAYER).values()
            if w.is_combat(u["type"]) and w.it_class[u["type"]] != UNIT_CLASS_SCOUT
        ]

    def _known(self, war: bool) -> list[tuple[int, int]]:
        """Remembered (public) cities of the majors the player is (not) at war with."""
        return [
            (kc["r"], kc["c"])
            for kc in self.w.known_cities.values()
            if kc["owner"] < self.w.n_major and (kc["owner"] in self.at_war) == war
        ]

    # --------------------------------------------------------------- march
    def _enemy_capitals(self) -> list[tuple[int, int]]:
        """Remembered (public) capitals of the majors the player is at war with."""
        return [
            (kc["r"], kc["c"])
            for kc in self.w.known_cities.values()
            if kc["capital"] and kc["owner"] in self.at_war
        ]

    def _see_troop(self, u: dict[str, Any], r: int, c: int) -> None:
        """S65: the unit stands (or is about to stand) on (r, c)."""
        key = self.w.r.items[u["type"]]["key"]
        t = self.troops.get(u["id"])
        if t is None:
            if key not in REACH_UNITS:
                return
            t = {"unit": key, "tile": (u["r"], u["c"]), "moved": False}
            t.update(war=False, nearest=None, last=None, ways=set())
            self.troops[u["id"]] = t
        t["moved"] |= (r, c) != t["tile"]
        if self.at_war:
            t["war"] = True
            near = [dist(r, c, *p) for p in self._capitals]
            t["last"] = min(near, default=None)
            if t["nearest"] is not None:
                near.append(t["nearest"])
            t["nearest"] = min(near, default=None)

    def _wait(self, u: dict[str, Any], action: int) -> None:
        """S65: could the unit have come closer to a known capital of an enemy, and did it stay instead?"""
        w = self.w
        capitals = self._enemy_capitals()
        if (
            not capitals
            or not w.is_combat(u["type"])
            or w.it_class[u["type"]] == UNIT_CLASS_SCOUT
        ):
            return
        r, c = u["r"], u["c"]
        d = min(dist(r, c, *p) for p in capitals)
        band = _band(d, WAIT_BANDS)
        if band is None or not any(
            min(dist(r + dr, c + dc, *p) for p in capitals) < d
            and w.move_kind(u, r + dr, c + dc) != MK_ILLEGAL
            for dr, dc in DIRS
        ):
            return
        for unit in ("ALL", w.r.items[u["type"]]["key"]):
            if unit in self.wait:
                self.wait[unit][f"{band}_can_approach"] += 1
                self.wait[unit][f"{band}_waited"] += action in (A_FORTIFY, A_PASS)

    def _march_result(self) -> dict[str, Any]:
        reach: dict[str, Counter[str]] = {u: Counter() for u in REACH_UNITS}
        for t in self.troops.values():
            if t["war"]:
                n = t["nearest"]
                c = reach[t["unit"]]
                c["war_units"] += 1
                c["never_moved"] += not t["moved"]
                c["unknown" if n is None else str(_band(n, REACH_BANDS))] += 1
        return {
            name: {u: dict(sorted(c.items())) for u, c in part.items() if c}
            for name, part in (("wait", self.wait), ("reach", reach))
        }

    # ------------------------------------------------- S68: siege units on the march
    def _diag(self, unit: str, part: str) -> Counter[str]:
        return self.diag.setdefault(unit, {}).setdefault(part, Counter())

    def _way(self, u: dict[str, Any], r: int, c: int) -> str:
        """Why can (or can't) ``u`` step on the neighbouring tile (r, c)? One of ``DIAG_WAYS``."""
        w = self.w
        if w.move_kind(u, r, c) != MK_ILLEGAL:
            return "open"
        if not w.grid.onmap[r, c] or not w.passable[w.terrain[r, c]]:
            return "closed"
        mid, city, to = int(w.mil[r, c]), int(w.city_at[r, c]), int(w.tile_owner[r, c])
        if (
            (mid >= 0 and w.units[mid]["owner"] != PLAYER)
            or (city >= 0 and w.cities[city]["owner"] != PLAYER)
            or (int(w.civ[r, c]) >= 0 and w.units[int(w.civ[r, c])]["owner"] != PLAYER)
            or (1 <= to < w.n_major and not w.hostile(PLAYER, to))
        ):
            return "closed"
        if u["mp"] < w.it_moves[u["type"]] and u["mp"] < w.move_cost(r, c):
            return "low_mp"
        return "own_blocked" if mid >= 0 else "closed"

    def _siege_seen(self, obs: Mapping[str, np.ndarray]) -> None:
        """What the observation shows in the decision of a siege unit in a war."""
        w, u = self.w, self.w.units[self.env.active_unit]
        key = w.r.items[u["type"]]["key"]
        if key not in DIAG_UNITS or not self.at_war:
            return
        row = obs["units"][0]
        hot = np.zeros(7)
        hot[w.it_class[u["type"]]] = 1.0
        cities = obs["cities"][obs["cities_mask"]]
        shown = {
            (u["r"] + dr, u["c"] + dc)
            for dr, dc in np.rint(cities[:, 4:6] * 16.0).astype(int).tolist()
        }
        near = min(
            self._capitals, key=lambda p: (dist(u["r"], u["c"], *p), p), default=None
        )
        c = self._diag(key, "obs")
        c["decisions"] += 1
        c["active_row"] += bool(
            obs["units_mask"][0]
            and row[0] == 1.0
            and row[1] == 1.0
            and not row[9:11].any()
            and (row[2:9] == hot).all()
        )
        c["capital_known"] += near is not None
        c["capital_shown"] += near in shown
        c["city_shown"] += any(p in shown for p in self._known(True))

    def _siege_decision(self, u: dict[str, Any], action: int) -> None:
        w, key = self.w, self.w.r.items[u["type"]]["key"]
        if key not in DIAG_UNITS or not self.at_war:
            return
        r, c = u["r"], u["c"]
        capitals = self._enemy_capitals()

        def far(r: int, c: int) -> int:
            return min(dist(r, c, *p) for p in capitals)

        name = {A_FORTIFY: "FORTIFY", A_PASS: "PASS"}.get(action, "OTHER")
        if A_RANGED <= action < A_RANGED + 18:
            name = "ATTACK"
        elif A_MOVE <= action < A_MOVE + 6:
            dr, dc = DIRS[action - A_MOVE]
            if w.move_kind(u, r + dr, c + dc) in (MK_ATTACK_CITY, MK_ATTACK_UNIT):
                name = "ATTACK"
            elif capitals:
                x = far(r + dr, c + dc) - far(r, c)
                name = f"MOVE_{'TOWARD' if x < 0 else 'AWAY' if x > 0 else 'SAME'}"
            else:
                name = "MOVE"
        if not capitals:
            band = way = NO_TARGET
        else:
            d = far(r, c)
            band = str(_band(d, DIAG_BANDS))
            tiles = [(r + dr, c + dc) for dr, dc in DIRS]
            ways = {t: self._way(u, *t) for t in tiles if far(*t) < d}
            way = next((x for x in DIAG_WAYS if x in ways.values()), "closed")
            if way == "own_blocked" and band != "0..2":
                for (tr, tc), x in ways.items():
                    if x == way:
                        other = w.units[int(w.mil[tr, tc])]["type"]
                        self._diag(key, "blockers")[w.r.items[other]["key"]] += 1
        self._diag(key, "decisions")[f"{band}|{way}|{name}"] += 1
        if u["id"] in self.troops:
            self.troops[u["id"]]["ways"].add("near" if band == "0..2" else way)

    def _siege_units(self) -> None:
        """The units of ``reach``: lost where, and why some of them never left their first tile."""
        for uid, t in self.troops.items():
            if not t["war"] or t["unit"] not in DIAG_UNITS:
                continue
            c, n = self._diag(t["unit"], "fate"), t["nearest"]
            front = "after" if n is not None and n <= FRONT_BAND else "before"
            c["war_units"] += 1
            c["reached_front"] += front == "after"
            if uid not in self.w.units:
                last = t["last"]
                c[f"lost_{front}_front"] += 1
                c[
                    f"lost_at_{'unknown' if last is None else _band(last, REACH_BANDS)}"
                ] += 1
            if not t["moved"]:
                ways = t["ways"]
                why = (
                    "could_approach"
                    if "open" in ways
                    else "own_blocked"
                    if "own_blocked" in ways
                    else "no_decision"
                    if not ways
                    else NO_TARGET
                    if ways == {NO_TARGET}
                    else "other"
                )
                c[f"never_moved_{why}"] += 1

    # ------------------------------------------------------- S68: walls of the AI capitals
    def _watch_ai_walls(self) -> None:
        """The turns in which an AI's original capital works on Ancient Walls; the call is passed on unchanged."""
        w = self.w
        turn = w._city_turn

        def city_turn(city: dict[str, Any], y: dict[str, float]) -> None:
            if (
                not 1 <= city["owner"] < w.n_major
                or not city["capital"]
                or not city["orig_capital"]
                or city["walls"]
            ):
                turn(city, y)
                return
            if city["prod"] == w.WALLS:
                rec = self.ai_walls.setdefault(city["id"], {"start": int(w.turn)})
                rec.setdefault("production", round(float(y["prod"]), 2))
            turn(city, y)
            if city["walls"]:
                rec = self.ai_walls[city["id"]]
                rec["done"] = int(w.turn)
                rec["strength"] = float(w.city_strength(city))

        w._city_turn = city_turn  # type: ignore[method-assign]

    def _ai_walls_result(self) -> dict[str, Any]:
        w = self.w
        recs = list(self.ai_walls.values())
        done = [x for x in recs if "done" in x]
        held = {
            ct["orig_owner"]
            for ct in w.cities.values()
            if ct["orig_capital"] and ct["owner"] == ct["orig_owner"]
        }
        walled = {
            w.cities[cid]["orig_owner"]
            for cid, x in self.ai_walls.items()
            if "done" in x and cid in w.cities
        }
        gone = sum(
            "done" in x and cid not in w.cities for cid, x in self.ai_walls.items()
        )
        majors = set(range(1, w.n_major))
        return {
            "capitals": len(majors),
            "start_turns": sorted(int(x["start"]) for x in recs),
            "done_turns": sorted(int(x["done"]) for x in done),
            "build_turns": sorted(int(x["done"] - x["start"]) + 1 for x in done),
            "production_at_start": sorted(x["production"] for x in recs),
            "city_strength": sorted(x["strength"] for x in done),
            # no walls until the end: the capital still stood / had fallen
            "unwalled_standing": len((majors & held) - walled),
            "unwalled_lost": len(majors - held - walled) - gone,
        }

    # --------------------------------------------------------------- siege
    def _watch_siege(self) -> None:
        """S62: look at the state right around three calls; arguments and results are passed on unchanged."""
        w = self.w
        complete, damage, start = w._complete_item, w._damage_city, w._start_war

        def complete_item(city: dict[str, Any], slot: int) -> bool:
            if city["owner"] != PLAYER:
                return complete(city, slot)
            item = w.slot_item(PLAYER, slot, city)
            # a purchase is played before anything else of its step (the turn may end in the same step)
            into, self._buying = self.bought if self._buying else self.produced, False
            done = complete(city, slot)
            if done and w.it_military[item]:
                into[w.r.items[item]["key"]] += 1
            return done

        def damage_city(
            city: dict[str, Any],
            dmg: float,
            attacker: int,
            ranged: bool,
            bombard: bool = False,
        ) -> None:
            wall = int(city.get("wall_hp", 0))
            if not (
                attacker == PLAYER
                and self._attacker is not None
                and 1 <= city["owner"] < w.n_major
                and city["capital"]
                and wall > 0
            ):
                damage(city, dmg, attacker, ranged, bombard)
                return
            supported = not ranged and w.siege_breach(PLAYER, city)
            damage(city, dmg, attacker, ranged, bombard)
            lost = wall - int(city["wall_hp"])
            c = self.hits.setdefault(self._attacker, Counter())
            c["attacks"] += 1
            c["wall_damage"] += lost
            c["supported_attacks"] += supported
            c["supported_wall_damage"] += lost if supported else 0
            self.walls_broken += lost == wall

        def start_war(pid: int) -> None:
            units = self._combat_units()
            near = (
                sum(
                    dist(u["r"], u["c"], ct["r"], ct["c"]) <= FRONT_RADIUS
                    for u in units
                )
                for ct in w.cities.values()
                if ct["owner"] == pid
            )
            by = "player" if pid == self._target else "ai"
            self.war_start[by].append(max(near, default=0))
            start(pid)

        w._complete_item = complete_item  # type: ignore[method-assign]
        w._damage_city = damage_city  # type: ignore[method-assign]
        w._start_war = start_war  # type: ignore[method-assign]

    # ------------------------------------------------------------- loyalty
    def _watch_loyalty_turn(self) -> None:
        """Describe the player's cities right before the loyalty step and keep the ones it takes away."""
        w = self.w
        step = w._loyalty_turn

        def watched() -> None:
            own = w.owner_alive_cities(PLAYER)
            self.own_since = {c: self.own_since.get(c, int(w.turn)) for c in own}
            self.joined &= set(own)
            state = {cid: self._city_loyalty(w.cities[cid]) for cid in own}
            step()
            now = set(w.owner_alive_cities(PLAYER))
            self.losses += [state[cid] for cid in own if cid not in now]
            self.joined |= now - set(own)

        w._loyalty_turn = watched  # type: ignore[method-assign]

    def _city_loyalty(self, city: dict[str, Any]) -> dict[str, Any]:
        """What the player's own city screens show at the end of the turn."""
        w, rule = self.w, self.w.C["loyalty"]
        cid, founder = city["id"], int(city["orig_owner"])
        if cid in self.joined:
            origin = "joined"
        elif founder == PLAYER:
            origin = "own_settled"
        elif founder >= w.n_major:
            origin = "captured_city_state"
        else:
            origin = f"captured_{'' if city['orig_capital'] else 'non'}capital"
        mid = int(w.mil[city["r"], city["c"]])
        garrisoned = mid >= 0 and w.units[mid]["owner"] == PLAYER
        change = w.loyalty_change(city)
        unguarded = (
            not garrisoned and city["occupied"] and w.hostile(PLAYER, founder)
        )  # the only case in which a garrison changes anything
        others = (w.cities[c] for c in w.owner_alive_cities(PLAYER) if c != cid)
        return {
            "turn": int(w.turn),
            "origin": origin,
            "palace": bool(city["capital"]),
            "garrisoned": garrisoned,
            "turns_held": int(w.turn) - self.own_since[cid],
            "loyalty_change": round(float(change), 2),
            "garrison_would_hold": bool(
                unguarded and change - float(rule["occupied_at_war"]) >= 0
            ),
            "support_cities": sum(
                dist(city["r"], city["c"], ct["r"], ct["c"])
                <= int(rule["pressure_range"])
                for ct in others
            ),
        }

    # ----------------------------------------------------- decision frames
    def observe(self, obs: Mapping[str, np.ndarray]) -> None:
        if obs["global"][19] > 0:
            self._mark("met_major")
        rows = obs["cities"][obs["cities_mask"]]
        rows = rows[(rows[:, 1] < 0.5) & (rows[:, 2] < 0.5)]  # major AIs
        if len(rows):
            self._mark("enemy_city_sighted")
            if (rows[:, 3] >= 0.5).any():
                self._mark("enemy_cap_sighted")
        self._capitals = self._enemy_capitals()
        for u in self.w.units_of(PLAYER).values():
            self._see_troop(u, u["r"], u["c"])
        units = self._combat_units()
        self.combat_max = max(self.combat_max, len(units))
        if self.at_war:
            for ct in self.w.cities.values():
                if ct["owner"] in self.at_war:
                    n = sum(
                        dist(u["r"], u["c"], ct["r"], ct["c"]) <= FRONT_RADIUS
                        for u in units
                    )
                    self.front = max(self.front, n)
        if self.env.phase == PH_UNIT:
            self._friend_or_foe(obs, rows)
            self._siege_seen(obs)

    def _friend_or_foe(self, obs: Mapping[str, np.ndarray], majors: np.ndarray) -> None:
        """S56 §4.1. The situation is the same for 16 and 18 / 20 columns; ``*_unresolved`` counts the decisions in
        which the observation does not carry the right answer."""
        w, c = self.w, self.c
        cr, cc = self.env._center()
        units = obs["units"][obs["units_mask"]]
        units = units[(units[:, 1] < -0.25) & (units[:, 1] > -0.75)]  # not barbarians
        war = bool(self.at_war)
        c["war_decisions"] += war
        if len(units):
            owner = []
            for dr, dc in np.rint(units[:, 9:11] * 16.0).astype(int).tolist():
                r, col = cr + dr, cc + dc
                uid = max(int(w.mil[r, col]), int(w.civ[r, col]), int(w.sup[r, col]))
                owner.append(w.units[uid]["owner"])
            city_state = [pid >= w.n_major for pid in owner]
            enemy = [pid in self.at_war for pid in owner]
            c["foreign_rows"] += len(owner)
            c["city_state_rows"] += sum(city_state)
            wide = units.shape[1] > 16
            if wide:
                c["wrong_labels"] += (units[:, 16] > 0.5).tolist() != city_state
                c["wrong_labels"] += (units[:, 17] > 0.5).tolist() != enemy
            if war:
                c["war_unit_decisions"] += 1
                c["war_units_all_neutral"] += not any(enemy)
                c["war_units_unresolved"] += not any(enemy) and not wide
        if war and len(majors):
            by_tile = {(k["r"], k["c"]): k["owner"] for k in w.known_cities.values()}
            enemy = [
                by_tile[cr + dr, cc + dc] in self.at_war
                for dr, dc in np.rint(majors[:, 4:6] * 16.0).astype(int).tolist()
            ]
            wide = majors.shape[1] > 16
            if wide:
                c["wrong_labels"] += (majors[:, 19] > 0.5).tolist() != enemy
            c["war_cities_all_neutral"] += not any(enemy)
            c["war_cities_mixed"] += any(enemy) and not all(enemy)
            c["war_cities_unresolved"] += not all(enemy) and not wide

    # ------------------------------------------------------------- pre-war
    def _peace_ready(self) -> bool:
        """At peace with every major, with an army around a known city of one of them."""
        if self.at_war:
            return False
        units = self._combat_units()
        return len(units) >= READY_UNITS and any(
            sum(dist(u["r"], u["c"], r, c) <= READY_RADIUS for u in units)
            >= READY_UNITS
            for r, c in self._known(False)
        )

    def declare_war_option(
        self,
        obs: Mapping[str, np.ndarray],
        action: int,
        probability: Callable[[int], float] | None = None,
    ) -> None:
        """S60: count a decision in which action 93 is legal; call it before ``step``."""
        if self.env.phase != PH_CITY or not obs["action_mask"][A_DECLARE_WAR]:
            return
        p = None if probability is None else probability(A_DECLARE_WAR)
        for key, hit in (("legal", True), ("ready", self._peace_ready())):
            if hit:
                self.pre_war[key] += 1
                self.pre_war[f"{key}_chosen"] += action == A_DECLARE_WAR
                if p is not None:
                    self.war_prob[key].append(p)

    # ----------------------------------------------------------- one step
    def before(self, action: int) -> None:
        env, w = self.env, self.w
        self._target, self._buying, self._attacker = -1, False, None
        own = w.owner_alive_cities(PLAYER)
        self._prod = {cid: w.cities[cid]["prod"] for cid in own}
        if env.phase == PH_CITY:
            ct = w.cities[env.active_city]
            if action == A_DECLARE_WAR:
                self._target = w._nearest_remembered(
                    w.declare_war_candidates(), ct["r"], ct["c"]
                )
            elif A_PRODUCE <= action < A_PRODUCE + 16:
                self._prod[ct["id"]] = action - A_PRODUCE
            elif A_BUY <= action < A_BUY + 5:
                self.gold_scouts += env.rules.buy_units[action - A_BUY] == w.SCOUT
                self._buying = True
        elif env.phase == PH_UNIT:
            self._unit_action(w.units[env.active_unit], action)
        # the item a slot stands for is resolved now, research may change it at the end of the turn
        self._items = {
            cid: env.rules.items[w.slot_item(PLAYER, s, w.cities[cid])]["key"]
            for cid, s in self._prod.items()
            if s >= 0 and len(self.built) < 3
        }

    def _unit_action(self, u: dict[str, Any], action: int) -> None:
        w = self.w
        self._attacker = w.r.items[u["type"]]["key"]
        self._wait(u, action)
        self._siege_decision(u, action)
        if A_MOVE <= action < A_MOVE + 6:
            dr, dc = DIRS[action - A_MOVE]
            r, c = u["r"] + dr, u["c"] + dc
            kind = w.move_kind(u, r, c)
            if kind in (MK_MOVE, MK_CAPTURE_CIV, MK_CAPTURE_CITY):
                # now: the unit may die in the same step, when the turn ends
                self._capitals = self._enemy_capitals()
                self._see_troop(u, r, c)
            if kind in (MK_ATTACK_CITY, MK_CAPTURE_CITY):
                self._city_attack(w.cities[int(w.city_at[r, c])])
            elif (
                kind == MK_MOVE
                and self.at_war
                and w.is_combat(u["type"])
                and w.it_class[u["type"]] != UNIT_CLASS_SCOUT
            ):
                self._march(u, r, c)
        elif A_RANGED <= action < A_RANGED + 18:
            dr, dc = RANGED_OFFSETS[action - A_RANGED]
            r, c = u["r"] + dr, u["c"] + dc
            cid, mid = int(w.city_at[r, c]), int(w.mil[r, c])
            if cid >= 0 and (
                mid < 0 or w.units[mid]["owner"] == w.cities[cid]["owner"]
            ):
                self._city_attack(w.cities[cid])

    def _city_attack(self, city: dict[str, Any]) -> None:
        if not 1 <= city["owner"] < self.w.n_major:
            return
        self.c["city_attacks"] += 1
        if city.get("wall_hp", 0) > 0:
            key = "capital" if city["capital"] else "noncapital"
            self.c[f"walled_{key}_attacks"] += 1

    def _march(self, u: dict[str, Any], r: int, c: int) -> None:
        """Did a combat unit in a war move toward the nearest known city of an enemy (or of a neutral major)?"""

        def step(cities: list[tuple[int, int]]) -> tuple[int, int]:
            d0 = min(dist(u["r"], u["c"], *p) for p in cities)
            return d0, min(dist(r, c, *p) for p in cities) - d0

        enemy, neutral = self._known(True), self._known(False)
        if not enemy:
            return
        d, x = step(enemy)
        band = "far" if d >= FAR else "near" if d <= NEAR else "mid"
        self.c[f"{band}_moves"] += 1
        self.c[f"{band}_toward"] += x < 0
        self.c[f"{band}_away"] += x > 0
        if neutral:
            self.c["choice_moves"] += 1
            self.c["wrong_way_moves"] += x >= 0 and step(neutral)[1] < 0

    def after(self, info: Mapping[str, Any]) -> None:
        w = self.w
        now = self._at_war()
        for pid in sorted(now - self.at_war):
            by = "player" if pid == self._target else "ai"
            self.war_by[pid] = by
            self.wars[by] += 1
            if self.first_war_by is None:
                self.first_war_by = by
        if now - self.at_war:
            self._mark("any_war")
        self.at_war = now
        held = set(w.held_ai_capitals())
        for cid in sorted(held - self.held):
            self.win_war = self.war_by.get(int(w.cities[cid]["orig_owner"]))
        self.held = held
        if info["l2_turn_summaries"]:
            for cid, item in self._items.items():
                ct = w.cities.get(cid)  # completed: still the player's, queue empty
                if ct is not None and ct["owner"] == PLAYER and ct["prod"] < 0:
                    self.built = [*self.built, item][:3]
            if not self.env.done:
                self._sample_turn()

    def _sample_turn(self) -> None:
        """The player's city screens at the start of a turn."""
        w, t = self.w, self.turns
        own = w.owner_alive_cities(PLAYER)
        if not own:
            return
        t["turns"] += 1
        if w.amenities:
            surplus = w.amenity_surplus()
            t["city_turns"] += len(own)
            t["amenity_deficit_turns"] += any(a < 0 for a in surplus.values())
            t["amenity_deficit_city_turns"] += sum(a < 0 for a in surplus.values())
        if w.war_weariness:
            t["weariness_turns"] += sum(w.city_weariness().values()) > 0
        if w.loyalty:
            pressure = w._loyalty_pressure()
            t["loyalty_falling_turns"] += any(
                w.loyalty_change(w.cities[c], pressure) < 0 for c in own
            )

    # ------------------------------------------------------------- result
    def result(self, seed: int, info: Mapping[str, Any]) -> dict[str, Any]:
        w, c, t = self.w, self.c, self.turns
        m = info["episode_metrics"]
        self._siege_units()
        won = bool(m["won"])
        outcome = "win" if won else "loss" if self.env.terminated else "timeout"
        captured = int(m["captured_enemy_cities"]) - self._totals["captured_cities"]
        stage = None
        if outcome == "timeout":
            passed = (
                "enemy_city_sighted" in self.first,
                "any_war" in self.first,
                c["city_attacks"] > 0,
                captured > 0,
            )
            stage = STAGES[passed.index(False) if False in passed else 4]
        return {
            "seed": int(seed),
            "outcome": outcome,
            "ended_turn": int(m["ended_turn"]),
            "win_war_declared_by": (self.win_war or "none") if won else None,
            "timeout_stage": stage,
            "first_turn": {k: self.first[k] for k in sorted(self.first)},
            "war_declared": int(m["wars_declared_by_player"])
            > self._totals["wars_declared"],
            "wars_by_player": self.wars["player"],
            "wars_by_ai": self.wars["ai"],
            "first_war_by": self.first_war_by,
            "front_max": self.front,
            "combat_units_max": self.combat_max,
            "cities_final": int(m["cities_count"]),
            "captured_cities": captured,
            "first_builds": self.built,
            "gold_scouts": int(self.gold_scouts),
            "counts": {k: int(c[k]) for k in sorted(c)},
            "pre_war": {
                "declare_war_legal_decisions": self.pre_war["legal"],
                "declare_war_chosen": self.pre_war["legal_chosen"],
                "peace_ready_decisions": self.pre_war["ready"],
                "declare_war_chosen_when_ready": self.pre_war["ready_chosen"],
                **{
                    f"declare_war_prob_when_{k}_{name}": fn(v) if v else None
                    for k, v in self.war_prob.items()
                    for name, fn in (("sum", fsum), ("max", max))
                },
            },
            "siege": {
                "produced": dict(sorted(self.produced.items())),
                "bought": dict(sorted(self.bought.items())),
                "walled_capital_hits": {
                    k: dict(sorted(v.items())) for k, v in sorted(self.hits.items())
                },
                "walls_broken": self.walls_broken,
            },
            "march": self._march_result(),
            "siege_diag": {
                unit: {part: dict(sorted(n.items())) for part, n in sorted(x.items())}
                for unit, x in sorted(self.diag.items())
            },
            "ai_walls": self._ai_walls_result(),
            "war_start_units": {k: list(v) for k, v in self.war_start.items()},
            "turn_counts": {k: int(t[k]) for k in sorted(t)},
            # None: the rule is off
            "loyalty_cities_lost": self._since_start("loyalty_cities_lost")
            if w.loyalty
            else None,
            "loyalty_losses": self.losses if w.loyalty else None,
            "peace_count": self._since_start("peace_count") if w.peace_treaty else None,
            "peace_refusals": self._since_start("peace_refusals")
            if w.peace_treaty
            else None,
        }

    def _since_start(self, key: str) -> int:
        return int(self.w.p[key]) - self._totals[key]


def _play(
    env: Civ6EraEnv,
    policy_fn: PolicyFn,
    obs: Mapping[str, np.ndarray],
    info: Mapping[str, Any],
    stop: int | None = None,
) -> tuple[T1Collector, Mapping[str, Any]]:
    """From the current decision to the end of the game, or to the first decision of turn ``stop``."""
    col = T1Collector(env)
    while not env.done and (stop is None or col.w.turn < stop):
        col.observe(obs)
        action = int(policy_fn(obs))
        col.declare_war_option(obs, action, getattr(policy_fn, "probability", None))
        col.before(action)
        obs, _r, _term, _trunc, info = env.step(action)
        col.after(info)
    return col, info


def play_episode(env: Civ6EraEnv, policy_fn: PolicyFn, seed: int) -> dict[str, Any]:
    """One game from ``env.reset(seed=seed)`` to its end; read-only apart from ``reset`` / ``step``."""
    col, info = _play(env, policy_fn, *env.reset(seed=int(seed)))
    return col.result(seed, info)


def play_snapshot(
    env: Civ6EraEnv,
    policy_fn: PolicyFn,
    snap: dict[str, Any],
    max_turns: int = POOL_MAX_TURNS,
    start: int = 0,
) -> dict[str, Any]:
    """S70: at most ``max_turns`` turns from a snapshot; ``start`` is its place in the pool."""
    turn = int(snap["turn"])
    col, _ = _play(env, policy_fn, *env.load_snapshot(snap), stop=turn + max_turns)
    game = col.result(snap["seed"], {"episode_metrics": env.episode_metrics()})
    return {
        **game,
        "start": int(start),
        "start_turn": turn,
        "turns_played": game["ended_turn"] - turn + int(env.done),
        "ai_walls": None,  # most were built before the start
    }


# --------------------------------------------------------------------- policies
def _checkpoint_agent(path: str) -> Any:
    """``rl.ppo.PPO`` with the checkpoint's own observation widths and layouts (``torch`` is imported here)."""
    import torch

    from rl.ppo import PPO

    torch.set_num_threads(1)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    agent = PPO()
    agent.restore(
        path,
        weights_only=True,
        requested_columns=saved.get("obs_cities_columns", 16),
        requested_units_columns=saved.get("obs_units_columns", 16),
        allow_expansion=False,
    )
    return agent


def _greedy(agent: Any) -> PolicyFn:
    import torch

    from rl.ppo import tensors

    def logits(obs: Mapping[str, np.ndarray]) -> np.ndarray:
        batch = {k: np.asarray(v)[None] for k, v in obs.items()}
        with torch.inference_mode():
            return agent.forward(tensors(batch, agent.device))[0][0].cpu().numpy()

    return GreedyPolicy(logits)


def _play_seeds(
    task: tuple[dict[str, Any], str, str | None, list[int]],
) -> list[dict[str, Any]]:
    config, policy, checkpoint, seeds = task
    act = _greedy(_checkpoint_agent(checkpoint)) if checkpoint else None
    env = Civ6EraEnv(config)
    return [play_episode(env, act or builtin_policy(policy, s), s) for s in seeds]


def _play_pool(
    task: tuple[dict[str, Any], str, str | None, list[tuple[int, dict[str, Any]]], int],
) -> list[dict[str, Any]]:
    config, policy, checkpoint, starts, max_turns = task
    act = _greedy(_checkpoint_agent(checkpoint)) if checkpoint else None
    env = Civ6EraEnv(config)
    return [
        play_snapshot(
            env, act or builtin_policy(policy, snap["seed"]), snap, max_turns, i
        )
        for i, snap in starts
    ]


# ---------------------------------------------------------------------- summary
def _rate(n: float, d: float) -> float | None:
    return round(n / d, 4) if d else None


def _dist(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "median": None, "mean": None, "min": None, "max": None}
    return {
        "n": len(values),
        "median": round(float(statistics.median(values)), 2),
        "mean": round(statistics.fmean(values), 2),
        "min": min(values),
        "max": max(values),
    }


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    """95 % Wilson interval of a proportion."""
    p, d = k / n, 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, mid - half), 4), round(min(1.0, mid + half), 4)]


def _loyalty_losses(games: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """S59: the cities lost to loyalty by origin, garrison and support; ``None`` while the rule is off."""
    on = games[0]["loyalty_losses"] is not None
    lost = [x for g in games for x in g["loyalty_losses"] or ()]
    out: dict[str, Any] = {
        **{
            f"loyalty_lost_{o}": sum(x["origin"] == o for x in lost)
            for o in LOSS_ORIGINS
        },
        "loyalty_lost_palace": sum(x["palace"] for x in lost),
        "loyalty_lost_garrisoned": sum(x["garrisoned"] for x in lost),
        "loyalty_lost_ungarrisoned": sum(not x["garrisoned"] for x in lost),
        "loyalty_lost_garrison_would_hold": sum(x["garrison_would_hold"] for x in lost),
        "loyalty_lost_unsupported": sum(x["support_cities"] == 0 for x in lost),
        "loyalty_lost_turns_held": _dist([x["turns_held"] for x in lost]),
    }
    return out if on else dict.fromkeys(out)


def _pre_war(games: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """S60: chances to declare war; the probabilities are ``None`` for a policy without them."""
    rows = [g["pre_war"] for g in games]
    ready = [r for r in rows if r["peace_ready_decisions"]]
    out: dict[str, Any] = {
        "ready_units": READY_UNITS,
        "ready_radius": READY_RADIUS,
        "declare_war_legal_episodes": sum(
            r["declare_war_legal_decisions"] > 0 for r in rows
        ),
        "peace_ready_episodes": len(ready),
        # ready at least once, and 93 never chosen in such a decision
        "peace_ready_episodes_not_declared": sum(
            not r["declare_war_chosen_when_ready"] for r in ready
        ),
        **{
            k: sum(r[k] for r in rows)
            for k in (
                "declare_war_legal_decisions",
                "declare_war_chosen",
                "peace_ready_decisions",
                "declare_war_chosen_when_ready",
            )
        },
    }
    for k, n in (
        ("legal", out["declare_war_legal_decisions"]),
        ("ready", out["peace_ready_decisions"]),
    ):
        name = f"declare_war_prob_when_{k}"
        some = [r for r in rows if r[f"{name}_sum"] is not None]
        # six significant digits: a suppressed action must not be rounded to 0
        out[f"{name}_mean"] = (
            float(f"{fsum(r[f'{name}_sum'] for r in some) / n:.6g}") if some else None
        )
        out[f"{name}_max"] = (
            float(f"{max(r[f'{name}_max'] for r in some):.6g}") if some else None
        )
    return out


def _siege(games: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """S62: units made, hits on walled capitals and broken walls."""
    n, rows = len(games), [g["siege"] for g in games]
    made: dict[str, Counter[str]] = {"produced": Counter(), "bought": Counter()}
    hits: dict[str, Counter[str]] = {}
    for r in rows:
        for k, v in made.items():
            v.update(r[k])
        for unit, c in r["walled_capital_hits"].items():
            hits.setdefault(unit, Counter()).update(c)
    broken = [g for g in games if g["siege"]["walls_broken"]]
    total = sum((c for c in hits.values()), Counter())
    return {
        **{
            f"{k}_per_game": {
                u: _rate(v[u], n) for u in sorted({*v, *SIEGE_UNITS, "WARRIOR"})
            }
            for k, v in made.items()
        },
        "walled_capital_hits": {
            unit: {
                "attacks": c["attacks"],
                "wall_damage_mean": _rate(c["wall_damage"], c["attacks"]),
                # melee next to a ram / siege tower that works on the wall
                "supported_attacks": c["supported_attacks"],
                "supported_wall_damage_mean": _rate(
                    c["supported_wall_damage"], c["supported_attacks"]
                ),
                "unsupported_wall_damage_mean": _rate(
                    c["wall_damage"] - c["supported_wall_damage"],
                    c["attacks"] - c["supported_attacks"],
                ),
            }
            for unit, c in sorted(hits.items())
        },
        "wall_damage_mean": _rate(total["wall_damage"], total["attacks"]),
        "walled_capital_games": sum(bool(r["walled_capital_hits"]) for r in rows),
        "walls_broken_games": len(broken),
        "walls_broken_wins": sum(g["outcome"] == "win" for g in broken),
    }


def _march_summary(games: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """S65: waiting by distance and the smallest distance reached; ``None`` rates without a decision / unit."""
    n: dict[str, dict[str, Counter[str]]] = {"wait": {}, "reach": {}}
    for g in games:
        for part, by_unit in n.items():
            for unit, c in g["march"][part].items():
                names = (
                    (unit, SIEGE_RANGED)
                    if unit in ("CATAPULT", "TREBUCHET")
                    else (unit,)
                )
                for name in names:
                    by_unit.setdefault(name, Counter()).update(c)
    none: Counter[str] = Counter()
    wait: dict[str, Any] = {}
    for unit in (*WAIT_UNITS, SIEGE_RANGED):
        c = n["wait"].get(unit, none)
        wait[unit] = {
            band: {
                "can_approach_decisions": c[f"{band}_can_approach"],
                "waited": c[f"{band}_waited"],
                "wait_rate": _rate(c[f"{band}_waited"], c[f"{band}_can_approach"]),
            }
            for band, _ in reversed(WAIT_BANDS)
        }
    reach: dict[str, Any] = {}
    for unit in (*REACH_UNITS, SIEGE_RANGED):
        c = n["reach"].get(unit, none)
        reach[unit] = {
            "war_units": c["war_units"],
            "min_distance": {band: c[band] for band in REACH_ORDER},
            "never_moved": c["never_moved"],
            "never_moved_rate": _rate(c["never_moved"], c["war_units"]),
        }
    return {"wait": wait, "reach": reach}


def _siege_diag(games: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """S68: what siege units did on the way to the capital, what the observation showed, where they were lost."""
    total: dict[str, dict[str, Counter[str]]] = {}
    for g in games:
        for unit, parts in g.get("siege_diag", {}).items():
            names = [unit, "ALL"]
            names += [SIEGE_RANGED] if unit in ("CATAPULT", "TREBUCHET") else []
            for name in names:
                for part, n in parts.items():
                    total.setdefault(name, {}).setdefault(part, Counter()).update(n)
    out: dict[str, Any] = {}
    for unit in ("ALL", *DIAG_UNITS, SIEGE_RANGED):
        x = total.get(unit, {})
        none: Counter[str] = Counter()
        seen, units, blockers = (x.get(k, none) for k in ("obs", "fate", "blockers"))
        # band -> way -> action
        n: dict[str, dict[str, Counter[str]]] = {
            band: {way: Counter() for way in DIAG_WAYS} for band, _ in DIAG_BANDS
        }
        blind: Counter[str] = Counter()
        for key, k in x.get("decisions", none).items():
            band, way, action = key.split("|")
            (blind if band == NO_TARGET else n[band][way])[action] += k

        def part(bands: Sequence[str], n: Any = n) -> dict[str, Any]:
            ways = {w: sum((n[b][w] for b in bands), Counter[str]()) for w in DIAG_WAYS}
            actions = sum(ways.values(), Counter[str]())
            all_, open_ = actions.total(), ways["open"]
            return {
                "decisions": all_,
                "actions": {a: _rate(actions[a], all_) for a in DIAG_ACTIONS},
                "way": {w: _rate(c.total(), all_) for w, c in ways.items()},
                "toward_blocked_rate": _rate(ways["own_blocked"].total(), all_),
                "open_decisions": open_.total(),
                "open_actions": {
                    a: _rate(open_[a], open_.total()) for a in DIAG_ACTIONS
                },
                "own_blocked_actions": {
                    a: _rate(ways["own_blocked"][a], ways["own_blocked"].total())
                    for a in DIAG_ACTIONS
                },
            }

        near_first = [band for band, _ in reversed(DIAG_BANDS)]
        lost = units["lost_before_front"] + units["lost_after_front"]
        out[unit] = {
            "war_decisions": seen["decisions"],
            "march": part([b for b in near_first if b != "0..2"]),
            "bands": {b: part([b]) for b in near_first},
            NO_TARGET: {
                "decisions": blind.total(),
                "actions": dict(sorted(blind.items())),
            },
            "blockers": dict(sorted(blockers.items())),
            "obs": {
                "active_row_rate": _rate(seen["active_row"], seen["decisions"]),
                "capital_known_rate": _rate(seen["capital_known"], seen["decisions"]),
                "target_city_in_obs_rate": _rate(seen["city_shown"], seen["decisions"]),
                "target_capital_in_obs_rate": _rate(
                    seen["capital_shown"], seen["decisions"]
                ),
                "known_capital_in_obs_rate": _rate(
                    seen["capital_shown"], seen["capital_known"]
                ),
            },
            "fate": {
                "war_units": units["war_units"],
                "reached_front": units["reached_front"],
                "lost": lost,
                "lost_before_front": units["lost_before_front"],
                "lost_after_front": units["lost_after_front"],
                "lost_at": {b: units[f"lost_at_{b}"] for b in REACH_ORDER},
                "never_moved": {k: units[f"never_moved_{k}"] for k in NEVER_MOVED},
            },
        }
    return out


def _ai_walls(games: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """S68: Ancient Walls of the original capitals of the major AIs."""
    rows = [g["ai_walls"] for g in games]

    def turns(key: str) -> dict[str, Any]:
        v = [x for r in rows for x in r[key]]
        p90 = round(float(np.percentile(v, 90)), 2) if v else None
        return {**_dist(v), "p90": p90}

    n, done = sum(r["capitals"] for r in rows), turns("done_turns")
    standing = sum(r["unwalled_standing"] for r in rows)
    return {
        "capitals": n,
        "completed": done["n"],
        "completion_rate": _rate(done["n"], n),
        "unwalled_standing": standing,
        "unwalled_lost": sum(r["unwalled_lost"] for r in rows),
        **{
            k: turns(k)
            for k in (
                "start_turns",
                "done_turns",
                "build_turns",
                "production_at_start",
                "city_strength",
            )
        },
    }


def _war_start(games: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """S62: troops at the enemy city when a war began, one value per game and declaring side."""
    out: dict[str, Any] = {"radius": FRONT_RADIUS}
    for by in ("player", "ai"):
        some = [
            (g["outcome"] == "win", max(g["war_start_units"][by]))
            for g in games
            if g["war_start_units"][by]
        ]
        out[f"declared_by_{by}"] = {
            "all": _dist([x for _, x in some]),
            "win": _dist([x for won, x in some if won]),
            "not_win": _dist([x for won, x in some if not won]),
        }
    return out


def _pool_summary(games: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """S70: only for games that started from snapshots."""
    damage: Counter[str] = Counter()
    for g in games:
        for unit, c in g["siege"]["walled_capital_hits"].items():
            damage[unit] += c["wall_damage"]
    return {
        "start_turn": _dist([g["start_turn"] for g in games]),
        "turns_played": _dist([g["turns_played"] for g in games]),
        "wins_war_before_start": sum(
            g["win_war_declared_by"] == BEFORE_START for g in games
        ),
        "wall_damage": damage.total(),
        "wall_damage_share": {
            unit: {"wall_damage": n, "share": _rate(n, damage.total())}
            for unit, n in sorted(damage.items())
        },
    }


def summarize(games: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(games)
    out = Counter(g["outcome"] for g in games)
    c: Counter[str] = Counter()
    t: Counter[str] = Counter()
    for g in games:
        c.update(g["counts"])
        t.update(g["turn_counts"])

    def total(key: str) -> int | None:  # None while the rule is off
        return None if games[0][key] is None else sum(g[key] for g in games)

    def events(key: str) -> dict[str, Any]:
        turns = [g["first_turn"][key] for g in games if key in g["first_turn"]]
        return {"games": len(turns), "rate": _rate(len(turns), n), **_dist(turns)}

    by = Counter(g["win_war_declared_by"] for g in games)
    builds = Counter(" > ".join(g["first_builds"]) for g in games)
    top, top_n = min(builds.items(), key=lambda kv: (-kv[1], kv[0]))
    items = Counter(x for g in games for x in g["first_builds"])
    amen = "city_turns" in games[0]["turn_counts"]
    weary = "weariness_turns" in games[0]["turn_counts"]
    return {
        "episodes": n,
        "wins": out["win"],
        "timeouts": out["timeout"],
        "losses": out["loss"],
        "win_rate": _rate(out["win"], n),
        "win_rate_ci95": wilson(out["win"], n),
        "timeout_rate": _rate(out["timeout"], n),
        "loss_rate": _rate(out["loss"], n),
        "wins_player_declared_war": by["player"],
        "wins_ai_declared_war": by["ai"],
        "wins_no_war": by["none"],
        "timeout_stage": {
            s: sum(g["timeout_stage"] == s for g in games) for s in STAGES
        },
        "funnel": {
            **{
                k: events(k)
                for k in ("met_major", "enemy_city_sighted", "enemy_cap_sighted")
            },
            "war_declared": {
                "games": sum(g["war_declared"] for g in games),
                "rate": _rate(sum(g["war_declared"] for g in games), n),
            },
            "any_war": events("any_war"),
        },
        "front_max": _dist([g["front_max"] for g in games]),
        "front_max_by_outcome": {
            o: _dist([g["front_max"] for g in games if g["outcome"] == o])
            for o in ("win", "timeout", "loss")
        },
        "combat_units_max": _dist([g["combat_units_max"] for g in games]),
        "march": {
            f"{band}_{way}": _rate(c[f"{band}_{way}"], c[f"{band}_moves"])
            for band in ("far", "near")
            for way in ("toward", "away")
        }
        | _march_summary(games)
        | {"siege_diag": _siege_diag(games)},
        "friend_or_foe": {
            "city_state_share_of_foreign_rows": _rate(
                c["city_state_rows"], c["foreign_rows"]
            ),
            "war_only_neutral_units": _rate(
                c["war_units_all_neutral"], c["war_unit_decisions"]
            ),
            "war_only_neutral_cities": _rate(
                c["war_cities_all_neutral"], c["war_decisions"]
            ),
            "war_mixed_cities": _rate(c["war_cities_mixed"], c["war_decisions"]),
            "unresolved_units": _rate(
                c["war_units_unresolved"], c["war_unit_decisions"]
            ),
            "unresolved_cities": _rate(c["war_cities_unresolved"], c["war_decisions"]),
            "wrong_labels": c["wrong_labels"],
            "wrong_way_moves": _rate(c["wrong_way_moves"], c["choice_moves"]),
        },
        "opening": {
            "first_three_builds": top,
            "first_three_builds_games": top_n,
            "most_common_item": min(items.items(), key=lambda kv: (-kv[1], kv[0]))[0]
            if items
            else None,
            "cities_final_mean": _dist([g["cities_final"] for g in games])["mean"],
            "gold_scouts_per_game": _rate(sum(g["gold_scouts"] for g in games), n),
        },
        "pre_war": _pre_war(games),
        "siege": _siege(games),
        "war_start": _war_start(games),
        "ai_capital_walls": None if games[0]["ai_walls"] is None else _ai_walls(games),
        "friction": {
            "loyalty_cities_lost": total("loyalty_cities_lost"),
            **_loyalty_losses(games),
            "loyalty_falling_turn_rate": _rate(t["loyalty_falling_turns"], t["turns"])
            if "loyalty_falling_turns" in games[0]["turn_counts"]
            else None,
            "peace_count": total("peace_count"),
            "peace_refusals": total("peace_refusals"),
            "amenity_deficit_turn_rate": _rate(t["amenity_deficit_turns"], t["turns"])
            if amen
            else None,
            "amenity_deficit_city_turn_rate": _rate(
                t["amenity_deficit_city_turns"], t["city_turns"]
            )
            if amen
            else None,
            "weariness_turn_rate": _rate(t["weariness_turns"], t["turns"])
            if weary
            else None,
            "city_attacks": c["city_attacks"],
            "walled_noncapital_attacks": c["walled_noncapital_attacks"],
            "walled_capital_attacks": c["walled_capital_attacks"],
        },
    }


def paired(base: Mapping[str, Any], cand: Mapping[str, Any]) -> dict[str, Any] | None:
    """Same-seed win flips and the exact two-sided sign (McNemar) test; ``None`` for different seeds (or pools)."""
    # S70: a pool may hold a seed twice, and two pools of one seed band have different starts
    a, b = (
        {(g["seed"], g.get("start")): g["outcome"] == "win" for g in r["games"]}
        for r in (base, cand)
    )
    pools = [r.get("pool", {}).get("sha256") for r in (base, cand)]
    if a.keys() != b.keys() or pools[0] != pools[1]:
        return None
    lost = sum(a[s] and not b[s] for s in a)
    gained = sum(b[s] and not a[s] for s in a)
    k = lost + gained
    p = min(1.0, 2 * sum(comb(k, i) for i in range(min(lost, gained) + 1)) / 2**k)
    # games that went the same way in every measurement both rule sets have
    only_rule = {
        "turn_counts",
        "loyalty_cities_lost",
        "loyalty_losses",
        "peace_count",
        "peace_refusals",
        "pre_war",  # not in reports written before S60
        "march",  # not before S65
        "siege",  # these two: not before S62
        "war_start_units",
        "siege_diag",  # these two: not before S68
        "ai_walls",
    }
    same = sum(
        all(x[key] == y[key] for key in x if key not in only_rule)
        for x, y in zip(base["games"], cand["games"], strict=True)
    )
    return {"lost": lost, "gained": gained, "p": round(p, 4), "identical_games": same}


def _run_label(policy: str, checkpoint: str | None, label: str | None) -> str | None:
    if (policy == "checkpoint") != (checkpoint is not None):
        raise ValueError("--checkpoint goes with --policy checkpoint (and only there)")
    if label is not None:
        return _checked_label(label)
    return None if checkpoint is None else _checkpoint_label(checkpoint)


def _obs_config(
    checkpoint: str | None,
    units_columns: int | None,
    cities_columns: int | None,
    units_layout: str | None,
    cities_layout: str | None,
) -> dict[str, Any]:
    """The observation part of the env config; ``ValueError`` for a wish the checkpoint does not fit."""
    if checkpoint is not None:
        if not Path(checkpoint).is_file():
            raise ValueError(f"checkpoint not found: {checkpoint}")
        agent = _checkpoint_agent(checkpoint)
        for name, want, have in (
            ("units-columns", units_columns, agent.obs_units_columns),
            ("cities-columns", cities_columns, agent.obs_cities_columns),
            ("units-layout", units_layout, agent.obs_units_layout),
            ("cities-layout", cities_layout, agent.obs_cities_layout),
        ):
            if want not in (None, have):
                raise ValueError(f"--obs-{name} {want}: the checkpoint has {have}")
        units_columns, cities_columns = (
            agent.obs_units_columns,
            agent.obs_cities_columns,
        )
        units_layout, cities_layout = agent.obs_units_layout, agent.obs_cities_layout
    return {
        "obs_units_columns": units_columns or DEFAULT_OBS_UNITS_COLUMNS,
        "obs_cities_columns": cities_columns or DEFAULT_OBS_CITIES_COLUMNS,
        # ``is None``: any other wrong value, "" included, is refused by the env
        "obs_units_layout": DEFAULT_OBS_UNITS_LAYOUT
        if units_layout is None
        else units_layout,
        "obs_cities_layout": DEFAULT_OBS_CITIES_LAYOUT
        if cities_layout is None
        else cities_layout,
    }


def _in_workers(
    fn: Callable[[Any], list[dict[str, Any]]], tasks: Sequence[Any], jobs: int
) -> list[dict[str, Any]]:
    if jobs == 1:
        return [g for task in tasks for g in fn(task)]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn")) as ex:
        return [g for part in ex.map(fn, tasks) for g in part]


def run_anatomy(
    *,
    policy: str = "conquest",
    checkpoint: str | None = None,
    preset: str = "b1",
    difficulty: str = "prince",
    units_columns: int | None = None,
    cities_columns: int | None = None,
    seed_start: int = 200000,
    episodes: int = 32,
    jobs: int = 1,
    rules_on: Sequence[str] = (),
    rules_off: Sequence[str] = (),
    label: str | None = None,
    units_layout: str | None = None,
    cities_layout: str | None = None,
) -> dict[str, Any]:
    """Play the games and return the public report. The result does not depend on ``jobs``.

    ``None`` columns / layouts: those of the checkpoint; for a built-in policy 16 columns and the CONTRACT v0.4 row
    layouts (the env default). ``rl.eval_compare`` plays its baselines with ``"legacy"`` for both layouts (S67).
    """
    label = _run_label(policy, checkpoint, label)
    if episodes < 1 or not 1 <= jobs <= 16:
        raise ValueError("episodes must be positive, jobs in 1..16")
    bad = [r for r in (*rules_on, *rules_off) if r not in ABLATION_RULES]
    if bad or set(rules_on) & set(rules_off):
        raise ValueError(
            f"rules_on / rules_off: distinct names of {ABLATION_RULES}, got {bad}"
        )
    config: dict[str, Any] = {
        "stage": "medieval",
        "max_turns": HORIZON,
        "difficulty": difficulty,
        **PRESETS[preset],
        **dict.fromkeys(rules_on, True),
        **dict.fromkeys(rules_off, False),
    }
    config |= _obs_config(
        checkpoint, units_columns, cities_columns, units_layout, cities_layout
    )
    env = Civ6EraEnv(config)  # refuses an illegal combination before any worker starts
    seeds = list(range(seed_start, seed_start + episodes))
    jobs = min(jobs, episodes)
    # small interleaved chunks: long games do not pile up in one worker, a checkpoint is loaded once per chunk
    n = min(episodes, 4 * jobs) if jobs > 1 else 1
    tasks = [(config, policy, checkpoint, seeds[i::n]) for i in range(n)]
    games = _in_workers(_play_seeds, tasks, jobs)
    games.sort(key=lambda g: g["seed"])
    report = {
        "schema": SCHEMA,
        "source": "vic666reg-sim",
        "policy": policy,
        "checkpoint": Path(checkpoint).name if checkpoint else None,
        "label": label,
        "preset": preset,
        "rules_on": sorted(rules_on),
        "rules_off": sorted(rules_off),
        "v06_options": {k: env.config[k] for k in V06_DEFAULTS if k in env.config},
        "difficulty": difficulty,
        "horizon": HORIZON,
        "obs_units_columns": env.obs_units_columns,
        "obs_cities_columns": env.obs_cities_columns,
        "obs_units_layout": env.obs_units_layout,
        "obs_cities_layout": env.obs_cities_layout,
        "seed_start": int(seed_start),
        "episodes": int(episodes),
        "summary": summarize(games),
        "games": games,
    }
    check_public(report)
    return report


def _load_starts(path: str) -> tuple[SnapshotPool, dict[str, Any], str]:
    """The pool, the one env config that all its snapshots share, and the SHA-256 of the file."""
    try:
        sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        pool = SnapshotPool.load(path)
        configs = [
            {k: snap["config"][k] for k in POOL_CONFIG if k in snap["config"]}
            for snap in pool
        ]
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        name = Path(path).name
        raise ValueError(f"cannot read the snapshot pool {name}: {e!r}") from None
    if not configs:
        raise ValueError(f"empty snapshot pool: {Path(path).name}")
    if any(c != configs[0] for c in configs):
        raise ValueError("the snapshots of the pool have different rules or horizons")
    return pool, configs[0], sha


def run_pool_anatomy(
    pool_file: str,
    *,
    pool_max_turns: int = POOL_MAX_TURNS,
    policy: str = "conquest",
    checkpoint: str | None = None,
    units_columns: int | None = None,
    cities_columns: int | None = None,
    episodes: int | None = None,
    jobs: int = 1,
    label: str | None = None,
    units_layout: str | None = None,
    cities_layout: str | None = None,
) -> dict[str, Any]:
    """S70: :func:`run_anatomy` from the snapshots of ``pool_file`` (the first ``episodes``; ``None`` = all)."""
    label = _run_label(policy, checkpoint, label)
    if pool_max_turns < 1 or not 1 <= jobs <= 16:
        raise ValueError("--pool-max-turns must be positive, jobs in 1..16")
    pool, rules, sha = _load_starts(pool_file)
    if episodes is None:
        episodes = len(pool)
    if not 1 <= episodes <= len(pool):
        raise ValueError(f"--episodes {episodes}: the pool has {len(pool)} snapshots")
    config = rules | _obs_config(
        checkpoint, units_columns, cities_columns, units_layout, cities_layout
    )
    env = Civ6EraEnv(config)  # refuses an illegal combination before any worker starts
    starts = list(enumerate(pool.snaps[:episodes]))
    jobs = min(jobs, episodes)
    n = min(episodes, 4 * jobs) if jobs > 1 else 1
    tasks = [
        (config, policy, checkpoint, starts[i::n], pool_max_turns) for i in range(n)
    ]
    games = _in_workers(_play_pool, tasks, jobs)
    games.sort(key=lambda g: g["start"])
    report = {
        "schema": SCHEMA,
        "source": "vic666reg-sim",
        "policy": policy,
        "checkpoint": Path(checkpoint).name if checkpoint else None,
        "label": label,
        "preset": "pool",
        "rules_on": [],
        "rules_off": [],
        "v06_options": {k: env.config[k] for k in V06_DEFAULTS if k in env.config},
        "difficulty": env.config["difficulty"].lower(),
        "horizon": env.max_turns,
        "obs_units_columns": env.obs_units_columns,
        "obs_cities_columns": env.obs_cities_columns,
        "obs_units_layout": env.obs_units_layout,
        "obs_cities_layout": env.obs_cities_layout,
        "seed_start": None,
        "episodes": int(episodes),
        "pool": {
            "file": Path(pool_file).name,
            "sha256": sha,
            "snapshots": len(pool),
            "relay_mode": snapshot_relay_mode(pool.snaps[0]),
            "max_turns": int(pool_max_turns),
        },
        "summary": summarize(games) | {"pool": _pool_summary(games)},
        "games": games,
    }
    check_public(report)
    return report


# ----------------------------------------------------------------------- output
def _checked_label(text: str) -> str:
    text = text.strip()
    if not text or not text.isprintable() or set("|`") & set(text):
        raise ValueError("--label: one line of text without | and `")
    return text


def _checkpoint_label(path: str) -> str:
    """The file name; ``folder/name`` when the name is one that every run uses (never the whole local path)."""
    p = Path(path)
    if p.stem in GENERIC_NAMES and p.parent.name not in ("", ".."):
        return f"{p.parent.name}/{p.name}".replace("|", "_").replace("`", "_")
    return p.name


def _tell_apart(reports: Sequence[dict[str, Any]], paths: Sequence[str]) -> None:
    """Add the report's file name to headers that are equal, e.g. of files written before S59."""
    heads = [_label(r) for r in reports]
    stems = [Path(p).stem for p in paths]
    for rep, head, stem, path in zip(reports, heads, stems, paths, strict=True):
        if heads.count(head) > 1:
            folder = Path(path).parent.name if stems.count(stem) > 1 else ""
            rep["label"] = f"{_name(rep)} [{folder + '/' if folder else ''}{stem}]"


def _name(rep: Mapping[str, Any]) -> str:
    return rep.get("label") or rep["checkpoint"] or rep["policy"]


def _label(rep: Mapping[str, Any]) -> str:
    name = _name(rep)
    rules = "".join(f" +{r}" for r in rep["rules_on"])
    rules += "".join(f" -{r}" for r in rep["rules_off"])
    layouts = (rep["obs_units_layout"], rep["obs_cities_layout"])
    default = (DEFAULT_OBS_UNITS_LAYOUT, DEFAULT_OBS_CITIES_LAYOUT)
    return (
        f"{name} · {rep['preset']}{rules} · "
        f"{rep['obs_units_columns']}u+{rep['obs_cities_columns']}c"
        # S67: only where it was a choice; the list above the table names the layouts of every report
        + (
            ""
            if rep["checkpoint"] or layouts == default
            else f" · {' + '.join(layouts)}"
        )
    )


def _rules(rep: Mapping[str, Any]) -> str:
    """Every CONTRACT v0.6 / v0.7 option that is switched on; a value is shown unless it is ``True``."""
    on = sorted(rep["v06_options"].items())
    return ", ".join(k if v is True else f"{k}={v}" for k, v in on) or "—"


def _source(rep: Mapping[str, Any]) -> str:
    """Where the games of a report start."""
    if "pool" not in rep:
        return f"시드 {rep['seed_start']}..{rep['seed_start'] + rep['episodes'] - 1}"
    pool, turn = rep["pool"], rep["summary"]["pool"]["start_turn"]
    return (
        f"스냅샷 풀 `{pool['file']}` {rep['episodes']}/{pool['snapshots']}개 "
        f"(시작 T{turn['min']}~T{turn['max']}, 최대 {pool['max_turns']}턴)"
    )


def render(reports: Sequence[Mapping[str, Any]]) -> str:
    """Markdown table, one column per report; with equal seeds also the paired comparison with the first one."""

    def pct(x: float | None) -> str:
        return "—" if x is None else f"{100 * x:.1f}%"

    def num(x: float | None) -> str:
        return "—" if x is None else f"{x:g}"

    def mid(d: Mapping[str, Any]) -> str:
        if not d["n"]:
            return "—"
        return f"{num(d['median'])} / {num(d['mean'])} [{d['min']}~{d['max']}]"

    def funnel(key: str) -> Callable[[Mapping[str, Any]], str]:
        def cell(s: Mapping[str, Any]) -> str:
            f = s["funnel"][key]
            turn = f.get("median")
            return f"{f['games']} ({pct(f['rate'])})" + (
                f", T{num(turn)}" if turn is not None else ""
            )

        return cell

    def ff(key: str) -> Callable[[Mapping[str, Any]], str]:
        return lambda s: pct(s["friend_or_foe"][key])

    def fr(key: str, fmt: Callable[[Any], str] = num) -> Callable[..., str]:
        return lambda s: fmt(s["friction"][key])

    def lost(*keys: str) -> Callable[[Mapping[str, Any]], str]:
        # .get: reports written before S59 have no breakdown
        return lambda s: " / ".join(
            num(s["friction"].get(f"loyalty_lost_{k}")) for k in keys
        )

    def pre(cell: Callable[[Mapping[str, Any]], str]) -> Callable[..., str]:
        # reports written before S60 have no such section
        return lambda s: cell(s["pre_war"]) if "pre_war" in s else "—"

    def siege(cell: Callable[[Mapping[str, Any]], str]) -> Callable[..., str]:
        # reports written before S62 have neither this section nor the next one
        return lambda s: cell(s["siege"]) if "siege" in s else "—"

    def made(key: str) -> Callable[..., str]:
        return siege(
            lambda x: " / ".join(
                num(round(x[f"{key}_per_game"][u], 2))
                for u in ("WARRIOR", *SIEGE_UNITS)
            )
        )

    def hits(x: Mapping[str, Any]) -> str:
        by_unit = sorted(
            x["walled_capital_hits"].items(), key=lambda kv: (-kv[1]["attacks"], kv[0])
        )
        return (
            ", ".join(
                f"{unit} {h['attacks']}회 {h['wall_damage_mean']:.1f}"
                + (
                    f" (지원 {h['supported_attacks']}회 {h['supported_wall_damage_mean']:.1f})"
                    if h["supported_attacks"]
                    else ""
                )
                for unit, h in by_unit
            )
            or "—"
        )

    def start(by: str) -> Callable[[Mapping[str, Any]], str]:
        def cell(s: Mapping[str, Any]) -> str:
            if "war_start" not in s:
                return "—"
            d = s["war_start"][f"declared_by_{by}"]
            return " · ".join(
                f"{num(d[k]['median'])} / {num(d[k]['mean'])} ({d[k]['n']}판)"
                for k in ("win", "not_win")
            )

        return cell

    def wait(unit: str) -> Callable[[Mapping[str, Any]], str]:
        def cell(s: Mapping[str, Any]) -> str:
            # reports written before S65 have neither this section nor the next one
            bands = s["march"].get("wait", {}).get(unit)
            if bands is None:
                return "—"
            return " / ".join(
                f"{pct(bands[b]['wait_rate'])} ({bands[b]['can_approach_decisions']})"
                for b, _ in reversed(WAIT_BANDS)  # a saved report has sorted keys
            )

        return cell

    def reach(unit: str) -> Callable[[Mapping[str, Any]], str]:
        def cell(s: Mapping[str, Any]) -> str:
            x = s["march"].get("reach", {}).get(unit)
            if x is None or not x["war_units"]:
                return "—"
            near = (x["min_distance"][b] for b in REACH_ORDER)
            return (
                f"{' / '.join(map(str, near))} · "
                f"{pct(x['never_moved_rate'])} ({x['never_moved']}/{x['war_units']}기)"
            )

        return cell

    def diag(
        unit: str, cell: Callable[[Mapping[str, Any]], str]
    ) -> Callable[[Mapping[str, Any]], str]:
        def text(s: Mapping[str, Any]) -> str:
            # reports written before S68 have neither this section nor the walls of the AI
            x = s["march"].get("siege_diag", {}).get(unit)
            return "—" if x is None or not x["fate"]["war_units"] else cell(x)

        return text

    def way(x: Mapping[str, Any]) -> str:
        m = x["march"]
        return (
            " / ".join(pct(m["way"][k]) for k in DIAG_WAYS) + f" ({m['decisions']}회)"
        )

    def choice(x: Mapping[str, Any]) -> str:
        m = x["march"]
        a = " / ".join(pct(m["open_actions"][k]) for k in DIAG_ACTIONS)
        return f"{a} ({m['open_decisions']}회)"

    def shown(x: Mapping[str, Any]) -> str:
        keys = ("active_row", "target_city_in_obs", "target_capital_in_obs")
        return " / ".join(pct(x["obs"][f"{k}_rate"]) for k in keys)

    def fate(x: Mapping[str, Any]) -> str:
        u = x["fate"]
        return (
            f"{u['reached_front']} / {u['lost_before_front']} / {u['lost_after_front']} / "
            f"{u['lost_at']['9+']} ({u['war_units']}기)"
        )

    def ai_walls(s: Mapping[str, Any]) -> str:
        x = s.get("ai_capital_walls")
        if x is None or not x["completed"]:
            return "—"
        t = x["done_turns"]
        return (
            f"{x['completed']}/{x['capitals']} ({pct(x['completion_rate'])}), "
            f"T{t['min']} / T{num(t['median'])} / T{num(t['p90'])}"
        )

    def damage(s: Mapping[str, Any]) -> str:
        by_unit = s.get("pool", {}).get("wall_damage_share", {})
        ranked = sorted(by_unit.items(), key=lambda kv: (-kv[1]["wall_damage"], kv[0]))
        return (
            ", ".join(
                f"{unit} {pct(x['share'])} ({x['wall_damage']})" for unit, x in ranked
            )
            or "—"
        )

    siege_unit_rows = (
        (
            "수도 3칸 이상에서 접근로: 열림 / 아군 길막 / 이동력 부족 / 지형 등",
            way,
        ),
        (
            "접근로가 열렸을 때: 접근 / 옆걸음 / 후퇴 / 공격 / 요새화 / 패스 / 기타",
            choice,
        ),
        ("관측에 보임: 활성 유닛 행 / 적 도시 / 적 수도", shown),
        (
            "전방(4칸 이내) 도달 / 도달 전 손실 / 도달 후 손실 / 9칸 이상에서 손실",
            fate,
        ),
    )
    # S70: below the usual rows as soon as one report comes from a snapshot pool
    pool_rows: list[tuple[str, Callable[[Mapping[str, Any]], str]]] = [
        *(
            (f"공성탑, {what}", diag("SIEGE_TOWER", cell))
            for what, cell in siege_unit_rows
        ),
        ("유닛별 수도 성벽 피해 몫 (피해량)", damage),
        (
            "스냅샷 이전에 시작된 전쟁에서 승리",
            lambda s: str(s["pool"]["wins_war_before_start"]) if "pool" in s else "—",
        ),
    ]
    rows: list[tuple[str, Callable[[Mapping[str, Any]], str]]] = [
        (
            "승 / 시간 종료 / 패",
            lambda s: f"{s['wins']} / {s['timeouts']} / {s['losses']}",
        ),
        (
            "승률 (95% 구간)",
            lambda s: (
                f"{pct(s['win_rate'])} "
                f"({pct(s['win_rate_ci95'][0])}~{pct(s['win_rate_ci95'][1])})"
            ),
        ),
        (
            "승리한 전쟁의 개시: 플레이어 / AI / 전쟁 없음",
            lambda s: (
                f"{s['wins_player_declared_war']} / "
                f"{s['wins_ai_declared_war']} / {s['wins_no_war']}"
            ),
        ),
        (
            "시간 종료가 멈춘 곳: 도시 미발견 / 평화 / 공격 없음 / 점령 0 / 비수도만",
            lambda s: " / ".join(str(s["timeout_stage"][k]) for k in STAGES),
        ),
        ("주요 문명 조우 (첫 턴 중앙값)", funnel("met_major")),
        ("적 도시 발견", funnel("enemy_city_sighted")),
        ("적 수도 발견", funnel("enemy_cap_sighted")),
        ("플레이어 선전포고 (`93`)", funnel("war_declared")),
        (
            "평화 준비 기회 (판/결정)",
            pre(
                lambda p: f"{p['peace_ready_episodes']} / {p['peace_ready_decisions']}"
            ),
        ),
        (
            "준비 시 93 선택 / 평균 확률",
            pre(
                lambda p: (
                    f"{p['declare_war_chosen_when_ready']} / "
                    f"{num(p['declare_war_prob_when_ready_mean'])}"
                )
            ),
        ),
        ("전쟁 시작 (누가 했든)", funnel("any_war")),
        ("적 도시 3칸 안 최대 병력: 중앙값 / 평균", lambda s: mid(s["front_max"])),
        *(
            (
                f"— {name}",
                lambda s, o=o: mid(s["front_max_by_outcome"][o]),
            )
            for o, name in (
                ("win", "승리"),
                ("timeout", "시간 종료"),
                ("loss", "패배"),
            )
        ),
        *(
            (
                f"{name} 선포 순간 적 도시 {FRONT_RADIUS}칸 안 병력, 중앙값 / 평균: 승리 판 · 그 밖의 판",
                start(by),
            )
            for by, name in (("player", "플레이어"), ("ai", "AI"))
        ),
        ("전투 유닛 최대 수: 중앙값 / 평균", lambda s: mid(s["combat_units_max"])),
        *(
            (
                f"행군, 적 도시까지 {name}: 접근 / 이탈",
                lambda s, b=band: (
                    f"{pct(s['march'][f'{b}_toward'])} / {pct(s['march'][f'{b}_away'])}"
                ),
            )
            for band, name in (("far", f"{FAR}칸 이상"), ("near", f"{NEAR}칸 이내"))
        ),
        *(
            (
                f"접근 가능한데 대기 (결정 수), 적 수도까지 3~4 / 5~8 / 9~15 / 16칸 이상: {name}",
                wait(unit),
            )
            for unit, name in (
                ("ALL", "전체 전투 유닛"),
                ("WARRIOR", "전사"),
                (SIEGE_RANGED, "투석기·트레뷰셋"),
            )
        ),
        *(
            (
                f"적 수도까지 최소 거리 2칸 이하 / 3~4 / 5~8 / 9칸 이상 / 수도 모름 · 미이동: {name}",
                reach(unit),
            )
            for unit, name in (
                ("WARRIOR", "전사"),
                (SIEGE_RANGED, "투석기·트레뷰셋"),
                ("BATTERING_RAM", "망치"),
                ("SIEGE_TOWER", "공성탑"),
            )
        ),
        *(
            (f"{name}, {what}", diag(unit, cell))
            for unit, name in (
                (SIEGE_RANGED, "투석기·트레뷰셋"),
                ("BATTERING_RAM", "망치"),
            )
            for what, cell in siege_unit_rows
        ),
        ("AI 원래 수도 고대 성벽 완성: 비율, 최소 / 중앙 / p90", ai_walls),
        ("외국 유닛 중 도시국가", ff("city_state_share_of_foreign_rows")),
        ("전쟁 중 비전쟁 유닛만 보임", ff("war_only_neutral_units")),
        ("전쟁 중 아는 도시가 모두 비상대", ff("war_only_neutral_cities")),
        ("전쟁 중 상대·비상대 도시 섞임", ff("war_mixed_cities")),
        ("관측으로 구별 불가: 유닛", ff("unresolved_units")),
        ("관측으로 구별 불가: 도시", ff("unresolved_cities")),
        ("비상대 도시 쪽으로만 간 행군", ff("wrong_way_moves")),
        (
            "첫 3생산 최빈",
            lambda s: (
                f"{s['opening']['first_three_builds'] or '—'} "
                f"({s['opening']['first_three_builds_games']}판)"
            ),
        ),
        ("평균 최종 도시 수", lambda s: num(s["opening"]["cities_final_mean"])),
        ("판당 골드 정찰병", lambda s: num(s["opening"]["gold_scouts_per_game"])),
        ("충성도로 잃은 도시", fr("loyalty_cities_lost")),
        (
            "— 점령 비수도 / 점령 수도 / 점령 도시국가 / 직접 건설 / 편입",
            lost(*LOSS_ORIGINS),
        ),
        ("— 주둔 / 무주둔", lost("garrisoned", "ungarrisoned")),
        (
            "— 주둔했으면 유지 / 9칸 안 다른 자국 도시 없음",
            lost("garrison_would_hold", "unsupported"),
        ),
        (
            "— 보유 턴: 중앙값 / 평균",
            lambda s: mid(s["friction"].get("loyalty_lost_turns_held") or {"n": 0}),
        ),
        ("충성도가 내려가는 도시가 있는 턴", fr("loyalty_falling_turn_rate", pct)),
        ("쾌적도 적자 턴", fr("amenity_deficit_turn_rate", pct)),
        ("전쟁 피로 페널티 턴", fr("weariness_turn_rate", pct)),
        (
            "휴전 / 거절",
            lambda s: (
                f"{num(s['friction']['peace_count'])} / "
                f"{num(s['friction']['peace_refusals'])}"
            ),
        ),
        ("주요 문명 도시 공격", fr("city_attacks")),
        ("— 성벽 있는 비수도", fr("walled_noncapital_attacks")),
        ("— 성벽 있는 수도", fr("walled_capital_attacks")),
        ("— 유닛별 횟수와 1타 평균 성벽 피해 (망치·공성탑 지원)", siege(hits)),
        (
            "수도 성벽을 때린 판 / 0까지 허문 판 / 그중 승리",
            siege(
                lambda x: (
                    f"{x['walled_capital_games']} / {x['walls_broken_games']} / "
                    f"{x['walls_broken_wins']}"
                )
            ),
        ),
        *(
            (
                f"판당 {name}: 전사 / 투석기 / 망치 / 트레뷰셋 / 공성탑 / 궁수 / 투석병",
                made(key),
            )
            for key, name in (("produced", "생산"), ("bought", "구매"))
        ),
    ]
    if any("pool" in r for r in reports):
        rows += pool_rows
    first = reports[0]
    head = " | ".join(_label(r) for r in reports)
    lines = [
        *(
            f"- `{_label(r)}`: {r['difficulty']} T{r['horizon']}, {_source(r)}, {r['obs_units_layout']} + {r['obs_cities_layout']}, "
            f"규칙: {_rules(r)}"
            for r in reports
        ),
        "",
        f"| 항목 | {head} |",
        "|---|" + "---:|" * len(reports),
    ]
    for name, cell in rows:
        lines.append(f"| {name} | {' | '.join(cell(r['summary']) for r in reports)} |")
    pairs = [paired(first, r) for r in reports[1:]]
    if any(pairs):
        cells = [
            "—"
            if p is None
            else f"-{p['lost']} / +{p['gained']}, p={p['p']:g}, 완전히 같은 판 {p['identical_games']}"
            for p in pairs
        ]
        lines.append(
            f"| 같은 시드 승패 변화 (첫 열 대비) | 기준 | {' | '.join(cells)} |"
        )
    return "\n".join(lines) + "\n"


def load_report(path: str) -> dict[str, Any]:
    """Read a ``--json-out`` file; ``ValueError`` when it is not a report of this tool."""
    try:
        rep = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ValueError(f"cannot read {path}: {e}") from None
    if not isinstance(rep, dict) or rep.get("schema") != SCHEMA:
        raise ValueError(f"{path} is not a {SCHEMA} report")
    check_public(rep)
    return rep


def main(argv: list[str] | None = None) -> int:
    def rules(text: str) -> list[str]:
        return [x.strip() for x in text.split(",") if x.strip()]

    ap = argparse.ArgumentParser(
        description="Read-only anatomy of T1 -> T120 games (medieval, CONTRACT v0.7)."
    )
    ap.add_argument(
        "--policy", default="conquest", choices=(*POLICIES[::-1], "checkpoint")
    )
    ap.add_argument("--checkpoint", help="rl.ppo .pt file, played greedily")
    ap.add_argument(
        "--label",
        action="append",
        help="column header instead of the checkpoint / policy name; "
        "with --render-from once per file",
    )
    ap.add_argument("--v06-preset", choices=tuple(PRESETS), help="default: b1")
    names = ", ".join(ABLATION_RULES)
    ap.add_argument(
        "--rules-on", type=rules, default=[], help=f"comma list added to it: {names}"
    )
    ap.add_argument(
        "--rules-off", type=rules, default=[], help="comma list removed from it"
    )
    ap.add_argument(
        "--difficulty",
        type=str.lower,
        choices=DIFFICULTY_CHOICES,
        help="default: prince",
    )
    ap.add_argument(
        "--obs-units-columns",
        type=int,
        choices=OBS_UNITS_COLUMNS,
        help="default: 16, or the width of the checkpoint",
    )
    ap.add_argument(
        "--obs-cities-columns",
        type=int,
        choices=OBS_CITIES_COLUMNS,
        help="default: 16, or the width of the checkpoint",
    )
    for name, choices, default in (
        ("units", OBS_UNITS_LAYOUTS, DEFAULT_OBS_UNITS_LAYOUT),
        ("cities", OBS_CITIES_LAYOUTS, DEFAULT_OBS_CITIES_LAYOUT),
    ):
        ap.add_argument(
            f"--obs-{name}-layout",
            type=str.lower,
            choices=choices,
            help=f"default: {default}, or the layout of the checkpoint; "
            "legacy for the baselines of rl.eval_compare",
        )
    ap.add_argument("--seed-start", type=int, help="default: 200000")
    ap.add_argument(
        "--episodes",
        type=int,
        help="default: 32; with --pool-file the first N snapshots, default all",
    )
    ap.add_argument(
        "--pool-file",
        metavar="PATH",
        help="JSONL snapshot pool (rl.relay): start from its states, with their rules, instead of turn 1",
    )
    ap.add_argument(
        "--pool-max-turns",
        type=int,
        metavar="N",
        help=f"with --pool-file: turns to play from each snapshot, default {POOL_MAX_TURNS}",
    )
    ap.add_argument(
        "--jobs", type=int, default=1, choices=range(1, 17), metavar="1..16"
    )
    ap.add_argument("--json-out", help="write the report (parent folders are created)")
    ap.add_argument(
        "--render-from",
        nargs="+",
        metavar="PATH",
        help="print the table of saved reports side by side instead of playing",
    )
    args = ap.parse_args(argv)
    labels = args.label or []
    try:
        if args.pool_file is None and args.pool_max_turns is not None:
            raise ValueError("--pool-max-turns goes with --pool-file")
        if len(labels) > 1 and not args.render_from:
            raise ValueError("one run has one --label")
        common = {
            "policy": args.policy,
            "checkpoint": args.checkpoint,
            "units_columns": args.obs_units_columns,
            "cities_columns": args.obs_cities_columns,
            "jobs": args.jobs,
            "label": labels[0] if labels else None,
            "units_layout": args.obs_units_layout,
            "cities_layout": args.obs_cities_layout,
        }
        # what the snapshots decide in a pool run
        own = {
            "preset": args.v06_preset,
            "difficulty": args.difficulty,
            "seed_start": args.seed_start,
            "rules_on": args.rules_on or None,
            "rules_off": args.rules_off or None,
        }
        own = {k: v for k, v in own.items() if v is not None}
        if args.pool_file is not None:
            if own or args.render_from:
                raise ValueError(
                    "--pool-file: rules, difficulty and seeds come from the snapshots, so no --v06-preset, "
                    "--difficulty, --seed-start, --rules-on, --rules-off (and no --render-from)"
                )
            limit = args.pool_max_turns
            reports = [
                run_pool_anatomy(
                    args.pool_file,
                    pool_max_turns=POOL_MAX_TURNS if limit is None else limit,
                    episodes=args.episodes,
                    **common,
                )
            ]
        elif args.render_from:
            reports = [load_report(p) for p in args.render_from]
            if labels and len(labels) != len(reports):
                raise ValueError("--render-from needs one --label per file")
            for rep, text in zip(reports, labels, strict=False):
                rep["label"] = _checked_label(text)
            _tell_apart(reports, args.render_from)
        else:
            if args.episodes is not None:
                own["episodes"] = args.episodes
            reports = [run_anatomy(**own, **common)]
        if args.json_out and not args.render_from:
            out = Path(args.json_out)
            out.parent.mkdir(parents=True, exist_ok=True)
            text = json.dumps(reports[0], ensure_ascii=False, indent=1, sort_keys=True)
            out.write_text(text + "\n", encoding="utf-8")
        sys.stdout.write(render(reports))
    except ValueError as e:
        ap.error(str(e))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
