"""Game-state container and rule mechanics for the Stage-1 simulator (sim/world.py).

``World`` owns the full (hidden) game state: map arrays, cities, units,
players, barbarian camps and the player's economy. ``sim.env.Civ6EraEnv`` is
the only consumer; it turns this hidden state into CONTRACT v0.1 public
observations and never hands ``World`` objects to the agent.

Player indices: ``0`` = agent (Rome/Trajan), ``1..7`` = AI majors,
``8..19`` = city-states, ``20`` = barbarians (with the STANDARD preset).

Every random draw goes through ``self.rng`` (one PCG64 stream) and every
iteration order is sorted by integer id, so ``(seed, action sequence)``
fully determines the trajectory.

CONTRACT v0.2 (``stage="classical"``, T1~T55) mechanics -- strategic
stockpiles, Rome's LEGION/BATH, unit upgrades, Oligarchy, player-declared war,
manual walled-city strikes, the T30 era judgement, classical historic moments
and Deity AI tier-up -- are all gated on ``self.classical``; with
``stage="ancient"`` the world behaves exactly as in CONTRACT v0.1.1 / S02.

CONTRACT v0.3 / v0.3.1 / v0.3.2 (``stage="medieval"``) rules are gated on
``self.medieval``; v0.3.2 adds ``city["last_damaged_turn"]`` (walls repair after
3 undamaged turns), Under Siege (no city-HP regen) and the escort layer
``self.sup`` (one support unit stacked under one friendly combat unit).
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any

import numpy as np

from sim.hexgrid import DIRS, DISKS, RANGED_OFFSETS, Grid, dist, hex_dist
from sim.mapgen import (
    F_MARSH,
    F_NONE,
    F_RAINFOREST,
    F_WOODS,
    T_COAST,
    T_GRASS,
    T_MOUNTAIN,
    T_OCEAN,
    T_PLAINS,
    generate_map,
)
from sim.rules import (
    UNIT_CLASS_BUILDER,
    UNIT_CLASS_CAVALRY,
    UNIT_CLASS_MELEE,
    UNIT_CLASS_SCOUT,
    Rules,
)

PLAYER = 0
_EMPTY: dict[int, dict[str, Any]] = {}
# remembered owner on visible tiles: tile_owner -1 -> 0 (none), 0 -> 1 (player), other -> -1 (foreign)
_MEM_OWNER_LUT = np.array([0, 1] + [-1] * 62, dtype=np.int8)
_RING_ORDER: dict[int, list[tuple[int, int]]] = {}


def _outer_ring_order(radius: int) -> list[tuple[int, int]]:
    """Offsets at hex distance 2..radius sorted by (distance, dr, dc) (memoised, S08)."""
    ring = _RING_ORDER.get(radius)
    if ring is None:
        off = DISKS[radius]
        ring = [
            (dr, dc)
            for _, dr, dc in sorted(
                (hex_dist(int(dr), int(dc)), int(dr), int(dc))
                for dr, dc in off
                if hex_dist(int(dr), int(dc)) > 1
            )
        ]
        _RING_ORDER[radius] = ring
    return ring


_GRIDS: dict[tuple[int, int], Grid] = {}


def _grid(width: int, height: int) -> Grid:
    """S08: map geometry is static -- share one Grid (and its disk cache) per map size."""
    g = _GRIDS.get((width, height))
    if g is None:
        g = _GRIDS[(width, height)] = Grid(width, height)
    return g


NEVER_DAMAGED = -99  # CONTRACT v0.3.2: city["last_damaged_turn"] of a city never hit

# move_kind() results
MK_ILLEGAL = 0
MK_MOVE = 1
MK_ATTACK_UNIT = 2
MK_ATTACK_CITY = 3
MK_CAPTURE_CITY = 4
MK_CAPTURE_CIV = 5

IMP_NONE, IMP_FARM, IMP_MINE, IMP_PASTURE, IMP_CAMP, IMP_QUARRY, IMP_PLANTATION = range(
    7
)

# CONTRACT v0.2 player-economy keys (defaults also back-fill pre-S03 snapshots)
P_DEFAULTS_V02: dict[str, Any] = {
    "iron": 0.0,
    "horses": 0.0,
    "era": 0,  # 0 ancient, 1 classical
    "age": 0,  # -1 dark, 0 normal, +1 golden (judged at the end of T30)
    "gov_tier": 0,  # 0 chiefdom (or none), 1 oligarchy
    "ancient_era_score": 0,
    "captured_ai_capitals": 0,
    "wars_declared": 0,
    "legions_trained": 0,
    "declared_turn": -1,
    "firsts": [],
}

# CONTRACT v0.3 keys (stage="medieval" only; back-filled when restoring older medieval snapshots)
P_DEFAULTS_V03: dict[str, Any] = {
    "classical_era_score": 0,  # era score gained T31~T55, judged at the end of T55
}


class World:
    """Hidden full game state + mechanics."""

    # ------------------------------------------------------------------ setup
    def __init__(
        self,
        rules: Rules,
        max_turns: int,
        *,
        ai_noncapital_walls: bool = False,
        continue_after_capital: bool = False,
        track_yield_gap: bool = False,
        conquest_edge_fixes: bool = False,
        rome_capture_effects: bool = False,
        peace_treaty: bool = False,
        loyalty: bool = False,
        amenities: bool = False,
        war_weariness: bool = False,
        ai_capital_walls: bool = False,
        siege_no_move_and_fire: bool = False,
        ai_capital_wall_overflow_cap: bool = False,
    ) -> None:
        self.r = rules
        # ---- S44 (S43 v0.6a) opt-in rules: everything below is off by default (bit-identical pre-S44 game) ----
        self.ai_noncapital_walls = bool(ai_noncapital_walls)
        self.continue_after_capital = bool(continue_after_capital)
        self.track_yield_gap = bool(track_yield_gap)
        # ---- S47 (S45 §5.1 b1) opt-in rules, off by default as well ----
        self.conquest_edge_fixes = bool(conquest_edge_fixes)
        self.rome_capture_effects = bool(rome_capture_effects)
        # ---- S48 (S45 §5.1 b2) opt-in rule, off by default as well ----
        self.peace_treaty = bool(peace_treaty)
        # ---- S49 (S45 §5.1 b3) opt-in rule, off by default as well ----
        self.loyalty = bool(loyalty)
        # ---- S50 (S45 §5.1 b4) opt-in rule, off by default as well; derived from the state, no state keys ----
        self.amenities = bool(amenities)
        # ---- S51 (S45 §5.1 b5) opt-in rule, off by default as well; needs ``amenities`` ----
        self.war_weariness = bool(war_weariness)
        # ---- S62 (CONTRACT v0.7 §6) opt-in rule, off by default as well; only sets ``_ai_cls_walls`` below ----
        self.ai_capital_walls = bool(ai_capital_walls)
        # ---- S66 (CONTRACT v0.7 §7) opt-in rule, off by default as well; only read by ``ranged_targets`` ----
        self.siege_no_move_and_fire = bool(siege_no_move_and_fire)
        # ---- S69 (CONTRACT v0.7 §9) opt-in rule, off by default as well; only read by ``_ai_turn`` ----
        self.ai_capital_wall_overflow_cap = bool(ai_capital_wall_overflow_cap)
        self._loy_cache: tuple[Any, ...] | None = (
            None  # derived pressure table, see _loyalty_pressure
        )
        # eliminations go through _check_elimination and stay hidden in the fog (loyalty eliminates civs as well)
        self.fog_defeat = self.conquest_edge_fixes or self.loyalty
        # S44 / S47 / S48 / S49 (FoW): foreign cities are shown from memory alone, a razing or a change of owner out
        # of sight is not revealed
        self.fog_city_memory = (
            self.continue_after_capital
            or self.conquest_edge_fixes
            or self.peace_treaty
            or self.loyalty
        )
        # hidden running yield totals of the majors since t0 (terminal reward only, never in obs / info)
        self.yield_gap: dict[str, Any] | None = None
        pre = rules.map_preset
        self.grid = _grid(int(pre["width"]), int(pre["height"]))
        self.max_turns = int(max_turns)
        self.n_major = int(pre["major_civs"])
        self.n_cs = int(pre["city_states"])
        self.BARB = self.n_major + self.n_cs
        self.n_players = self.BARB + 1
        c = rules.const
        self.C = c
        items = rules.items
        # compact per-item tables for hot paths
        self.it_class = [
            int(it.get("unit_class", -1)) if it["kind"] in ("unit", "trader") else -1
            for it in items
        ]
        self.it_combat = [int(it.get("combat", 0)) for it in items]
        self.it_ranged = [int(it.get("ranged", 0)) for it in items]
        self.it_range = [int(it.get("range", 0)) for it in items]
        self.it_moves = [int(it.get("moves", 0)) for it in items]
        self.it_military = [bool(it.get("military", False)) for it in items]
        self.it_maint = [float(it.get("maintenance", 0)) for it in items]
        self.SCOUT = rules.item_by_key["SCOUT"]
        self.WARRIOR = rules.item_by_key["WARRIOR"]
        self.SLINGER = rules.item_by_key["SLINGER"]
        self.SETTLER = rules.item_by_key["SETTLER"]
        self.BUILDER = rules.item_by_key["BUILDER"]
        self.TRADER = rules.item_by_key["TRADER"]
        self.ARCHER = rules.item_by_key["ARCHER"]
        self.WALLS = rules.item_by_key["ANCIENT_WALLS"]
        # ---- CONTRACT v0.2 (stage="classical") ----
        self.stage = rules.stage
        # stage='medieval' runs every classical rule plus the CONTRACT v0.3 medieval layer
        self.classical = rules.stage in ("classical", "medieval")
        self.medieval = rules.stage == "medieval"
        self.LEGION = rules.item_by_key.get("LEGION", -1)
        self.BATH = rules.item_by_key.get("BATH", -1)
        self.it_chop_charges = [
            bool(it.get("chop_with_charges", False)) for it in items
        ]
        self.it_strategic = [dict(it.get("strategic_cost", {})) for it in items]
        self.it_bombard = [
            bool(it.get("bombard", False)) for it in items
        ]  # CONTRACT v0.3.1 (medieval only)
        # CONTRACT v0.3.2 (medieval only): support units (BATTERING_RAM, SIEGE_TOWER) may share a tile with one
        # friendly combat unit (escort stacking)
        self.it_support = [bool(it.get("support", False)) for it in items]
        # CITY_PRODUCE slot -> replacement chain for the player, highest tier first:
        # [(item, unlocking tech, required building or None), ...]
        # (classical: Rome's LEGION/BATH; medieval adds MAN_AT_ARMS, CROSSBOWMAN, KNIGHT, SIEGE_TOWER, MEDIEVAL_WALLS)
        self.slot_chain: dict[int, list[tuple[int, int, str | None]]] = {}
        for i, it in enumerate(items):
            if it.get("replaces_slot") is not None:
                self.slot_chain.setdefault(int(it["replaces_slot"]), []).insert(
                    0,
                    (
                        i,
                        rules.tech_by_key[it["prereq_tech"]],
                        it.get("requires_building"),
                    ),
                )
        paths = dict(rules.upgrades.get("paths", {}))
        if rules.stage == "medieval":
            paths.update(
                {
                    k: v
                    for k, v in rules.upgrades.get("medieval_paths", {}).items()
                    if not k.startswith("_")
                }
            )
        self.upgrade_paths: dict[int, tuple[int, int]] = {
            rules.item_by_key[k]: (
                rules.item_by_key[v["to"]],
                rules.tech_by_key[v["tech"]],
            )
            for k, v in paths.items()
        }
        stage_cfg = c.get("stages", {}).get(self.stage, {})
        self.ancient_end_turn = int(stage_cfg.get("ancient_end_turn", 10**9))
        self.oligarchy = rules.governments.get("OLIGARCHY", {})
        self.res_by_key = {res["key"]: res["id"] for res in rules.resources}
        # ---- CONTRACT v0.3 (S05, stage='medieval') ----
        self.classical_end_turn = int(stage_cfg.get("classical_end_turn", 10**9))
        self.TOWER = rules.item_by_key.get("SIEGE_TOWER", -1)
        self.MAN_AT_ARMS = rules.item_by_key.get("MAN_AT_ARMS", -1)
        self.CROSSBOWMAN = rules.item_by_key.get("CROSSBOWMAN", -1)
        self.KNIGHT = rules.item_by_key.get("KNIGHT", -1)
        # SELECT_TECH slot -> tier-2 tech index (selected once the slot's tier-1 tech is done)
        self.tier2_by_slot: dict[int, int] = {
            int(t["slot"]): i
            for i, t in enumerate(rules.techs)
            if int(t.get("tier", 1)) == 2
        }
        self.mine_bonus_tech = next(
            (
                i
                for i, t in enumerate(rules.techs)
                if t.get("effect", {}).get("mine_production")
            ),
            -1,
        )
        ab_m = c["ai_behaviour"].get("medieval", {}) if self.medieval else {}
        self.ai_med = ab_m
        self.ai_med_slots: dict[int, int] = {
            int(k): rules.item_by_key[v] for k, v in ab_m.get("slot_items", {}).items()
        }
        # ---- CONTRACT v0.2.1 (S04) ----
        self.RAM = rules.item_by_key.get("BATTERING_RAM", -1)
        self.wall_dmg = dict(c["city"].get("wall_damage", {})) if self.classical else {}
        era_c = c["era"]
        thr = era_c.get("stage_thresholds", {}).get(self.stage, {})
        self.golden_threshold = int(
            thr.get("golden_threshold", era_c["golden_threshold"])
        )
        self.dark_threshold = int(thr.get("dark_threshold", era_c["dark_threshold"]))
        t = c["terrain"]
        f = c["features"]
        self.passable = np.asarray(
            t["passable_land"] + [False], dtype=bool
        )  # index -1 -> False
        self.feat_def = list(f["defense"])
        self.feat_move = list(f["extra_move_cost"])
        self.res_class = {res["id"]: res["class"] for res in rules.resources}
        self.res_imp = {
            res["id"]: rules.improvement_by_key[res["improvement"]]
            for res in rules.resources
        }
        self.res_reveal = {res["id"]: res.get("reveal_tech") for res in rules.resources}
        imp = c["improvements"]
        self.imp_tech = [
            None if k is None else rules.tech_by_key[k] for k in imp["required_tech"]
        ]
        self.unit_vision = int(c["vision"]["unit_radius"])
        # S09: building key -> (food, production, science, culture, faith) yields, ``.get(key, 0)`` semantics
        self._bld_yields: dict[str, tuple[Any, ...]] = {}
        for key, idx in rules.item_by_key.items():
            ys = rules.items[idx].get("yields", {})
            self._bld_yields[key] = (
                ys.get("food", 0),
                ys.get("production", 0),
                ys.get("science", 0),
                ys.get("culture", 0),
                ys.get("faith", 0),
            )
        self.city_vision = int(c["vision"]["city_radius"])
        self.speed = rules.speed
        self.diff = rules.diff
        # S11 difficulty switches for the abstracted Deity-economy AI rules (all True on DEITY = pre-S11 behaviour)
        self._ai_cls_walls = self.ai_capital_walls or bool(
            self.diff.get("ai_classical_capital_walls", True)
        )
        self._ai_med_walls = bool(self.diff.get("ai_medieval_capital_walls", True))
        self._ai_med_upgrades = bool(self.diff.get("ai_medieval_free_upgrades", True))
        ncw = c["ai_behaviour"].get(
            "noncapital_walls", {}
        )  # S44: difficulty -> unlock turn (None = never)
        self._ai_nc_walls_turn = ncw.get("ancient_walls_turn", {}).get(rules.difficulty)
        self._ai_nc_med_walls_turn = ncw.get("medieval_walls_turn", {}).get(
            rules.difficulty
        )
        self.combat = c["combat"]
        self.pantheon_threshold = float(c["pantheon_faith_threshold_online"])
        self._onmap_u8 = self.grid.onmap.astype(np.uint8)
        self._onmap_rows = (
            self.grid.onmap_rows
        )  # S10: read-only map mask as nested lists (static)
        self._pyield_cache = None

    # ---------------------------------------------------------------- new game
    def new_game(self, seed: int) -> None:
        self.rng = np.random.Generator(np.random.PCG64(int(seed)))
        self.seed = int(seed)
        g = self.grid
        m = generate_map(g, self.r, self.rng)
        shape = g.shape
        self.terrain = m["terrain"]
        self.hills = m["hills"]
        self.feature = m["feature"]
        self.river = m["river"]
        self.resource = m["resource"]
        self.village = m["village"]
        self.improvement = np.zeros(shape, dtype=np.int8)
        self.road = np.zeros(shape, dtype=np.uint8)
        self.tile_city = np.full(shape, -1, dtype=np.int32)
        self.tile_owner = np.full(shape, -1, dtype=np.int16)
        self.city_at = np.full(shape, -1, dtype=np.int32)
        self.camp = np.full(shape, -1, dtype=np.int32)
        self.mil = np.full(shape, -1, dtype=np.int32)
        self.civ = np.full(shape, -1, dtype=np.int32)
        # CONTRACT v0.3.2 escort layer (medieval only): an escorted support unit lives here while its escort
        # (a friendly combat unit) holds ``mil``; a lone support unit sits in ``mil`` as before.
        self.sup = np.full(shape, -1, dtype=np.int32)
        # player (agent) knowledge
        self.explored = np.zeros(shape, dtype=np.uint8)
        self.visible = np.zeros(shape, dtype=np.uint8)
        self.mem_owner = np.zeros(shape, dtype=np.int8)
        self.mem_village = np.zeros(shape, dtype=np.uint8)
        self.mem_camp = np.zeros(shape, dtype=np.uint8)

        self.turn = 1
        self.units: dict[int, dict[str, Any]] = {}
        self._init_caches()
        self.cities: dict[int, dict[str, Any]] = {}
        self.camps: dict[int, dict[str, Any]] = {}
        self.next_uid = 0
        self.next_cid = 0
        self.next_camp = 0
        self.known_cities: dict[int, dict[str, Any]] = {}
        self._pyield_cache = None
        self.settle_block = np.zeros(shape, dtype=np.int16)

        self.players: list[dict[str, Any]] = []
        starts = m["starts_major"] + m["starts_cs"]
        ab = self.r.const["ai_behaviour"]
        for pid in range(self.n_players):
            if pid == PLAYER:
                kind = "player"
            elif pid < self.n_major:
                kind = "major"
            elif pid < self.BARB:
                kind = "cs"
            else:
                kind = "barb"
            st = list(starts[pid]) if pid < len(starts) else [-1, -1]
            self.players.append(
                {
                    "pid": pid,
                    "kind": kind,
                    "alive": kind == "barb" or pid < len(starts),
                    "start": st,
                    "met": False,
                    "at_war": False,
                    "capital": -1,
                    "cities_founded": 0,
                    "settlers_trained": 0,
                    "builders_trained": 0,
                    "pantheon_turn": int(
                        self.rng.integers(
                            int(ab["pantheon_pick_turn_min"]),
                            int(ab["pantheon_pick_turn_max"]) + 1,
                        )
                    ),
                    "pantheon_done": False,
                    "best_melee": 0,
                }
            )

        # player economy & research
        nt, nc = len(self.r.techs), len(self.r.civics)
        self.p = {
            "gold": float(self.r.const["player"]["start_gold"]),
            "faith": 0.0,
            "era_score": 0,
            "tech_prog": [0.0] * nt,
            "tech_done": [False] * nt,
            "tech_boost": [False] * nt,
            "civic_prog": [0.0] * nc,
            "civic_done": [False] * nc,
            "civic_boost": [False] * nc,
            "cur_tech": -1,
            "cur_civic": -1,
            "sci_overflow": 0.0,
            "cul_overflow": 0.0,
            "government": False,
            "policies": [False] * 8,
            "policy_window": False,
            "policy_toggles": 0,
            "pantheon": -1,
            "pantheons_taken": [False] * 6,
            "trade_routes": 0,
            "events": {},
            "moments": {},
            "first_district": False,
            # metrics
            "cum_science": 0.0,
            "cum_culture": 0.0,
            "cum_production": 0.0,
            "cum_gold": 0.0,
            "units_lost": 0,
            "enemies_killed": 0,
            "camps_cleared": 0,
            "captured_cities": 0,
            "chops": 0,
            "invest_total": 0.0,
            "invest_military": 0.0,
            "capital_lost": False,
            "had_capital": False,
        }
        for k, v in P_DEFAULTS_V02.items():
            self.p[k] = list(v) if isinstance(v, list) else v
        if self.medieval:
            for k, v in P_DEFAULTS_V03.items():
                self.p[k] = v
        if (
            self.conquest_edge_fixes
        ):  # S47: state keys of the option, absent (no trace) when it is off
            self.p[
                "capture_moment_cities"
            ] = []  # city ids whose capture already paid its era score
        if self.fog_defeat:
            for pl in self.players[1 : self.BARB]:
                pl["defeat_known"] = not pl["alive"]  # public side of ``alive``
        if self.peace_treaty:  # S48: likewise state keys of the option only
            self.p.update(peace_count=0, peace_refusals=0, war_turns=0)
            for pl in self.players[1 : self.n_major]:
                # turn of the last declaration / first turn a war / a proposal is possible again
                pl.update(war_since=-1, truce_until=0, peace_retry=0)
        if self.loyalty:  # S49: metrics of the option only
            self.p.update(loyalty_cities_lost=0, loyalty_cities_gained=0)
        if (
            self.war_weariness
        ):  # S51: points per major civ / a combat with a major this turn
            self.p.update(
                weary_combat=False, weary_at=None
            )  # S52: weary_at = [r, c] attacked in the latest one
            for pl in self.players[1 : self.n_major]:
                pl["weariness"] = 0
        self._recompute_tile_yields()

        # ---- spawn starting units ----
        start_units = [
            self.r.item_by_key[k] for k in self.r.const["player"]["start_units"]
        ]
        pr, pc = self.players[PLAYER]["start"]
        for ut in start_units:
            self.spawn_unit(PLAYER, ut, pr, pc, near=True, radius=3)
        d = self.diff
        for pid in range(1, self.n_major):
            if not self.players[pid]["alive"]:
                continue
            r0, c0 = self.players[pid]["start"]
            # Deity AI: settles capital on T1 with its initial settler
            self.found_city(pid, r0, c0)
            for _ in range(int(d["ai_start_warriors"])):
                self.spawn_unit(pid, self.WARRIOR, r0, c0, near=True, radius=3)
            for _ in range(int(d["ai_start_builders"])):
                self.spawn_unit(pid, self.BUILDER, r0, c0, near=True, radius=3)
        for pid in range(self.n_major, self.BARB):
            if not self.players[pid]["alive"]:
                continue
            r0, c0 = self.players[pid]["start"]
            cid = self.found_city(pid, r0, c0)
            if d.get("city_state_ancient_walls") and cid >= 0:
                self._add_walls(self.cities[cid])
            self.spawn_unit(pid, self.WARRIOR, r0, c0, near=True)

        # ---- barbarian camps ----
        for _ in range(int(self.r.const["barbarians"]["initial_camps"])):
            self._spawn_camp(initial=True)

        if self.track_yield_gap:
            self.start_yield_gap()
        self.refresh_vision()

    # ============================================================ tile yields
    def _recompute_tile_yields(self) -> None:
        c = self.C
        t = c["terrain"]
        f = c["features"]
        imp = c["improvements"]
        nres = len(self.r.resources)
        rf = np.zeros(nres + 1, np.float32)
        rp = np.zeros(nres + 1, np.float32)
        rg = np.zeros(nres + 1, np.float32)
        rs = np.zeros(nres + 1, np.float32)
        for res in self.r.resources:
            rev = res.get("reveal_tech")
            if rev is not None and not self.p["tech_done"][self.r.tech_by_key[rev]]:
                continue
            i = res["id"]
            rf[i], rp[i], rg[i], rs[i] = (
                res["food"],
                res["production"],
                res["gold"],
                res["science"],
            )
        tf = np.asarray(t["food"] + [0], np.float32)
        tp = np.asarray(t["production"] + [0], np.float32)
        tg = np.asarray(t["gold"] + [0], np.float32)
        ff = np.asarray(f["food"], np.float32)
        fp = np.asarray(f["production"], np.float32)
        imf = np.asarray(imp["food"], np.float32)
        imp_ = np.asarray(imp["production"], np.float32)
        img = np.asarray(imp["gold"], np.float32)
        hp = float(t["hills_production"])
        ter, feat, res_, im = (
            self.terrain,
            self.feature,
            self.resource,
            self.improvement,
        )
        self.y_food = tf[ter] + ff[feat] + rf[res_] + imf[im]
        self.y_prod = (
            tp[ter]
            + fp[feat]
            + rp[res_]
            + imp_[im]
            + self.hills.astype(np.float32) * hp
        )
        self.y_gold = tg[ter] + rg[res_] + img[im]
        self.y_sci = rs[res_].copy()
        # visible resource class for observation (strategic only once revealed)
        cls = np.zeros(nres + 1, np.int8)
        for res in self.r.resources:
            rev = res.get("reveal_tech")
            if rev is not None and not self.p["tech_done"][self.r.tech_by_key[rev]]:
                continue
            cls[res["id"]] = {"bonus": 1, "luxury": 2, "strategic": 3}[res["class"]]
        self.res_vis_class = cls[res_]
        self.yields_dirty = True
        self._yver += 1
        # S08: lookup tables of this tech state, for the per-tile refresh below
        self._ylut = (tf, tp, tg, ff, fp, rf, rp, rg, rs, imf, imp_, img, hp, cls)
        self._ytiles_dirty: set[tuple[int, int]] = set()

    def _tile_changed(self, r: int, c: int) -> None:
        """A tile's terrain/feature/resource/improvement changed (yields refreshed at the next recompute)."""
        self._ytiles_dirty.add((r, c))

    def _refresh_tile_yields(self) -> None:
        """S08: same values as ``_recompute_tile_yields`` when only the tiles marked by ``_tile_changed``
        differ since the last full recompute (no tech state change): element-wise float32 arithmetic in the
        same operation order."""
        tf, tp, tg, ff, fp, rf, rp, rg, rs, imf, imp_, img, hp, cls = self._ylut
        for r, c in sorted(self._ytiles_dirty):
            ter, feat, res_, im = (
                self.terrain[r, c],
                self.feature[r, c],
                self.resource[r, c],
                self.improvement[r, c],
            )
            self.y_food[r, c] = tf[ter] + ff[feat] + rf[res_] + imf[im]
            self.y_prod[r, c] = (
                tp[ter]
                + fp[feat]
                + rp[res_]
                + imp_[im]
                + np.float32(self.hills[r, c]) * hp
            )
            self.y_gold[r, c] = tg[ter] + rg[res_] + img[im]
            self.y_sci[r, c] = rs[res_]
            self.res_vis_class[r, c] = cls[res_]
            owner_city = int(self.tile_city[r, c])
            if (
                owner_city >= 0
            ):  # only that city's worked-tile memo depends on this tile
                self._ycity_ver[owner_city] = self._ycity_ver.get(owner_city, 0) + 1
        self._ytiles_dirty = set()
        self.yields_dirty = True

    # ================================================================ helpers
    def is_major(self, pid: int) -> bool:
        return 0 <= pid < self.n_major

    def hostile(self, a: int, b: int) -> bool:
        if a == b:
            return False
        if a == self.BARB or b == self.BARB:
            return True
        if a == PLAYER:
            return bool(self.players[b]["at_war"])
        if b == PLAYER:
            return bool(self.players[a]["at_war"])
        return False

    def _can_step(self, u: dict[str, Any], nr: int, nc: int) -> bool:
        """S10: ``move_kind(u, nr, nc) == MK_MOVE`` without the attack / capture classification.

        Same checks in the same order as ``move_kind``; every branch where ``move_kind`` would return anything
        but MK_MOVE returns False here (both functions are side-effect free).
        """
        if not self._onmap_rows[nr][nc] or not self.passable.item(
            self.terrain.item(nr, nc)
        ):
            return False
        ut = u["type"]
        mp = u["mp"]
        if mp <= 0:
            return False
        if mp < self.it_moves[ut]:
            if self.road.item(nr, nc):
                cost = 1
            else:
                cost = (
                    1
                    + self.hills.item(nr, nc)
                    + self.feat_move[self.feature.item(nr, nc)]
                )
            if mp < cost:
                return False
        owner = u["owner"]
        ca = self.city_at.item(nr, nc)
        if ca >= 0 and self.cities[ca]["owner"] != owner:
            return False
        mid = self.mil.item(nr, nc)
        if mid >= 0 and self.units[mid]["owner"] != owner:
            return False
        cvid = self.civ.item(nr, nc)
        if cvid >= 0 and self.units[cvid]["owner"] != owner:
            return False
        mil_unit = self.it_military[ut]
        if mil_unit:
            if mid >= 0 and not (self.medieval and self.can_stack(ut, owner, nr, nc)):
                return False
        elif cvid >= 0:
            return False
        to = self.tile_owner.item(nr, nc)
        if (
            to >= 0
            and to != owner
            and owner != self.BARB
            and self.is_major(to)
            and self.is_major(owner)
            and not self.hostile(owner, to)
        ):
            return False
        return mil_unit or owner == self.BARB or self.camp.item(nr, nc) < 0

    def move_cost(self, r: int, c: int) -> int:
        if self.road.item(r, c):
            return 1
        return 1 + self.hills.item(r, c) + self.feat_move[self.feature.item(r, c)]

    def is_military(self, u: dict[str, Any]) -> bool:
        return self.it_military[u["type"]]

    def owner_alive_cities(self, pid: int) -> list[int]:
        cache = self._city_owner_cache
        if cache is None:
            cache = {}
            for cid in sorted(self.cities):
                cache.setdefault(self.cities[cid]["owner"], []).append(cid)
            self._city_owner_cache = cache
        return list(cache.get(pid, ()))

    def owner_units(self, pid: int) -> list[int]:
        return sorted(self.uidx.get(pid, ()))

    def units_of(self, pid: int) -> dict[int, dict[str, Any]]:
        """Units of ``pid`` in ascending uid order (the same order as filtering ``self.units``). Read-only."""
        return self.uidx.get(pid, _EMPTY)

    def _init_caches(self) -> None:
        """S08 derived-state caches (never part of a snapshot or of ``state_hash``)."""
        # per-owner unit index (uid -> unit, ascending uid like ``self.units``) and per-owner city list
        self.uidx: dict[int, dict[int, dict[str, Any]]] = {}
        self._city_owner_cache: dict[int, list[int]] | None = None
        # city id -> version, bumped whenever one of the city's tile_city entries changes (work-tile cache key)
        self._tc_ver: dict[int, int] = {}
        self._work_cache: dict[int, tuple[int, np.ndarray, np.ndarray]] = {}
        self._wsum_cache: dict[int, tuple[Any, ...]] = {}
        self._yver = 0  # bumped by every full tile-yield recompute
        self._ycity_ver: dict[
            int, int
        ] = {}  # bumped when a city's own tile yields are refreshed
        self._ytiles_dirty: set[tuple[int, int]] = set()
        self._coastal: dict[tuple[int, int], bool] = {}
        self._nearest_camp_memo: dict[tuple[int, int, int], tuple[int, int] | None] = {}
        self._vis_fp: dict[tuple[int, int, int], np.ndarray] = (
            self.grid.__dict__.setdefault("_vis_fp", {})
        )
        # S09: last union of the player's vision disks, keyed by (radii, unit positions, city positions)
        self._vis_base_key: tuple[Any, ...] | None = None
        self._vis_base: np.ndarray | None = None
        self._vis_idx_src: np.ndarray | None = (
            None  # the ``visible`` array ``_vis_idx`` was computed from
        )
        self._vis_idx: np.ndarray | None = None
        # S10: vision-input version (bumped by every internal write to tile_owner / village / camp / mil / civ /
        # sup / city_at) and the state of the last full refresh, for the refresh skip
        self._vin = 0
        self._vis_last: tuple[Any, ...] | None = None
        self._ayield_cache: dict[
            int, tuple[tuple[Any, ...], dict[str, float]]
        ] = {}  # S10: non-player cities
        # S50: (rows, cols, resource ids, connecting improvements) of the luxury tiles; luxuries never leave the map
        self._lux_tiles: tuple[np.ndarray, ...] | None = None

    def reindex(self) -> None:
        """Rebuild the S08 caches after ``units`` / ``cities`` / arrays were replaced (snapshot restore)."""
        self._init_caches()
        for uid in sorted(self.units):
            u = self.units[uid]
            self.uidx.setdefault(u["owner"], {})[uid] = u

    # ================================================================= units
    def _free_tile_for(
        self, owner: int, ut: int, r: int, c: int, radius: int = 1
    ) -> tuple[int, int] | None:
        mil = self.it_military[ut]
        cand = [(r, c)] + [(r + dr, c + dc) for dr, dc in DIRS]
        if radius > 1:
            cand += [(r + dr, c + dc) for dr, dc in _outer_ring_order(radius)]
        for nr, nc in cand:
            if not (0 <= nr < self.grid.rows and 0 <= nc < self.grid.cols):
                continue
            if (
                not self.grid.in_bounds(nr, nc)
                or not self.passable[self.terrain[nr, nc]]
            ):
                continue
            if self.camp[nr, nc] >= 0 and owner != self.BARB:
                continue
            ca = self.city_at[nr, nc]
            if ca >= 0 and self.cities[ca]["owner"] != owner:
                continue
            mid, cid = self.mil[nr, nc], self.civ[nr, nc]
            if mid >= 0 and self.units[mid]["owner"] != owner:
                continue
            if cid >= 0 and self.units[cid]["owner"] != owner:
                continue
            if (
                mil
                and mid >= 0
                and not (self.medieval and self.can_stack(ut, owner, nr, nc))
            ):
                continue
            if not mil and cid >= 0:
                continue
            return nr, nc
        return None

    def is_combat(self, ut: int) -> bool:
        """Combat unit (melee/ranged/cavalry/siege): military with strength and not a support unit."""
        return (
            self.it_military[ut]
            and not self.it_support[ut]
            and (self.it_combat[ut] > 0 or self.it_ranged[ut] > 0)
        )

    def can_stack(self, ut: int, owner: int, r: int, c: int) -> bool:
        """CONTRACT v0.3.2 (medieval): may a unit of type ``ut`` join the friendly military unit on (r, c)?

        Exactly one support unit + one combat unit per tile: never two support or two combat units.
        """
        mid = int(self.mil[r, c])
        if mid < 0 or self.sup[r, c] >= 0:
            return False
        other = self.units[mid]
        if other["owner"] != owner:
            return False
        if self.it_support[ut]:
            return self.is_combat(other["type"])
        return self.is_combat(ut) and self.it_support[other["type"]]

    def _occupy(self, u: dict[str, Any], r: int, c: int) -> None:
        uid = u["id"]
        self._vin += 1  # S10: occupancy is a vision input (meet scan)
        if not self.it_military[u["type"]]:
            self.civ[r, c] = uid
            return
        mid = self.mil.item(r, c)
        if self.medieval and mid >= 0 and mid != uid:
            if self.it_support[u["type"]]:
                self.sup[r, c] = uid  # escorted by the combat unit already there
            else:
                self.sup[r, c] = mid  # the lone support unit becomes escorted
                self.mil[r, c] = uid
            return
        self.mil[r, c] = uid

    def _vacate(self, uid: int, r: int, c: int) -> None:
        self._vin += 1  # S10: occupancy is a vision input (meet scan)
        sup, mil = self.sup, self.mil
        if sup.item(r, c) == uid:
            sup[r, c] = -1
        if mil.item(r, c) == uid:
            mil[r, c] = -1
            if (
                sup.item(r, c) >= 0
            ):  # escort left/died: the support unit is alone (and attackable) again
                mil[r, c] = sup[r, c]
                sup[r, c] = -1
        if self.civ.item(r, c) == uid:
            self.civ[r, c] = -1

    def spawn_unit(
        self,
        owner: int,
        ut: int,
        r: int,
        c: int,
        near: bool = True,
        role: str = "",
        radius: int = 1,
    ) -> int:
        pos = self._free_tile_for(owner, ut, r, c, radius) if near else (r, c)
        if pos is None:
            return -1
        uid = self.next_uid
        self.next_uid += 1
        it = self.r.items[ut]
        u = {
            "id": uid,
            "owner": owner,
            "type": ut,
            "r": pos[0],
            "c": pos[1],
            "hp": 100,
            "mp": self.it_moves[ut],
            "xp": 0,
            "lvl": 0,
            "charges": int(it.get("charges", 0)),
            "fort": False,
            "acted": False,
            "attacked": False,
            "done": False,
            "role": role,
            "tr": -1,
            "tc": -1,
            "home": -1,
            "stuck": 0,
        }
        self.units[uid] = u
        self.uidx.setdefault(owner, {})[uid] = u
        if self.it_class[ut] in (UNIT_CLASS_MELEE, UNIT_CLASS_CAVALRY):
            pl = self.players[owner]
            pl["best_melee"] = max(int(pl.get("best_melee", 0)), self.it_combat[ut])
        self._occupy(u, pos[0], pos[1])
        if owner == PLAYER:
            self.yields_dirty = True
            self._pop_village(u)
        return uid

    def remove_unit(self, uid: int) -> None:
        u = self.units.pop(uid)
        del self.uidx[u["owner"]][uid]
        if u["owner"] == PLAYER:
            self.yields_dirty = True
        self._vacate(uid, u["r"], u["c"])

    def _place(self, u: dict[str, Any], r: int, c: int) -> None:
        self._vacate(u["id"], u["r"], u["c"])
        u["r"], u["c"] = r, c
        self._occupy(u, r, c)

    def move_kind(self, u: dict[str, Any], nr: int, nc: int) -> int:
        """Classify moving unit ``u`` onto (nr, nc) under the game rules."""
        # S09: ndarray.item() scalar reads (plain Python int / bool, same values as int(arr[r, c]))
        if not self._onmap_rows[nr][nc] or not self.passable.item(
            self.terrain.item(nr, nc)
        ):
            return MK_ILLEGAL
        ut = u["type"]
        mp = u["mp"]
        if mp <= 0:
            return MK_ILLEGAL
        if (
            mp < self.it_moves[ut]
        ):  # S08: the move cost only matters below full movement points
            if self.road.item(nr, nc):
                cost = 1
            else:
                cost = (
                    1
                    + self.hills.item(nr, nc)
                    + self.feat_move[self.feature.item(nr, nc)]
                )
            if mp < cost:
                return MK_ILLEGAL
        owner = u["owner"]
        mil_unit = self.it_military[ut]
        ca = self.city_at.item(nr, nc)
        mid = self.mil.item(nr, nc)
        if ca >= 0 and self.cities[ca]["owner"] != owner:
            city = self.cities[ca]
            can_melee = mil_unit and self.it_combat[ut] > 0 and self.it_ranged[ut] == 0
            if not self.hostile(owner, city["owner"]) or not can_melee:
                return MK_ILLEGAL
            if u["attacked"]:
                return MK_ILLEGAL
            if city["hp"] <= 0 and self.it_class[ut] in (
                UNIT_CLASS_MELEE,
                UNIT_CLASS_CAVALRY,
            ):
                return MK_CAPTURE_CITY
            return MK_ATTACK_CITY
        if mid >= 0 and self.units[mid]["owner"] != owner:
            can_melee = mil_unit and self.it_combat[ut] > 0 and self.it_ranged[ut] == 0
            if (
                can_melee
                and not u["attacked"]
                and self.hostile(owner, self.units[mid]["owner"])
            ):
                return MK_ATTACK_UNIT
            return MK_ILLEGAL
        cvid = self.civ.item(nr, nc)
        if cvid >= 0 and self.units[cvid]["owner"] != owner:
            can_melee = mil_unit and self.it_combat[ut] > 0 and self.it_ranged[ut] == 0
            if can_melee and self.hostile(owner, self.units[cvid]["owner"]):
                return MK_CAPTURE_CIV
            return MK_ILLEGAL
        if (
            mil_unit
            and mid >= 0
            and not (self.medieval and self.can_stack(ut, owner, nr, nc))
        ):
            return MK_ILLEGAL
        if not mil_unit and cvid >= 0:
            return MK_ILLEGAL
        to = self.tile_owner.item(nr, nc)
        if (
            to >= 0
            and to != owner
            and owner != self.BARB
            and self.is_major(to)
            and self.is_major(owner)
            and not self.hostile(owner, to)
        ):
            return MK_ILLEGAL  # closed borders (no open-borders agreements in Stage 1)
        if self.camp.item(nr, nc) >= 0 and owner != self.BARB and not mil_unit:
            return MK_ILLEGAL
        return MK_MOVE

    def do_move(self, u: dict[str, Any], nr: int, nc: int, kind: int) -> None:
        """Execute a move/attack previously classified by move_kind()."""
        cost = self.move_cost(nr, nc)
        if kind == MK_MOVE or kind == MK_CAPTURE_CIV:
            if kind == MK_CAPTURE_CIV:
                cvid = int(self.civ[nr, nc])
                victim = self.units[cvid]
                if victim["owner"] == PLAYER:
                    self.p["units_lost"] += 1
                self.remove_unit(cvid)
            u["mp"] = max(0, u["mp"] - cost)
            u["fort"] = False
            u["acted"] = True
            self._place(u, nr, nc)
            self._after_enter(u, nr, nc)
        elif kind == MK_ATTACK_UNIT:
            foe = self.units[int(self.mil[nr, nc])]
            fight = self._fight_begin(u["owner"], foe["owner"], nr, nc)
            self._melee_unit(u, foe)
            self._fight_end(fight)
        elif kind == MK_ATTACK_CITY:
            city = self.cities[int(self.city_at[nr, nc])]
            fight = self._fight_begin(u["owner"], city["owner"], nr, nc)
            self._melee_city(u, city)
            self._fight_end(fight)
        elif kind == MK_CAPTURE_CITY:
            u["mp"] = 0
            u["acted"] = True
            u["fort"] = False
            city = self.cities[int(self.city_at[nr, nc])]
            fight = self._fight_begin(u["owner"], city["owner"], nr, nc)
            self._take_city(u, city)
            self._fight_end(fight)
        else:  # pragma: no cover - guarded by callers
            raise ValueError("illegal move kind")

    def _after_enter(self, u: dict[str, Any], r: int, c: int) -> None:
        if self.village.item(r, c) and u["owner"] != self.BARB:
            self._pop_village(u)
        cp = self.camp.item(r, c)
        if cp >= 0 and u["owner"] != self.BARB and self.it_military[u["type"]]:
            self._clear_camp(cp, u["owner"])

    def _pop_village(self, u: dict[str, Any]) -> None:
        r, c = u["r"], u["c"]
        if not self.village[r, c]:
            return
        self.village[r, c] = 0
        self._vin += 1  # S10: village changed (vision input)
        if u["owner"] != PLAYER:
            return
        self._moment("tribal_village")
        tv = self.C["tribal_village"]["rewards"]
        w = np.asarray([x["weight"] for x in tv], dtype=np.float64)
        k = int(self.rng.choice(len(tv), p=w / w.sum()))
        rw = tv[k]
        kind = rw["kind"]
        if kind == "gold":
            self.p["gold"] += float(rw["amount_standard"]) * self.speed
        elif kind == "faith":
            self.p["faith"] += float(rw["amount_standard"]) * self.speed
        elif kind == "population":
            cities = self.owner_alive_cities(PLAYER)
            if cities:
                best = min(
                    cities,
                    key=lambda cid: (
                        dist(r, c, self.cities[cid]["r"], self.cities[cid]["c"]),
                        cid,
                    ),
                )
                self.cities[best]["pop"] += int(rw["amount"])
            else:
                self.p["gold"] += 60.0 * self.speed
        elif kind == "free_unit":
            self.spawn_unit(PLAYER, self.r.item_by_key[rw["unit"]], r, c, near=True)
        elif kind == "eureka":
            cand = [
                i
                for i in range(len(self.r.techs))
                if not self.p["tech_done"][i]
                and not self.p["tech_boost"][i]
                and self.tech_available(i)
            ]
            if cand:
                self._boost_tech(cand[int(self.rng.integers(len(cand)))])
            else:
                self.p["gold"] += 60.0 * self.speed
        elif kind == "inspiration":
            cand = [
                i
                for i in range(len(self.r.civics))
                if not self.p["civic_done"][i]
                and not self.p["civic_boost"][i]
                and self.civic_available(i)
            ]
            if cand:
                self._boost_civic(cand[int(self.rng.integers(len(cand)))])
            else:
                self.p["gold"] += 60.0 * self.speed
        self.yields_dirty = True

    # ================================================================ combat
    def unit_strength(
        self, u: dict[str, Any], defending: bool, vs_owner: int, ranged: bool = False
    ) -> float:
        ut = u["type"]
        s = float(self.it_ranged[ut] if ranged else self.it_combat[ut])
        s += self.combat["promotion_strength"] * u["lvl"]
        owner = u["owner"]
        if 1 <= owner < self.n_major:
            s += float(self.diff["ai_combat_bonus"])
        if owner == PLAYER and vs_owner == self.BARB and self.p["policies"][0]:
            s += float(self.combat["discipline_vs_barbarians"])
        if (
            owner == PLAYER
            and self.p["gov_tier"] >= 1
            and self.it_class[ut] == UNIT_CLASS_MELEE
            and not ranged
        ):
            s += float(self.oligarchy["effect"]["melee_combat_bonus"])
        if defending:
            r, c = u["r"], u["c"]
            s += (
                self.C["terrain"]["hills_defense"] * int(self.hills[r, c])
                + self.feat_def[int(self.feature[r, c])]
            )
            if u["fort"]:
                s += self.combat["fortify_bonus"]
        s -= round((100 - u["hp"]) / 10.0) * self.combat["hp_penalty_per_10_hp_lost"]
        return s

    def city_strength(self, city: dict[str, Any]) -> float:
        """City combat (Civ6): max(10, best melee CS ever - 10, garrison CS) + palace/hills/districts/walls."""
        d = self.C["city"]["defense"]
        owner = city["owner"]
        r, c = city["r"], city["c"]
        base = max(
            float(d["min_strength"]),
            float(self.players[owner].get("best_melee", 0))
            - float(d["best_melee_offset"]),
        )
        gid = self.mil.item(r, c)
        if gid >= 0 and self.units[gid]["owner"] == owner:
            base = max(base, float(self.it_combat[self.units[gid]["type"]]))
        s = base
        if "PALACE" in city["bld"]:
            s += float(d["capital_palace"])
        if self.hills.item(r, c):
            s += float(d["hills"])
        s += float(d["per_district"]) * sum(
            1 for b in city["bld"] if b in ("HOLY_SITE", "CAMPUS")
        )
        if city["walls"]:
            s += float(d["ancient_walls"])
            if self.medieval and "MEDIEVAL_WALLS" in city["bld"]:
                s += float(d["medieval_walls"])
        if 1 <= owner < self.n_major:
            s += float(self.diff["ai_combat_bonus"])
        return s

    def _damage(self, s_att: float, s_def: float) -> float:
        cb = self.combat
        return (
            float(cb["base_damage"])
            * math.exp(float(cb["exponent"]) * (s_att - s_def))
            * float(self.rng.uniform(cb["rand_low"], cb["rand_high"]))
        )

    def _gain_xp(self, u: dict[str, Any], amount: float) -> None:
        if (
            u["owner"] == PLAYER
            and self.it_class[u["type"]] == UNIT_CLASS_SCOUT
            and self.p["policies"][1]
        ):
            amount *= 2.0
        if u["owner"] == PLAYER and self.p["gov_tier"] >= 1:
            amount *= 1.0 + float(self.oligarchy["effect"]["combat_xp_bonus"])
        u["xp"] = int(u["xp"] + amount)

    def can_promote(self, u: dict[str, Any]) -> bool:
        th = self.combat["promotion_xp"]
        return (
            self.it_military[u["type"]]
            and u["lvl"] < len(th)
            and u["xp"] >= th[u["lvl"]]
        )

    def _kill(
        self, victim: dict[str, Any], killer_owner: int, killer: dict[str, Any] | None
    ) -> None:
        if victim["owner"] == PLAYER:
            self.p["units_lost"] += 1
        if killer_owner == PLAYER:
            self.p["enemies_killed"] += 1
            if victim["owner"] == self.BARB:
                self._event("kill_barbarian")
            if killer is not None and killer["type"] == self.SLINGER:
                self._event("kill_with_slinger")
        r, c = victim["r"], victim["c"]
        self.remove_unit(victim["id"])
        # a lone civilian sharing the tile is captured/destroyed with it
        cv = int(self.civ[r, c])
        if (
            cv >= 0
            and self.units[cv]["owner"] == victim["owner"]
            and killer_owner != victim["owner"]
        ):
            if self.units[cv]["owner"] == PLAYER:
                self.p["units_lost"] += 1
            self.remove_unit(cv)

    def _xp_amount(self, other_owner: int, base_key: str) -> float:
        return float(
            self.combat["xp_vs_barbarian"]
            if other_owner == self.BARB
            else self.combat[base_key]
        )

    def _melee_unit(self, att: dict[str, Any], dfn: dict[str, Any]) -> None:
        sa = self.unit_strength(att, False, dfn["owner"])
        sd = self.unit_strength(dfn, True, att["owner"])
        if self.it_combat[dfn["type"]] <= 0:
            sd = -100.0  # support/civilian-class military with no strength is overrun
        dmg_d = self._damage(sa, sd)
        dmg_a = self._damage(sd, sa) if sd > 0 else 0.0
        dfn["hp"] = round(dfn["hp"] - dmg_d)
        att["hp"] = round(att["hp"] - dmg_a)
        att["mp"] = 0
        att["attacked"] = True
        att["acted"] = True
        att["fort"] = False
        self._gain_xp(att, self._xp_amount(dfn["owner"], "xp_attack"))
        tr, tc = dfn["r"], dfn["c"]
        if att["hp"] <= 0:
            att["hp"] = 0
            if dfn["hp"] <= 0:
                dfn["hp"] = 1  # defender survives a mutual-kill (attacker dies first)
            self._kill(att, dfn["owner"], dfn)
            return
        if dfn["hp"] <= 0:
            self._kill(dfn, att["owner"], att)
            # melee winner advances if the tile is now enterable
            if self.mil[tr, tc] < 0 and self.city_at[tr, tc] < 0:
                self._place(att, tr, tc)
                self._after_enter(att, tr, tc)
        else:
            self._gain_xp(dfn, self._xp_amount(att["owner"], "xp_defend"))

    def _melee_city(self, att: dict[str, Any], city: dict[str, Any]) -> None:
        sa = self.unit_strength(att, False, city["owner"])
        sd = self.city_strength(city)
        self._damage_city(city, self._damage(sa, sd), att["owner"], ranged=False)
        att["hp"] = round(att["hp"] - self._damage(sd, sa))
        att["mp"] = 0
        att["attacked"] = True
        att["acted"] = True
        att["fort"] = False
        self._gain_xp(att, self._xp_amount(city["owner"], "xp_attack"))
        if att["hp"] <= 0:
            self._kill(att, city["owner"], None)
            city["hp"] = max(city["hp"], 1)
            return
        if city["hp"] <= 0:
            city["hp"] = 0
            if self.it_class[att["type"]] in (UNIT_CLASS_MELEE, UNIT_CLASS_CAVALRY):
                self._take_city(att, city)

    def _take_city(self, att: dict[str, Any], city: dict[str, Any]) -> None:
        """Melee unit enters a 0-HP city: garrison/civilians on the tile are destroyed, city changes hands."""
        r, c = city["r"], city["c"]
        for occ in (
            (self.sup, self.mil, self.civ) if self.medieval else (self.mil, self.civ)
        ):
            vid = int(occ[r, c])
            if vid >= 0 and self.units[vid]["owner"] != att["owner"]:
                self._kill(self.units[vid], att["owner"], att)
        self._place(att, r, c)
        self._capture_city(att["owner"], city)

    def ranged_attack(self, att: dict[str, Any], tr: int, tc: int) -> None:
        sa = self.unit_strength(att, False, -1, ranged=True)
        att["mp"] = 0
        att["attacked"] = True
        att["acted"] = True
        att["fort"] = False
        mid = int(self.mil[tr, tc])
        ca = int(self.city_at[tr, tc])
        if mid >= 0 and (
            ca < 0 or self.units[mid]["owner"] != self.cities[ca]["owner"]
        ):
            dfn = self.units[mid]
            fight = self._fight_begin(att["owner"], dfn["owner"], tr, tc)
            sa = self.unit_strength(att, False, dfn["owner"], ranged=True)
            if self.it_bombard[att["type"]]:  # GS: bombard units are weak against units
                sa -= float(self.wall_dmg["bombard_vs_units_penalty"])
            sd = self.unit_strength(dfn, True, att["owner"])
            dfn["hp"] = round(dfn["hp"] - self._damage(sa, sd))
            self._gain_xp(att, self._xp_amount(dfn["owner"], "xp_attack"))
            if dfn["hp"] <= 0:
                self._kill(dfn, att["owner"], att)
            self._fight_end(fight)
        elif ca >= 0:
            city = self.cities[ca]
            fight = self._fight_begin(att["owner"], city["owner"], tr, tc)
            sd = self.city_strength(city)
            self._damage_city(
                city,
                self._damage(sa, sd),
                att["owner"],
                ranged=True,
                bombard=self.it_bombard[att["type"]],
            )
            self._gain_xp(att, self._xp_amount(city["owner"], "xp_attack"))
            self._fight_end(fight)

    def ranged_targets(self, u: dict[str, Any]) -> list[tuple[int, int, int]]:
        """Legal ranged targets as (offset_index 0..17, row, col)."""
        ut = u["type"]
        rng_ = self.it_range[ut]
        if self.it_ranged[ut] <= 0 or rng_ <= 0 or u["attacked"] or u["mp"] <= 0:
            return []
        # S66: every step costs at least 1 mp and only the turn reset gives mp back, so "moved this turn" is the
        # same as "below full movement" -- no extra unit key, and a snapshot keeps it
        if (
            self.siege_no_move_and_fire
            and self.it_bombard[ut]
            and u["mp"] < self.it_moves[ut]
        ):
            return []
        out = []
        r, c = u["r"], u["c"]
        owner = u["owner"]
        for i, (dr, dc) in enumerate(RANGED_OFFSETS):
            if hex_dist(dr, dc) > rng_:
                continue
            tr, tc = r + dr, c + dc
            if not self.grid.onmap.item(tr, tc):
                continue
            if owner == PLAYER and not self.visible.item(tr, tc):
                continue
            mid = self.mil.item(tr, tc)
            ca = self.city_at.item(tr, tc)
            if (mid >= 0 and self.hostile(owner, self.units[mid]["owner"])) or (
                ca >= 0
                and self.hostile(owner, self.cities[ca]["owner"])
                and self.cities[ca]["hp"] > 0
            ):
                out.append((i, tr, tc))
        return out

    # ================================================================ cities
    def can_settle(self, owner: int, r: int, c: int) -> bool:
        if not self.grid.onmap[r, c] or not self.passable[self.terrain[r, c]]:
            return False
        if self.camp[r, c] >= 0 or self.city_at[r, c] >= 0:
            return False
        to = int(self.tile_owner[r, c])
        if to >= 0 and to != owner:
            return False
        return self.settle_block[r, c] == 0

    def rebuild_settle_block(self) -> None:
        self.settle_block = np.zeros(self.grid.shape, dtype=np.int16)
        for ct in self.cities.values():
            self._mark_settle_block(ct["r"], ct["c"], 1)

    def _mark_settle_block(self, r: int, c: int, delta: int) -> None:
        off = DISKS[int(self.C["city"]["settle_min_distance"]) - 1]
        rr = np.clip(off[:, 0] + r, 0, self.grid.rows - 1)
        cc = np.clip(off[:, 1] + c, 0, self.grid.cols - 1)
        np.add.at(self.settle_block, (rr, cc), delta)

    def _tc_touch(self, old_ids: np.ndarray, new_id: int) -> None:
        """Invalidate the work-tile cache of every city whose tile_city entries are about to change."""
        for cid in set(old_ids.tolist()) | {new_id}:
            if cid >= 0:
                self._tc_ver[cid] = self._tc_ver.get(cid, 0) + 1

    def _is_coastal(self, r: int, c: int) -> bool:
        hit = self._coastal.get((r, c))  # terrain is static during a game
        if hit is None:
            hit = False
            for dr, dc in DIRS:
                t = self.terrain[r + dr, c + dc]
                if t == T_COAST or t == T_OCEAN:
                    hit = True
                    break
            self._coastal[(r, c)] = hit
        return hit

    def found_city(self, owner: int, r: int, c: int) -> int:
        cid = self.next_cid
        self.next_cid += 1
        pl = self.players[owner]
        is_cap = pl["capital"] < 0
        city = {
            "id": cid,
            "owner": owner,
            "orig_owner": owner,
            "r": r,
            "c": c,
            "pop": 1,
            "food": 0.0,
            "hp": int(self.C["city"]["hp"]),
            "walls": False,
            "walls_hp": 0,
            "capital": is_cap,
            "bld": [],
            "prod": -1,
            "prog": [0.0] * 16,
            "overflow": 0.0,
            "cul_acc": 0.0,
            "tiles_acq": 0,
            "bought": False,
            "visited": False,
            "routes": [],
            "founded": self.turn,
            "struck": False,
            "orig_capital": is_cap,
        }
        if self.continue_after_capital and pl["cities_founded"] > 0:
            city["orig_capital"] = (
                False  # S44: only a civ's first city is its original capital, never a re-founded one
            )
        if self.classical:
            city["wall_hp"] = (
                0  # CONTRACT v0.2.1: current wall HP pool (max = walls_hp)
            )
        if self.medieval:
            city["last_damaged_turn"] = NEVER_DAMAGED  # CONTRACT v0.3.2
        if (
            self.loyalty
        ):  # S49; occupied: taken by force and not (yet) back with its founder
            city.update(
                loyalty=float(self.C["loyalty"]["start_founded"]), occupied=False
            )
        if is_cap:
            pl["capital"] = cid
            city["bld"].append("PALACE")
        self.cities[cid] = city
        self._city_owner_cache = None
        self.city_at[r, c] = cid
        self._mark_settle_block(r, c, 1)
        self.improvement[r, c] = IMP_NONE
        if self.feature[r, c] == F_MARSH:
            self.feature[r, c] = F_NONE
        self._tile_changed(r, c)
        self.village[r, c] = 0
        self._vin += 1  # S10: city_at / village / tile_owner changed (vision inputs)
        rows, cols = self.grid.disk(r, c, int(self.C["border"]["initial_radius"]))
        free = self.tile_owner[rows, cols] < 0
        self.tile_owner[rows[free], cols[free]] = owner
        self._tc_touch(self.tile_city[rows[free], cols[free]], cid)
        self.tile_city[rows[free], cols[free]] = cid
        self.tile_owner[r, c] = owner
        self._tc_touch(self.tile_city[r : r + 1, c], cid)
        self.tile_city[r, c] = cid
        pl["cities_founded"] += 1
        if owner == PLAYER:
            rome = self.C["rome_trajan"]
            if rome["free_monument_on_found"]:
                city["bld"].append("MONUMENT")
            city["bld"].append("TRADING_POST")
            cap = self.players[PLAYER]["capital"]
            if not is_cap and cap >= 0:
                capc = self.cities[cap]
                if dist(r, c, capc["r"], capc["c"]) <= int(
                    rome["auto_road_and_trading_post_range"]
                ):
                    self._build_road(capc["r"], capc["c"], r, c)
            if is_cap:
                self.p["had_capital"] = True
            if self._is_coastal(r, c):
                self._event("found_coastal_city")
            self.yields_dirty = True
        elif 1 <= owner < self.n_major:
            bonus = self.diff["ai_bonus_settler_on_city_founded"]
            if pl["cities_founded"] in bonus:
                self.spawn_unit(owner, self.SETTLER, r, c, near=True, radius=3)
        return cid

    def _add_walls(self, city: dict[str, Any]) -> None:
        if not city["walls"]:
            city["walls"] = True
            city["walls_hp"] = int(self.C["city"]["walls_hp"])
            if self.classical:
                city["wall_hp"] = city["walls_hp"]  # separate pool, hit before the city
            else:
                city["hp"] += city["walls_hp"]
            city["bld"].append("ANCIENT_WALLS")

    def _add_medieval_walls(self, city: dict[str, Any], add: int) -> None:
        """CONTRACT v0.3.5: MEDIEVAL_WALLS on top of ANCIENT_WALLS -- wall pool max 200, +add (100) current wall HP."""
        if "MEDIEVAL_WALLS" in city["bld"]:
            return
        city["bld"].append("MEDIEVAL_WALLS")
        city["walls_hp"] = int(self.C["city"]["medieval_walls_hp"])
        city["wall_hp"] = min(city["walls_hp"], int(city.get("wall_hp", 0)) + int(add))

    def city_max_hp(self, city: dict[str, Any]) -> int:
        """Max city (garrison) HP; in stage='classical' the walls are a separate pool (``wall_hp``)."""
        if self.classical:
            return int(self.C["city"]["hp"])
        return int(self.C["city"]["hp"]) + int(city["walls_hp"])

    def wall_repair_ready(self, city: dict[str, Any]) -> bool:
        """CONTRACT v0.3.2 (medieval): walls repair only when ``turn - last_damaged_turn >= 3``."""
        cd = int(self.C["city"]["wall_repair_cooldown_turns"])
        return self.turn - int(city.get("last_damaged_turn", NEVER_DAMAGED)) >= cd

    def under_siege(self, city: dict[str, Any]) -> bool:
        """CONTRACT v0.3.2 (medieval) Under Siege.

        Every passable (non-water, non-mountain) ring-1 tile of the city holds an enemy combat unit or lies in
        the zone of control (adjacent tile) of an enemy melee/cavalry combat unit. A city with no passable
        ring-1 tile is never besieged (no naval units in the simulator).
        """
        owner = city["owner"]
        r0, c0 = city["r"], city["c"]
        tiles = [
            (r0 + dr, c0 + dc)
            for dr, dc in DIRS
            if self.grid.onmap[r0 + dr, c0 + dc]
            and self.passable[self.terrain[r0 + dr, c0 + dc]]
        ]
        if not tiles:
            return False
        for r, c in tiles:
            mid = int(self.mil[r, c])
            if (
                mid >= 0
                and self.is_combat(self.units[mid]["type"])
                and self.hostile(owner, self.units[mid]["owner"])
            ):
                continue
            if not any(self._enemy_zoc(owner, r + dr, c + dc) for dr, dc in DIRS):
                return False
        return True

    def _enemy_zoc(self, owner: int, r: int, c: int) -> bool:
        if (
            not (0 <= r < self.grid.rows and 0 <= c < self.grid.cols)
            or not self.grid.onmap[r, c]
        ):
            return False
        mid = int(self.mil[r, c])
        if mid < 0:
            return False
        u = self.units[mid]
        return (
            self.it_class[u["type"]] in (UNIT_CLASS_MELEE, UNIT_CLASS_CAVALRY)
            and self.is_combat(u["type"])
            and self.hostile(owner, u["owner"])
        )

    def city_total_hp(self, city: dict[str, Any]) -> int:
        """City HP plus remaining wall HP (public defence figure shown in observations)."""
        return int(city["hp"]) + int(city.get("wall_hp", 0))

    def ram_adjacent(self, owner: int, city: dict[str, Any]) -> bool:
        """A BATTERING_RAM of ``owner`` stands within ``ram_radius`` (1) of the city tile."""
        return self._support_adjacent(owner, city, self.RAM)

    def tower_adjacent(self, owner: int, city: dict[str, Any]) -> bool:
        """A SIEGE_TOWER of ``owner`` stands within ``ram_radius`` (1) of the city tile (stage='medieval')."""
        return self._support_adjacent(owner, city, self.TOWER)

    def _support_adjacent(self, owner: int, city: dict[str, Any], ut: int) -> bool:
        if ut < 0:
            return False
        rad = int(self.wall_dmg.get("ram_radius", 1))
        r, c = city["r"], city["c"]
        return any(
            u["owner"] == owner
            and u["type"] == ut
            and hex_dist(u["r"] - r, u["c"] - c) <= rad
            for u in self.units.values()
        )

    def wall_level(self, city: dict[str, Any]) -> int:
        """0 no walls, 1 ancient walls, 2 medieval walls."""
        if not city["walls"]:
            return 0
        return 2 if "MEDIEVAL_WALLS" in city["bld"] else 1

    def siege_breach(self, owner: int, city: dict[str, Any]) -> bool:
        """Melee attacks of ``owner`` hit the walls at full strength (CONTRACT v0.2.1 / v0.3 §2.1).

        Ancient walls: an adjacent battering ram or siege tower. Medieval walls: only a siege tower.
        """
        wd = self.wall_dmg
        lvl = self.wall_level(city)
        if lvl <= int(wd.get("rams_work_on_wall_level", 1)) and self.ram_adjacent(
            owner, city
        ):
            return True
        return lvl <= int(
            wd.get("siege_tower_works_on_wall_level", 2)
        ) and self.tower_adjacent(owner, city)

    def _damage_city(
        self,
        city: dict[str, Any],
        dmg: float,
        attacker: int,
        ranged: bool,
        bombard: bool = False,
    ) -> None:
        """Apply ``dmg`` (base combat damage) to a city.

        stage='classical' (CONTRACT v0.2.1): while wall HP remains the walls absorb the hit -- melee x0.15
        (x1.0 with a friendly battering ram adjacent), ranged x0.5 -- and nothing spills into the city HP.
        stage='medieval' (CONTRACT v0.3.1): a friendly SIEGE_TOWER adjacent to the city sends melee damage
        85% to the city HP and 15% to the walls; bombard units (CATAPULT/TREBUCHET) deal x1.0 to the walls and,
        once the walls are down, x1.0 to the city HP.
        Otherwise (and in the ancient stage, unchanged): melee full damage, ranged x0.5 to the city HP.
        """
        wd = self.wall_dmg
        if (
            self.medieval and dmg > 0
        ):  # CONTRACT v0.3.2: wall repair needs 3 turns without damage
            city["last_damaged_turn"] = self.turn
        if self.classical and city.get("wall_hp", 0) > 0:
            if bombard:
                mult = float(wd["bombard"])
            elif ranged:
                mult = float(wd["ranged"])
            elif self.medieval and self.tower_adjacent(attacker, city):
                city["hp"] = round(
                    city["hp"] - float(wd["siege_tower_city_share"]) * dmg
                )
                city["wall_hp"] = max(
                    0,
                    round(city["wall_hp"] - float(wd["siege_tower_wall_share"]) * dmg),
                )
                return
            elif self.siege_breach(attacker, city):
                mult = float(wd["melee_with_ram"])
            else:
                mult = float(wd["melee"])
            city["wall_hp"] = max(0, round(city["wall_hp"] - mult * dmg))
            return
        if ranged:
            share = float(wd["bombard"]) if bombard else 0.5
            city["hp"] = max(0, round(city["hp"] - share * dmg))
        else:
            city["hp"] = round(city["hp"] - dmg)

    def _build_road(self, r0: int, c0: int, r1: int, c1: int) -> None:
        """BFS over passable land; mark the path as road (Rome: All Roads Lead to Rome)."""
        prev: dict[tuple[int, int], tuple[int, int] | None] = {(r0, c0): None}
        dq = deque([(r0, c0)])
        limit = int(self.C["rome_trajan"]["auto_road_and_trading_post_range"]) + 6
        while dq:
            r, c = dq.popleft()
            if (r, c) == (r1, c1):
                break
            if hex_dist(r - r0, c - c0) > limit:
                continue
            for dr, dc in DIRS:
                n = (r + dr, c + dc)
                if (
                    n in prev
                    or not self.grid.onmap[n]
                    or not self.passable[self.terrain[n]]
                ):
                    continue
                prev[n] = (r, c)
                dq.append(n)
        node: tuple[int, int] | None = (r1, c1)
        if node not in prev:
            return
        while node is not None:
            self.road[node] = 1
            node = prev[node]

    def _capture_city(self, new_owner: int, city: dict[str, Any]) -> None:
        old = city["owner"]
        if old == PLAYER and city["capital"]:
            self.p["capital_lost"] = True
        if new_owner == self.BARB:
            # Barbarians raze captured cities in this MVP.
            self._destroy_city(city)
            return
        if new_owner == PLAYER:
            self.p["captured_cities"] += 1
            if not self.conquest_edge_fixes:
                self._moment("enemy_city_captured")
            elif (
                city["orig_owner"] != PLAYER
                and city["id"] not in self.p["capture_moment_cities"]
            ):
                self.p["capture_moment_cities"].append(
                    city["id"]
                )  # S47 ①: once per city, never for an own city
                self._moment("enemy_city_captured")
            if city.get("orig_capital") and 1 <= int(city["orig_owner"]) < self.n_major:
                self.p["captured_ai_capitals"] += 1
        rows, cols = np.nonzero(self.tile_city == city["id"])
        self.tile_owner[rows, cols] = new_owner
        self._vin += 1  # S10: tile_owner changed (vision input)
        city["owner"] = new_owner
        self._city_owner_cache = None
        city["hp"] = max(1, self.city_max_hp(city) // 4)
        if "wall_hp" in city:
            city["wall_hp"] = 0
        city["pop"] = max(1, city["pop"] - 1)
        city["prod"] = -1
        city["prog"] = [0.0] * 16
        if self.continue_after_capital:
            city["overflow"] = (
                0.0  # S44: the old owner's banked production is not conquest loot
            )
        if city["capital"]:
            city["capital"] = False
            self.players[old]["capital"] = -1
        if "PALACE" in city["bld"]:
            city["bld"].remove("PALACE")
        city["routes"] = []
        if self.loyalty:
            city.update(
                loyalty=float(self.C["loyalty"]["start_captured"]),
                occupied=new_owner != city["orig_owner"],
            )
        if old == PLAYER or new_owner == PLAYER:
            self.yields_dirty = True
        if not self.owner_alive_cities(old) and old != PLAYER:
            self.players[old]["alive"] = False
        if self.fog_defeat:
            self._check_elimination(
                old,
                seen=new_owner == PLAYER or bool(self.visible[city["r"], city["c"]]),
            )
        if self.continue_after_capital:
            self._after_city_lost(old)
        if self.rome_capture_effects and new_owner == PLAYER:
            self._rome_capture(city)
        if self.fog_city_memory:
            if new_owner == PLAYER:
                self.known_cities.pop(
                    city["id"], None
                )  # an own city is no longer a foreign-city memory
            elif old == PLAYER:
                self._update_known_cities(
                    [city["id"]]
                )  # the player saw its own city fall

    # ------------------------------------------------- S47 (S45 §5.1 b1) opt-in conquest fixes
    def _check_elimination(self, old: int, seen: bool) -> None:
        """``conquest_edge_fixes`` / ``loyalty``: a major AI / city-state without a city is eliminated, its units
        leave the map.

        ``seen``: the player took the last city or watched it being razed. Only then the defeat is public
        (``defeat_known``) and the war with it ends; otherwise the diplomatic state the player sees stays as it was.
        S49: with ``peace_treaty`` the military strength at that moment is kept (``defeat_mil``), so that a peace
        proposal is still answered by the rule for living civs (S48 report §3, option 1).
        """
        if old == PLAYER or self.owner_alive_cities(old):
            return
        pl = self.players[old]
        pl["alive"] = False
        if self.peace_treaty and not seen and old < self.n_major:
            pl["defeat_mil"] = self.owner_military_strength(old)
        for uid in self.owner_units(old):  # not kills: no enemies_killed, no events
            self.remove_unit(uid)
        if seen:
            pl["defeat_known"] = True
            pl["at_war"] = False

    def _rome_capture(self, city: dict[str, Any]) -> None:
        """``rome_capture_effects`` (S45 §4): a conquered city gets the trading post and, within trade range, the
        road to the capital. The free monument is for founded cities only."""
        if "TRADING_POST" not in city["bld"]:
            city["bld"].append("TRADING_POST")
        cap = self.players[PLAYER]["capital"]
        if cap >= 0:
            capc = self.cities[cap]
            if hex_dist(city["r"] - capc["r"], city["c"] - capc["c"]) <= int(
                self.C["rome_trajan"]["auto_road_and_trading_post_range"]
            ):
                self._build_road(capc["r"], capc["c"], city["r"], city["c"])

    # ------------------------------------------------- S44 (S43 v0.6a) conquest that goes on after a capital
    def _after_city_lost(self, old: int) -> None:
        """``continue_after_capital``: palace move, elimination and held-capital count after ``old`` lost a city."""
        pl = self.players[old]
        if old != PLAYER and not pl["alive"]:
            for uid in self.owner_units(
                old
            ):  # an eliminated civ leaves no frozen units on the map
                self.remove_unit(uid)
        elif 1 <= old < self.n_major and pl["capital"] < 0:
            cities = self.owner_alive_cities(old)
            if (
                cities
            ):  # the palace moves to the most populous remaining city (ties: lowest id)
                cid = max(cities, key=lambda i: (self.cities[i]["pop"], -i))
                self.cities[cid]["capital"] = True
                self.cities[cid]["bld"].append("PALACE")
                pl["capital"] = cid
        self.p["captured_ai_capitals"] = len(self.held_ai_capitals())

    def ai_original_capitals(self) -> list[int]:
        """Original capitals of the other major civs that still exist (razed ones are gone), ascending city id."""
        return [
            cid
            for cid, ct in sorted(self.cities.items())
            if ct["orig_capital"] and 1 <= int(ct["orig_owner"]) < self.n_major
        ]

    def held_ai_capitals(self) -> list[int]:
        """Original capitals of other major civs the player holds *now*."""
        return [
            cid
            for cid in self.ai_original_capitals()
            if self.cities[cid]["owner"] == PLAYER
        ]

    def conquest_victory(self, need: int | str) -> bool:
        """Does the player hold ``need`` (or ``"all"``) of the other majors' existing original capitals?

        Holding every one that still exists is always enough, e.g. when barbarians razed some and ``need`` is
        out of reach.
        """
        held = len(self.held_ai_capitals())
        if held == 0:
            return False
        return (need != "all" and held >= int(need)) or held == len(
            self.ai_original_capitals()
        )

    def start_yield_gap(self) -> None:
        """(Re)start the ``timeout_reward_mode='yield_gap'`` totals at the current turn (t0)."""
        self.yield_gap = {
            "t0": int(self.turn),
            "total": [0.0] * self.n_major,
            "ai": [pid for pid in range(1, self.n_major) if self.players[pid]["alive"]],
        }

    def _add_yield_gap(self, pid: int, y: dict[str, float]) -> None:
        assert self.yield_gap is not None
        # gross gold for every civ: the simulator has no AI unit maintenance to subtract
        self.yield_gap["total"][pid] += y["sci"] + y["cul"] + y["prod"] + y["gold"]

    def yield_gap_reward(self, beta: float) -> float:
        """``beta * (E_P - mean(E_AI)) / (E_P + mean(E_AI))`` over the majors alive at t0; 0 if undefined."""
        assert self.yield_gap is not None
        tot, ai = self.yield_gap["total"], self.yield_gap["ai"]
        if not ai:
            return 0.0
        e_p, e_ai = tot[PLAYER], sum(tot[pid] for pid in ai) / len(ai)
        den = e_p + e_ai
        return float(beta * (e_p - e_ai) / den) if den > 0.0 else 0.0

    def _destroy_city(self, city: dict[str, Any]) -> None:
        rows, cols = np.nonzero(self.tile_city == city["id"])
        self.tile_owner[rows, cols] = -1
        self._tc_touch(self.tile_city[rows, cols], -1)
        self.tile_city[rows, cols] = -1
        self.city_at[city["r"], city["c"]] = -1
        self._vin += 1  # S10: tile_owner / city_at changed (vision inputs)
        self._mark_settle_block(city["r"], city["c"], -1)
        old = city["owner"]
        if city["capital"]:
            self.players[old]["capital"] = -1
        del self.cities[city["id"]]
        self._city_owner_cache = None
        # S44 (FoW): a city razed out of sight stays in the player's memory until its tile is seen again
        if (
            not self.fog_city_memory
            or old == PLAYER
            or self.visible[city["r"], city["c"]]
        ):
            self.known_cities.pop(city["id"], None)
        if old == PLAYER:
            self.yields_dirty = True
        if self.fog_defeat:
            self._check_elimination(old, seen=bool(self.visible[city["r"], city["c"]]))
        if self.continue_after_capital:
            self._after_city_lost(old)

    # ------------------------------------------------- S49 (S45 §1.1, §5.1 b3) opt-in loyalty
    def _loyalty_pressure(self) -> dict[int, tuple[float, float, int]]:
        """City id -> (domestic pressure, foreign pressure, major with the highest foreign pressure or -1).

        Cities of majors only: city-states neither exert nor feel pressure. Exact integer arithmetic (no BLAS, no
        summation order), so the table is the same on every machine. Memoised on exactly its inputs.
        """
        key = (
            self.p["age"],
            [
                (cid, ct["owner"], ct["pop"], ct["capital"])
                for cid, ct in self.cities.items()
            ],
        )
        if self._loy_cache is not None and self._loy_cache[0] == key:
            return self._loy_cache[1]
        cts = [ct for ct in self.cities.values() if ct["owner"] < self.n_major]
        rule = self.C["loyalty"]
        rng_ = int(rule["pressure_range"])
        # per citizen in half points: base 1, +1 in the capital, +-0.5 for the player's golden / dark age
        # (AI majors have no age in this simulator)
        half = np.array(
            [
                ct["pop"]
                * (
                    2 * int(rule["citizen_pressure"])
                    + 2 * int(rule["capital_citizen_bonus"]) * int(ct["capital"])
                    + (int(self.p["age"]) if ct["owner"] == PLAYER else 0)
                )
                for ct in cts
            ],
            dtype=np.int64,
        )
        r = np.array([ct["r"] for ct in cts], dtype=np.int64)
        c = np.array([ct["c"] for ct in cts], dtype=np.int64)
        dr, dc = r[:, None] - r, c[:, None] - c
        d = (np.abs(dr) + np.abs(dc) + np.abs(dr + dc)) // 2
        w = (
            np.where(d <= rng_, rng_ + 1 - d, 0) * half
        )  # 10 % less per tile: (10 - d) tenths within 9 tiles
        owner = np.array([ct["owner"] for ct in cts], dtype=np.int64)
        by = np.zeros((len(cts), self.n_major), dtype=np.int64)
        for pid in set(owner.tolist()):
            by[:, pid] = w[:, owner == pid].sum(axis=1)
        den = 2.0 * (rng_ + 1)
        out: dict[int, tuple[float, float, int]] = {}
        for ct, row in zip(cts, by.tolist()):
            dom, row[ct["owner"]] = row[ct["owner"]], 0
            top = max(row)
            out[ct["id"]] = (
                dom / den,
                sum(row) / den,
                row.index(top) if top > 0 else -1,
            )  # ties: lowest id
        self._loy_cache = (key, out)
        return out

    def loyalty_change(
        self,
        city: dict[str, Any],
        pressure: dict[int, tuple[float, float, int]] | None = None,
    ) -> float:
        """Loyalty change per turn of a major's city in the current state, before the 0..100 bounds.

        ``pressure``: the current :meth:`_loyalty_pressure`, for callers that ask for several cities."""
        rule = self.C["loyalty"]
        dom, foreign, _ = (self._loyalty_pressure() if pressure is None else pressure)[
            city["id"]
        ]
        cap = float(rule["pressure_change_cap"])
        x = (
            float(rule["pressure_scale"])
            * (dom - foreign)
            / (min(dom, foreign) + float(rule["pressure_offset"]))
        )
        x = min(cap, max(-cap, x))
        if "MONUMENT" in city["bld"]:
            x += float(rule["monument"])
        if city["occupied"] and self.hostile(city["owner"], city["orig_owner"]):
            gid = self.mil.item(city["r"], city["c"])
            if (
                gid < 0 or self.units[gid]["owner"] != city["owner"]
            ):  # a garrison cancels the penalty
                x += float(rule["occupied_at_war"])
        return x

    def _loyalty_level(self, city: dict[str, Any]) -> int:
        """Index into ``loyalty.levels``: the first level whose ``min`` the city's loyalty reaches."""
        return next(
            i
            for i, lv in enumerate(self.C["loyalty"]["levels"])
            if city["loyalty"] >= lv["min"]
        )

    def _loyalty_turn(self) -> None:
        """End of turn: every major's city changes by :meth:`loyalty_change`, then cities at 0 change sides.

        All changes come from the same state (no order effects). MVP: no Free City stage -- the city joins the major
        with the highest foreign pressure at once; without any foreign pressure it stays at 0.
        """
        pressure = self._loyalty_pressure()
        change = {
            cid: self.loyalty_change(self.cities[cid], pressure) for cid in pressure
        }
        for cid, x in change.items():
            ct = self.cities[cid]
            ct["loyalty"] = min(100.0, max(0.0, ct["loyalty"] + x))
        for cid, (_, _, to) in sorted(pressure.items()):
            if (
                to >= 0
                and self.cities[cid]["loyalty"] <= 0.0
                and self.owner_alive_cities(to)
            ):
                self._defect_city(self.cities[cid], to)

    def _defect_city(self, city: dict[str, Any], new_owner: int) -> None:
        """A city at 0 loyalty joins ``new_owner``. Not a conquest: population, buildings and HP stay, no era score,
        no ``captured_cities``, no conquest penalty, no Rome capture effects."""
        old, r, c = city["owner"], city["r"], city["c"]
        seen = PLAYER in (old, new_owner) or bool(self.visible[r, c])
        if city["capital"]:
            if old == PLAYER:
                self.p["capital_lost"] = True
            city["capital"] = False
            self.players[old]["capital"] = -1
        if "PALACE" in city["bld"]:
            city["bld"].remove("PALACE")
        rows, cols = np.nonzero(self.tile_city == city["id"])
        self.tile_owner[rows, cols] = new_owner
        self._vin += 1  # S10: tile_owner changed (vision input)
        city.update(
            owner=new_owner,
            prod=-1,
            prog=[0.0] * 16,
            overflow=0.0,
            routes=[],
            occupied=False,
            loyalty=float(self.C["loyalty"]["start_defected"]),
        )
        self._city_owner_cache = None
        for uid in sorted(
            {int(occ[r, c]) for occ in (self.mil, self.civ, self.sup)} - {-1}
        ):
            u = self.units[
                uid
            ]  # the old owner's units leave the city; without a free tile they disband
            pos = self._free_tile_for(
                old, u["type"], r, c, int(self.C["loyalty"]["eject_radius"])
            )
            if pos is None:
                self.remove_unit(uid)
                continue
            self._place(u, *pos)
            if old == PLAYER:
                self._pop_village(u)
        if old == PLAYER:
            self.p["loyalty_cities_lost"] += 1
            self._update_known_cities([city["id"]])
        elif new_owner == PLAYER:
            self.p["loyalty_cities_gained"] += 1
            self.known_cities.pop(city["id"], None)
        self.yields_dirty = True
        self._check_elimination(old, seen)
        self._after_city_lost(old)

    # ------------------------------------------------- S50 (S45 §1.2, §5.1 b4) opt-in amenities
    def connected_luxuries(self) -> list[int]:
        """Resource ids of the luxury kinds the player owns with their improvement built, ascending."""
        if self._lux_tiles is None:
            ids = [i for i, cls in self.res_class.items() if cls == "luxury"]
            rows, cols = np.nonzero(np.isin(self.resource, ids))
            kind = self.resource[rows, cols]
            self._lux_tiles = (
                rows,
                cols,
                kind,
                np.array([self.res_imp[k] for k in kind.tolist()], dtype=np.int64),
            )
        rows, cols, kind, imp = self._lux_tiles
        on = (self.tile_owner[rows, cols] == PLAYER) & (
            self.improvement[rows, cols] == imp
        )
        return sorted(set(kind[on].tolist()))

    def amenity_surplus(self) -> dict[int, int]:
        """Player city id -> amenities minus need, in the current state (no other civ has amenities: A = 0).

        Each connected luxury kind gives +1 to the ``luxury_cities`` cities that lack most at that moment (ties:
        lowest id); further copies of a kind give nothing.
        """
        rule = self.C["amenities"]
        weary = self.city_weariness() if self.war_weariness else {}
        out: dict[int, int] = {}
        for cid in self.owner_alive_cities(PLAYER):
            ct = self.cities[cid]
            out[cid] = (
                int(rule["palace"]) * ("PALACE" in ct["bld"])
                + int(rule["bath"]) * ("BATH" in ct["bld"])
                - self._amenity_need(ct)
                - weary.get(cid, 0)
            )
        n = int(rule["luxury_cities"])
        for _ in self.connected_luxuries():
            for cid in sorted(out, key=lambda i: (out[i], i))[:n]:
                out[cid] += 1
        return out

    def _amenity_need(self, city: dict[str, Any]) -> int:
        rule = self.C["amenities"]
        return max(
            0,
            (city["pop"] - int(rule["free_citizens"]))
            // int(rule["citizens_per_amenity"]),
        )

    def _amenity_level(self, surplus: int) -> dict[str, Any]:
        """The first entry of ``amenities.levels`` whose ``min`` is reached (``None``: no lower limit)."""
        return next(
            lv
            for lv in self.C["amenities"]["levels"]
            if lv["min"] is None or surplus >= lv["min"]
        )

    # ------------------------------------------------- S51 (S45 §1.3, §5.1 b5) opt-in war weariness
    def _fight_begin(
        self, a: int, b: int, r: int, c: int
    ) -> tuple[int, int, int, list[int]] | None:
        """Call before a combat of ``a`` and ``b`` over tile (r, c) is resolved (a capture changes the tile's owner).

        Returns what :meth:`_fight_end` needs, ``None`` if the combat does not weary the player: rule off, the player
        not involved, or against barbarians / a city-state.
        """
        if not self.war_weariness or PLAYER not in (a, b):
            return None
        foe = b if a == PLAYER else a
        if not 1 <= foe < self.n_major:
            return None
        rule = self.C["war_weariness"]
        mult = int(rule["home" if self.tile_owner.item(r, c) == PLAYER else "away"])
        return foe, mult, self.p["units_lost"], [int(r), int(c)]

    def _fight_end(self, fight: tuple[int, int, int, list[int]] | None) -> None:
        if fight is None:
            return
        foe, mult, lost, at = fight
        rule = self.C["war_weariness"]
        if (
            self.p["units_lost"] > lost
        ):  # once per combat, however many units shared the tile
            mult += int(rule["own_unit_lost"])
        before = self.weariness_amenities()
        self.players[foe]["weariness"] += int(rule["era_base"][self.p["era"]]) * mult
        self.p["weary_combat"] = True
        moved, self.p["weary_at"] = self.p.get("weary_at") != at, at
        after = self.weariness_amenities()
        if after != before or (
            moved and after > 0
        ):  # the place decides between equally populous cities
            self.yields_dirty = True

    def weariness_amenities(self) -> int:
        """Amenities the player's cities lose together, before the limit of each city."""
        return sum(pl["weariness"] for pl in self.players[1 : self.n_major]) // int(
            self.C["war_weariness"]["points_per_amenity"]
        )

    def city_weariness(self) -> dict[int, int]:
        """Player city id -> amenities lost to war weariness (cities that lose none may be missing).

        S52: one city after the other, each up to its limit: cities founded by another civ first, then the most
        populous, then the nearest to the player's latest combat with a major (none yet: lowest id). The limit is the
        city's need, ``occupied_cap_mult`` times that in a city founded by another civ. Uses only what the player
        knows: own cities with their founder, and the place of an own combat.
        """
        left = self.weariness_amenities()
        out: dict[int, int] = {}
        if left <= 0:
            return out
        mult, at = (
            int(self.C["war_weariness"]["occupied_cap_mult"]),
            self.p.get("weary_at"),
        )
        order = []
        for cid in self.owner_alive_cities(PLAYER):
            ct = self.cities[cid]
            own = ct["orig_owner"] == PLAYER
            cap = self._amenity_need(ct) * (1 if own else mult)
            if cap > 0:
                order.append(
                    (
                        own,
                        -ct["pop"],
                        dist(ct["r"], ct["c"], *at) if at else 0,
                        cid,
                        cap,
                    )
                )
        for *_, cid, cap in sorted(order):
            out[cid] = min(cap, left)
            left -= out[cid]
            if left <= 0:
                break
        return out

    def _weariness_turn(self) -> None:
        """End of turn: weariness fades, faster when the player is at war with no major (public knowledge only)."""
        rule = self.C["war_weariness"]
        majors = self.players[1 : self.n_major]
        fought, self.p["weary_combat"] = self.p["weary_combat"], False
        if not any(pl["at_war"] and self._publicly_alive(pl) for pl in majors):
            cut = int(rule["peace_decay"])
        else:
            cut = 0 if fought else int(rule["idle_decay"])
        total = sum(pl["weariness"] for pl in majors)
        cut = min(cut, total)
        if cut <= 0:
            return
        # in proportion to W_i, in whole points: rounded down, the rest to the largest remainders (ties: lowest id)
        share = [divmod(cut * pl["weariness"], total) for pl in majors]
        rest = cut - sum(q for q, _ in share)
        extra = sorted(range(len(majors)), key=lambda i: (-share[i][1], i))[:rest]
        for i, pl in enumerate(majors):
            pl["weariness"] -= share[i][0] + (i in extra)

    # -------------------------------------------------------------- yields
    def housing(self, city: dict[str, Any]) -> float:
        g = self.C["growth"]
        h = float(g["housing_base"])
        r, c = city["r"], city["c"]
        if self.river[r, c]:
            h += float(g["housing_river"])
        elif self._is_coastal(r, c):
            h += float(g["housing_coast"])
        if "GRANARY" in city["bld"]:
            h += float(g["housing_granary"])
        if "PALACE" in city["bld"]:
            h += float(self.C["yields"]["palace"]["housing"])
        if self.classical and "BATH" in city["bld"]:
            h += float(self.r.items[self.BATH]["housing"])
        return h

    def city_yields(
        self, city: dict[str, Any], amen: dict[int, int] | None = None
    ) -> dict[str, float]:
        """Per-turn yields of a city (with owner-specific modifiers).

        S10: for a non-player city the result depends only on (its tile-city version, the tile-yield versions,
        pop, buildings, whether it has trade routes, owner); it is memoised on exactly that key. Player cities
        (policies, pantheon, golden / dark age, APPRENTICESHIP, routes) are always computed. ``amen``: the current
        :meth:`amenity_surplus` (S50), for callers that ask for several player cities.
        """
        owner = city["owner"]
        if owner == PLAYER:
            return self._city_yields_calc(city, amen)
        cid = city["id"]
        key = (
            self._tc_ver.get(cid, 0),
            self._yver,
            self._ycity_ver.get(cid, 0),
            city["pop"],
            tuple(city["bld"]),
            bool(city["routes"]),
            owner,
        )
        if self.loyalty and owner < self.n_major:
            key += (self._loyalty_level(city), city["loyalty"] >= 100.0)
        hit = self._ayield_cache.get(cid)
        if hit is not None and hit[0] == key:
            return dict(hit[1])
        y = self._city_yields_calc(city)
        self._ayield_cache[cid] = (key, dict(y))
        return y

    def _city_yields_calc(
        self, city: dict[str, Any], amen: dict[int, int] | None = None
    ) -> dict[str, float]:
        y = self.C["yields"]
        r, c = city["r"], city["c"]
        ver = self._tc_ver.get(city["id"], 0)
        ent = self._work_cache.get(city["id"])
        if ent is None or ent[0] != ver:
            rows, cols = self.grid.disk(r, c, int(y["work_radius"]))
            sel = (self.tile_city[rows, cols] == city["id"]) & ~(
                (rows == r) & (cols == c)
            )
            ent = (ver, rows[sel], cols[sel])
            self._work_cache[city["id"]] = ent
        rows, cols = ent[1], ent[2]
        mine_bonus = (
            self.medieval
            and city["owner"] == PLAYER
            and self.mine_bonus_tech >= 0
            and self.p["tech_done"][self.mine_bonus_tech]
        )
        # S08: worked-tile choice and sums depend only on (work tiles, tile yields, pop) -> memoised per city
        wkey = (ver, self._yver, self._ycity_ver.get(city["id"], 0))
        wc = None if mine_bonus else self._wsum_cache.get(city["id"])
        if wc is None or wc[0] != wkey:
            f = self.y_food[rows, cols]
            p = self.y_prod[rows, cols]
            if mine_bonus:
                # APPRENTICESHIP: +1 production on every mine (CONTRACT v0.3 §2.2)
                p = p + float(
                    self.r.techs[self.mine_bonus_tech]["effect"]["mine_production"]
                ) * (self.improvement[rows, cols] == IMP_MINE)
            g = self.y_gold[rows, cols]
            s = self.y_sci[rows, cols]
            w = y["tile_score_weights"]
            score = (
                f * w["food"] + p * w["production"] + g * w["gold"] + s * w["science"]
            )
            wc = (wkey, np.lexsort((np.arange(len(score)), -score)), f, p, g, s, {})
            if not mine_bonus:
                self._wsum_cache[city["id"]] = wc
        full_order, f, p, g, s, sums = wc[1], wc[2], wc[3], wc[4], wc[5], wc[6]
        n = min(int(city["pop"]), len(full_order))
        owner = city["owner"]
        culture_tiles = 0.0
        if n > 0:
            order = full_order[:n]
            tot4 = sums.get(n)
            if tot4 is None:
                tot4 = sums[n] = (
                    float(f[order].sum()),
                    float(p[order].sum()),
                    float(g[order].sum()),
                    float(s[order].sum()),
                )
            food, prod, gold, sci = tot4
            if owner == PLAYER and self.p["pantheon"] >= 0:
                imps = self.improvement[rows[order], cols[order]]
                eff = self.r.pantheons[self.p["pantheon"]]["effect"].get(
                    "improvement_yield", {}
                )
                for key, add in eff.items():
                    k = int((imps == self.r.improvement_by_key[key]).sum())
                    food += k * add.get("food", 0)
                    prod += k * add.get("production", 0)
                    culture_tiles += k * add.get("culture", 0)
        else:
            food = prod = gold = sci = 0.0
        cy = self.C["yields"]
        food += max(
            self.y_food.item(r, c), float(cy["city_center_min_food"])
        )  # .item() == float(arr[r, c])
        prod += max(self.y_prod.item(r, c), float(cy["city_center_min_production"]))
        gold += self.y_gold.item(r, c)
        sci += self.y_sci.item(r, c) + float(cy["citizen_science"]) * city["pop"]
        cul = float(cy["citizen_culture"]) * city["pop"] + culture_tiles
        faith = 0.0
        bld = city["bld"]
        if "PALACE" in bld:
            pal = cy["palace"]
            prod += pal["production"]
            sci += pal["science"]
            gold += pal["gold"]
            cul += pal["culture"]
        by = self._bld_yields
        for b in bld:
            t = by.get(b)
            if (
                t is not None
            ):  # S09: the same five ``ys.get(key, 0)`` terms, looked up once per rules
                food += t[0]
                prod += t[1]
                sci += t[2]
                cul += t[3]
                faith += t[4]
        if self.loyalty and city["loyalty"] < 100.0 and "MONUMENT" in bld:
            cul -= float(
                self.C["loyalty"]["monument_culture_at_max"]
            )  # the +1 of a city at maximum loyalty
        if "TRADING_POST" in bld:
            gold += float(self.C["rome_trajan"]["trading_post_gold"]) * (
                1 if city["routes"] else 0
            )
        if owner == PLAYER:
            pol = self.p["policies"]
            if pol[2] and city["capital"]:
                faith += 1.0
                gold += 1.0
            if pol[3]:
                prod += 1.0
            tr = self.r.items[self.TRADER]
            for route in city["routes"]:
                if route == "domestic":
                    food += tr["route_domestic"]["food"]
                    prod += tr["route_domestic"]["production"]
                else:
                    gold += tr["route_international"]["gold"]
                gold += float(self.C["rome_trajan"]["trading_post_gold"])
            if self.classical and self.p["age"] != 0:
                eff = self.C["era"]["age_effects"][
                    "golden" if self.p["age"] > 0 else "dark"
                ]
                if "all_yields" in eff:
                    k = 1.0 + float(eff["all_yields"])
                    food, prod, gold, sci, cul, faith = (
                        food * k,
                        prod * k,
                        gold * k,
                        sci * k,
                        cul * k,
                        faith * k,
                    )
                cul *= 1.0 + float(eff.get("culture", 0.0))
        elif 1 <= owner < self.n_major:
            d = self.diff
            prod *= 1.0 + float(d["ai_production_bonus"])
            gold *= 1.0 + float(d["ai_gold_bonus"])
            sci *= 1.0 + float(d["ai_science_bonus"])
            cul *= 1.0 + float(d["ai_culture_bonus"])
            faith *= 1.0 + float(d["ai_faith_bonus"])
        if self.loyalty and owner < self.n_major:
            k = float(self.C["loyalty"]["levels"][self._loyalty_level(city)]["yields"])
            if (
                k != 1.0
            ):  # food is left to the growth penalty (_grow), so it is not cut twice
                prod, gold, sci, cul, faith = (
                    prod * k,
                    gold * k,
                    sci * k,
                    cul * k,
                    faith * k,
                )
        out = {
            "food": food,
            "prod": prod,
            "gold": gold,
            "sci": sci,
            "cul": cul,
            "faith": faith,
            "upkeep": float(self.C["yields"]["food_per_citizen"]) * city["pop"],
        }
        if self.amenities and owner == PLAYER:
            a = (self.amenity_surplus() if amen is None else amen)[city["id"]]
            lv = self._amenity_level(a)
            if lv["yields"] != 1.0:
                for key in ("prod", "gold", "sci", "cul", "faith"):
                    out[key] *= lv["yields"]
            out["food"] *= lv["food"]
            out["amenity"] = (
                a  # read by _city_turn: growth uses the same table as the yields of the turn
            )
        return out

    def player_yields(self) -> dict[str, Any]:
        """Cached per-city and total player yields (recomputed when state changed)."""
        if not self.yields_dirty and self._pyield_cache is not None:
            return self._pyield_cache
        per: dict[int, dict[str, float]] = {}
        tot = {
            "food": 0.0,
            "prod": 0.0,
            "gold": 0.0,
            "sci": 0.0,
            "cul": 0.0,
            "faith": 0.0,
        }
        amen = self.amenity_surplus() if self.amenities else None
        for cid in self.owner_alive_cities(PLAYER):
            y = self.city_yields(self.cities[cid], amen)
            per[cid] = y
            for k in tot:
                tot[k] += y[k]
        maint = sum(self.it_maint[u["type"]] for u in self.units_of(PLAYER).values())
        tot["gold_net"] = tot["gold"] - maint
        self._pyield_cache = {"per": per, "tot": tot}
        self.yields_dirty = False
        return self._pyield_cache

    # ---------------------------------------------------------- production
    def slot_item(
        self, owner: int, slot: int, city: dict[str, Any] | None = None
    ) -> int:
        """Item index produced by CITY_PRODUCE ``slot``.

        stage='classical': Rome's unique replacements (LEGION, BATH). stage='medieval' adds the generic medieval
        tier (CONTRACT v0.3 §2.1). The highest unlocked tier wins; a unit without its strategic stockpile
        (iron < 10) falls back down the chain (CONTRACT v0.2.1). MEDIEVAL_WALLS need ``city`` with ANCIENT_WALLS.
        """
        if self.classical and owner == PLAYER:
            for item, tech, bld in self.slot_chain.get(slot, ()):
                if (
                    self.loyalty
                    and item == self.BATH
                    and city is not None
                    and (
                        "BATH" in city["bld"] or not self._fresh_water_or_mountain(city)
                    )
                ):
                    continue  # S49 (S45 §4.2): the slot returns to MONUMENT where no BATH is left to build
                if (
                    self.p["tech_done"][tech]
                    and self.has_strategic(PLAYER, item)
                    and (bld is None or (city is not None and bld in city["bld"]))
                ):
                    return item
        elif (
            self.medieval
            and 1 <= owner < self.n_major
            and self.turn >= int(self.ai_med["unit_tier_turn"])
        ):
            item = self.ai_med_slots.get(slot)
            if item is not None:
                bld = self.r.items[item].get("requires_building")
                if bld is None or (city is not None and bld in city["bld"]):
                    return item
        return slot

    def has_strategic(self, owner: int, item: int) -> bool:
        if owner != PLAYER:
            return True  # AI strategic economy is abstracted away
        st = self.C.get("strategic", {}).get("resources", {})
        return all(
            self.p[st[k]] >= float(v) for k, v in self.it_strategic[item].items()
        )

    def _consume_strategic(self, owner: int, item: int) -> None:
        if owner != PLAYER:
            return
        st = self.C["strategic"]["resources"]
        for k, v in self.it_strategic[item].items():
            self.p[st[k]] -= float(v)

    def item_cost_for(
        self, owner: int, slot: int, city: dict[str, Any] | None = None
    ) -> float:
        idx = self.slot_item(owner, slot, city)
        it = self.r.items[idx]
        before = 0
        if it["key"] == "SETTLER":
            before = self.players[owner]["settlers_trained"]
        elif it["key"] == "BUILDER":
            before = self.players[owner]["builders_trained"]
        return self.r.item_cost(idx, before)

    def prod_multiplier(
        self, owner: int, slot: int, city: dict[str, Any] | None = None
    ) -> float:
        if owner != PLAYER:
            return 1.0
        it = self.r.items[self.slot_item(owner, slot, city)]
        m = 1.0
        for i, on in enumerate(self.p["policies"]):
            if not on:
                continue
            eff = self.r.policies[i]["effect"]
            if eff.get("production_bonus_tag") and it.get(eff["production_bonus_tag"]):
                m += float(eff["production_bonus"])
            if eff.get("production_bonus_unit") == it["key"]:
                m += float(eff["production_bonus"])
        if self.p["pantheon"] >= 0:
            eff = self.r.pantheons[self.p["pantheon"]]["effect"]
            if eff.get("production_bonus_military") and it.get("military"):
                m += float(eff["production_bonus_military"])
        return m

    def districts_allowed(self, city: dict[str, Any]) -> int:
        return 1 + (city["pop"] - 1) // int(self.C["city"]["district_pop_step"])

    def trade_destination(self, city: dict[str, Any]) -> str | None:
        rng_ = int(self.C["city"]["trade_route_range"])
        for cid in self.owner_alive_cities(PLAYER):
            o = self.cities[cid]
            if cid != city["id"] and dist(o["r"], o["c"], city["r"], city["c"]) <= rng_:
                return "domestic"
        if self.loyalty:  # S49 (FoW): cities change owner out of sight, so only remembered ones can be a destination
            return (
                "international"
                if any(
                    not self.hostile(PLAYER, kc["owner"])
                    and dist(kc["r"], kc["c"], city["r"], city["c"]) <= rng_
                    for kc in self.known_cities.values()
                )
                else None
            )
        for cid in sorted(self.cities):
            o = self.cities[cid]
            if o["owner"] == PLAYER or self.hostile(PLAYER, o["owner"]):
                continue
            if (
                self.players[o["owner"]]["met"]
                and dist(o["r"], o["c"], city["r"], city["c"]) <= rng_
            ):
                return "international"
        return None

    def trade_capacity(self) -> int:
        return 1 if self.p["civic_done"][self.r.civic_by_key["FOREIGN_TRADE"]] else 0

    def can_produce(self, city: dict[str, Any], slot: int) -> bool:
        """Game-rule availability of production slot ``slot`` in a player city."""
        idx = self.slot_item(PLAYER, slot, city)
        it = self.r.items[idx]
        pt, pc = it.get("prereq_tech"), it.get("prereq_civic")
        if pt is not None and not self.p["tech_done"][self.r.tech_by_key[pt]]:
            return False
        if pc is not None and not self.p["civic_done"][self.r.civic_by_key[pc]]:
            return False
        kind = it["kind"]
        if kind == "unit":
            if city["pop"] < int(it.get("min_pop", 1)):
                return False
            return self.has_strategic(PLAYER, idx)
        if kind == "trader":
            in_prod = sum(
                1
                for ct in self.cities.values()
                if ct["owner"] == PLAYER
                and ct["prod"] == slot
                and ct["id"] != city["id"]
            )
            if self.p["trade_routes"] + in_prod >= self.trade_capacity():
                return False
            return self.trade_destination(city) is not None
        if it["key"] in city["bld"]:
            return False
        if it.get("requires_river") and not self.river[city["r"], city["c"]]:
            return False
        if it.get(
            "requires_fresh_water_or_mountain"
        ) and not self._fresh_water_or_mountain(city):
            return False
        if kind == "district":
            n = sum(1 for b in city["bld"] if b in ("HOLY_SITE", "CAMPUS"))
            if n >= self.districts_allowed(city):
                return False
        return True

    def _fresh_water_or_mountain(self, city: dict[str, Any]) -> bool:
        r, c = city["r"], city["c"]
        if self.river[r, c]:
            return True
        return any(self.terrain[r + dr, c + dc] == T_MOUNTAIN for dr, dc in DIRS)

    def _complete_item(self, city: dict[str, Any], slot: int) -> bool:
        owner = city["owner"]
        idx = self.slot_item(owner, slot, city)
        it = self.r.items[idx]
        kind = it["kind"]
        cost = self.item_cost_for(owner, slot, city)
        if kind == "unit":
            if self.spawn_unit(owner, idx, city["r"], city["c"], near=True) < 0:
                return False
            if self.classical and owner == PLAYER:
                self._consume_strategic(owner, idx)
                self._unit_firsts(idx)
            if it["key"] == "SETTLER":
                self.players[owner]["settlers_trained"] += 1
                city["pop"] = max(1, city["pop"] - int(it.get("pop_cost", 1)))
            elif it["key"] == "BUILDER":
                self.players[owner]["builders_trained"] += 1
        elif kind == "trader":
            if owner == PLAYER:
                dest = self.trade_destination(city)
                if dest is None:
                    return False
                city["routes"].append(dest)
                self.p["trade_routes"] += 1
                self._event("trade_route")
        elif kind == "building":
            if it.get("medieval_walls"):
                self._add_medieval_walls(city, int(it["wall_hp_add"]))
                if owner == PLAYER:
                    self._event("build_medieval_walls")
            elif it.get("walls"):
                self._add_walls(city)
                if self.classical and owner == PLAYER:
                    self._event("build_ancient_walls")
                    self._first_moment("first_ancient_walls", "first_ancient_walls")
            else:
                city["bld"].append(it["key"])
                if self.classical and owner == PLAYER and it["key"] == "WATER_MILL":
                    self._event("build_water_mill")
        elif kind == "unique_district":
            city["bld"].append(it["key"])
            if owner == PLAYER:
                self._first_moment(
                    "unique_district_" + it["key"], "unique_district_first"
                )
        elif kind == "district":
            city["bld"].append(it["key"])
            if owner == PLAYER:
                self._event("build_district")
                if not self.p["first_district"]:
                    self.p["first_district"] = True
                    self._moment("first_district")
        if owner == PLAYER:
            self.p["invest_total"] += cost
            if it.get("military"):
                self.p["invest_military"] += cost
            self.yields_dirty = True
        return True

    def buy_cost(
        self, owner: int, slot: int, city: dict[str, Any] | None = None
    ) -> float:
        return self.item_cost_for(owner, slot, city) * float(
            self.C["purchase"]["unit_gold_per_production"]
        )

    def tile_purchase(self, city: dict[str, Any]) -> tuple[int, int, float] | None:
        """Best purchasable tile (highest yield) adjacent to the city's borders."""
        cand = self._border_candidates(city)
        if not cand:
            return None
        best = None
        best_s = -1e9
        for r, c in cand:
            s = float(
                self.y_food[r, c]
                + self.y_prod[r, c]
                + 0.5 * self.y_gold[r, c]
                + self.y_sci[r, c]
            )
            if s > best_s:
                best_s, best = s, (r, c)
        assert best is not None
        pu = self.C["purchase"]
        d = dist(city["r"], city["c"], best[0], best[1])
        cost = (
            float(pu["tile_cost_standard"])
            + float(pu["tile_cost_per_distance_standard"]) * (d - 1)
        ) * self.speed
        return best[0], best[1], cost

    def _border_candidates(self, city: dict[str, Any]) -> list[tuple[int, int]]:
        """Unowned disk tiles adjacent to one of the city's tiles, in disk order."""
        rows, cols = self.grid.disk(
            city["r"], city["c"], int(self.C["border"]["max_radius"])
        )
        free = (
            self.tile_owner[rows, cols] < 0
        )  # S09: ownership filtered in one vector op, then scalar .item() reads
        tc, cid = self.tile_city, city["id"]
        out = []
        for r, c in zip(rows[free].tolist(), cols[free].tolist()):
            for dr, dc in DIRS:
                if tc.item(r + dr, c + dc) == cid:
                    out.append((r, c))
                    break
        return out

    def _acquire_tile(self, city: dict[str, Any], r: int, c: int) -> None:
        self.tile_owner[r, c] = city["owner"]
        self._vin += 1  # S10: tile_owner changed (vision input)
        self._tc_touch(self.tile_city[r : r + 1, c], city["id"])
        self.tile_city[r, c] = city["id"]
        if city["owner"] == PLAYER:
            self.yields_dirty = True

    def _border_growth(self, city: dict[str, Any], culture: float) -> None:
        b = self.C["border"]
        mult = 1.0
        if city["owner"] == PLAYER and self.p["pantheon"] >= 0:
            mult += float(
                self.r.pantheons[self.p["pantheon"]]["effect"].get(
                    "border_growth_bonus", 0.0
                )
            )
        city["cul_acc"] += culture * mult
        need = (
            float(b["cost_base_standard"])
            + (float(b["per_tile"]) * city["tiles_acq"]) ** float(b["exponent"])
        ) * self.speed
        if city["cul_acc"] >= need:
            cand = self._border_candidates(city)
            if cand:
                best = max(
                    cand,
                    key=lambda rc: (
                        float(self.y_food[rc] + self.y_prod[rc] + 0.5 * self.y_gold[rc])
                        + (1.0 if self.resource[rc] >= 0 else 0.0),
                        -rc[0],
                        -rc[1],
                    ),
                )
                self._acquire_tile(city, best[0], best[1])
                city["cul_acc"] -= need
                city["tiles_acq"] += 1
            else:
                city["cul_acc"] = need

    def _grow(
        self, city: dict[str, Any], food: float, upkeep: float, amenity: int = 0
    ) -> None:
        g = self.C["growth"]
        happy = (
            float(self._amenity_level(amenity)["growth"]) if amenity else 1.0
        )  # S50: 0 = no growth at all
        surplus = food - upkeep
        if surplus > 0:
            h = self.housing(city)
            mult_tab = g["housing_growth_multipliers"]
            pop = city["pop"]
            if pop >= h + 5:
                m = mult_tab["cap_plus_5"]
            elif pop >= h:
                m = mult_tab["at_cap"]
            elif pop >= h - 1:
                m = mult_tab["at_minus_1"]
            else:
                m = mult_tab["below_minus_1"]
            if city["owner"] == PLAYER and self.p["pantheon"] >= 0:
                m *= 1.0 + float(
                    self.r.pantheons[self.p["pantheon"]]["effect"].get(
                        "growth_bonus", 0.0
                    )
                )
            if self.classical and city["owner"] == PLAYER:
                if "BATH" in city["bld"]:
                    m *= 1.0 + float(self.r.items[self.BATH]["growth_bonus"])
                if self.p["age"] < 0:
                    m *= 1.0 + float(
                        self.C["era"]["age_effects"]["dark"].get("growth", 0.0)
                    )
            if self.loyalty and city["owner"] < self.n_major:
                m *= float(
                    self.C["loyalty"]["levels"][self._loyalty_level(city)]["growth"]
                )
            if happy != 1.0:
                m *= happy
            city["food"] += surplus * m
        else:
            city["food"] += surplus
        need = (
            float(g["base"])
            + float(g["per_pop"]) * (city["pop"] - 1)
            + (city["pop"] - 1) ** float(g["exponent"])
        ) * self.speed
        if city["food"] >= need:
            if happy > 0.0:  # a stopped city keeps what it has stored
                city["food"] -= need
                city["pop"] += 1
        elif city["food"] < 0:
            city["food"] = 0.0
            if city["pop"] > 1:
                city["pop"] -= 1

    # ============================================================ research
    def tech_for_slot(self, slot: int) -> int:
        """Tech index behind SELECT_TECH ``slot``: the tier-2 tech once the tier-1 tech is done (stage='medieval')."""
        t2 = self.tier2_by_slot.get(slot)
        if t2 is not None and self.p["tech_done"][slot]:
            return t2
        return slot

    def tech_available(self, i: int) -> bool:
        if self.p["tech_done"][i]:
            return False
        return all(
            self.p["tech_done"][self.r.tech_by_key[k]]
            for k in self.r.techs[i]["prereqs"]
        )

    def civic_available(self, i: int) -> bool:
        if self.p["civic_done"][i]:
            return False
        return all(
            self.p["civic_done"][self.r.civic_by_key[k]]
            for k in self.r.civics[i]["prereqs"]
        )

    def _boost_tech(self, i: int) -> None:
        if self.p["tech_boost"][i] or self.p["tech_done"][i]:
            return
        self.p["tech_boost"][i] = True
        self.p["tech_prog"][i] += float(
            self.C["boost"]["eureka_fraction"]
        ) * self.r.tech_cost(i)

    def _boost_civic(self, i: int) -> None:
        if self.p["civic_boost"][i] or self.p["civic_done"][i]:
            return
        self.p["civic_boost"][i] = True
        self.p["civic_prog"][i] += float(
            self.C["boost"]["inspiration_fraction"]
        ) * self.r.civic_cost(i)

    def _event(self, name: str, value: int | None = None) -> None:
        ev = self.p["events"]
        if value is None:
            ev[name] = int(ev.get(name, 0)) + 1
        else:
            ev[name] = max(int(ev.get(name, 0)), int(value))
        cnt = ev[name]
        for i, t in enumerate(self.r.techs):
            e = t.get("eureka")
            if e and e["event"] == name and cnt >= int(e["count"]):
                self._boost_tech(i)
        for i, cv in enumerate(self.r.civics):
            e = cv.get("inspiration")
            if e and e["event"] == name and cnt >= int(e["count"]):
                self._boost_civic(i)

    def _moment(self, key: str) -> None:
        val = int(self.C["era"]["moments"].get(key, 0))
        self.p["era_score"] += val
        self.p["moments"][key] = int(self.p["moments"].get(key, 0)) + 1

    def _classical_moment(self, key: str) -> None:
        val = int(self.C["era"]["classical_moments"].get(key, 0))
        self.p["era_score"] += val
        self.p["moments"][key] = int(self.p["moments"].get(key, 0)) + 1

    def _first_moment(self, flag: str, key: str) -> None:
        """Historic moment granted the first time ``flag`` happens (stage='classical' only)."""
        if not self.classical or flag in self.p["firsts"]:
            return
        self.p["firsts"].append(flag)
        self._classical_moment(key)

    def _count_archers_event(self) -> None:
        if self.medieval:
            n = sum(
                1 for u in self.units_of(PLAYER).values() if u["type"] == self.ARCHER
            )
            self._event("own_archers", n)

    def _unit_firsts(self, item: int) -> None:
        if item == self.LEGION:
            self.p["legions_trained"] += 1
            self._first_moment("unique_unit_LEGION", "unique_unit_first")
        elif item == self.ARCHER:
            self._first_moment("first_archer", "first_archer")
            self._count_archers_event()

    def _complete_tech(self, i: int) -> None:
        self.p["tech_done"][i] = True
        key = self.r.techs[i]["key"]
        if any(res.get("reveal_tech") == key for res in self.r.resources):
            self._recompute_tile_yields()
        self.yields_dirty = True

    def _complete_civic(self, i: int) -> None:
        self.p["civic_done"][i] = True
        if self.r.civics[i]["key"] == "CODE_OF_LAWS":
            self.p["government"] = True
        if self.classical and self.r.civics[i]["key"] == self.oligarchy.get(
            "unlocked_by"
        ):
            self.p["government"] = True
            self.p["gov_tier"] = int(self.oligarchy.get("tier", 1))
        if self.p["government"]:
            self.p["policy_window"] = True
            self.p["policy_toggles"] = 0
        self.yields_dirty = True

    def policy_unlocked(self, i: int) -> bool:
        key = self.r.policies[i]["unlocked_by"]
        return bool(self.p["civic_done"][self.r.civic_by_key[key]])

    def policy_toggle_legal(self, i: int) -> bool:
        if not self.p["government"] or not self.policy_unlocked(i):
            return False
        if self.p["policies"][i]:
            return True
        ptype = self.r.policies[i]["type"]
        slots = self.r.gov_slots if self.p["gov_tier"] < 1 else self.oligarchy["slots"]
        used = {t: 0 for t in ("military", "economic")}
        for j, on in enumerate(self.p["policies"]):
            if on:
                used[self.r.policies[j]["type"]] = (
                    used.get(self.r.policies[j]["type"], 0) + 1
                )
        if used[ptype] < int(slots.get(ptype, 0)):
            return True
        # wildcard slots take any card type once the typed slots are full
        overflow = sum(max(0, n - int(slots.get(t, 0))) for t, n in used.items())
        return overflow < int(slots.get("wildcard", 0))

    def pantheon_available(self, i: int) -> bool:
        return (
            self.p["pantheon"] < 0
            and not self.p["pantheons_taken"][i]
            and self.p["faith"] >= self.pantheon_threshold
        )

    def choose_pantheon(self, i: int) -> None:
        self.p["faith"] -= self.pantheon_threshold
        self.p["pantheon"] = i
        self.p["pantheons_taken"][i] = True
        eff = self.r.pantheons[i]["effect"]
        if eff.get("free_builder_in_capital"):
            cap = self.players[PLAYER]["capital"]
            if cap >= 0:
                ct = self.cities[cap]
                self.spawn_unit(PLAYER, self.BUILDER, ct["r"], ct["c"], near=True)
        self._event("found_pantheon")
        self._moment("pantheon_founded")
        self.yields_dirty = True

    # ============================================================ builders
    def improvement_for(self, r: int, c: int) -> int:
        """The single 'basic improvement' (action 26) the rules allow on this tile, or 0."""
        if self.improvement[r, c] != IMP_NONE or self.city_at[r, c] >= 0:
            return IMP_NONE
        res = int(self.resource[r, c])
        feat = int(self.feature[r, c])
        imp = IMP_NONE
        if res >= 0 and self.res_vis_class[r, c] > 0:
            imp = self.res_imp[res]
            if imp in (IMP_FARM, IMP_MINE, IMP_PASTURE, IMP_QUARRY) and feat != F_NONE:
                imp = IMP_NONE
        elif feat == F_NONE:
            t = int(self.terrain[r, c])
            if self.hills[r, c]:
                imp = IMP_MINE
            elif t in (T_GRASS, T_PLAINS):
                imp = IMP_FARM
        if imp != IMP_NONE:
            req = self.imp_tech[imp]
            if req is not None and not self.p["tech_done"][req]:
                return IMP_NONE
        return imp

    def chop_kind(self, r: int, c: int) -> str | None:
        if self.city_at[r, c] >= 0:
            return None
        feat = int(self.feature[r, c])
        req = self.C["chop"]["required_tech"]
        if feat == F_WOODS:
            k = "WOODS"
        elif feat == F_RAINFOREST:
            k = "RAINFOREST"
        elif feat == F_MARSH:
            k = "MARSH"
        else:
            k = None
        if k is not None:
            return k if self.p["tech_done"][self.r.tech_by_key[req[k]]] else None
        res = int(self.resource[r, c])
        if (
            res >= 0
            and self.res_class[res] == "bonus"
            and self.improvement[r, c] == IMP_NONE
        ):
            ht = self.r.resources[res].get("harvest_tech")
            if ht is None or self.p["tech_done"][self.r.tech_by_key[ht]]:
                return "BONUS_RESOURCE"
        return None

    def chop_progress(self) -> float:
        ch = self.C["chop"]
        return max(
            sum(self.p["tech_done"]) / float(ch["total_techs"]),
            sum(self.p["civic_done"]) / float(ch["total_civics"]),
        )

    def chop_yields(self, kind: str, r: int, c: int) -> dict[str, float]:
        """GS harvest formula: base * (1 + 9 * progress) * speed, per yield type."""
        ch = self.C["chop"]
        mult = (1.0 + float(ch["progress_scale"]) * self.chop_progress()) * self.speed
        out: dict[str, float] = {}
        for ykind, base in ch["base_yields"][kind].items():
            if ykind == "auto":
                ykind = self.r.resources[int(self.resource[r, c])].get(
                    "harvest_yield", "food"
                )
            out[ykind] = out.get(ykind, 0.0) + float(base) * mult
        return out

    def builder_can_act(self, u: dict[str, Any]) -> tuple[bool, bool]:
        """(can_improve, can_chop) for a player builder on its current tile."""
        if (
            self.it_class[u["type"]] != UNIT_CLASS_BUILDER
            or u["charges"] <= 0
            or u["mp"] <= 0
        ):
            return False, False
        r, c = u["r"], u["c"]
        if self.tile_owner[r, c] != u["owner"]:
            return False, False
        return self.improvement_for(r, c) != IMP_NONE, self.chop_kind(r, c) is not None

    def legion_can_chop(self, u: dict[str, Any]) -> bool:
        """Rome's Legion spends its build charge to harvest (CONTRACT v0.2 action 27)."""
        if not self.it_chop_charges[u["type"]] or u["charges"] <= 0 or u["mp"] <= 0:
            return False
        r, c = u["r"], u["c"]
        return (
            bool(self.tile_owner[r, c] == u["owner"])
            and self.chop_kind(r, c) is not None
        )

    def can_farm_hills(self, u: dict[str, Any]) -> bool:
        """CONTRACT v0.2 action 92: Farm on flat-free hills grassland/plains (no feature, no known resource,
        no improvement), independent of action 26 which builds the default Mine there."""
        if (
            not self.classical
            or self.it_class[u["type"]] != UNIT_CLASS_BUILDER
            or u["charges"] <= 0
            or u["mp"] <= 0
        ):
            return False
        r, c = u["r"], u["c"]
        if (
            self.tile_owner[r, c] != u["owner"]
            or self.city_at[r, c] >= 0
            or not self.hills[r, c]
        ):
            return False
        if self.feature[r, c] != F_NONE or self.improvement[r, c] != IMP_NONE:
            return False
        if self.resource[r, c] >= 0 and self.res_vis_class[r, c] > 0:
            return False  # only resources the player can see block it (no hidden-resource leak)
        return int(self.terrain[r, c]) in (T_GRASS, T_PLAINS)

    def build_farm_hills(self, u: dict[str, Any]) -> None:
        r, c = u["r"], u["c"]
        self.improvement[r, c] = IMP_FARM
        self._tile_changed(r, c)
        if u["owner"] == PLAYER:
            self._event("improve_tile")
        self._use_charge(u)
        self._refresh_tile_yields()

    def _use_charge(self, u: dict[str, Any]) -> None:
        u["charges"] -= 1
        u["mp"] = 0
        u["acted"] = True
        if u["charges"] <= 0 and not self.it_military[u["type"]]:
            self.remove_unit(u["id"])

    def build_improvement(self, u: dict[str, Any]) -> None:
        r, c = u["r"], u["c"]
        imp = self.improvement_for(r, c)
        self.improvement[r, c] = imp
        self._tile_changed(r, c)
        res = int(self.resource[r, c])
        if u["owner"] == PLAYER:
            self._event("improve_tile")
            if imp == IMP_QUARRY:
                self._event("build_quarry")
            if imp == IMP_PASTURE:
                self._event("build_pasture")
            if imp == IMP_FARM and res >= 0:
                self._event("farm_resource")
            if self.medieval and imp == IMP_MINE:
                self._event("build_mine")
            if imp == IMP_MINE and res >= 0:
                self._event("mine_resource")
                if self.r.resources[res]["key"] == "IRON":
                    self._event("mine_iron")
            if res >= 0:
                self._first_moment(
                    f"improve_resource_{self.r.resources[res]['key']}",
                    "resource_type_first_improved",
                )
        self._use_charge(u)
        self._refresh_tile_yields()

    def chop(self, u: dict[str, Any]) -> None:
        r, c = u["r"], u["c"]
        kind = self.chop_kind(r, c)
        assert kind is not None
        gains = self.chop_yields(kind, r, c)
        if kind == "BONUS_RESOURCE":
            self.resource[r, c] = -1
        else:
            self.feature[r, c] = F_NONE
        self._tile_changed(r, c)
        city = self.cities[int(self.tile_city[r, c])]
        prod = gains.get("production", 0.0)
        if prod > 0:
            if city["prod"] >= 0:
                city["prog"][city["prod"]] += prod
            else:
                city["overflow"] += prod
            self.p["cum_production"] += prod
        if gains.get("food", 0.0) > 0:
            city["food"] += gains["food"]
        if gains.get("gold", 0.0) > 0:
            self.p["gold"] += gains["gold"]
            self.p["cum_gold"] += gains["gold"]
        if u["owner"] == PLAYER:
            self.p["chops"] += 1
        self._use_charge(u)
        self._refresh_tile_yields()

    # ============================================================== vision
    # arrays a refresh reads (inputs) or writes (outputs); the skip requires the very same objects
    _VISION_ARRAYS = (
        "tile_owner",
        "village",
        "camp",
        "mil",
        "civ",
        "sup",
        "city_at",
        "visible",
        "explored",
        "mem_owner",
        "mem_village",
        "mem_camp",
    )
    vision_skip = (
        True  # S10: set False (class or instance) to always run the full refresh
    )

    def touch_vision(self) -> None:
        """S10: declare an out-of-band write to a vision input array (tests / tools editing arrays directly)."""
        self._vin += 1
        self._vis_last = None

    def refresh_vision(self, allow_skip: bool = False) -> None:
        uv, cv = self.unit_vision, self.city_vision
        cities = self.cities
        # S09: the union of the vision disks depends only on where the player's units / cities stand, so it is
        # memoised on that exact position tuple (any move, spawn, loss or new city gives a new key)
        key = (
            uv,
            cv,
            tuple([(u["r"], u["c"]) for u in self.units_of(PLAYER).values()]),
            tuple(
                [
                    (cities[cid]["r"], cities[cid]["c"])
                    for cid in self.owner_alive_cities(PLAYER)
                ]
            ),
        )
        # S10: refresh skip. Visibility, exploration, the tile memories and the meet scan are pure functions of
        # (positions, tile_owner, village, camp, occupancy, city_at) -- unit owners never change in place -- and
        # re-applying them is idempotent. When the positions, the input version and every array object are those
        # of the last full refresh, only the public snapshot of the seen foreign cities (pop / HP / walls change
        # without touching any array) is re-read. Only the env's per-action refresh opts in (``allow_skip``).
        last = self._vis_last
        if (
            allow_skip
            and self.vision_skip
            and last is not None
            and last[0] == self._vin
            and last[1] == key
        ):
            arrs = last[2]
            if all(getattr(self, n) is a for n, a in zip(self._VISION_ARRAYS, arrs)):
                self._update_known_cities(last[3])
                return
        base = self._vis_base
        if key != self._vis_base_key or base is None:
            base = np.zeros(self.grid.shape, dtype=np.uint8)
            fp = self._vision_footprint
            srcs = [fp(r, c, uv) for r, c in key[2]] + [fp(r, c, cv) for r, c in key[3]]
            if srcs:
                base.reshape(-1)[np.concatenate(srcs)] = 1
            self._vis_base_key, self._vis_base = key, base
        # own territory is visible: (disks | own tiles) & on-map, as 0 / 1 uint8 (a new array every call)
        vis = np.bitwise_or(base, self.tile_owner == PLAYER)
        vis &= self._onmap_u8
        self.visible = vis
        self.explored |= vis
        idx = np.flatnonzero(
            vis.view(np.bool_)
        )  # vis holds exactly 0 / 1; the bool view scans faster
        self._vis_idx_src, self._vis_idx = vis, idx
        to = self.tile_owner.take(idx)
        np.put(self.mem_owner, idx, _MEM_OWNER_LUT[to + 1])
        np.put(self.mem_village, idx, self.village.take(idx))
        np.put(
            self.mem_camp, idx, self.camp.take(idx) >= 0
        )  # bool -> uint8 0 / 1 on write
        # known cities (public snapshot of last seen state)
        seen_cities = self.city_at.take(idx)
        seen = sorted(seen_cities[seen_cities >= 0].tolist())
        if (
            self.fog_city_memory
        ):  # S44: forget a remembered city once its empty tile is seen
            for cid in [
                k
                for k, kc in self.known_cities.items()
                if k not in self.cities and vis.item(kc["r"], kc["c"])
            ]:
                del self.known_cities[cid]
        self._update_known_cities(seen)
        self._meet_scan(to, idx)
        self._vis_last = (
            self._vin,
            key,
            tuple(getattr(self, n) for n in self._VISION_ARRAYS),
            seen,
        )

    def _update_known_cities(self, seen: list[int]) -> None:
        for cid in seen:
            ct = self.cities[cid]
            if ct["owner"] != PLAYER:
                self.known_cities[ct["id"]] = {
                    "owner": ct["owner"],
                    "r": ct["r"],
                    "c": ct["c"],
                    "pop": ct["pop"],
                    "hp": self.city_total_hp(ct),
                    "walls": ct["walls"],
                    "def": self.city_strength(ct),
                    "capital": ct["capital"],
                }

    def _meet_scan(self, to: np.ndarray, idx: np.ndarray) -> None:
        players = self.players
        if all(players[pid]["met"] for pid in range(1, self.BARB)):
            return  # S08: nobody left to meet -- the scan below could not change anything
        seen_owners = set(to.tolist())
        units = self.units
        own_d = self.units_of(PLAYER)
        for uid in self.visible_unit_ids(idx):
            if (
                uid not in own_d
            ):  # S09: == owner != PLAYER (owner index), skipped without a dict lookup
                seen_owners.add(units[uid]["owner"])
        for pid in sorted(seen_owners):
            if 1 <= pid < self.BARB and not self.players[pid]["met"]:
                self.players[pid]["met"] = True
                if pid < self.n_major:
                    self._event("meet_civilization")
                    self._moment("meet_civilization")
                else:
                    self._event("meet_city_state", self.known_cs())
                    self._moment("meet_city_state")

    def _vision_footprint(self, r: int, c: int, radius: int) -> np.ndarray:
        """Flat indices of the (array-clipped) vision disk around (r, c); memoised."""
        key = (r, c, radius)
        idx = self._vis_fp.get(key)
        if idx is None:
            g = self.grid
            off = DISKS[radius]
            rr = np.clip(off[:, 0] + r, 0, g.rows - 1)
            cc = np.clip(off[:, 1] + c, 0, g.cols - 1)
            idx = self._vis_fp[key] = rr * g.cols + cc
        return idx

    def visible_flat(self) -> np.ndarray:
        """S09: flat indices of the currently visible tiles (shared, do not modify)."""
        if self._vis_idx_src is self.visible:
            return self._vis_idx
        return np.flatnonzero(self.visible)

    def visible_unit_ids(self, idx: np.ndarray) -> list[int]:
        """Ids of every unit standing on the tiles of flat indices ``idx`` (occupancy layers mil/civ/sup)."""
        ids = np.concatenate(
            (self.mil.take(idx), self.civ.take(idx), self.sup.take(idx))
        )
        return ids[ids >= 0].tolist()

    def known_civs(self) -> int:
        return sum(1 for pid in range(1, self.n_major) if self.players[pid]["met"])

    def known_cs(self) -> int:
        return sum(
            1 for pid in range(self.n_major, self.BARB) if self.players[pid]["met"]
        )

    # ============================================================ barbarians
    def _spawn_camp(self, initial: bool = False) -> None:
        b = self.C["barbarians"]
        if len(self.camps) >= int(b["max_camps"]):
            return
        g = self.grid
        ok = (
            g.onmap
            & self.passable[self.terrain]
            & (self.tile_owner < 0)
            & (self.city_at < 0)
        )
        ok &= (self.mil < 0) & (self.civ < 0) & (self.village == 0) & (self.camp < 0)
        if not initial:
            ok &= self.visible == 0
        if not ok.any():
            return
        anchors = [(ct["r"], ct["c"]) for ct in self.cities.values()]
        anchors += [
            tuple(p["start"])
            for p in self.players
            if p["kind"] in ("player", "major", "cs") and p["start"][0] >= 0
        ]
        mdc = int(b["camp_min_city_distance"])
        mdu = int(b["camp_min_unit_distance"])
        # S08: tiles closer than the minimum distances are stamped out with (memoised) disks instead of
        # building candidate x anchor distance matrices -- same candidate set, same row-major order
        # S09: all stamps are gathered as memoised flat disk indices and written with a single scatter
        near = np.zeros(g.shape, dtype=bool)
        stamps: list[np.ndarray] = []
        if mdc > 0:
            stamps += [g.disk_flat(int(ar), int(ac), mdc - 1) for ar, ac in anchors]
        if mdu > 0:
            for pid, us in self.uidx.items():
                if pid != self.BARB:
                    stamps += [
                        g.disk_flat(u["r"], u["c"], mdu - 1) for u in us.values()
                    ]
        if stamps:
            near.reshape(-1)[np.concatenate(stamps)] = True
        rr, cc = np.nonzero(ok & ~near)
        idx = np.arange(len(rr))
        if len(idx) == 0:
            return
        k = int(idx[int(self.rng.integers(len(idx)))])
        r, c = int(rr[k]), int(cc[k])
        cid = self.next_camp
        self.next_camp += 1
        self.camps[cid] = {
            "id": cid,
            "r": r,
            "c": c,
            "alert_turn": -1,
            "target": -1,
            "last_spawn": self.turn,
        }
        self._nearest_camp_memo = {}
        self.camp[r, c] = cid
        self._vin += 1  # S10: camp changed (vision input)
        gid = self.spawn_unit(
            self.BARB, self.WARRIOR, r, c, near=False, role="garrison"
        )
        if gid >= 0:
            self.units[gid]["home"] = cid
        sid = self.spawn_unit(self.BARB, self.SCOUT, r, c, near=True, role="bscout")
        if sid >= 0:
            self.units[sid]["home"] = cid

    def _clear_camp(self, cid: int, by_owner: int) -> None:
        cp = self.camps.pop(cid)
        self._nearest_camp_memo = {}
        self.camp[cp["r"], cp["c"]] = -1
        self._vin += 1  # S10: camp changed (vision input)
        if by_owner == PLAYER:
            self.p["gold"] += (
                float(self.C["barbarians"]["camp_clear_gold_standard"]) * self.speed
            )
            self.p["camps_cleared"] += 1
            self._event("clear_camp")
            mo = self.C["era"]["moments"]
            near = any(
                hex_dist(ct["r"] - cp["r"], ct["c"] - cp["c"])
                <= int(mo["barbarian_camp_near_radius"])
                for ct in self.cities.values()
                if ct["owner"] == PLAYER
            )
            self._moment(
                "barbarian_camp_cleared_near" if near else "barbarian_camp_cleared_far"
            )
        for u in list(self.units.values()):
            if u["owner"] == self.BARB and u["home"] == cid:
                u["home"] = -1
                if u["role"] == "garrison":
                    u["role"] = "raider"

    # ========================================================= AI movement
    def _step_toward(
        self, u: dict[str, Any], tr: int, tc: int, allow_attack: bool = True
    ) -> bool:
        """Greedy one-tile step (or attack) toward a target. Returns True if acted."""
        r, c = u["r"], u["c"]
        best = None
        best_d = hex_dist(tr - r, tc - c)
        for dr, dc in DIRS:
            nr, nc = r + dr, c + dc
            ddr, ddc = tr - nr, tc - nc
            d = (abs(ddr) + abs(ddc) + abs(ddr + ddc)) // 2  # hex_dist, inlined (S08)
            if d >= best_d:
                continue
            k = self.move_kind(u, nr, nc)
            if k == MK_ILLEGAL or (not allow_attack and k != MK_MOVE):
                continue
            best, best_d = (nr, nc, k), d
        if best is None:
            # blocked (own units / terrain): try a sideways move that keeps the distance
            cur = hex_dist(tr - r, tc - c)
            for d in self._perm6():
                dr, dc = DIRS[d]
                nr, nc = r + dr, c + dc
                if hex_dist(tr - nr, tc - nc) == cur and self._can_step(u, nr, nc):
                    self.do_move(u, nr, nc, MK_MOVE)
                    return False
            return False
        self.do_move(u, best[0], best[1], best[2])
        return True

    def _perm6(self) -> list[int]:
        """Random order of the 6 directions == ``self.rng.permutation(6).tolist()`` (S09).

        ``Generator.permutation(n)`` is ``arange(n)`` + ``Generator.shuffle``, and shuffling a Python list runs
        the same Fisher-Yates loop (one ``random_interval(i)`` draw for i = 5..1), so the result and the
        bit-generator state afterwards are identical; it just skips the ndarray round trip.
        """
        order = [0, 1, 2, 3, 4, 5]
        self.rng.shuffle(order)
        return order

    def _random_step(
        self,
        u: dict[str, Any],
        anchor: tuple[int, int] | None,
        radius: int,
        stay_owner: int | None = None,
    ) -> bool:
        r, c = u["r"], u["c"]
        for d in self._perm6():
            dr, dc = DIRS[d]
            nr, nc = r + dr, c + dc
            if anchor is not None:
                ddr, ddc = nr - anchor[0], nc - anchor[1]
                if (
                    abs(ddr) + abs(ddc) + abs(ddr + ddc)
                ) // 2 > radius:  # hex_dist, inlined (S08)
                    continue
            if stay_owner is not None and self.tile_owner.item(nr, nc) != stay_owner:
                continue
            if self._can_step(u, nr, nc):  # S10: == (move_kind(...) == MK_MOVE)
                self.do_move(u, nr, nc, MK_MOVE)
                return True
        return False

    def _adjacent_attack(self, u: dict[str, Any]) -> bool:
        """Attack an adjacent hostile (melee) or in-range target (ranged) if any."""
        if u["mp"] <= 0 or u["attacked"]:
            return False
        if self.it_ranged[u["type"]] > 0:
            tg = self.ranged_targets(u)
            if tg:
                _, tr, tc = tg[0]
                self.ranged_attack(u, tr, tc)
                return True
            return False
        if self.it_combat[u["type"]] <= 0:
            return False
        r, c = u["r"], u["c"]
        for dr, dc in DIRS:
            nr, nc = r + dr, c + dc
            k = self.move_kind(u, nr, nc)
            if k in (MK_ATTACK_UNIT, MK_ATTACK_CITY, MK_CAPTURE_CITY, MK_CAPTURE_CIV):
                self.do_move(u, nr, nc, k)
                return True
        return False

    def _threat_map(self) -> np.ndarray:
        """Tiles within distance 2 of any unit that could be hostile to someone."""
        t = np.zeros(self.grid.shape, dtype=bool)
        war = any(p["at_war"] for p in self.players)
        # S09: the clipped radius-2 disks are the memoised flat vision footprints (same clip, same tiles)
        fp = self._vision_footprint
        srcs = [fp(u["r"], u["c"], 2) for u in self.units_of(self.BARB).values()]
        if war:
            srcs += [fp(u["r"], u["c"], 2) for u in self.units_of(PLAYER).values()]
        if srcs:
            t.reshape(-1)[np.concatenate(srcs)] = True
        return t

    # ============================================================= turn end
    def end_turn(self) -> dict[str, Any]:
        """Process the end of the current turn for every player. Returns the L2 summary."""
        py = self.player_yields()
        tot = py["tot"]
        # ---- player cities ----
        for cid in self.owner_alive_cities(PLAYER):
            city = self.cities[cid]
            y = py["per"][cid]
            self._city_turn(city, y)
        p = self.p
        p["cum_science"] += tot["sci"]
        p["cum_culture"] += tot["cul"]
        p["cum_production"] += tot["prod"]
        p["cum_gold"] += max(0.0, tot["gold_net"])
        if self.track_yield_gap:
            self._add_yield_gap(PLAYER, tot)
        # research
        if p["cur_tech"] >= 0:
            i = p["cur_tech"]
            p["tech_prog"][i] += tot["sci"]
            if p["tech_prog"][i] >= self.r.tech_cost(i):
                p["sci_overflow"] = p["tech_prog"][i] - self.r.tech_cost(i)
                p["tech_prog"][i] = self.r.tech_cost(i)
                p["cur_tech"] = -1
                self._complete_tech(i)
        else:
            p["sci_overflow"] += tot["sci"]
        if p["cur_civic"] >= 0:
            i = p["cur_civic"]
            p["civic_prog"][i] += tot["cul"]
            if p["civic_prog"][i] >= self.r.civic_cost(i):
                p["cul_overflow"] = p["civic_prog"][i] - self.r.civic_cost(i)
                p["civic_prog"][i] = self.r.civic_cost(i)
                p["cur_civic"] = -1
                self._complete_civic(i)
        else:
            p["cul_overflow"] += tot["cul"]
        p["faith"] += tot["faith"]
        p["gold"] += tot["gold_net"]
        if p["gold"] < 0.0:
            # bankrupt: clamp to zero and disband one maintenance-costing unit (game rule)
            p["gold"] = 0.0
            costly = [
                u
                for u in self.units_of(PLAYER).values()
                if self.it_maint[u["type"]] > 0
            ]
            if costly:
                self.remove_unit(max(costly, key=lambda x: x["id"])["id"])
        total_pop = sum(self.cities[c]["pop"] for c in self.owner_alive_cities(PLAYER))
        self._event("total_population", total_pop)
        if self.classical:
            self._accumulate_strategic()
        # player units heal / reset
        self._units_heal_reset(PLAYER)

        # ---- AI, city-states, barbarians ----
        self._ai_turn()
        self._barbarian_turn()
        self._city_strikes()
        for pid in range(1, self.BARB):
            self._units_heal_reset(pid)
        self._units_heal_reset(self.BARB)
        if self.war_weariness:
            self._weariness_turn()
        if self.loyalty:
            self._loyalty_turn()

        if self.peace_treaty and any(
            pl["at_war"] and self._publicly_alive(pl)
            for pl in self.players[1 : self.n_major]
        ):
            self.p["war_turns"] += (
                1  # metric only: turns that end at war with at least one major
            )
        ended = self.turn
        self.turn += 1
        for city in self.cities.values():
            city["bought"] = False
            city["visited"] = False
            city["struck"] = False
        if self.classical and ended == self.ancient_end_turn:
            self._enter_classical_era()
        if self.medieval and ended == self.classical_end_turn:
            self._enter_medieval_era()
        self.yields_dirty = True
        self.refresh_vision()
        return self.l2_summary(ended)

    def _accumulate_strategic(self) -> None:
        st = self.C["strategic"]
        add = float(st["per_tile_per_turn_online"])
        cap = float(st["stockpile_cap"])
        own = (self.tile_owner == PLAYER) & (self.res_vis_class > 0)
        for key, pkey in st["resources"].items():
            rid = self.res_by_key[key]
            n = int(
                np.count_nonzero(
                    own
                    & (self.resource == rid)
                    & (self.improvement == self.res_imp[rid])
                )
            )
            if n:
                self.p[pkey] = min(cap, self.p[pkey] + add * n)

    def _enter_classical_era(self) -> None:
        """T30 -> T31 (CONTRACT v0.2 §4): judge the Ancient era score, start the Classical era."""
        score = int(self.p["era_score"])
        if score >= self.golden_threshold:  # classical MVP 14 / 6 (CONTRACT v0.2.1)
            age = 1
        elif score < self.dark_threshold:
            age = -1
        else:
            age = 0
        self.p["ancient_era_score"] = score
        self.p["era_score"] = 0
        self.p["era"] = 1
        self.p["age"] = age
        self.yields_dirty = True

    def _enter_medieval_era(self) -> None:
        """T55 -> T56 (CONTRACT v0.3 §4): judge the era score gained in the Classical era, start the Medieval era."""
        tr = self.C["era"]["medieval_transition"]
        delta = int(self.p["era_score"])
        if delta >= int(tr["golden_delta"]):
            age = 1
        elif delta < int(tr["dark_delta"]):
            age = -1
        else:
            age = 0
        self.p["classical_era_score"] = delta
        self.p["era_score"] = 0
        self.p["era"] = 2
        self.p["age"] = age
        self.yields_dirty = True

    def _city_turn(self, city: dict[str, Any], y: dict[str, float]) -> None:
        self._grow(city, y["food"], y["upkeep"], y.get("amenity", 0))
        slot = city["prod"]
        if slot >= 0:
            city["prog"][slot] += (
                y["prod"] * self.prod_multiplier(city["owner"], slot, city)
                + city["overflow"]
            )
            city["overflow"] = 0.0
            cost = self.item_cost_for(city["owner"], slot, city)
            # _complete_item() False -> stall (no spawn tile / no trade destination)
            if city["prog"][slot] >= cost and self._complete_item(city, slot):
                city["overflow"] = city["prog"][slot] - cost
                city["prog"][slot] = 0.0
                city["prod"] = -1
        else:
            city["overflow"] += y["prod"]
        self._border_growth(city, y["cul"])
        self._heal_city(city)

    def _units_heal_reset(self, owner: int) -> None:
        heal = self.C["heal"]
        for u in self.units_of(owner).values():
            if not u["acted"] and u["hp"] < 100:
                r, c = u["r"], u["c"]
                ca = self.city_at[r, c]
                if ca >= 0 and self.cities[ca]["owner"] == owner:
                    h = heal["city"]
                elif self.tile_owner[r, c] == owner:
                    h = heal["friendly"]
                elif self.tile_owner[r, c] < 0:
                    h = heal["neutral"]
                else:
                    h = heal["enemy"]
                u["hp"] = min(100, u["hp"] + int(h))
            u["mp"] = self.it_moves[u["type"]]
            u["acted"] = False
            u["attacked"] = False
            u["done"] = False

    def _heal_city(self, city: dict[str, Any]) -> None:
        """End-of-turn city HP / wall HP regeneration (+heal_per_turn)."""
        mx = self.city_max_hp(city)
        heal = int(self.C["city"]["heal_per_turn"])
        if self.medieval:
            # CONTRACT v0.3.2: no city-HP regen while under siege; wall repair only after 3 undamaged turns
            # (under_siege() has no side effects: skip it when there is nothing to heal anyway)
            used = (
                0
                if city["hp"] >= mx or self.under_siege(city)
                else min(heal, max(0, mx - city["hp"]))
            )
            city["hp"] += used
            if city["walls"] and self.wall_repair_ready(city):
                city["wall_hp"] = min(
                    int(city["walls_hp"]), int(city.get("wall_hp", 0)) + heal - used
                )
        elif self.classical and city["walls"]:
            # heal the city first, the remainder repairs the walls
            used = min(heal, max(0, mx - city["hp"]))
            city["hp"] += used
            city["wall_hp"] = min(
                int(city["walls_hp"]), int(city.get("wall_hp", 0)) + heal - used
            )
        else:
            city["hp"] = min(mx, city["hp"] + heal)

    def _city_strikes(self) -> None:
        """Walled cities strike the weakest hostile unit within range (auto, all owners).

        stage='classical': the player's cities do not auto-fire; the agent controls them via action 94.
        """
        rng_ = int(self.C["city"]["strike_range"])
        for cid in sorted(self.cities):
            city = self.cities.get(cid)
            if city is None or (
                self.C["city"]["strike_needs_walls"] and not city["walls"]
            ):
                continue
            if self.classical and city["owner"] == PLAYER:
                continue
            rows, cols = self.grid.disk(city["r"], city["c"], rng_)
            best = None
            for r, c in zip(rows.tolist(), cols.tolist()):
                mid = int(self.mil[r, c])
                if mid >= 0 and self.hostile(city["owner"], self.units[mid]["owner"]):
                    u = self.units[mid]
                    if best is None or (u["hp"], u["id"]) < (best["hp"], best["id"]):
                        best = u
            if best is not None:
                self._strike(city, best)

    def _strike(self, city: dict[str, Any], target: dict[str, Any]) -> None:
        fight = self._fight_begin(
            city["owner"], target["owner"], target["r"], target["c"]
        )
        sa = self.city_strength(city)
        sd = self.unit_strength(target, True, city["owner"])
        target["hp"] = round(target["hp"] - self._damage(sa, sd))
        if target["hp"] <= 0:
            self._kill(target, city["owner"], None)
        self._fight_end(fight)

    # ------------------------------------------------- CONTRACT v0.2 actions
    def strike_target(self, city: dict[str, Any]) -> dict[str, Any] | None:
        """Action 94 target: lowest-HP visible hostile unit within range (ties: nearest, then id)."""
        if not self.classical or city["owner"] != PLAYER or city.get("struck"):
            return None
        if self.C["city"]["strike_needs_walls"] and not city["walls"]:
            return None
        rows, cols = self.grid.disk(
            city["r"], city["c"], int(self.C["city"]["strike_range"])
        )
        best = None
        best_key = None
        for r, c in zip(rows.tolist(), cols.tolist()):
            mid = int(self.mil[r, c])
            if mid < 0 or not self.visible[r, c]:
                continue
            u = self.units[mid]
            if not self.hostile(PLAYER, u["owner"]):
                continue
            key = (u["hp"], hex_dist(r - city["r"], c - city["c"]), u["id"])
            if best_key is None or key < best_key:
                best, best_key = u, key
        return best

    def city_strike(self, city: dict[str, Any]) -> None:
        target = self.strike_target(city)
        assert target is not None
        city["struck"] = True
        self._strike(city, target)

    def _publicly_alive(self, pl: dict[str, Any]) -> bool:
        # S47: a civ eliminated out of sight still counts (``defeat_known`` exists with the option only)
        return bool(pl["alive"] or not pl.get("defeat_known", True))

    def _in_truce(self, pl: dict[str, Any]) -> bool:
        return bool(
            self.turn < pl.get("truce_until", 0)
        )  # S48: the key exists with ``peace_treaty`` only

    def declare_war_candidates(self) -> list[int]:
        return [
            pid
            for pid in range(1, self.n_major)
            if self._publicly_alive(self.players[pid])
            and self.players[pid]["met"]
            and not self.players[pid]["at_war"]
            and not self._in_truce(self.players[pid])
        ]

    def can_declare_war(self) -> bool:
        return (
            self.classical
            and self.p["declared_turn"] != self.turn
            and bool(self.declare_war_candidates())
        )

    def declare_war_nearest(self, r: int, c: int) -> int:
        """Action 93: declare war on the nearest met, not-yet-hostile major AI.

        Distance uses only public memory (last-seen cities of that civ); civs with no seen city rank last.
        """
        pid = self._nearest_remembered(self.declare_war_candidates(), r, c)
        self._start_war(pid)
        self.p["wars_declared"] += 1
        self.p["declared_turn"] = self.turn
        self._assign_war_raiders(pid)
        return pid

    def _nearest_remembered(self, pids: list[int], r: int, c: int) -> int:
        """The civ with the nearest remembered city (public ``known_cities`` only); ties: lowest id."""

        def key(pid: int) -> tuple[int, int]:
            ds = [
                hex_dist(kc["r"] - r, kc["c"] - c)
                for kc in self.known_cities.values()
                if kc["owner"] == pid
            ]
            return (min(ds) if ds else 10**6, pid)

        return min(pids, key=key)

    def _start_war(self, pid: int) -> None:
        self.players[pid]["at_war"] = True
        if self.peace_treaty:
            self.players[pid]["war_since"] = self.turn

    # ------------------------------------------------- S48 (S45 §1.4, §5.1 b2) opt-in peace treaties
    def peace_candidates(self) -> list[int]:
        """Majors the player may ask for peace now. Public facts only: the war, its length, the last refusal.

        Neither the chance of a refusal nor an elimination out of sight shows here.
        """
        if not self.peace_treaty:
            return []
        first = self.turn - int(
            self.C["peace_treaty"]["min_war_turns"]
        )  # latest declaration old enough
        return [
            pid
            for pid in range(1, self.n_major)
            if self.players[pid]["at_war"]
            and self.players[pid]["war_since"] <= first
            and self.players[pid]["peace_retry"] <= self.turn
            and self._publicly_alive(self.players[pid])
        ]

    def propose_peace_nearest(self, r: int, c: int) -> bool:
        """Action 92 in PH_CITY: ask the nearest :meth:`peace_candidates` civ for peace; True = accepted.

        No random draw: the AI refuses while it is militarily superior (the ``_ai_war_check`` test). S49: a civ that
        was eliminated out of sight answers by the same test with its strength at that moment (``defeat_mil``), so
        neither answer tells that it is gone.
        """
        rule = self.C["peace_treaty"]
        pid = self._nearest_remembered(self.peace_candidates(), r, c)
        pl = self.players[pid]
        if self._ai_superior(pid):
            pl["peace_retry"] = self.turn + int(rule["refusal_cooldown_turns"])
            self.p["peace_refusals"] += 1
            return False
        pl.update(
            at_war=False, war_since=-1, truce_until=self.turn + int(rule["truce_turns"])
        )
        self.p["peace_count"] += 1
        if (
            self.war_weariness
        ):  # only the weariness of this war goes, not that of the others
            pl["weariness"] -= min(
                int(self.C["war_weariness"]["treaty_relief"]), pl["weariness"]
            )
            self.yields_dirty = True
        for u in self.units_of(pid).values():  # the raiders stand down
            if u["role"] == "war":
                u["role"] = ""
        return True

    def upgrade_cost(self, old_item: int, new_item: int) -> float:
        """Civ6 GS (CONTRACT v0.2.1): (2 * (new_cost_std - old_cost_std) + 10) * speed_multiplier."""
        up = self.r.upgrades
        delta = float(self.r.items[new_item]["cost_standard"]) - float(
            self.r.items[old_item]["cost_standard"]
        )
        return (
            float(up["cost_delta_multiplier"]) * delta + float(up["base_std"])
        ) * self.speed

    def upgrade_target(self, u: dict[str, Any]) -> int:
        """Action 95: item index the unit can upgrade to right now, or -1."""
        if not self.classical or u["owner"] != PLAYER or u["mp"] <= 0 or u["attacked"]:
            return -1
        path = self.upgrade_paths.get(u["type"])
        if path is None or self.tile_owner[u["r"], u["c"]] != PLAYER:
            return -1
        new, tech = path
        if not self.p["tech_done"][tech] or self.p["gold"] < self.upgrade_cost(
            u["type"], new
        ):
            return -1
        return new if self.has_strategic(PLAYER, new) else -1

    def upgrade_unit(self, u: dict[str, Any]) -> None:
        new = self.upgrade_target(u)
        assert new >= 0
        cost = self.upgrade_cost(u["type"], new)
        self.p["gold"] -= cost
        self._consume_strategic(PLAYER, new)
        u["type"] = new
        u["charges"] = int(self.r.items[new].get("charges", 0))
        u["mp"] = 0
        u["acted"] = True
        u["fort"] = False
        u["done"] = True
        if self.it_class[new] in (UNIT_CLASS_MELEE, UNIT_CLASS_CAVALRY):
            pl = self.players[PLAYER]
            pl["best_melee"] = max(int(pl.get("best_melee", 0)), self.it_combat[new])
        self.p["invest_total"] += cost
        self.p["invest_military"] += cost
        self._unit_firsts(new)
        self.yields_dirty = True

    # ------------------------------------------------------------------ AI
    def _ai_medieval_upgrades(self, pid: int) -> None:
        """Deity AI medieval tier-up (CONTRACT v0.3 §4, abstracted): upgrade a few old units per turn for free."""
        ups = {
            self.r.item_by_key[k]: self.r.item_by_key[v]
            for k, v in self.ai_med["unit_upgrades"].items()
        }
        left = int(self.ai_med["units_upgraded_per_turn"])
        pl = self.players[pid]
        for uid in self.owner_units(pid):
            if left <= 0:
                break
            u = self.units[uid]
            new = ups.get(u["type"])
            if new is None:
                continue
            u["type"] = new
            u["charges"] = int(self.r.items[new].get("charges", 0))
            if self.it_class[new] in (UNIT_CLASS_MELEE, UNIT_CLASS_CAVALRY):
                pl["best_melee"] = max(
                    int(pl.get("best_melee", 0)), self.it_combat[new]
                )
            left -= 1

    def _ai_turn(self) -> None:
        ab = self.C["ai_behaviour"]
        threat = self._threat_map()
        for pid in range(1, self.BARB):
            pl = self.players[pid]
            if not pl["alive"]:
                continue
            is_cs = pl["kind"] == "cs"
            cities = self.owner_alive_cities(pid)
            units = self.owner_units(pid)
            # S09: one pass over the owner's units (same counts as the three per-uid generator sums)
            n_mil = n_set = n_bld = 0
            it_mil, settler, builder = self.it_military, self.SETTLER, self.BUILDER
            for u in self.units_of(pid).values():
                ut = u["type"]
                if it_mil[ut]:
                    n_mil += 1
                if ut == settler:
                    n_set += 1
                elif ut == builder:
                    n_bld += 1
            melee, ranged = self.WARRIOR, self.SLINGER
            ac = ab.get("classical", {})
            if self.classical and not is_cs and self.turn >= int(ac["unit_tier_turn"]):
                melee = self.r.item_by_key[ac["melee_unit"]]
                ranged = self.r.item_by_key[ac["ranged_unit"]]
            am = self.ai_med
            med_tier = (
                self.medieval and not is_cs and self.turn >= int(am["unit_tier_turn"])
            )
            if med_tier:  # slots 1/6 resolve to MAN_AT_ARMS / CROSSBOWMAN for AI majors (slot_item)
                melee, ranged = int(am["melee_slot"]), int(am["ranged_slot"])
                if (
                    self._ai_med_upgrades
                    and self.turn % int(am.get("upgrade_every_n_turns", 1)) == 0
                ):  # v0.3.1: 1 unit every 2 turns
                    self._ai_medieval_upgrades(pid)
            for cid in cities:
                city = self.cities[cid]
                y = self.city_yields(city)
                if self.track_yield_gap and not is_cs:
                    self._add_yield_gap(pid, y)
                if (
                    self.ai_noncapital_walls and not is_cs
                ):  # S44: replaces the two capital-only rules below
                    if city["prod"] < 0 and self._ai_wall_turn(pid, city, cities):
                        city["prod"] = self.WALLS
                        city["overflow"] = min(
                            city["overflow"], y["prod"]
                        )  # S43 §1.2: no one-turn wall from the bank
                elif (
                    city["prod"] < 0
                    and self.classical
                    and not is_cs
                    and city["capital"]
                    and not city["walls"]
                    and self._ai_cls_walls
                    and self.turn >= int(ac["capital_walls_turn"])
                ):
                    city["prod"] = self.WALLS
                    if self.ai_capital_wall_overflow_cap:  # S69: as S43 §1.2 above
                        city["overflow"] = min(city["overflow"], y["prod"])
                if (
                    not self.ai_noncapital_walls
                    and city["prod"] < 0
                    and med_tier
                    and self._ai_med_walls
                    and city["capital"]
                    and city["walls"]
                    and "MEDIEVAL_WALLS" not in city["bld"]
                    and self.turn >= int(am["capital_walls_turn"])
                ):
                    city["prod"] = (
                        self.WALLS
                    )  # resolves to MEDIEVAL_WALLS (city has ANCIENT_WALLS)
                    if self.ai_capital_wall_overflow_cap:
                        city["overflow"] = min(city["overflow"], y["prod"])
                if city["prod"] < 0:
                    if is_cs:
                        if n_mil < int(ab["city_state_max_warriors"]):
                            city["prod"] = self.WARRIOR
                    elif (
                        len(cities) < int(ab["target_cities"])
                        and city["pop"] >= int(ab["settler_min_pop"])
                        and n_set == 0
                        and not any(
                            self.cities[c]["prod"] == self.SETTLER for c in cities
                        )
                    ):
                        city["prod"] = self.SETTLER
                    elif len(units) < int(ab["max_units_per_ai"]):
                        if n_mil < int(ab["garrison_per_city"]) * len(cities) + 3:
                            city["prod"] = melee if (cid + self.turn) % 3 else ranged
                        elif n_bld < len(cities):
                            city["prod"] = self.BUILDER
                        else:
                            city["prod"] = melee
                self._city_turn(city, y)
            # units
            units = self.owner_units(pid)
            cap = pl["capital"]
            cap_pos = (
                (self.cities[cap]["r"], self.cities[cap]["c"])
                if cap >= 0
                else tuple(pl["start"])
            )
            garrisoned = {self.cities[c]["id"]: False for c in cities}
            for uid in units:
                u = self.units.get(uid)
                if u is None:
                    continue
                ut = u["type"]
                if ut == self.SETTLER:
                    self._ai_settler(u, cap_pos)
                    continue
                if ut == self.BUILDER:
                    r, c = u["r"], u["c"]
                    if (
                        self.tile_owner.item(r, c) == pid
                        and self.improvement.item(r, c) == IMP_NONE
                        and self.city_at.item(r, c) < 0
                        and self.feature.item(r, c) == F_NONE
                        and self.terrain.item(r, c) in (T_GRASS, T_PLAINS)
                        and self.rng.random() < 0.5
                    ):
                        self.improvement[r, c] = (
                            IMP_MINE if self.hills.item(r, c) else IMP_FARM
                        )
                        self._tile_changed(r, c)
                        u["charges"] -= 1
                        if u["charges"] <= 0:
                            self.remove_unit(uid)
                            continue
                        self._refresh_tile_yields()
                    else:
                        self._random_step(u, cap_pos, 4, stay_owner=pid)
                    continue
                if u["role"] == "war" and u["hp"] < int(ab["war_retreat_hp"]):
                    # wounded attackers fall back toward their capital to heal
                    if hex_dist(u["r"] - cap_pos[0], u["c"] - cap_pos[1]) > 1:
                        self._step_toward(u, cap_pos[0], cap_pos[1], allow_attack=False)
                    continue
                # S14: ndarray.item() scalar reads (plain bool / int, same truth value and dict key as the
                # numpy scalars: hash(np.int64(k)) == hash(k))
                if threat.item(u["r"], u["c"]) and self._adjacent_attack(u):
                    continue
                ca = self.city_at.item(u["r"], u["c"])
                if ca >= 0 and ca in garrisoned and not garrisoned[ca]:
                    garrisoned[ca] = True
                    u["fort"] = True
                    continue
                if pl["at_war"] and u["role"] == "war":
                    tgt = self._nearest_player_city(u["r"], u["c"])
                    if tgt is not None:
                        for _ in range(2):
                            if u["mp"] <= 0 or u["id"] not in self.units:
                                break
                            if not self._step_toward(u, tgt[0], tgt[1]):
                                break
                        continue
                if is_cs:
                    home = (
                        (self.cities[cities[0]]["r"], self.cities[cities[0]]["c"])
                        if cities
                        else cap_pos
                    )
                    self._random_step(u, home, 2)
                    continue
                # hunt a nearby barbarian camp, else explore
                camp = self._nearest_camp(cap_pos, int(ab["explore_radius"]))
                if camp is not None and u["id"] % 2 == 0:
                    self._step_toward(u, camp[0], camp[1])
                else:
                    self._random_step(u, cap_pos, int(ab["explore_radius"]))
            if not is_cs:
                self._ai_war_check(pid, cap_pos)
                if pl["at_war"]:
                    self._assign_war_raiders(pid)
                if not pl["pantheon_done"] and self.turn >= pl["pantheon_turn"]:
                    pl["pantheon_done"] = True
                    k = int(self.rng.integers(int(self.C["pantheon_pool_size"])))
                    if k < 6:
                        free = [i for i in range(6) if not self.p["pantheons_taken"][i]]
                        if free:
                            self.p["pantheons_taken"][free[k % len(free)]] = True
            self._ai_world_events(pid, cities)

    def _ai_next_wall_open(self, city: dict[str, Any]) -> bool:
        """``ai_noncapital_walls``: is the next wall level of this AI major's city unlocked and still missing?

        Capitals keep the T35 / T62 rules and difficulty switches; other cities use the
        ``ai_behaviour.noncapital_walls`` turns of the difficulty (S43 §1.3).
        """
        ab = self.C["ai_behaviour"]
        cap = city["capital"]
        if not city["walls"]:
            on = self._ai_cls_walls if cap else self._ai_nc_walls_turn is not None
            return (
                self.classical
                and on
                and self.turn
                >= int(
                    ab["classical"]["capital_walls_turn"]
                    if cap
                    else self._ai_nc_walls_turn
                )
            )
        if (
            not self.medieval
            or "MEDIEVAL_WALLS" in city["bld"]
            or self.turn < int(self.ai_med["unit_tier_turn"])
        ):
            return False
        on = self._ai_med_walls if cap else self._ai_nc_med_walls_turn is not None
        return on and self.turn >= int(
            self.ai_med["capital_walls_turn"] if cap else self._ai_nc_med_walls_turn
        )

    def _ai_wall_turn(self, pid: int, city: dict[str, Any], cities: list[int]) -> bool:
        """``ai_noncapital_walls``: may this idle city start a wall now?

        One wall per civ at a time, the capital first, then ascending city id (the order of the caller's loop).
        """
        if not self._ai_next_wall_open(city) or any(
            self.cities[c]["prod"] == self.WALLS for c in cities
        ):
            return False
        cap = self.players[pid]["capital"]
        return (
            city["capital"] or cap < 0 or not self._ai_next_wall_open(self.cities[cap])
        )

    def _ai_settler(self, u: dict[str, Any], cap_pos: tuple[int, int]) -> None:
        pid = u["owner"]
        r, c = u["r"], u["c"]
        if u["tr"] < 0 or not self.can_settle(pid, u["tr"], u["tc"]):
            ab = self.C["ai_behaviour"]
            rows, cols = self.grid.disk(
                cap_pos[0], cap_pos[1], int(ab["settle_search_max"])
            )
            dr0, dc0 = rows - cap_pos[0], cols - cap_pos[1]
            dcap = (np.abs(dr0) + np.abs(dc0) + np.abs(dr0 + dc0)) // 2
            to = self.tile_owner[rows, cols]
            ok = (dcap >= int(ab["settle_search_min"])) & (
                self.settle_block[rows, cols] == 0
            )
            ok &= self.passable[self.terrain[rows, cols]] & ((to < 0) | (to == pid))
            ok &= (self.camp[rows, cols] < 0) & (self.city_at[rows, cols] < 0)
            best = None
            if ok.any():
                rows, cols = rows[ok], cols[ok]
                dr1, dc1 = rows - r, cols - c
                dself = (np.abs(dr1) + np.abs(dc1) + np.abs(dr1 + dc1)) // 2
                score = (
                    self.y_food[rows, cols]
                    + self.y_prod[rows, cols]
                    + 0.6 * self.river[rows, cols]
                    - 0.15 * dself
                    + 0.3 * self.rng.random(len(rows))
                )
                k = int(np.argmax(score))
                best = (int(rows[k]), int(cols[k]))
            if best is None:
                u["stuck"] += 1
                if u["stuck"] > 3 and self.can_settle(pid, r, c):
                    self.remove_unit(u["id"])
                    self.found_city(pid, r, c)
                return
            u["tr"], u["tc"] = best
        if (r, c) == (u["tr"], u["tc"]):
            self.remove_unit(u["id"])
            self.found_city(pid, r, c)
            return
        moved = False
        for _ in range(2):
            if u["mp"] <= 0:
                break
            if not self._step_toward(u, u["tr"], u["tc"], allow_attack=False):
                break
            moved = True
            if (u["r"], u["c"]) == (u["tr"], u["tc"]) and self.can_settle(
                pid, u["r"], u["c"]
            ):
                self.remove_unit(u["id"])
                self.found_city(pid, u["r"], u["c"])
                return
        if not moved:
            u["stuck"] += 1
            if u["stuck"] > 2:
                u["tr"], u["tc"] = -1, -1
                if self.can_settle(pid, r, c):
                    self.remove_unit(u["id"])
                    self.found_city(pid, r, c)

    def _nearest_player_city(self, r: int, c: int) -> tuple[int, int] | None:
        best = None
        bd = 10**9
        for cid in self.owner_alive_cities(PLAYER):
            ct = self.cities[cid]
            d = hex_dist(ct["r"] - r, ct["c"] - c)
            if d < bd:
                bd, best = d, (ct["r"], ct["c"])
        return best

    def _nearest_camp(
        self, pos: tuple[int, int], radius: int
    ) -> tuple[int, int] | None:
        # S08: memoised until a camp is created or cleared (camp positions never change otherwise)
        key = (pos[0], pos[1], radius)
        memo = self._nearest_camp_memo
        if key in memo:
            return memo[key]
        memo[key] = best = self._nearest_camp_scan(pos, radius)
        return best

    def _nearest_camp_scan(
        self, pos: tuple[int, int], radius: int
    ) -> tuple[int, int] | None:
        best = None
        bd = radius + 1
        pr, pc = pos
        for cp in self.camps.values():  # insertion order == ascending camp id
            dr, dc = cp["r"] - pr, cp["c"] - pc
            d = (abs(dr) + abs(dc) + abs(dr + dc)) // 2
            if d < bd:
                bd, best = d, (cp["r"], cp["c"])
        return best

    def _ai_war_check(self, pid: int, cap_pos: tuple[int, int]) -> None:
        ab = self.C["ai_behaviour"]
        pl = self.players[pid]
        if (
            pl["at_war"]
            or not pl["met"]
            or self.turn < int(ab["war_min_turn"])
            or self._in_truce(pl)
        ):
            return
        target = self._nearest_player_city(cap_pos[0], cap_pos[1])
        if target is None or hex_dist(
            target[0] - cap_pos[0], target[1] - cap_pos[1]
        ) > int(ab["war_capital_distance"]):
            return
        chance = float(
            ab["war_declare_chance_superior"]
            if self._ai_superior(pid)
            else ab["war_declare_chance"]
        )
        if self.rng.random() < chance:
            self._start_war(pid)
            self._assign_war_raiders(pid)

    def _ai_superior(self, pid: int) -> bool:
        ratio = float(self.C["ai_behaviour"]["war_superiority_ratio"])
        pl = self.players[pid]
        # S49: ``defeat_mil`` exists only for a major eliminated out of sight with ``peace_treaty`` on
        mil = (
            pl["defeat_mil"]
            if "defeat_mil" in pl
            else self.owner_military_strength(pid)
        )
        return mil >= ratio * self.military_strength()

    def owner_military_strength(self, pid: int) -> float:
        """Sum of base strengths of an AI's military units (incl. Deity combat bonus)."""
        bonus = float(self.diff["ai_combat_bonus"]) if 1 <= pid < self.n_major else 0.0
        return float(
            sum(
                max(self.it_combat[u["type"]], self.it_ranged[u["type"]]) + bonus
                for u in self.units.values()
                if u["owner"] == pid and self.it_military[u["type"]]
            )
        )

    def _assign_war_raiders(self, pid: int) -> None:
        """Keep up to ``war_raiders`` non-garrison melee units marching on the player."""
        want = int(self.C["ai_behaviour"]["war_raiders"])
        uids = self.owner_units(pid)
        have = sum(1 for uid in uids if self.units[uid]["role"] == "war")
        for uid in uids:
            if have >= want:
                break
            u = self.units[uid]
            if (
                u["role"] != "war"
                and self.it_military[u["type"]]
                and self.it_combat[u["type"]] > 0
                and self.it_ranged[u["type"]] == 0
                and self.city_at[u["r"], u["c"]] < 0
            ):
                u["role"] = "war"
                have += 1

    def _ai_world_events(self, pid: int, cities: list[int]) -> None:
        """Abstracted AI scouting: villages/camps near AI cities get popped/cleared."""
        if not cities:
            return
        tv = self.C["tribal_village"]
        bb = self.C["barbarians"]
        for cid in cities:
            ct = self.cities[cid]
            if self.rng.random() < float(tv["ai_pop_chance_per_turn"]):
                rows, cols = self.grid.disk(ct["r"], ct["c"], int(tv["ai_pop_radius"]))
                sel = self.village[rows, cols] > 0
                if sel.any():
                    k = int(np.flatnonzero(sel)[0])
                    self.village[rows[k], cols[k]] = 0
                    self._vin += 1  # S10: village changed (vision input)
            if self.rng.random() < float(bb["ai_clear_chance_per_turn"]):
                for camp_id in sorted(self.camps):
                    cp = self.camps[camp_id]
                    if (
                        hex_dist(cp["r"] - ct["r"], cp["c"] - ct["c"])
                        <= int(bb["ai_clear_radius"])
                        and self.mil[cp["r"], cp["c"]] < 0
                    ):
                        self._clear_camp(camp_id, pid)
                        break

    # ----------------------------------------------------------- barbarians
    def _barbarian_turn(self) -> None:
        b = self.C["barbarians"]
        if self.turn % int(b["new_camp_every_turns"]) == 0:
            self._spawn_camp()
        for cid in sorted(self.camps):
            cp = self.camps.get(cid)
            if cp is None:
                continue
            if (
                cp["alert_turn"] >= 0
                and self.turn >= cp["alert_turn"]
                and cp["target"] in self.cities
            ):
                raiders = sum(
                    1
                    for u in self.units_of(self.BARB).values()
                    if u["home"] == cid and u["role"] == "raider"
                )
                if raiders < int(b["max_raiders_per_camp"]) and self.turn - cp[
                    "last_spawn"
                ] >= int(b["raid_spawn_every_turns"]):
                    types = b["raider_types"]
                    ut = self.r.item_by_key[types[int(self.rng.integers(len(types)))]]
                    uid = self.spawn_unit(
                        self.BARB, ut, cp["r"], cp["c"], near=True, role="raider"
                    )
                    if uid >= 0:
                        self.units[uid]["home"] = cid
                        cp["last_spawn"] = self.turn
        det = int(b["scout_detect_radius"])
        for uid in self.owner_units(self.BARB):
            u = self.units.get(uid)
            if u is None:
                continue
            role = u["role"]
            if role == "garrison":
                self._adjacent_attack(u)
                continue
            if role == "bscout":
                cp = self.camps.get(u["home"])
                if cp is None:
                    u["role"] = "raider"
                    continue
                if cp["alert_turn"] < 0:
                    tgt = self._city_within(u["r"], u["c"], det)
                    if tgt is not None:
                        cp["alert_turn"] = self.turn + int(b["alert_delay_turns"])
                        cp["target"] = tgt
                        cp["last_spawn"] = -999
                self._random_step(u, (cp["r"], cp["c"]), 10)
                continue
            # raider
            if self._adjacent_attack(u):
                continue
            cp = self.camps.get(u["home"])
            tgt_id = cp["target"] if cp is not None else -1
            if tgt_id not in self.cities:
                near = self._city_within(u["r"], u["c"], 12)
                tgt_id = -1 if near is None else near
            if tgt_id in self.cities:
                ct = self.cities[tgt_id]
                for _ in range(2):
                    if u["id"] not in self.units or u["mp"] <= 0:
                        break
                    if not self._step_toward(u, ct["r"], ct["c"]):
                        break
            else:
                self._random_step(u, None, 0)

    def _city_within(self, r: int, c: int, radius: int) -> int | None:
        best = None
        bd = radius + 1
        for cid, ct in self.cities.items():  # insertion order == ascending city id
            dr, dc = ct["r"] - r, ct["c"] - c
            d = (abs(dr) + abs(dc) + abs(dr + dc)) // 2
            if d < bd:
                bd, best = d, cid
        return best

    # ============================================================ reporting
    def military_strength(self) -> int:
        s = 0
        it_mil, it_combat, it_ranged = self.it_military, self.it_combat, self.it_ranged
        for u in self.units_of(PLAYER).values():
            ut = u["type"]
            if it_mil[ut]:
                s += max(it_combat[ut], it_ranged[ut])
        return int(s)

    def l2_summary(self, turn: int) -> dict[str, Any]:
        py = self.player_yields()
        tot = py["tot"]
        cities = self.owner_alive_cities(PLAYER)
        return {
            "turn": int(turn),
            "cities_count": len(cities),
            "total_pop": int(sum(self.cities[c]["pop"] for c in cities)),
            "gold": float(round(self.p["gold"], 4)),
            "gold_pt": float(round(tot["gold_net"], 4)),
            "science_pt": float(round(tot["sci"], 4)),
            "culture_pt": float(round(tot["cul"], 4)),
            "faith": float(round(self.p["faith"], 4)),
            "faith_pt": float(round(tot["faith"], 4)),
            "era_score": int(self.p["era_score"]),
            "explored_tiles": int(self.explored.sum()),
            "known_civs": self.known_civs(),
            "known_city_states": self.known_cs(),
            "barb_camps_seen": int(self.mem_camp.sum()),
            "techs_completed": int(sum(self.p["tech_done"])),
            "civics_completed": int(sum(self.p["civic_done"])),
            "military_strength": self.military_strength(),
        }
