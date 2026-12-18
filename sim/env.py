"""CONTRACT v0.1 environment: ``Civ6EraEnv`` (sim/env.py).

Headless Civilization VI (Gathering Storm) Ancient-era MVP simulator:
Rome/Trajan, Pangaea STANDARD (84x54, 8 civs, 12 city-states), Deity,
Online speed, T1..T30.

Interface (docs/CONTRACT_v0.1.md):
- ``reset(seed=..., options={"snapshot": ...})`` -> ``(obs, info)``
- ``step(action)`` -> ``(obs, reward, terminated, truncated, info)``
- ``export_snapshot()`` -> JSON-serialisable dict; ``state_hash()`` -> SHA-256

Public-information principle: every observation tensor is built from the
player's own knowledge layers (``explored``/``visible``/remembered owner,
village and camp memories, last-seen foreign cities, currently visible
foreign units). The hidden ``World`` state is never exposed.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import zlib
from typing import Any, Callable, Optional

import numpy as np

from sim.hexgrid import DIRS, HALF, PATCH, RANGED_OFFSETS
from sim.rules import UNIT_CLASS_BUILDER, UNIT_CLASS_SETTLER, load_rules
from sim.world import MK_ILLEGAL, PLAYER, World

# ---- CONTRACT v0.1 action indices ----
A_PASS = 0
A_MOVE = 1          # 1..6
A_RANGED = 7        # 7..24
A_SETTLE = 25
A_IMPROVE = 26
A_CHOP = 27
A_FORTIFY = 28
A_PROMOTE = 29
A_PRODUCE = 30      # 30..45
A_BUY = 46          # 46..51
A_TECH = 52         # 52..67
A_CIVIC = 68        # 68..77
A_POLICY = 78       # 78..85
A_PANTHEON = 86     # 86..91
A_RESERVED = 92     # 92..95

PH_TECH, PH_CIVIC, PH_POLICY, PH_PANTHEON, PH_CITY, PH_UNIT, PH_TURN = range(7)

DEFAULT_CONFIG: dict[str, Any] = {
    "stage": "ancient",
    "max_turns": 30,
    "reward_mode": "sparse",
    "player_civ": "ROME_TRAJAN",
    "map_type": "PANGAEA",
    "map_size": "STANDARD",
    "difficulty": "DEITY",
    "game_speed": "ONLINE",
    "data_dir": "data",
}

OBS_SPEC: dict[str, tuple[tuple[int, ...], Any]] = {
    "global": ((32,), np.float32),
    "local_map": ((PATCH, PATCH, 14), np.float32),
    "cities": ((8, 16), np.float32),
    "cities_mask": ((8,), np.bool_),
    "units": ((24, 16), np.float32),
    "units_mask": ((24,), np.bool_),
    "tech_civic": ((32,), np.float32),
    "action_mask": ((96,), np.bool_),
}

_ARRAY_FIELDS = (
    "terrain", "hills", "feature", "river", "resource", "village", "improvement", "road",
    "tile_city", "tile_owner", "city_at", "camp", "mil", "civ",
    "explored", "visible", "mem_owner", "mem_village", "mem_camp",
)
_SNAPSHOT_VERSION = 1


def _enc(a: np.ndarray) -> dict[str, Any]:
    return {
        "dtype": str(a.dtype),
        "shape": list(a.shape),
        "z": base64.b64encode(zlib.compress(np.ascontiguousarray(a).tobytes(), 1)).decode("ascii"),
    }


def _dec(d: dict[str, Any]) -> np.ndarray:
    raw = zlib.decompress(base64.b64decode(d["z"]))
    return np.frombuffer(raw, dtype=np.dtype(d["dtype"])).reshape(d["shape"]).copy()


def _int_keys(d: dict[str, Any]) -> dict[int, Any]:
    return {int(k): v for k, v in d.items()}


class Civ6EraEnv:
    ACTION_SPACE_SIZE: int = 96
    MAX_CITIES: int = 8
    MAX_UNITS: int = 24
    LOCAL_PATCH_SIZE: int = 17

    def __init__(self, config: Optional[dict[str, Any]] = None) -> None:
        cfg = dict(DEFAULT_CONFIG)
        if config:
            cfg.update(config)
        if cfg["player_civ"] != "ROME_TRAJAN" or cfg["map_type"] != "PANGAEA":
            raise ValueError("S01 supports only player_civ=ROME_TRAJAN, map_type=PANGAEA")
        if cfg["stage"] != "ancient":
            raise ValueError("S01 supports only stage='ancient' (T1~T30)")
        if cfg["reward_mode"] not in ("sparse", "stage1_neutral_end"):
            raise ValueError(f"Unknown reward_mode {cfg['reward_mode']!r}")
        self.config = cfg
        self.rules = load_rules(cfg["data_dir"], cfg["game_speed"], cfg["difficulty"], cfg["map_size"])
        self.max_turns = int(cfg["max_turns"])
        # Optional hook (not part of the JSON config): terminal reward for
        # reward_mode="stage1_neutral_end" survivors, e.g. rl/rewards.py.
        self.terminal_reward_fn: Optional[Callable[[dict[str, Any]], float]] = cfg.get("terminal_reward_fn")
        self.world: World | None = None
        self._obs: dict[str, np.ndarray] | None = None
        self._mask: np.ndarray = np.zeros(96, dtype=np.bool_)
        self._t_terrain_norm: np.ndarray | None = None

    # ================================================================= API
    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        snap = (options or {}).get("snapshot")
        self.world = World(self.rules, self.max_turns)
        if snap is not None:
            self._restore(snap)
            if self.done:
                self._mask = np.zeros(96, dtype=np.bool_)
                self._mask[A_PASS] = True
            else:
                self._mask = self._compute_mask()
        else:
            if seed is None:
                seed = int(np.random.SeedSequence().entropy % (2 ** 31))
            self.world.new_game(int(seed))
            self.phase = PH_TECH
            self.active_city = -1
            self.active_unit = -1
            self.done = False
            self.terminated = False
            self.truncated = False
            self.last_summary: dict[str, Any] | None = None
            self.ended_turn = -1
            self._advance(collect=[])
        self._prepare_static()
        obs = self._build_obs()
        info = self._info(turn_ended=False, summaries=[])
        return obs, info

    def step(self, action: int) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        if self.world is None:
            raise RuntimeError("call reset() before step()")
        if self.done:
            raise RuntimeError("episode is over; call reset()")
        if isinstance(action, np.ndarray) and action.shape == () and np.issubdtype(action.dtype, np.integer):
            action = action.item()
        if isinstance(action, (bool, np.bool_)) or not isinstance(action, (int, np.integer)):
            raise ValueError(f"action must be an int in [0, 96), got {action!r}")
        a = int(action)
        if not 0 <= a < self.ACTION_SPACE_SIZE or not self._mask[a]:
            raise ValueError(f"illegal action {a} for decision_phase {self.phase}")
        self._apply(a)
        summaries: list[dict[str, Any]] = []
        self._advance(collect=summaries)
        obs = self._build_obs()
        reward = self._reward()
        info = self._info(turn_ended=bool(summaries), summaries=summaries)
        return obs, reward, bool(self.terminated), bool(self.truncated), info

    def export_snapshot(self) -> dict[str, Any]:
        w = self._w()
        state = {
            "version": _SNAPSHOT_VERSION,
            "config": {k: v for k, v in self.config.items() if k != "terminal_reward_fn"},
            "rng": w.rng.bit_generator.state,
            "seed": w.seed,
            "turn": w.turn,
            "next_uid": w.next_uid,
            "next_cid": w.next_cid,
            "next_camp": w.next_camp,
            "players": copy.deepcopy(w.players),
            "p": copy.deepcopy(w.p),
            "units": [copy.deepcopy(w.units[k]) for k in sorted(w.units)],
            "cities": [copy.deepcopy(w.cities[k]) for k in sorted(w.cities)],
            "camps": [copy.deepcopy(w.camps[k]) for k in sorted(w.camps)],
            "known_cities": {str(k): copy.deepcopy(w.known_cities[k]) for k in sorted(w.known_cities)},
            "arrays": {name: _enc(getattr(w, name)) for name in _ARRAY_FIELDS},
            "decision": {
                "phase": self.phase,
                "active_city": self.active_city,
                "active_unit": self.active_unit,
                "done": self.done,
                "terminated": self.terminated,
                "truncated": self.truncated,
                "ended_turn": self.ended_turn,
                "last_summary": copy.deepcopy(self.last_summary),
            },
        }
        return state

    def state_hash(self) -> str:
        snap = self.export_snapshot()
        blob = json.dumps(snap, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(blob.encode("ascii")).hexdigest()

    # ---------------------------------------------------------- restore
    def _restore(self, snap: dict[str, Any]) -> None:
        if int(snap.get("version", -1)) != _SNAPSHOT_VERSION:
            raise ValueError("unsupported snapshot version")
        snap = copy.deepcopy(snap)
        cfg = snap["config"]
        for k in ("max_turns", "map_size", "difficulty", "game_speed", "reward_mode"):
            if k in cfg and cfg[k] != self.config[k]:
                raise ValueError(f"snapshot config mismatch for {k!r}: {cfg[k]!r} != {self.config[k]!r}")
        w = self._w()
        w.rng = np.random.Generator(np.random.PCG64())
        w.rng.bit_generator.state = snap["rng"]
        w.seed = int(snap["seed"])
        w.turn = int(snap["turn"])
        w.next_uid = int(snap["next_uid"])
        w.next_cid = int(snap["next_cid"])
        w.next_camp = int(snap["next_camp"])
        w.players = snap["players"]
        w.p = snap["p"]
        w.units = {int(u["id"]): u for u in snap["units"]}
        w.cities = {int(c["id"]): c for c in snap["cities"]}
        w.camps = {int(c["id"]): c for c in snap["camps"]}
        w.known_cities = _int_keys(snap["known_cities"])
        for name in _ARRAY_FIELDS:
            setattr(w, name, _dec(snap["arrays"][name]))
        w._pyield_cache = None
        w.rebuild_settle_block()
        w._recompute_tile_yields()
        d = snap["decision"]
        self.phase = int(d["phase"])
        self.active_city = int(d["active_city"])
        self.active_unit = int(d["active_unit"])
        self.done = bool(d["done"])
        self.terminated = bool(d["terminated"])
        self.truncated = bool(d["truncated"])
        self.ended_turn = int(d["ended_turn"])
        self.last_summary = d["last_summary"]

    def _w(self) -> World:
        assert self.world is not None
        return self.world

    def _prepare_static(self) -> None:
        w = self._w()
        tn = np.where(w.terrain >= 0, (w.terrain.astype(np.float32) + 1.0) / 8.0, 0.0).astype(np.float32)
        self._t_terrain_norm = tn

    # ========================================================= decisions
    def _find_decision(self) -> bool:
        w = self._w()
        p = w.p
        if p["cur_tech"] < 0 and any(w.tech_available(i) for i in range(len(self.rules.techs))):
            self.phase, self.active_city, self.active_unit = PH_TECH, -1, -1
            return True
        if p["cur_civic"] < 0 and any(w.civic_available(i) for i in range(len(self.rules.civics))):
            self.phase, self.active_city, self.active_unit = PH_CIVIC, -1, -1
            return True
        if p["policy_window"]:
            self.phase, self.active_city, self.active_unit = PH_POLICY, -1, -1
            return True
        if any(w.pantheon_available(i) for i in range(6)):
            self.phase, self.active_city, self.active_unit = PH_PANTHEON, -1, -1
            return True
        for cid in w.owner_alive_cities(PLAYER):
            ct = w.cities[cid]
            if ct["visited"]:
                continue
            if ct["prod"] < 0 or (not ct["bought"] and self._any_buy(ct)):
                self.phase, self.active_city, self.active_unit = PH_CITY, cid, -1
                return True
        for uid in w.owner_units(PLAYER):
            u = w.units[uid]
            if not u["done"] and u["mp"] > 0:
                self.phase, self.active_city, self.active_unit = PH_UNIT, -1, uid
                return True
        return False

    def _advance(self, collect: list[dict[str, Any]]) -> None:
        w = self._w()
        while not self.done:
            self._check_defeat(after_end_turn=False)
            if self.done:
                break
            if self._find_decision():
                self._mask = self._compute_mask()
                return
            summary = w.end_turn()
            self.last_summary = summary
            collect.append(summary)
            self._check_defeat(after_end_turn=True)
            if not self.done and w.turn > self.max_turns:
                self.done = True
                self.truncated = True
                self.ended_turn = self.max_turns
        self._mask = np.zeros(96, dtype=np.bool_)
        self._mask[A_PASS] = True

    def _check_defeat(self, after_end_turn: bool) -> None:
        w = self._w()
        if self.done:
            return
        lost = w.p["capital_lost"]
        if not lost:
            has_city = bool(w.owner_alive_cities(PLAYER))
            has_settler = any(u["owner"] == PLAYER and u["type"] == w.SETTLER for u in w.units.values())
            lost = not has_city and not has_settler
        if lost:
            self.done = True
            self.terminated = True
            self.ended_turn = w.turn - 1 if after_end_turn else w.turn

    # ============================================================== mask
    def _any_buy(self, city: dict[str, Any]) -> bool:
        return bool(self._buy_mask(city).any())

    def _buy_mask(self, city: dict[str, Any]) -> np.ndarray:
        w = self._w()
        m = np.zeros(6, dtype=np.bool_)
        if city["bought"]:
            return m
        gold = w.p["gold"]
        for k, slot in enumerate(self.rules.buy_units):
            if w.can_produce(city, slot) and gold >= w.buy_cost(PLAYER, slot) \
                    and w._free_tile_for(PLAYER, slot, city["r"], city["c"]) is not None:
                m[k] = True
        tp = w.tile_purchase(city)
        if tp is not None and gold >= tp[2]:
            m[5] = True
        return m

    def _compute_mask(self) -> np.ndarray:
        w = self._w()
        m = np.zeros(96, dtype=np.bool_)
        ph = self.phase
        if ph == PH_TECH:
            for i in range(len(self.rules.techs)):
                m[A_TECH + i] = w.tech_available(i)
        elif ph == PH_CIVIC:
            for i in range(len(self.rules.civics)):
                m[A_CIVIC + i] = w.civic_available(i)
        elif ph == PH_POLICY:
            m[A_PASS] = True
            if w.p["policy_toggles"] < self.rules.policy_window_max_toggles:
                for i in range(8):
                    m[A_POLICY + i] = w.policy_toggle_legal(i)
        elif ph == PH_PANTHEON:
            for i in range(6):
                m[A_PANTHEON + i] = w.pantheon_available(i)
        elif ph == PH_CITY:
            ct = w.cities[self.active_city]
            m[A_PASS] = ct["prod"] >= 0
            for s in range(16):
                m[A_PRODUCE + s] = w.can_produce(ct, s)
            m[A_BUY:A_BUY + 6] = self._buy_mask(ct)
        elif ph == PH_UNIT:
            u = w.units[self.active_unit]
            m[A_PASS] = True
            r, c = u["r"], u["c"]
            for d, (dr, dc) in enumerate(DIRS):
                m[A_MOVE + d] = w.move_kind(u, r + dr, c + dc) != MK_ILLEGAL
            for i, _, _ in w.ranged_targets(u):
                m[A_RANGED + i] = True
            ucls = w.it_class[u["type"]]
            if ucls == UNIT_CLASS_SETTLER:
                m[A_SETTLE] = w.can_settle(PLAYER, r, c)
            if ucls == UNIT_CLASS_BUILDER:
                imp, chop = w.builder_can_act(u)
                m[A_IMPROVE] = imp
                m[A_CHOP] = chop
            if w.is_military(u):
                m[A_FORTIFY] = True
                m[A_PROMOTE] = w.can_promote(u)
        if not m.any():  # defensive: contract invariant (should be unreachable)
            m[A_PASS] = True
        m[A_RESERVED:] = False
        return m

    # ============================================================ actions
    def _apply(self, a: int) -> None:
        w = self._w()
        p = w.p
        ph = self.phase
        if ph == PH_TECH:
            i = a - A_TECH
            p["cur_tech"] = i
            p["tech_prog"][i] += p["sci_overflow"]
            p["sci_overflow"] = 0.0
        elif ph == PH_CIVIC:
            i = a - A_CIVIC
            p["cur_civic"] = i
            p["civic_prog"][i] += p["cul_overflow"]
            p["cul_overflow"] = 0.0
        elif ph == PH_POLICY:
            if a == A_PASS:
                p["policy_window"] = False
                p["policy_toggles"] = 0
            else:
                i = a - A_POLICY
                p["policies"][i] = not p["policies"][i]
                p["policy_toggles"] += 1
                w.yields_dirty = True
        elif ph == PH_PANTHEON:
            w.choose_pantheon(a - A_PANTHEON)
        elif ph == PH_CITY:
            ct = w.cities[self.active_city]
            if a == A_PASS:
                ct["visited"] = True
            elif A_PRODUCE <= a < A_PRODUCE + 16:
                slot = a - A_PRODUCE
                if ct["prod"] != slot and ct["overflow"] > 0:
                    ct["prog"][slot] += ct["overflow"]
                    ct["overflow"] = 0.0
                ct["prod"] = slot
                ct["visited"] = True
            else:
                k = a - A_BUY
                if k == 5:
                    r, c, cost = w.tile_purchase(ct)  # type: ignore[misc]
                    p["gold"] -= cost
                    w._acquire_tile(ct, r, c)
                else:
                    slot = self.rules.buy_units[k]
                    cost = w.buy_cost(PLAYER, slot)
                    p["gold"] -= cost
                    w._complete_item(ct, slot)
                p["gold"] = max(0.0, p["gold"])
                ct["bought"] = True
                w.yields_dirty = True
        elif ph == PH_UNIT:
            u = w.units[self.active_unit]
            if a == A_PASS:
                u["done"] = True
            elif A_MOVE <= a < A_MOVE + 6:
                dr, dc = DIRS[a - A_MOVE]
                nr, nc = u["r"] + dr, u["c"] + dc
                w.do_move(u, nr, nc, w.move_kind(u, nr, nc))
            elif A_RANGED <= a < A_RANGED + 18:
                dr, dc = RANGED_OFFSETS[a - A_RANGED]
                w.ranged_attack(u, u["r"] + dr, u["c"] + dc)
            elif a == A_SETTLE:
                r, c = u["r"], u["c"]
                w.remove_unit(u["id"])
                w.found_city(PLAYER, r, c)
            elif a == A_IMPROVE:
                w.build_improvement(u)
            elif a == A_CHOP:
                w.chop(u)
            elif a == A_FORTIFY:
                u["fort"] = True
                u["mp"] = 0
                u["done"] = True
            elif a == A_PROMOTE:
                u["lvl"] += 1
                u["hp"] = min(100, u["hp"] + int(w.combat["promotion_heal"]))
                u["mp"] = 0
                u["done"] = True
            if u["id"] in w.units and w.units[u["id"]]["mp"] <= 0:
                w.units[u["id"]]["done"] = True
            w.refresh_vision()

    # ============================================================= reward
    def _reward(self) -> float:
        if not self.done:
            return 0.0
        if self._w().p["capital_lost"] or self.terminated:
            return -1.0
        if self.config["reward_mode"] == "stage1_neutral_end" and self.terminal_reward_fn is not None:
            return float(self.terminal_reward_fn(self.episode_metrics()))
        return 0.0

    # ====================================================== observations
    def _center(self) -> tuple[int, int]:
        w = self._w()
        if self.phase == PH_UNIT and self.active_unit in w.units:
            u = w.units[self.active_unit]
            return u["r"], u["c"]
        if self.phase == PH_CITY and self.active_city in w.cities:
            ct = w.cities[self.active_city]
            return ct["r"], ct["c"]
        cap = w.players[PLAYER]["capital"]
        if cap >= 0 and cap in w.cities:
            return w.cities[cap]["r"], w.cities[cap]["c"]
        own = w.owner_alive_cities(PLAYER)
        if own:
            return w.cities[own[0]]["r"], w.cities[own[0]]["c"]
        units = w.owner_units(PLAYER)
        if units:
            return w.units[units[0]]["r"], w.units[units[0]]["c"]
        st = w.players[PLAYER]["start"]
        return int(st[0]), int(st[1])

    def _build_obs(self) -> dict[str, np.ndarray]:
        w = self._w()
        cr, cc = self._center()
        obs = {
            "global": self._obs_global(),
            "local_map": self._obs_local(cr, cc),
            "tech_civic": self._obs_tech_civic(),
            "action_mask": self._mask.copy(),
        }
        obs["cities"], obs["cities_mask"] = self._obs_cities(cr, cc)
        obs["units"], obs["units_mask"] = self._obs_units(cr, cc)
        del w
        return obs

    def _obs_global(self) -> np.ndarray:
        w = self._w()
        p = w.p
        g = np.zeros(32, dtype=np.float32)
        tot = w.player_yields()["tot"]
        era = self.rules.const["era"]
        turn = min(w.turn, self.max_turns)
        g[0] = turn / self.max_turns
        g[1] = min(1.0, turn / float(era["ancient_max_turns_online"]))
        g[2] = p["gold"] / 500.0
        g[3] = tot["gold_net"] / 50.0
        g[4] = tot["sci"] / 50.0
        g[5] = tot["cul"] / 50.0
        g[6] = p["faith"] / 200.0
        g[7] = tot["faith"] / 30.0
        g[8] = p["era_score"] / 40.0
        g[9] = float(era["golden_threshold"]) / 40.0
        g[10] = float(era["dark_threshold"]) / 40.0
        if not self.done and 0 <= self.phase <= 5:
            g[11 + self.phase] = 1.0
        g[17] = len(w.owner_alive_cities(PLAYER)) / 8.0
        g[18] = sum(1 for u in w.units.values() if u["owner"] == PLAYER) / 24.0
        g[19] = w.known_civs() / 7.0
        g[20] = w.known_cs() / 12.0
        if p["cur_tech"] >= 0:
            g[21] = p["tech_prog"][p["cur_tech"]] / self.rules.tech_cost(p["cur_tech"])
        if p["cur_civic"] >= 0:
            g[22] = p["civic_prog"][p["cur_civic"]] / self.rules.civic_cost(p["cur_civic"])
        g[23] = 1.0 if p["pantheon"] >= 0 else 0.0
        g[24] = sum(1 for pl in w.players[1:w.n_major] if pl["at_war"]) / 7.0
        g[25] = w.military_strength() / 300.0
        return g

    def _obs_local(self, cr: int, cc: int) -> np.ndarray:
        w = self._w()
        sl = (slice(cr - HALF, cr + HALF + 1), slice(cc - HALF, cc + HALF + 1))
        out = np.empty((PATCH, PATCH, 14), dtype=np.float32)
        ex = w.explored[sl]
        out[:, :, 0] = ex
        out[:, :, 1] = w.visible[sl]
        assert self._t_terrain_norm is not None
        out[:, :, 2] = self._t_terrain_norm[sl]
        out[:, :, 3] = w.hills[sl]
        feat = w.feature[sl]
        out[:, :, 4] = feat == 1
        out[:, :, 5] = feat == 2
        out[:, :, 6] = feat == 3
        out[:, :, 7] = w.river[sl]
        rc = w.res_vis_class[sl]
        out[:, :, 8] = rc == 1
        out[:, :, 9] = rc == 2
        out[:, :, 10] = rc == 3
        out[:, :, 11] = w.mem_owner[sl]
        out[:, :, 12] = w.mem_village[sl]
        out[:, :, 13] = w.mem_camp[sl]
        # Fog of War: unexplored tiles expose nothing beyond explored == 0
        out[:, :, 1:] *= ex[:, :, None]
        return out

    def _obs_cities(self, cr: int, cc: int) -> tuple[np.ndarray, np.ndarray]:
        w = self._w()
        rows: list[tuple[int, int, list[float]]] = []
        py = w.player_yields()["per"]
        for cid in w.owner_alive_cities(PLAYER):
            ct = w.cities[cid]
            y = py.get(cid)
            if y is None:
                y = w.city_yields(ct)
            slot = ct["prod"]
            prog = 0.0
            if slot >= 0:
                prog = min(1.0, ct["prog"][slot] / max(1e-6, w.item_cost_for(PLAYER, slot)))
            f = [
                1.0 if (self.phase == PH_CITY and cid == self.active_city) else 0.0,
                1.0, 0.0, 1.0 if ct["capital"] else 0.0,
                (ct["r"] - cr) / 16.0, (ct["c"] - cc) / 16.0,
                ct["pop"] / 15.0, ct["hp"] / 200.0, w.city_strength(ct) / 50.0,
                1.0 if ct["walls"] else 0.0,
                y["food"] / 20.0, y["prod"] / 20.0, y["sci"] / 20.0, y["cul"] / 20.0,
                prog, 1.0 if "MONUMENT" in ct["bld"] else 0.0,
            ]
            d = abs(ct["r"] - cr) + abs(ct["c"] - cc) + abs(ct["r"] - cr + ct["c"] - cc)
            rows.append((0 if f[0] else 1, d, f))
        foreign: list[tuple[int, int, list[float]]] = []
        for cid in sorted(w.known_cities):
            kc = w.known_cities[cid]
            if cid not in w.cities or w.cities[cid]["owner"] == PLAYER:
                continue
            f = [
                0.0, 0.0, 1.0 if kc["owner"] >= w.n_major else 0.0, 1.0 if kc["capital"] else 0.0,
                (kc["r"] - cr) / 16.0, (kc["c"] - cc) / 16.0,
                kc["pop"] / 15.0, kc["hp"] / 200.0, kc["def"] / 50.0, 1.0 if kc["walls"] else 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0,  # private yields / production never exposed
            ]
            d = abs(kc["r"] - cr) + abs(kc["c"] - cc) + abs(kc["r"] - cr + kc["c"] - cc)
            foreign.append((2, d, f))
        allr = sorted(rows + foreign, key=lambda x: (x[0], x[1]))[: self.MAX_CITIES]
        arr = np.zeros((self.MAX_CITIES, 16), dtype=np.float32)
        msk = np.zeros(self.MAX_CITIES, dtype=np.bool_)
        for i, (_, _, f) in enumerate(allr):
            arr[i] = f
            msk[i] = True
        return arr, msk

    def _obs_units(self, cr: int, cc: int) -> tuple[np.ndarray, np.ndarray]:
        w = self._w()
        arr = np.zeros((self.MAX_UNITS, 16), dtype=np.float32)
        msk = np.zeros(self.MAX_UNITS, dtype=np.bool_)
        own: list[dict[str, Any]] = []
        foreign: list[tuple[int, int, dict[str, Any]]] = []
        vis = w.visible
        for uid in sorted(w.units):
            u = w.units[uid]
            if u["owner"] == PLAYER:
                own.append(u)
            elif vis[u["r"], u["c"]]:
                d = abs(u["r"] - cr) + abs(u["c"] - cc) + abs(u["r"] - cr + u["c"] - cc)
                foreign.append((d, uid, u))
        active = self.active_unit if self.phase == PH_UNIT else -1
        own.sort(key=lambda u: (0 if u["id"] == active else 1, u["id"]))
        foreign.sort(key=lambda x: (x[0], x[1]))
        i = 0
        for u in own:
            if i >= self.MAX_UNITS:
                break
            ut = u["type"]
            row = arr[i]
            row[0] = 1.0 if u["id"] == active else 0.0
            row[1] = 1.0
            row[2 + w.it_class[ut]] = 1.0
            row[9] = (u["r"] - cr) / 16.0
            row[10] = (u["c"] - cc) / 16.0
            row[11] = u["hp"] / 100.0
            row[12] = u["mp"] / 4.0
            row[13] = max(w.it_combat[ut], w.it_ranged[ut]) / 50.0
            row[14] = u["charges"] / 5.0
            row[15] = 1.0 if w.can_promote(u) else 0.0
            msk[i] = True
            i += 1
        for _, _, u in foreign:
            if i >= self.MAX_UNITS:
                break
            ut = u["type"]
            row = arr[i]
            row[1] = -1.0 if u["owner"] == w.BARB else -0.5
            row[2 + w.it_class[ut]] = 1.0
            row[9] = (u["r"] - cr) / 16.0
            row[10] = (u["c"] - cc) / 16.0
            row[11] = u["hp"] / 100.0
            row[13] = max(w.it_combat[ut], w.it_ranged[ut]) / 50.0  # public base strength only
            msk[i] = True
            i += 1
        return arr, msk

    def _obs_tech_civic(self) -> np.ndarray:
        w = self._w()
        p = w.p
        t = np.zeros(32, dtype=np.float32)
        for i in range(11):
            t[i] = 1.0 if p["tech_done"][i] else (0.5 if p["tech_boost"][i] else 0.0)
        for i in range(7):
            t[11 + i] = 1.0 if p["civic_done"][i] else (0.5 if p["civic_boost"][i] else 0.0)
        for i in range(8):
            t[18 + i] = 1.0 if p["policies"][i] else 0.0
        return t

    # ================================================================ info
    def episode_metrics(self) -> dict[str, Any]:
        w = self._w()
        p = w.p
        era = self.rules.const["era"]
        cities = w.owner_alive_cities(PLAYER)
        survived = not p["capital_lost"] and not self.terminated
        return {
            "survived": bool(survived),
            "ended_turn": int(self.ended_turn if self.done else min(w.turn, self.max_turns)),
            "cities_count": len(cities),
            "total_pop": int(sum(w.cities[c]["pop"] for c in cities)),
            "cumulative_science": float(round(p["cum_science"], 4)),
            "cumulative_culture": float(round(p["cum_culture"], 4)),
            "cumulative_production": float(round(p["cum_production"], 4)),
            "cumulative_gold": float(round(p["cum_gold"], 4)),
            "military_strength": w.military_strength(),
            "units_lost": int(p["units_lost"]),
            "enemies_killed": int(p["enemies_killed"]),
            "camps_cleared": int(p["camps_cleared"]),
            "era_score": int(p["era_score"]),
            "golden_age_achieved": bool(p["era_score"] >= int(era["golden_threshold"])),
            "dark_age_triggered": bool(p["era_score"] < int(era["dark_threshold"])),
            "captured_enemy_cities": int(p["captured_cities"]),
            # extra (non-contract) diagnostics
            "chops_performed": int(p["chops"]),
            "explored_tiles": int(w.explored.sum()),
            "techs_completed": int(sum(p["tech_done"])),
            "civics_completed": int(sum(p["civic_done"])),
        }

    def behavior_descriptor(self) -> list[float]:
        w = self._w()
        p = w.p
        cities = len(w.owner_alive_cities(PLAYER))
        mil = p["invest_military"] / p["invest_total"] if p["invest_total"] > 0 else 0.0
        return [
            float(np.clip((cities - 1) / 4.0, 0.0, 1.0)),
            float(np.clip(mil, 0.0, 1.0)),
            float(np.clip(p["chops"] / 6.0, 0.0, 1.0)),
            float(np.clip(int(w.explored.sum()) / 250.0, 0.0, 1.0)),
        ]

    def _info(self, *, turn_ended: bool, summaries: list[dict[str, Any]]) -> dict[str, Any]:
        w = self._w()
        info: dict[str, Any] = {
            "turn": int(self.ended_turn if self.done else min(w.turn, self.max_turns)),
            "decision_phase": int(self.phase),
            "turn_ended": bool(turn_ended),
            "l2_turn_summary": summaries[-1] if summaries else None,
            "l2_turn_summaries": summaries,
            "episode_metrics": None,
            "behavior_descriptor": None,
        }
        if self.done:
            info["episode_metrics"] = self.episode_metrics()
            info["behavior_descriptor"] = self.behavior_descriptor()
        return info
