"""One decision per turn. Ancient slots 30/31/32 produce wealth, colony, guard.

Classical alternates city, builder and warrior. A nearby walled capital,
a single enemy and a hill stand in for the full simulator's map.
"""

import hashlib
import json

import numpy as np
from gymnasium.spaces import Discrete

from .obs_layout import validate_cities_columns, validate_units_columns
from .relay import DIFFICULTIES, HORIZONS
from .rewards import terminal

TIER_SLOTS = (63, 64, 66, 67)

DEFAULT_CONFIG = {
    "stage": "ancient",
    "max_turns": 30,
    "reward_mode": "sparse",
    "player_civ": "ROME_TRAJAN",
    "map_type": "PANGAEA",
    "map_size": "STANDARD",
    "difficulty": "deity",
    "game_speed": "ONLINE",
    "data_dir": "data",
}


class MockEnv:
    ACTION_SPACE_SIZE = 96
    MAX_CITIES = 8
    MAX_UNITS = 24
    LOCAL_PATCH_SIZE = 17

    def __init__(self, config=None, *, stage=None):
        self.config = DEFAULT_CONFIG | (config or {})
        self.obs_units_columns = validate_units_columns(
            self.config.get("obs_units_columns", 16)
        )
        self.obs_cities_columns = validate_cities_columns(
            self.config.get("obs_cities_columns", 16)
        )
        self.config["difficulty"] = self.config["difficulty"].lower()
        if self.config["difficulty"] not in DIFFICULTIES:
            raise ValueError("Unknown difficulty")
        if stage is not None:
            self.config["stage"] = stage
        self.medieval = self.config["stage"] == "medieval"
        self.classical = self.medieval or self.config["stage"] == "classical"
        if "max_turns" not in (config or {}):
            self.config["max_turns"] = HORIZONS[self.config["stage"]]
        self.max_turns = self.config["max_turns"]
        self.limit = self.config["max_turns"]
        self.action_space = Discrete(96)
        self.rng = np.random.default_rng()

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        snapshot = (options or {}).get("snapshot")
        if snapshot is not None:
            self.s = snapshot["state"].copy()
            self.rng.bit_generator.state = snapshot["rng"]
        else:
            self.s = {
                "t": 0,
                "c": 1,
                "u": 0,
                "g": 0.0,
                "output": 0.0,
                "spent": 0,
                "threat": int(self.rng.integers(1, 4)),
            }
            if self.classical:
                self.s.update(
                    u=1,
                    war=False,
                    enemy=True,
                    improvement=0,
                    legions=0,
                    won=False,
                    bath=False,
                    iron=10,
                    army_cost=0,
                )
            if self.medieval:
                self.s.update(researched=(), walls=0, upgraded=False, iron=20)
        return self.obs(), self.info()

    def export_snapshot(self):
        return {"state": self.s.copy(), "rng": self.rng.bit_generator.state}

    def state_hash(self):
        return hashlib.sha256(
            json.dumps(self.export_snapshot(), sort_keys=True).encode()
        ).hexdigest()

    def phase(self):
        # One research choice per cycle after automatic classical prerequisites.
        if (
            self.medieval
            and self.s["t"] >= 30
            and self.s["t"] % 6 == 1
            and len(self.s["researched"]) < 4
        ):
            return 0
        return 5 if self.classical and self.s["t"] % 3 else 4

    def mask(self):
        m = np.zeros(96, bool)
        m[0] = True
        s = self.s
        if s["t"] >= self.limit or s.get("won"):
            return m
        if self.classical:
            if self.phase() == 0:
                for slot in TIER_SLOTS:
                    m[slot] = slot not in s["researched"]
            elif self.phase() == 4:
                m[30] = True
                m[31] = s["u"] < 22 and (s["t"] < 30 or s["iron"] >= 10)
                if self.medieval:
                    m[[31, 36, 38, 39]] = s["u"] < 22
                    m[43] = s["walls"] == 0 or (
                        s["walls"] == 1 and 67 in s["researched"]
                    )
                m[40] = s["t"] >= 30 and not s["bath"]
                m[93] = not s["war"]
                m[94] = s["war"] and s["enemy"]
            elif s["t"] % 3 == 1:
                m[[26, 92]] = not s["improvement"]
            else:
                m[95] = s["t"] >= 30 and s["iron"] >= 10 and s["g"] >= 10
                if self.medieval and 64 in s["researched"]:
                    m[95] = bool(
                        s["legions"]
                        and not s["upgraded"]
                        and s["g"] >= 55
                        and s["iron"] >= 10
                    )
                m[1] = s["war"]
            return m
        m[30] = True
        m[31] = self.s["c"] < 8
        m[32] = self.s["u"] < 24
        return m

    def obs(self):
        s = self.s
        c, u = s["c"], s["u"]
        g = np.zeros(32, np.float32)
        g[:6] = [
            min(s["t"] + 1, self.limit) / self.limit,
            s["t"] / self.limit,
            s["g"] / 500,
            c / 50,
            c / 50,
            2 * c / 50,
        ]
        g[15:19] = [1, 0, c / 8, u / 24]
        g[25] = u * 10 / 300
        patch = np.zeros((17, 17, 14), np.float32)
        patch[8, 8 : 8 + c, :2] = 1
        patch[8, 8 : 8 + c, 11] = 1
        cities = np.zeros((8, self.obs_cities_columns), np.float32)
        cities[0, [0, 3]] = 1
        cities[:c, 1] = 1
        cities[:c, 4] = np.arange(c) / 16
        cities[:c, 6:8] = [1 / 15, 1]
        cities[:c, 11:14] = [0.05, 0.05, 0.1]
        cities[:c, 15] = 1
        units = np.zeros((24, self.obs_units_columns), np.float32)
        units[:u, [1, 5, 11, 13]] = [1, 1, 1, 0.2]
        tech = np.zeros(32, np.float32)
        done = s["t"] >= self.limit or s.get("won", False)
        if self.classical:
            # T31 unlocks Iron Working, Engineering and Political Philosophy.
            turn = min(s["t"] + 1, self.limit)
            late = turn > 30
            g[1] = (turn - 31) / 25 if late else (turn - 1) / 30
            g[26:] = [late, 0, late, s["iron"] / 40, 0, s["won"] / 3]
            tech[[27, 29, 31]] = late
            if self.medieval:
                if turn >= 56:
                    g[1], g[26] = (turn - 56) / 25, 2
                for slot in TIER_SLOTS:
                    # Synthetic eurekas halfway through each research tier.
                    tech[slot - 37] = (
                        1
                        if slot in s["researched"]
                        else sum(turn >= t for t in (16, 31, 56)) / 4
                    )
            unit = self.phase() == 5
            g[11:17] = 0
            g[11 + self.phase()] = 1
            g[19] = 1 / 7
            g[24] = s["war"] / 7
            cities[0, 0] = self.phase() == 4
            cities[0, 9] = 1
            patch[8, 8, 3] = 1
            units[u, [1, 3, 11, 14]] = [1, 1, 1, 0 if s["improvement"] else 0.2]
            if s["legions"]:
                units[0, 13] = 0.9 if s.get("upgraded") else 0.8
            if unit:
                active = u if s["t"] % 3 == 1 else 0
                units[active, [0, 12]] = [1, 0.5]
            u += 1
            if s["enemy"]:
                patch[8, 7, :2] = 1
                units[u, [1, 5, 9, 11, 13]] = [-0.5, 1, -1 / 16, 1, 0.2]
                u += 1
            g[18] = (s["u"] + 1) / 24
        if done:
            g[11:17] = 0
            cities[:, 0] = 0
            units[:, 0] = 0
        return {
            "global": g,
            "local_map": patch,
            "cities": cities,
            "cities_mask": np.arange(8) < c,
            "units": units,
            "units_mask": np.arange(24) < u,
            "tech_civic": tech,
            "action_mask": self.mask(),
        }

    def info(self, done=False, survived=True):
        s = self.s
        t, c, u = s["t"], s["c"], s["u"]
        summary = metrics = bd = None
        if t:
            summary = {
                "turn": t,
                "cities_count": c,
                "total_pop": c,
                "gold": s["g"],
                "gold_pt": float(c),
                "science_pt": float(c),
                "culture_pt": 2.0 * c,
                "faith": 0.0,
                "faith_pt": 0.0,
                "era_score": 0,
                "explored_tiles": c,
                "known_civs": int(self.classical),
                "known_city_states": 0,
                "barb_camps_seen": 0,
                "techs_completed": 0,
                "civics_completed": 0,
                "military_strength": u * 10,
            }
        if done:
            metrics = {
                "survived": survived,
                "ended_turn": t,
                "cities_count": c,
                "total_pop": c,
                "cumulative_science": s["output"],
                "cumulative_culture": 2 * s["output"],
                "cumulative_production": s["output"],
                "cumulative_gold": s["g"],
                "military_strength": 10 * u,
                "units_lost": 0,
                "enemies_killed": 0,
                "camps_cleared": 0,
                "era_score": 0,
                "golden_age_achieved": False,
                "dark_age_triggered": False,
                "captured_enemy_cities": 0,
            }
            bd = [min(1.0, (c - 1) / 4), u / max(1, s["spent"]), 0.0, c / 250]
            if self.classical:
                metrics.update(
                    captured_ai_capitals=int(s["won"]),
                    wars_declared_by_player=int(s["war"]),
                    legions_trained=s["legions"],
                    captured_enemy_cities=int(s["won"]),
                    enemies_killed=int(not s["enemy"]),
                )
                bd = [
                    min(1.0, (c - 1) / 5),
                    s["army_cost"] / max(1, s["spent"]),
                    0.0,
                    c / 400,
                ]
        return {
            "turn": t if done else t + 1,
            "decision_phase": self.phase(),
            "turn_ended": t > 0,
            "l2_turn_summary": summary,
            "episode_metrics": metrics,
            "behavior_descriptor": bd,
        }

    def step(self, action):
        s = self.s
        if (
            s["t"] >= self.limit
            or s.get("won", False)
            or not self.action_space.contains(action)
            or not self.mask()[action]
        ):
            raise ValueError(action)
        if self.classical:
            self.classical_action(int(action))
        else:
            s["c"] += int(action == 31)
            s["u"] += int(action == 32)
            s["spent"] += int(action != 0)
        s["t"] += 1
        s["output"] += s["c"] + int(s.get("bath", False))
        s["g"] += s["c"] + 10 * int(action == 30) + int(bool(s.get("improvement")))
        won = s.get("won", False)
        lost = not won and s["t"] == self.limit and s["u"] < s["threat"]
        done = won or s["t"] == self.limit
        info = self.info(done, not lost)
        return (
            self.obs(),
            terminal(info["episode_metrics"], self.config["reward_mode"]),
            won or lost,
            done and not (lost or won),
            info,
        )

    def classical_action(self, action):
        s = self.s
        if action in TIER_SLOTS:
            s["researched"] += (action,)
        elif action == 43:
            s["walls"] += 1
        elif action in (26, 92):
            s["improvement"] = action
        elif action == 93:
            s["war"] = True
        elif action == 94:
            s["enemy"] = False
        elif action == 40:
            s["bath"] = True
            s["spent"] += 13.5
        elif action in (31, 36, 38, 39, 95):
            techs = s.get("researched", ())
            iron = s["iron"] >= 10 and s["t"] >= 30
            if action == 95:
                cost = 55 if 64 in techs else 10
                s["g"] -= cost
            else:
                s["u"] += 1
                cost = {
                    31: (80 if 64 in techs else 55) if iron else 20,
                    36: 90 if 66 in techs else 30,
                    38: 110 if 63 in techs and iron else 32.5,
                    39: 50 if s["t"] >= 30 else 32.5,
                }[action]
            s["spent"] += cost
            s["army_cost"] += cost
            if iron and action in (31, 95):
                s["iron"] -= 10
                if 64 in techs:
                    s["upgraded"] = True
                else:
                    s["legions"] += 1
            if iron and action == 38 and 63 in techs:
                s["iron"] -= 10
        elif action == 1:
            if s["enemy"]:
                s["enemy"] = False
            elif s["legions"] or s["u"] > s["threat"]:
                s["won"] = True
                s["c"] += 1
