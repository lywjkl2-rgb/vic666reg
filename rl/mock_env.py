"""One city decision per turn. Mock slots 30/31/32 produce wealth, colony, guard."""

import hashlib
import json

import numpy as np
from gymnasium.spaces import Discrete

from .rewards import terminal

DEFAULT_CONFIG = {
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


class MockEnv:
    ACTION_SPACE_SIZE = 96
    MAX_CITIES = 8
    MAX_UNITS = 24
    LOCAL_PATCH_SIZE = 17

    def __init__(self, config=None):
        self.config = DEFAULT_CONFIG | (config or {})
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
        return self.obs(), self.info()

    def export_snapshot(self):
        return {"state": self.s.copy(), "rng": self.rng.bit_generator.state}

    def state_hash(self):
        return hashlib.sha256(
            json.dumps(self.export_snapshot(), sort_keys=True).encode()
        ).hexdigest()

    def mask(self):
        m = np.zeros(96, bool)
        m[[0, 30]] = True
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
        cities = np.zeros((8, 16), np.float32)
        cities[0, [0, 3]] = 1
        cities[:c, 1] = 1
        cities[:c, 4] = np.arange(c) / 16
        cities[:c, 6:8] = [1 / 15, 1]
        cities[:c, 11:14] = [0.05, 0.05, 0.1]
        cities[:c, 15] = 1
        units = np.zeros((24, 16), np.float32)
        units[:u, [1, 5, 11, 13]] = [1, 1, 1, 0.2]
        return {
            "global": g,
            "local_map": patch,
            "cities": cities,
            "cities_mask": np.arange(8) < c,
            "units": units,
            "units_mask": np.arange(24) < u,
            "tech_civic": np.zeros(32, np.float32),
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
                "known_civs": 0,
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
        return {
            "turn": min(t + 1, self.limit),
            "decision_phase": 4,
            "turn_ended": t > 0,
            "l2_turn_summary": summary,
            "episode_metrics": metrics,
            "behavior_descriptor": bd,
        }

    def step(self, action):
        s = self.s
        if (
            s["t"] >= self.limit
            or not self.action_space.contains(action)
            or not self.mask()[action]
        ):
            raise ValueError(action)
        s["t"] += 1
        s["c"] += int(action == 31)
        s["u"] += int(action == 32)
        s["spent"] += int(action != 0)
        s["output"] += s["c"]
        s["g"] += s["c"] + 10 * int(action == 30)
        done = s["t"] == self.limit
        lost = done and s["u"] < s["threat"]
        info = self.info(done, not lost)
        return (
            self.obs(),
            terminal(info["episode_metrics"], self.config["reward_mode"]),
            lost,
            done and not lost,
            info,
        )
