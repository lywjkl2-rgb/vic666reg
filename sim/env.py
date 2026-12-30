"""CONTRACT v0.1.1 / v0.2 environment: ``Civ6EraEnv`` (sim/env.py).

Headless Civilization VI (Gathering Storm) simulator: Rome/Trajan, Pangaea
STANDARD (84x54, 8 civs, 12 city-states), Deity, Online speed.

- ``stage="ancient"`` (default): T1..T30, CONTRACT v0.1.1 (slots 92..95 always False).
- ``stage="medieval"``: T1..T80, CONTRACT v0.3: every classical rule plus the tier-2
  tech slots (STIRRUPS/APPRENTICESHIP/MACHINERY/CASTLES), medieval production tier
  (Man-at-Arms, Crossbowman, Knight, Siege Tower, Medieval Walls), the T55 -> T56
  era judgement and the Deity AI medieval tier-up. Tensors and Discrete(96) unchanged.
  CONTRACT v0.3.2 adds the 3-turn wall-repair cooldown, Under Siege (no city-HP regen)
  and support-unit escort stacking (snapshot array ``sup``, medieval only).
- ``stage="classical"``: T1..T55, CONTRACT v0.2 (Ancient + Classical, early conquest):
  slots 92..95 active, Legion/Bath, strategic stockpiles, Oligarchy, T30 era
  judgement, and the objective outcome: capturing a major AI's original capital
  ends the episode with ``+1.0``; losing the capital (or every city and settler)
  with ``-1.0``; reaching T55 is ``truncated`` with ``0.0`` in sparse mode.

Interface (docs/CONTRACT_v0.1.md):
- ``reset(seed=..., options={"snapshot": ...})`` -> ``(obs, info)``
- ``step(action)`` -> ``(obs, reward, terminated, truncated, info)``
- ``export_snapshot()`` -> JSON-serialisable dict; ``load_snapshot(snap)`` restores it; ``state_hash()`` -> SHA-256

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
from collections.abc import Callable
from typing import Any

import numpy as np

from sim.hexgrid import DIRS, HALF, PATCH, RANGED_OFFSETS
from sim.rules import (
    UNIT_CLASS_BUILDER,
    UNIT_CLASS_SETTLER,
    load_rules,
    normalize_difficulty,
)
from sim.world import (
    MK_ILLEGAL,
    NEVER_DAMAGED,
    P_DEFAULTS_V02,
    P_DEFAULTS_V03,
    PLAYER,
    World,
)

# ---- CONTRACT v0.1 action indices ----
A_PASS = 0
A_MOVE = 1  # 1..6
A_RANGED = 7  # 7..24
A_SETTLE = 25
A_IMPROVE = 26
A_CHOP = 27
A_FORTIFY = 28
A_PROMOTE = 29
A_PRODUCE = 30  # 30..45
A_BUY = 46  # 46..51
A_TECH = 52  # 52..67
A_CIVIC = 68  # 68..77
A_POLICY = 78  # 78..85
A_PANTHEON = 86  # 86..91
A_RESERVED = 92  # 92..95 (CONTRACT v0.1.x: always False)
A_FARM_HILLS = 92  # CONTRACT v0.2, PH_UNIT
A_PEACE = (
    92  # S48 opt-in peace_treaty, PH_CITY (same index as A_FARM_HILLS, other phase)
)
A_DECLARE_WAR = 93  # CONTRACT v0.2, PH_CITY
A_CITY_STRIKE = 94  # CONTRACT v0.2, PH_CITY
A_UPGRADE = 95  # CONTRACT v0.2, PH_UNIT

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

# S44 (S43 v0.6a, H49 §3): opt-in rule switches. Rules are part of the state, so a non-default value is written to
# ``env.config`` (and with it to snapshots / state_hash()) and the snapshot is tagged CONTRACT_VERSION_V06. A
# default value -- omitted or passed explicitly -- is never written: hashes, snapshots and the tag stay pre-S44.
V06_DEFAULTS: dict[str, Any] = {
    "ai_noncapital_walls": False,  # AI majors also wall non-capital cities (S43 §1.3)
    "continue_after_capital": False,  # the first captured capital does not end the game (S43 §2, fixes of §2.2)
    "victory_capitals": "all",  # with continue_after_capital: original capitals to hold (1.. or "all")
    "timeout_reward_mode": "sparse",  # "sparse" = 0.0; "yield_gap" = one terminal empire-yield gap (S43 §2.4)
    "conquest_edge_fixes": False,  # S47: capture score once per city, eliminations and their fog (S45 §3)
    "rome_capture_effects": False,  # S47: trading post + capital road for captured cities (S45 §4.2)
    "peace_treaty": False,  # S48: propose peace with action 92 in PH_CITY, truces (S45 §1.4)
    "loyalty": False,  # S49: citizen pressure, cities at 0 loyalty change sides (S45 §1.1)
    "amenities": False,  # S50: happiness of the player's cities, yields and growth (S45 §1.2)
    "war_weariness": False,  # S51: combat with majors costs amenities (S45 §1.3), needs amenities
    "ai_capital_walls": False,  # S62: AI capitals get the classical wall rule on every difficulty (CONTRACT v0.7 §6)
    "siege_no_move_and_fire": False,  # S66: CATAPULT / TREBUCHET cannot shoot in a turn they moved (CONTRACT v0.7 §7)
    "ai_capital_wall_overflow_cap": False,  # S69: AI capitals start a wall with one turn of bank (CONTRACT v0.7 §9)
}
# in ``env.v06`` only when switched on
_V06B_KEYS = (
    "conquest_edge_fixes",
    "rome_capture_effects",
    "peace_treaty",
    "loyalty",
    "amenities",
    "war_weariness",
    "ai_capital_walls",
    "siege_no_move_and_fire",
    "ai_capital_wall_overflow_cap",
)
TIMEOUT_REWARD_MODES = ("sparse", "yield_gap")
YIELD_GAP_BETA = 0.5  # |R_T| <= 0.5: loss (-1) < time-out < victory (+1)

REWARD_MODES = ("sparse", "stage1_neutral_end", "stage3_conquest_anneal")

# S27 (S26 §4): how the 24 ``obs["units"]`` rows are ordered and cut. ``"legacy"`` (the default up to S32) is the
# CONTRACT v0.1 C14 order (active -> own by id -> visible foreign by distance). ``"nearest_14_10"`` keeps the
# active unit first, then the nearest own units (<= 13 more) and reserves 10 rows for the nearest visible foreign
# units; reserved rows a side cannot use go to the other side. Same rows, same features, same shape -- only the
# order / selection differs. The layout is an observation encoding, not game state: it is never written into a
# snapshot and never enters state_hash(). S33 (CONTRACT v0.4): ``"nearest_14_10"`` is the default, and the chosen
# layout -- default or explicit, ``"legacy"`` included -- is always kept in ``env.config`` (S32 §3.3 plan B).
OBS_UNITS_LAYOUTS = ("legacy", "nearest_14_10")
_UNITS_FOREIGN_RESERVED = {"nearest_14_10": 10}
# S30 (S29 plan B): how the 8 ``obs["cities"]`` rows are cut. ``"legacy"`` (the default up to S32) is the CONTRACT
# order (active city -> own cities by distance -> known foreign cities by distance, cut at 8). ``"cap_reserve_1"``
# first reserves 1 row for a remembered major-AI capital (``world.known_cities`` memory only; an AI the player is
# at war with first, then the nearest), fills the other rows with the legacy order and keeps the legacy order
# among the chosen rows (the active city stays row 0). Same features, same shape -- only which rows survive the
# cut differs. Like ``obs_units_layout`` it is an observation encoding: never in a snapshot or state_hash(). S33
# (CONTRACT v0.4): ``"cap_reserve_1"`` is the default, always kept in ``env.config`` like ``obs_units_layout``.
OBS_CITIES_LAYOUTS = ("legacy", "cap_reserve_1")
_CITIES_CAPITAL_RESERVED = {"cap_reserve_1": 1}
# S33: the CONTRACT v0.4 observation bundle is the default (S27 + S30 layouts). Pass "legacy" explicitly for the
# pre-v0.4 observation (old checkpoints, L2 / VIC-Classic continuity, pinned legacy fingerprints).
DEFAULT_OBS_UNITS_LAYOUT = "nearest_14_10"
DEFAULT_OBS_CITIES_LAYOUT = "cap_reserve_1"
LEGACY_OBS_LAYOUTS: dict[str, str] = {
    "obs_units_layout": "legacy",
    "obs_cities_layout": "legacy",
}

# S49 (S45 §2): number of ``obs["cities"]`` columns. 16 (the default) is the CONTRACT table; 20 appends 16 ``loyalty``,
# 17 ``loyalty_delta``, 18 ``amenity_surplus`` (S50) and 19 ``weariness`` (own rows, S51) / ``diplo`` (foreign
# rows); a column whose rule is off is 0. A display option like the layouts: never in a snapshot or state_hash(), and in
# ``env.config`` only when it is not the default.
OBS_CITIES_COLUMNS = (16, 20)
DEFAULT_OBS_CITIES_COLUMNS = 16
# S57 (S56 §4, plan A): number of ``obs["units"]`` columns. 16 (the default) is the CONTRACT table; 18 appends 16
# ``is_city_state`` and 17 ``diplo`` (the definition of city column 19: 1 at war, -(turns left) / 10 in a truce, else
# 0; major civs only). Only the rows of currently visible units exist, so nothing new is remembered or revealed. A
# display option exactly like ``obs_cities_columns``.
OBS_UNITS_COLUMNS = (16, 18)
DEFAULT_OBS_UNITS_COLUMNS = 16

# never in a snapshot / hash
_NOT_STATE_CONFIG = (
    "terminal_reward_fn",
    "obs_units_layout",
    "obs_cities_layout",
    "obs_cities_columns",
    "obs_units_columns",
)

# the default (16-column) observation; ``env.observation_space`` is the one of a given env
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


def obs_spec(
    cities_columns: int = DEFAULT_OBS_CITIES_COLUMNS,
    units_columns: int = DEFAULT_OBS_UNITS_COLUMNS,
) -> dict[str, tuple[tuple[int, ...], Any]]:
    """``OBS_SPEC`` for ``obs_cities_columns=cities_columns`` and ``obs_units_columns=units_columns``."""
    return {
        **OBS_SPEC,
        "cities": ((8, int(cities_columns)), np.float32),
        "units": ((24, int(units_columns)), np.float32),
    }


_ARRAY_FIELDS = (
    "terrain",
    "hills",
    "feature",
    "river",
    "resource",
    "village",
    "improvement",
    "road",
    "tile_city",
    "tile_owner",
    "city_at",
    "camp",
    "mil",
    "civ",
    "explored",
    "visible",
    "mem_owner",
    "mem_village",
    "mem_camp",
)
_SNAPSHOT_VERSION = 1
# S17 (S16 §6.1): the interface contract the simulator rules follow. Written as the top-level
# ``"contract_version"`` key of export_snapshot() so that pools taken under other rules (e.g. v0.3.4 medieval
# walls 300) can be told apart; it is NOT part of the state, so state_hash() / observations are unchanged.
CONTRACT_VERSION = "0.3.5"
CONTRACT_VERSION_V06 = (
    "0.6"  # S44: the tag instead of CONTRACT_VERSION when any V06_DEFAULTS option is on
)
# S08: value v in 0..3 -> one-hot of (v == 1, v == 2, v == 3); any other int8 value -> all zeros
_ONEHOT3 = np.zeros((256, 3), dtype=np.float32)
_ONEHOT3[1, 0] = _ONEHOT3[2, 1] = _ONEHOT3[3, 2] = 1.0
_ONEHOT3_T = np.ascontiguousarray(
    _ONEHOT3.T
)  # S09: (3, 256) for np.take(..., axis=1, out=plane)
_MEDIEVAL_ARRAY_FIELDS = (
    "sup",
)  # CONTRACT v0.3.2 escort layer (stage='medieval' snapshots only)


def _array_fields(w: World) -> tuple[str, ...]:
    return _ARRAY_FIELDS + _MEDIEVAL_ARRAY_FIELDS if w.medieval else _ARRAY_FIELDS


def _enc(a: np.ndarray) -> dict[str, Any]:
    return {
        "dtype": str(a.dtype),
        "shape": list(a.shape),
        "z": base64.b64encode(
            zlib.compress(np.ascontiguousarray(a).tobytes(), 1)
        ).decode("ascii"),
    }


def _dec(d: dict[str, Any]) -> np.ndarray:
    raw = zlib.decompress(base64.b64decode(d["z"]))
    return np.frombuffer(raw, dtype=np.dtype(d["dtype"])).reshape(d["shape"]).copy()


def _v06_options(cfg: dict[str, Any], n_major: int) -> dict[str, Any]:
    """Pop the S44 opt-in rule keys from ``cfg``, validate them and return the normalised values.

    The four v0.6a keys are always returned, the later ones (S47 ~ S51, S62, S66, S69) only when switched on.
    """
    opt = {k: cfg.pop(k, v) for k, v in V06_DEFAULTS.items()}
    for k in ("ai_noncapital_walls", "continue_after_capital", *_V06B_KEYS):
        if not isinstance(opt[k], (bool, np.bool_)):
            raise ValueError(f"{k} must be a bool, got {opt[k]!r}")  # noqa: TRY004 (config errors are ValueError)
        opt[k] = bool(opt[k])
        if opt[k] and cfg["stage"] == "ancient":
            raise ValueError(f"{k}=True needs stage='classical' or 'medieval'")
    if opt["war_weariness"] and not opt["amenities"]:
        raise ValueError("war_weariness=True needs amenities=True")
    k_cap = opt["victory_capitals"]
    if isinstance(k_cap, str):
        k_cap = k_cap.strip().lower()
        k_cap = int(k_cap) if k_cap.isdecimal() else k_cap
    if k_cap != "all" and (
        isinstance(k_cap, (bool, np.bool_))
        or not isinstance(k_cap, (int, np.integer))
        or not 1 <= k_cap < n_major
    ):
        raise ValueError(
            f"victory_capitals must be 'all' or 1..{n_major - 1}, got {opt['victory_capitals']!r}"
        )
    opt["victory_capitals"] = k_cap if k_cap == "all" else int(k_cap)
    if k_cap != "all" and not opt["continue_after_capital"]:
        raise ValueError("victory_capitals needs continue_after_capital=True")
    if opt["timeout_reward_mode"] not in TIMEOUT_REWARD_MODES:
        raise ValueError(
            f"Unknown timeout_reward_mode {opt['timeout_reward_mode']!r} "
            f"(expected one of {TIMEOUT_REWARD_MODES})"
        )
    if (
        opt["timeout_reward_mode"] != "sparse"
        and cfg["reward_mode"] == "stage1_neutral_end"
    ):
        raise ValueError(
            "timeout_reward_mode='yield_gap' and reward_mode='stage1_neutral_end' both define the "
            "time-out reward"
        )
    return {k: v for k, v in opt.items() if v or k not in _V06B_KEYS}


def _int_keys(d: dict[str, Any]) -> dict[int, Any]:
    return {int(k): v for k, v in d.items()}


class Civ6EraEnv:
    ACTION_SPACE_SIZE: int = 96
    MAX_CITIES: int = 8
    MAX_UNITS: int = 24
    LOCAL_PATCH_SIZE: int = 17

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = dict(DEFAULT_CONFIG)
        if config:
            cfg.update(config)
        if cfg["player_civ"] != "ROME_TRAJAN" or cfg["map_type"] != "PANGAEA":
            raise ValueError(
                "only player_civ=ROME_TRAJAN, map_type=PANGAEA are supported"
            )
        if cfg["stage"] not in ("ancient", "classical", "medieval"):
            raise ValueError(
                f"Unknown stage {cfg['stage']!r} (expected 'ancient', 'classical' or 'medieval')"
            )
        if cfg["stage"] == "classical" and not (config and "max_turns" in config):
            cfg["max_turns"] = 55  # CONTRACT v0.2 §1
        if cfg["stage"] == "medieval" and not (config and "max_turns" in config):
            cfg["max_turns"] = 80  # CONTRACT v0.3 §1
        cfg["difficulty"] = normalize_difficulty(
            cfg["difficulty"]
        )  # S11: 'prince'/'emperor'/'deity' -> upper-case key
        if cfg["reward_mode"] not in REWARD_MODES:
            raise ValueError(f"Unknown reward_mode {cfg['reward_mode']!r}")
        layout = cfg.pop("obs_units_layout", DEFAULT_OBS_UNITS_LAYOUT)
        if not isinstance(layout, str) or layout.lower() not in OBS_UNITS_LAYOUTS:
            raise ValueError(
                f"Unknown obs_units_layout {layout!r} (expected one of {OBS_UNITS_LAYOUTS})"
            )
        self.obs_units_layout = layout.lower()
        cfg["obs_units_layout"] = (
            self.obs_units_layout
        )  # S33 (S32 §3.3 plan B): always explicit; _NOT_STATE_CONFIG
        clayout = cfg.pop("obs_cities_layout", DEFAULT_OBS_CITIES_LAYOUT)
        if not isinstance(clayout, str) or clayout.lower() not in OBS_CITIES_LAYOUTS:
            raise ValueError(
                f"Unknown obs_cities_layout {clayout!r} (expected one of {OBS_CITIES_LAYOUTS})"
            )
        self.obs_cities_layout = clayout.lower()
        cfg["obs_cities_layout"] = (
            self.obs_cities_layout
        )  # S33: always explicit, never in a snapshot / state_hash()
        ncol = cfg.pop("obs_cities_columns", DEFAULT_OBS_CITIES_COLUMNS)
        if (
            isinstance(ncol, (bool, np.bool_))
            or not isinstance(ncol, (int, np.integer))
            or ncol not in OBS_CITIES_COLUMNS
        ):
            raise ValueError(
                f"Unknown obs_cities_columns {ncol!r} (expected one of {OBS_CITIES_COLUMNS})"
            )
        self.obs_cities_columns = int(ncol)
        if (
            self.obs_cities_columns != DEFAULT_OBS_CITIES_COLUMNS
        ):  # S49: the default leaves env.config unchanged
            cfg["obs_cities_columns"] = (
                self.obs_cities_columns
            )  # never in a snapshot / state_hash()
        ucol = cfg.pop("obs_units_columns", DEFAULT_OBS_UNITS_COLUMNS)
        if (
            isinstance(ucol, (bool, np.bool_))
            or not isinstance(ucol, (int, np.integer))
            or ucol not in OBS_UNITS_COLUMNS
        ):
            raise ValueError(
                f"Unknown obs_units_columns {ucol!r} (expected one of {OBS_UNITS_COLUMNS})"
            )
        self.obs_units_columns = int(ucol)
        # S57: like obs_cities_columns, in env.config only when it is not the default
        if self.obs_units_columns != DEFAULT_OBS_UNITS_COLUMNS:
            cfg["obs_units_columns"] = self.obs_units_columns
        self.config = cfg
        self.stage = cfg["stage"]
        self.classical = self.stage in (
            "classical",
            "medieval",
        )  # medieval runs every classical rule
        self.medieval = self.stage == "medieval"
        self.rules = load_rules(
            cfg["data_dir"],
            cfg["game_speed"],
            cfg["difficulty"],
            cfg["map_size"],
            self.stage,
        )
        self.max_turns = int(cfg["max_turns"])
        self.v06 = _v06_options(
            cfg, int(self.rules.map_preset["major_civs"])
        )  # S44 (see there)
        on = {k: v for k, v in self.v06.items() if v != V06_DEFAULTS[k]}
        cfg.update(on)  # only what is switched on becomes part of the config / state
        self.contract_version = CONTRACT_VERSION_V06 if on else CONTRACT_VERSION
        # Optional hook (not part of the JSON config): terminal reward for
        # reward_mode="stage1_neutral_end" survivors, e.g. rl/rewards.py.
        self.terminal_reward_fn: Callable[[dict[str, Any]], float] | None = cfg.get(
            "terminal_reward_fn"
        )
        self.world: World | None = None
        self._obs: dict[str, np.ndarray] | None = None
        self._mask: np.ndarray = np.zeros(96, dtype=np.bool_)
        self._t_terrain_norm: np.ndarray | None = None

    @property
    def observation_space(self) -> dict[str, tuple[tuple[int, ...], Any]]:
        """S49: ``{key: (shape, dtype)}`` of this env's observations (``OBS_SPEC`` unless wider rows are chosen)."""
        return obs_spec(self.obs_cities_columns, self.obs_units_columns)

    # ================================================================= API
    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """``options``: ``"snapshot"`` restores a state; ``"restart_yield_gap": True`` with it makes the restored turn
        the t0 of ``timeout_reward_mode="yield_gap"`` (relay start) instead of continuing the snapshot's totals."""
        snap = (options or {}).get("snapshot")
        self.world = World(
            self.rules,
            self.max_turns,
            ai_noncapital_walls=self.v06["ai_noncapital_walls"],
            continue_after_capital=self.v06["continue_after_capital"],
            track_yield_gap=self.v06["timeout_reward_mode"] == "yield_gap",
            **{k: True for k in _V06B_KEYS if k in self.v06},
        )
        if snap is not None:
            self._restore(snap)
            if self.world.track_yield_gap and (options or {}).get("restart_yield_gap"):
                self.world.start_yield_gap()
            if self.done:
                self._mask = np.zeros(96, dtype=np.bool_)
                self._mask[A_PASS] = True
            else:
                self._mask = self._compute_mask()
        else:
            if seed is None:
                seed = int(np.random.SeedSequence().entropy % (2**31))
            self.world.new_game(int(seed))
            self.phase = PH_TECH
            self.active_city = -1
            self.active_unit = -1
            self.done = False
            self.terminated = False
            self.truncated = False
            self.won = False
            self.last_summary: dict[str, Any] | None = None
            self.ended_turn = -1
            self._advance(collect=[])
        self._prepare_static()
        obs = self._build_obs()
        info = self._info(turn_ended=False, summaries=[])
        return obs, info

    def step(
        self, action: int
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        if self.world is None:
            raise RuntimeError("call reset() before step()")
        if self.done:
            raise RuntimeError("episode is over; call reset()")
        if (
            isinstance(action, np.ndarray)
            and action.shape == ()
            and np.issubdtype(action.dtype, np.integer)
        ):
            action = action.item()
        if isinstance(action, (bool, np.bool_)) or not isinstance(
            action, (int, np.integer)
        ):
            raise ValueError(f"action must be an int in [0, 96), got {action!r}")  # noqa: TRY004 (API contract)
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
        """Full JSON-serialisable state plus the top-level ``"contract_version"`` key (S17)."""
        snap = self._export_state()
        snap["contract_version"] = self.contract_version
        return snap

    def _export_state(self) -> dict[str, Any]:
        w = self._w()
        state = {
            "version": _SNAPSHOT_VERSION,
            "config": {
                k: v for k, v in self.config.items() if k not in _NOT_STATE_CONFIG
            },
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
            "known_cities": {
                str(k): copy.deepcopy(w.known_cities[k]) for k in sorted(w.known_cities)
            },
            "arrays": {name: _enc(getattr(w, name)) for name in _array_fields(w)},
            "decision": {
                "phase": self.phase,
                "active_city": self.active_city,
                "active_unit": self.active_unit,
                "done": self.done,
                "terminated": self.terminated,
                "truncated": self.truncated,
                "won": self.won,
                "ended_turn": self.ended_turn,
                "last_summary": copy.deepcopy(self.last_summary),
            },
        }
        if w.track_yield_gap:
            state["yield_gap"] = copy.deepcopy(w.yield_gap)
        return state

    def load_snapshot(
        self, snap: dict[str, Any], *, require_version: bool = False
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Restore a state produced by :meth:`export_snapshot` (alias of ``reset(options={"snapshot": snap})``).

        Accepts the dict itself or its JSON text; the stage/config must match this env.
        S17: ``require_version=True`` refuses (``ValueError``) a snapshot whose ``"contract_version"`` is not
        ``env.contract_version`` (:data:`CONTRACT_VERSION`, or "0.6" with an S44 option on) -- including a pre-S17 snapshot without the key. The default (``False``)
        restores every snapshot as before; the key is never read into the state.
        """
        if isinstance(snap, (str, bytes)):
            snap = json.loads(snap)
        if require_version and snap.get("contract_version") != self.contract_version:
            raise ValueError(
                f"snapshot contract_version {snap.get('contract_version')!r} != "
                f"simulator {self.contract_version!r}"
            )
        return self.reset(options={"snapshot": snap})

    def state_hash(self) -> str:
        snap = (
            self._export_state()
        )  # S17: without the contract_version tag (pre-S17 hashes unchanged)
        blob = json.dumps(
            snap, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        )
        return hashlib.sha256(blob.encode("ascii")).hexdigest()

    # ---------------------------------------------------------- restore
    def _restore(self, snap: dict[str, Any]) -> None:
        if int(snap.get("version", -1)) != _SNAPSHOT_VERSION:
            raise ValueError("unsupported snapshot version")
        snap = copy.deepcopy(snap)
        cfg = snap["config"]
        if cfg.get("stage", "ancient") != self.stage:
            raise ValueError(
                f"snapshot config mismatch for 'stage': {cfg.get('stage', 'ancient')!r} != {self.stage!r}"
            )
        if (
            "difficulty" in cfg
        ):  # S11: a snapshot only restores into an env of the same difficulty
            try:
                snap_diff = normalize_difficulty(cfg["difficulty"])
            except ValueError:
                snap_diff = cfg["difficulty"]
            if snap_diff != self.config["difficulty"]:
                raise ValueError(
                    f"snapshot config mismatch for 'difficulty': {cfg['difficulty']!r} != {self.config['difficulty']!r}"
                )
        for k in ("max_turns", "map_size", "game_speed", "reward_mode"):
            if k in cfg and cfg[k] != self.config[k]:
                raise ValueError(
                    f"snapshot config mismatch for {k!r}: {cfg[k]!r} != {self.config[k]!r}"
                )
        for (
            k,
            default,
        ) in (
            V06_DEFAULTS.items()
        ):  # S44: a pool taken under other opt-in rules is refused
            have, want = cfg.get(k, default), self.v06.get(k, default)
            if have != want:
                raise ValueError(
                    f"snapshot config mismatch for {k!r}: {have!r} != {want!r}"
                )
        w = self._w()
        if w.track_yield_gap:
            w.yield_gap = snap["yield_gap"]
        w.rng = np.random.Generator(np.random.PCG64())
        w.rng.bit_generator.state = snap["rng"]
        w.seed = int(snap["seed"])
        w.turn = int(snap["turn"])
        w.next_uid = int(snap["next_uid"])
        w.next_cid = int(snap["next_cid"])
        w.next_camp = int(snap["next_camp"])
        w.players = snap["players"]
        w.p = snap["p"]
        for k, v in P_DEFAULTS_V02.items():  # pre-v0.2 snapshots
            w.p.setdefault(k, list(v) if isinstance(v, list) else v)
        w.units = {int(u["id"]): u for u in snap["units"]}
        w.cities = {int(c["id"]): c for c in snap["cities"]}
        for ct in w.cities.values():
            ct.setdefault("struck", False)
            ct.setdefault("orig_capital", bool(ct["capital"]))
            if w.classical:  # pre-v0.2.1 snapshots: walls were folded into the city HP
                ct.setdefault("wall_hp", 0)
        if w.medieval:
            for k, v in P_DEFAULTS_V03.items():
                w.p.setdefault(k, v)
            for ct in w.cities.values():  # pre-v0.3.2 snapshots
                ct.setdefault("last_damaged_turn", NEVER_DAMAGED)
        w.camps = {int(c["id"]): c for c in snap["camps"]}
        w.known_cities = _int_keys(snap["known_cities"])
        for name in _ARRAY_FIELDS:
            setattr(w, name, _dec(snap["arrays"][name]))
        w.reindex()
        # CONTRACT v0.3.2 escort layer (medieval only; pre-v0.3.2 snapshots carry none)
        w.sup = (
            _dec(snap["arrays"]["sup"])
            if w.medieval and "sup" in snap["arrays"]
            else np.full_like(w.mil, -1)
        )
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
        self.won = bool(d.get("won", False))
        self.ended_turn = int(d["ended_turn"])
        self.last_summary = d["last_summary"]

    def _w(self) -> World:
        assert self.world is not None
        return self.world

    def _prepare_static(self) -> None:
        w = self._w()
        tn = np.where(
            w.terrain >= 0, (w.terrain.astype(np.float32) + 1.0) / 8.0, 0.0
        ).astype(np.float32)
        self._t_terrain_norm = tn

    # ========================================================= decisions
    def _find_decision(self) -> bool:
        w = self._w()
        p = w.p
        if p["cur_tech"] < 0 and any(
            w.tech_available(w.tech_for_slot(s)) for s in range(16)
        ):
            self.phase, self.active_city, self.active_unit = PH_TECH, -1, -1
            return True
        if p["cur_civic"] < 0 and any(
            w.civic_available(i) for i in range(len(self.rules.civics))
        ):
            self.phase, self.active_city, self.active_unit = PH_CIVIC, -1, -1
            return True
        if p["policy_window"]:
            self.phase, self.active_city, self.active_unit = PH_POLICY, -1, -1
            return True
        if any(w.pantheon_available(i) for i in range(6)):
            self.phase, self.active_city, self.active_unit = PH_PANTHEON, -1, -1
            return True
        own = w.owner_alive_cities(PLAYER)
        for cid in own:
            ct = w.cities[cid]
            if ct["visited"]:
                continue
            if (
                ct["prod"] < 0
                or (not ct["bought"] and self._any_buy(ct))
                or (self.classical and self._city_v02_decision(ct, cid == own[0]))
            ):
                self.phase, self.active_city, self.active_unit = PH_CITY, cid, -1
                return True
        for uid in w.owner_units(PLAYER):
            u = w.units[uid]
            if not u["done"] and u["mp"] > 0:
                self.phase, self.active_city, self.active_unit = PH_UNIT, -1, uid
                return True
        return False

    def _city_v02_decision(self, ct: dict[str, Any], first_city: bool) -> bool:
        """v0.2: a city is also visited for a manual strike (94); the first city also offers war (93)
        and, with S48 ``peace_treaty``, peace (92)."""
        w = self._w()
        return w.strike_target(ct) is not None or (
            first_city and (w.can_declare_war() or bool(w.peace_candidates()))
        )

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
        if (
            self.classical
            and w.p["captured_ai_capitals"] >= 1
            and not w.p["capital_lost"]
            and (
                not w.continue_after_capital
                or w.conquest_victory(self.v06["victory_capitals"])
            )
        ):
            # CONTRACT v0.2 §5.1: a major AI's original capital captured -> conquest win
            # S44 continue_after_capital: victory_capitals of them held now, and the own one kept
            self.done = True
            self.terminated = True
            self.won = True
            self.ended_turn = w.turn - 1 if after_end_turn else w.turn
            return
        lost = w.p["capital_lost"]
        if not lost:
            has_city = bool(w.owner_alive_cities(PLAYER))
            has_settler = any(
                u["type"] == w.SETTLER for u in w.units_of(PLAYER).values()
            )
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
            if (
                w.can_produce(city, slot)
                and gold >= w.buy_cost(PLAYER, slot, city)
                and w._free_tile_for(PLAYER, slot, city["r"], city["c"]) is not None
            ):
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
            for s in range(
                16
            ):  # CONTRACT v0.3 §2.2: a slot selects its tier-2 tech once tier 1 is done
                m[A_TECH + s] = w.tech_available(w.tech_for_slot(s))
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
            m[A_PRODUCE : A_PRODUCE + 16] = [
                bool(w.can_produce(ct, s)) for s in range(16)
            ]
            m[A_BUY : A_BUY + 6] = self._buy_mask(ct)
            if self.classical:
                own = w.owner_alive_cities(PLAYER)
                first_city = bool(own) and own[0] == ct["id"]
                m[A_PEACE] = first_city and bool(w.peace_candidates())
                m[A_DECLARE_WAR] = first_city and w.can_declare_war()
                m[A_CITY_STRIKE] = w.strike_target(ct) is not None
        elif ph == PH_UNIT:
            u = w.units[self.active_unit]
            m[A_PASS] = True
            r, c = u["r"], u["c"]
            mk = (
                w.move_kind
            )  # S09: the 6 move bits are written with one slice assignment
            m[A_MOVE : A_MOVE + 6] = [
                mk(u, r + dr, c + dc) != MK_ILLEGAL for dr, dc in DIRS
            ]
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
            if self.classical:
                if w.it_chop_charges[u["type"]]:
                    m[A_CHOP] = w.legion_can_chop(u)
                m[A_FARM_HILLS] = w.can_farm_hills(u)
                m[A_UPGRADE] = w.upgrade_target(u) >= 0
        if not m.any():  # defensive: contract invariant (should be unreachable)
            m[A_PASS] = True
        if not self.classical:
            m[A_RESERVED:] = False  # CONTRACT v0.1.1: reserved
        return m

    # ============================================================ actions
    def _apply(self, a: int) -> None:
        w = self._w()
        p = w.p
        ph = self.phase
        if ph == PH_TECH:
            i = w.tech_for_slot(a - A_TECH)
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
            elif a == A_DECLARE_WAR:
                w.declare_war_nearest(ct["r"], ct["c"])
            elif a == A_PEACE:
                w.propose_peace_nearest(ct["r"], ct["c"])
            elif a == A_CITY_STRIKE:
                w.city_strike(ct)
                w.refresh_vision()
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
                    cost = w.buy_cost(PLAYER, slot, ct)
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
            elif a == A_FARM_HILLS:
                w.build_farm_hills(u)
            elif a == A_UPGRADE:
                w.upgrade_unit(u)
            if u["id"] in w.units and w.units[u["id"]]["mp"] <= 0:
                w.units[u["id"]]["done"] = True
            w.refresh_vision(
                allow_skip=True
            )  # S10: skipped when no vision input changed

    # ============================================================= reward
    def _reward(self) -> float:
        if not self.done:
            return 0.0
        if self.won:
            return 1.0
        if self._w().p["capital_lost"] or self.terminated:
            return -1.0
        if (
            self.config["reward_mode"] == "stage1_neutral_end"
            and self.terminal_reward_fn is not None
        ):
            return float(self.terminal_reward_fn(self.episode_metrics()))
        if self.truncated and self.v06["timeout_reward_mode"] == "yield_gap":
            return self._w().yield_gap_reward(YIELD_GAP_BETA)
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

    def get_observation(self) -> dict[str, np.ndarray]:
        """S27: the observation of the current decision (the same arrays ``reset`` / ``step`` return)."""
        return self._build_obs()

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
        g: list[Any] = [
            0.0
        ] * 32  # S08: filled as a list, converted once (identical float32 casts)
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
        g[9] = (
            float(w.golden_threshold) / 40.0
        )  # stage thresholds (classical MVP 14 / 6, CONTRACT v0.2.1)
        g[10] = float(w.dark_threshold) / 40.0
        if not self.done and 0 <= self.phase <= 5:
            g[11 + self.phase] = 1.0
        g[17] = len(w.owner_alive_cities(PLAYER)) / 8.0
        g[18] = len(w.units_of(PLAYER)) / 24.0
        g[19] = w.known_civs() / 7.0
        g[20] = w.known_cs() / 12.0
        if p["cur_tech"] >= 0:
            g[21] = p["tech_prog"][p["cur_tech"]] / self.rules.tech_cost(p["cur_tech"])
        if p["cur_civic"] >= 0:
            g[22] = p["civic_prog"][p["cur_civic"]] / self.rules.civic_cost(
                p["cur_civic"]
            )
        g[23] = 1.0 if p["pantheon"] >= 0 else 0.0
        g[24] = sum(1 for pl in w.players[1 : w.n_major] if pl["at_war"]) / 7.0
        g[25] = w.military_strength() / 300.0
        if (
            self.classical
        ):  # CONTRACT v0.2 §3 (v0.1.1 reserved slots stay 0.0 in stage="ancient")
            if p["era"] >= 2:  # CONTRACT v0.3 §2.3: T56~T80
                g[1] = min(
                    1.0,
                    max(
                        0.0,
                        (turn - w.classical_end_turn)
                        / float(self.max_turns - w.classical_end_turn),
                    ),
                )
            elif p["era"] >= 1:
                end = w.classical_end_turn if self.medieval else self.max_turns
                g[1] = min(
                    1.0,
                    max(
                        0.0,
                        (turn - w.ancient_end_turn) / float(end - w.ancient_end_turn),
                    ),
                )
            g[26] = float(p["era"])
            g[27] = float(p["age"])
            g[28] = float(p["gov_tier"])
            cap = float(self.rules.const["strategic"]["stockpile_cap"])
            g[29] = p["iron"] / cap
            g[30] = p["horses"] / cap
            g[31] = p["captured_ai_capitals"] / 3.0
        return np.array(g, dtype=np.float32)

    def _obs_local(self, cr: int, cc: int) -> np.ndarray:
        w = self._w()
        sl = (slice(cr - HALF, cr + HALF + 1), slice(cc - HALF, cc + HALF + 1))
        # S09: built channel-first (contiguous planes), transposed once at the end. Every element gets the
        # same uint8/int8 -> float32 cast and the same `x * explored` product as the S08 channel-last build.
        buf = np.empty((14, PATCH, PATCH), dtype=np.float32)
        buf[0] = w.explored[sl]
        buf[1] = w.visible[sl]
        assert self._t_terrain_norm is not None
        buf[2] = self._t_terrain_norm[sl]
        buf[3] = w.hills[sl]
        # one-hot (value == 1, == 2, == 3); the uint8 view maps a negative int8 to 128..255 exactly like the
        # wrap-around row lookup of the 256-row table did, so both give all-zero rows
        np.take(_ONEHOT3_T, w.feature[sl].view(np.uint8), axis=1, out=buf[4:7])
        buf[7] = w.river[sl]
        np.take(_ONEHOT3_T, w.res_vis_class[sl].view(np.uint8), axis=1, out=buf[8:11])
        buf[11] = w.mem_owner[sl]
        buf[12] = w.mem_village[sl]
        buf[13] = w.mem_camp[sl]
        # Fog of War: unexplored tiles expose nothing beyond explored == 0
        buf[1:] *= buf[0]
        return buf.transpose(1, 2, 0).copy()

    def _diplo_value(self, owner: int) -> float:
        """The player's own diplomatic state with major civ ``owner`` (city column 19, unit column 17): 1 at war,
        -(turns left) / 10 in a truce, else 0 (also for the player, city-states and barbarians)."""
        w = self._w()
        if 1 <= owner < w.n_major:
            pl = w.players[owner]
            if pl["at_war"]:
                return 1.0
            if w._in_truce(pl):
                return -(pl["truce_until"] - w.turn) / 10.0
        return 0.0

    def city_extra_features(
        self,
        *,
        own: dict[str, Any] | None = None,
        owner: int = -1,
        pressure: dict[int, tuple[float, float, int]] | None = None,
        amenity: int | None = None,
        weary: dict[int, int] | None = None,
    ) -> list[float]:
        """S49 (S45 §2): columns 16.. of a city row -- ``own`` city, else a foreign one remembered as ``owner``'s.

        A foreign row shows the player's own diplomatic state with the remembered owner and nothing else. Of an own
        city's ``loyalty_delta`` only the total is shown, as in the game, never the pressure of single sources.
        ``pressure`` / ``amenity`` / ``weary`` (``World.city_weariness()``): the current values, for callers that have
        them.
        """
        if self.obs_cities_columns == 16:
            return []
        w = self._w()
        if own is not None:
            f = [0.0, 0.0, 0.0, 0.0]
            if w.loyalty:
                f[0] = own["loyalty"] / 100.0
                f[1] = min(1.5, max(-1.5, w.loyalty_change(own, pressure) / 20.0))
            if w.amenities:
                f[2] = min(
                    2.0,
                    max(
                        -2.0,
                        (w.amenity_surplus()[own["id"]] if amenity is None else amenity)
                        / 5.0,
                    ),
                )
            if w.war_weariness:
                f[3] = min(
                    2.0,
                    (w.city_weariness() if weary is None else weary).get(own["id"], 0)
                    / 5.0,
                )
            return f
        return [0.0, 0.0, 0.0, self._diplo_value(owner)]

    def _obs_cities(self, cr: int, cc: int) -> tuple[np.ndarray, np.ndarray]:
        w = self._w()
        wide = self.obs_cities_columns != 16
        pressure = (
            w._loyalty_pressure() if wide and w.loyalty else None
        )  # once for all own rows
        weary = w.city_weariness() if wide and w.war_weariness else None
        # row = (sort class, distance, features, capital rank); the rank is only read by the S30 opt-in layout:
        # -1 = not a remembered major-AI capital, 0 = one of an AI the player is at war with, 1 = otherwise
        rows: list[tuple[int, int, list[float], int]] = []
        py = w.player_yields()["per"]
        for cid in w.owner_alive_cities(PLAYER):
            ct = w.cities[cid]
            y = py.get(cid)
            if y is None:
                y = w.city_yields(ct)
            slot = ct["prod"]
            prog = 0.0
            if slot >= 0:
                prog = min(
                    1.0, ct["prog"][slot] / max(1e-6, w.item_cost_for(PLAYER, slot, ct))
                )
            f = [
                1.0 if (self.phase == PH_CITY and cid == self.active_city) else 0.0,
                1.0,
                0.0,
                1.0 if ct["capital"] else 0.0,
                (ct["r"] - cr) / 16.0,
                (ct["c"] - cc) / 16.0,
                ct["pop"] / 15.0,
                w.city_total_hp(ct) / 200.0,
                w.city_strength(ct) / 50.0,
                1.0 if ct["walls"] else 0.0,
                y["food"] / 20.0,
                y["prod"] / 20.0,
                y["sci"] / 20.0,
                y["cul"] / 20.0,
                prog,
                1.0 if "MONUMENT" in ct["bld"] else 0.0,
            ]
            if wide:
                f += self.city_extra_features(
                    own=ct, pressure=pressure, amenity=y.get("amenity"), weary=weary
                )
            d = abs(ct["r"] - cr) + abs(ct["c"] - cc) + abs(ct["r"] - cr + ct["c"] - cc)
            rows.append((0 if f[0] else 1, d, f, -1))
        foreign: list[tuple[int, int, list[float], int]] = []
        live = None if w.fog_city_memory else w.cities
        extra: dict[int, list[float]] = {}  # S49: columns 16.. by remembered owner
        for cid in sorted(w.known_cities):
            kc = w.known_cities[cid]
            # S44 (FoW): with continue_after_capital (S47: or conquest_edge_fixes) the memory alone decides (it never
            # holds an own city), so a city razed out of sight does not vanish from the observation
            if live is not None and (cid not in live or live[cid]["owner"] == PLAYER):
                continue
            f = [
                0.0,
                0.0,
                1.0 if kc["owner"] >= w.n_major else 0.0,
                1.0 if kc["capital"] else 0.0,
                (kc["r"] - cr) / 16.0,
                (kc["c"] - cc) / 16.0,
                kc["pop"] / 15.0,
                kc["hp"] / 200.0,
                kc["def"] / 50.0,
                1.0 if kc["walls"] else 0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,  # private yields / production never exposed
            ]
            if wide:
                if kc["owner"] not in extra:
                    extra[kc["owner"]] = self.city_extra_features(owner=kc["owner"])
                f += extra[kc["owner"]]
            d = abs(kc["r"] - cr) + abs(kc["c"] - cc) + abs(kc["r"] - cr + kc["c"] - cc)
            pid = kc["owner"]  # remembered (public) owner
            rank = (
                (0 if w.players[pid]["at_war"] else 1)
                if kc["capital"] and 1 <= pid < w.n_major
                else -1
            )
            foreign.append((2, d, f, rank))
        cap = self.MAX_CITIES
        allr = sorted(rows + foreign, key=lambda x: (x[0], x[1]))
        reserve = _CITIES_CAPITAL_RESERVED.get(self.obs_cities_layout)
        if reserve is not None and len(allr) > cap:
            # S30 opt-in (S29 plan B): keep `reserve` rows for remembered major-AI capitals (at war first, then
            # nearest), fill the rest in legacy order and keep the legacy order among the chosen rows
            caps = sorted(
                (i for i, x in enumerate(allr) if x[3] >= 0),
                key=lambda i: (allr[i][3], allr[i][1], i),
            )[:reserve]
            rest = [i for i in range(len(allr)) if i not in caps][: cap - len(caps)]
            allr = [allr[i] for i in sorted(caps + rest)]
        allr = allr[:cap]
        arr = np.zeros((self.MAX_CITIES, self.obs_cities_columns), dtype=np.float32)
        msk = np.zeros(self.MAX_CITIES, dtype=np.bool_)
        for i, (_, _, f, _) in enumerate(allr):
            arr[i] = f
            msk[i] = True
        return arr, msk

    def _obs_units(self, cr: int, cc: int) -> tuple[np.ndarray, np.ndarray]:
        w = self._w()
        wide = self.obs_units_columns != 16
        arr = np.zeros((self.MAX_UNITS, self.obs_units_columns), dtype=np.float32)
        msk = np.zeros(self.MAX_UNITS, dtype=np.bool_)
        own_d = w.units_of(PLAYER)
        units = w.units
        # S09: foreign units = every unit on a visible tile (occupancy layers) that is not the player's own;
        # unoccupied visible tiles contribute -1 and are dropped inside visible_unit_ids
        foreign: list[tuple[int, int, dict[str, Any]]] = []
        for uid in w.visible_unit_ids(w.visible_flat()):
            if uid in own_d:
                continue
            u = units[uid]
            d = abs(u["r"] - cr) + abs(u["c"] - cc) + abs(u["r"] - cr + u["c"] - cc)
            foreign.append((d, uid, u))
        active = self.active_unit if self.phase == PH_UNIT else -1
        own = sorted(own_d)  # ascending id; the active unit first
        if active in own_d:
            own.remove(active)
            own.insert(0, active)
        foreign.sort(key=lambda x: (x[0], x[1]))
        # S08/S09: rows are assembled as Python lists and written once (same float64 -> float32 casts per element)
        rows: list[list[float]] = []
        it_class, it_combat, it_ranged, it_mil = (
            w.it_class,
            w.it_combat,
            w.it_ranged,
            w.it_military,
        )
        th = w.combat["promotion_xp"]
        nth = len(th)
        cap = self.MAX_UNITS
        reserved = _UNITS_FOREIGN_RESERVED.get(self.obs_units_layout)
        if (
            reserved is not None
        ):  # S27 opt-in: nearest own + reserved nearest visible foreign
            rest = sorted(
                own[1:] if own and own[0] == active else own,
                key=lambda x: (
                    abs(own_d[x]["r"] - cr)
                    + abs(own_d[x]["c"] - cc)
                    + abs(own_d[x]["r"] - cr + own_d[x]["c"] - cc),
                    x,
                ),
            )
            own = ([active] if active in own_d else []) + rest
            own = own[: min(len(own), max(cap - reserved, cap - len(foreign)))]
        for uid in own[:cap]:
            u = own_d[uid]
            ut = u["type"]
            lvl = u["lvl"]
            row = [
                1.0 if uid == active else 0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                (u["r"] - cr) / 16.0,
                (u["c"] - cc) / 16.0,
                u["hp"] / 100.0,
                u["mp"] / 4.0,
                max(it_combat[ut], it_ranged[ut]) / 50.0,
                u["charges"] / 5.0,
                1.0 if (it_mil[ut] and lvl < nth and u["xp"] >= th[lvl]) else 0.0,
            ]  # == World.can_promote(u)
            row[2 + it_class[ut]] = 1.0
            if wide:
                row += [0.0, 0.0]
            rows.append(row)
        barb = w.BARB
        extra: dict[int, list[float]] = {}  # S57: columns 16.. by owner
        for _, _, u in foreign[: cap - len(rows)]:
            ut = u["type"]
            row = [
                0.0,
                -1.0 if u["owner"] == barb else -0.5,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                (u["r"] - cr) / 16.0,
                (u["c"] - cc) / 16.0,
                u["hp"] / 100.0,
                0.0,
                max(it_combat[ut], it_ranged[ut]) / 50.0,
                0.0,
                0.0,
            ]  # public base strength only
            row[2 + it_class[ut]] = 1.0
            if wide:
                pid = u["owner"]
                if pid not in extra:
                    is_cs = 1.0 if w.n_major <= pid < barb else 0.0
                    extra[pid] = [is_cs, self._diplo_value(pid)]
                row += extra[pid]
            rows.append(row)
        n = len(rows)
        if n:
            arr[:n] = rows
            msk[:n] = True
        return arr, msk

    def _obs_tech_civic(self) -> np.ndarray:
        w = self._w()
        p = w.p
        t = [
            0.0
        ] * 32  # S08: filled as a list, converted once (identical float32 casts)
        for i in range(11):
            t[i] = 1.0 if p["tech_done"][i] else (0.5 if p["tech_boost"][i] else 0.0)
        for i in range(7):
            t[11 + i] = (
                1.0 if p["civic_done"][i] else (0.5 if p["civic_boost"][i] else 0.0)
            )
        for i in range(8):
            t[18 + i] = 1.0 if p["policies"][i] else 0.0
        if self.classical:  # CONTRACT v0.2 §3: classical techs 11..15, POLITICAL_PHILOSOPHY (civic slot 8)
            for k in range(5):
                i = 11 + k
                t2 = w.tier2_by_slot.get(i)
                if t2 is None:
                    t[26 + k] = (
                        1.0
                        if p["tech_done"][i]
                        else (0.5 if p["tech_boost"][i] else 0.0)
                    )
                else:  # CONTRACT v0.3 §2.3: 0 / 0.25 tier-1 eureka / 0.5 tier-1 done / 0.75 tier-2 eureka / 1.0
                    if p["tech_done"][t2]:
                        t[26 + k] = 1.0
                    elif p["tech_done"][i]:
                        t[26 + k] = 0.75 if p["tech_boost"][t2] else 0.5
                    else:
                        t[26 + k] = 0.25 if p["tech_boost"][i] else 0.0
            t[31] = 1.0 if p["civic_done"][8] else (0.5 if p["civic_boost"][8] else 0.0)
        return np.array(t, dtype=np.float32)

    # ================================================================ info
    def episode_metrics(self) -> dict[str, Any]:
        w = self._w()
        p = w.p
        cities = w.owner_alive_cities(PLAYER)
        survived = not p["capital_lost"] and (not self.terminated or self.won)
        era_score = int(p["era_score"])
        golden = era_score >= w.golden_threshold
        dark = era_score < w.dark_threshold
        if p["era"] >= 1:  # classical stage after the T30 judgement
            era_score += int(p["ancient_era_score"])
            golden, dark = p["age"] > 0, p["age"] < 0
        if p["era"] >= 2:  # medieval stage after the T55 judgement
            era_score += int(p["classical_era_score"])
        return {
            "survived": bool(survived),
            "ended_turn": int(
                self.ended_turn if self.done else min(w.turn, self.max_turns)
            ),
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
            "era_score": era_score,
            "golden_age_achieved": bool(golden),
            "dark_age_triggered": bool(dark),
            "captured_enemy_cities": int(p["captured_cities"]),
            # CONTRACT v0.2 §5.2
            "captured_ai_capitals": int(p["captured_ai_capitals"]),
            "wars_declared_by_player": int(p["wars_declared"]),
            "legions_trained": int(p["legions_trained"]),
            # extra (non-contract) diagnostics
            "chops_performed": int(p["chops"]),
            "explored_tiles": int(w.explored.sum()),
            "techs_completed": int(sum(p["tech_done"])),
            "civics_completed": int(sum(p["civic_done"])),
            "won": bool(self.won),
            "age_type": int(p["age"]),
            "ancient_era_score": int(
                p["ancient_era_score"] if p["era"] >= 1 else p["era_score"]
            ),
            "classical_era_score": int(
                p["classical_era_score"]
                if p["era"] >= 2
                else (p["era_score"] if p["era"] >= 1 else 0)
            ),
            **(
                {"medieval_era_score": int(p["era_score"] if p["era"] >= 2 else 0)}
                if self.medieval
                else {}
            ),
            **(
                {k: int(p[k]) for k in ("peace_count", "peace_refusals", "war_turns")}
                if w.peace_treaty
                else {}
            ),
            **(
                {k: int(p[k]) for k in ("loyalty_cities_lost", "loyalty_cities_gained")}
                if w.loyalty
                else {}
            ),
        }

    def behavior_descriptor(self) -> list[float]:
        w = self._w()
        p = w.p
        cities = len(w.owner_alive_cities(PLAYER))
        mil = p["invest_military"] / p["invest_total"] if p["invest_total"] > 0 else 0.0
        # CONTRACT v0.1 §5 (T30) / v0.2 §5.3 (T55 scale)
        if self.medieval:  # CONTRACT v0.3 keeps the BD schema; T80 scale (⚠️ 확인 필요)
            exp_div, chop_div, expl_div = 6.0, 10.0, 550.0
        else:
            exp_div, chop_div, expl_div = (
                (5.0, 8.0, 400.0) if self.classical else (4.0, 6.0, 250.0)
            )
        return [
            float(np.clip((cities - 1) / exp_div, 0.0, 1.0)),
            float(np.clip(mil, 0.0, 1.0)),
            float(np.clip(p["chops"] / chop_div, 0.0, 1.0)),
            float(np.clip(int(w.explored.sum()) / expl_div, 0.0, 1.0)),
        ]

    def _info(
        self, *, turn_ended: bool, summaries: list[dict[str, Any]]
    ) -> dict[str, Any]:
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
