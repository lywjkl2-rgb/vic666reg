"""Public rule-table loader (sim/rules.py).

Reads the five ``data/*.json`` tables mandated by CONTRACT v0.1 §6 and builds
index lookups. No magic numbers live in the engine: anything game-balance
related is read from here. Loaded tables are cached per absolute data dir.

CONTRACT v0.2: ``stage="classical"`` applies ``techs.json`` ``stage_overrides``
(slots 14/15 -> ENGINEERING/CONSTRUCTION) and exposes Rome's unique items
(LEGION, BATH). Unique items are appended *after* the 16 CITY_PRODUCE slot
items, so slot indices 0..15 never move. ``stage="ancient"`` loads exactly the
v0.1.1 tables.

CONTRACT v0.3: ``stage="medieval"`` loads everything ``"classical"`` does, then
appends the tier-2 techs (STIRRUPS, APPRENTICESHIP, MACHINERY, CASTLES) after
the 16 slot techs and the generic medieval items (MAN_AT_ARMS, CROSSBOWMAN,
KNIGHT, SIEGE_TOWER, MEDIEVAL_WALLS) after the classical unique items.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent

UNIT_CLASS_SETTLER = 0
UNIT_CLASS_BUILDER = 1
UNIT_CLASS_SCOUT = 2
UNIT_CLASS_MELEE = 3
UNIT_CLASS_RANGED = 4
UNIT_CLASS_CAVALRY = 5
UNIT_CLASS_OTHER = 6

STAGES = ("ancient", "classical", "medieval")
# stages whose rule set includes each stage's content
_INCLUDES = {"ancient": (), "classical": ("classical",), "medieval": ("classical", "medieval")}


@dataclass
class Rules:
    data_dir: str
    game_speed: str
    difficulty: str
    map_size: str
    const: dict[str, Any]
    items: list[dict[str, Any]]
    techs: list[dict[str, Any]]
    civics: list[dict[str, Any]]
    policies: list[dict[str, Any]]
    pantheons: list[dict[str, Any]]
    policy_window_max_toggles: int
    resources: list[dict[str, Any]]
    buy_units: list[int]
    gov_slots: dict[str, int]
    stage: str = "ancient"
    governments: dict[str, Any] = field(default_factory=dict)
    upgrades: dict[str, Any] = field(default_factory=dict)
    item_by_key: dict[str, int] = field(default_factory=dict)
    tech_by_key: dict[str, int] = field(default_factory=dict)
    civic_by_key: dict[str, int] = field(default_factory=dict)
    improvement_by_key: dict[str, int] = field(default_factory=dict)

    # ---- derived convenience values ----
    @property
    def speed(self) -> float:
        return float(self.const["game_speed"][self.game_speed]["cost_multiplier"])

    @property
    def diff(self) -> dict[str, Any]:
        return self.const["difficulty"][self.difficulty]

    @property
    def map_preset(self) -> dict[str, Any]:
        return self.const["map_presets"][self.map_size]

    def item_cost(self, slot: int, trained_before: int = 0) -> float:
        it = self.items[slot]
        base = float(it["cost_standard"]) + float(it.get("cost_increment_standard", 0.0)) * trained_before
        return base * self.speed

    def tech_cost(self, slot: int) -> float:
        return float(self.techs[slot]["cost_standard"]) * self.speed

    def civic_cost(self, slot: int) -> float:
        return float(self.civics[slot]["cost_standard"]) * self.speed


_CACHE: dict[tuple[str, str, str, str], Rules] = {}


def _resolve_dir(data_dir: str) -> Path:
    p = Path(data_dir)
    if not p.is_absolute():
        p = _REPO_ROOT / p
    return p


DIFFICULTIES = ("PRINCE", "KING", "EMPEROR", "DEITY")  # S11/S12 CONTRACT v0.3.2 §5.3 ladder, easiest first
DIFFICULTY_CHOICES = tuple(d.lower() for d in DIFFICULTIES)  # CLI spelling


def normalize_difficulty(difficulty: str) -> str:
    """Canonical (upper-case) difficulty key: 'prince' / 'Emperor' / 'DEITY' -> 'PRINCE' / 'EMPEROR' / 'DEITY'."""
    key = str(difficulty).strip().upper()
    if key not in DIFFICULTIES:
        raise ValueError(f"Unknown difficulty {difficulty!r} (expected one of 'prince', 'king', 'emperor', 'deity')")
    return key


def load_rules(
    data_dir: str = "data",
    game_speed: str = "ONLINE",
    difficulty: str = "DEITY",
    map_size: str = "STANDARD",
    stage: str = "ancient",
) -> Rules:
    if stage not in STAGES:
        raise ValueError(f"Unknown stage {stage!r}")
    root = _resolve_dir(data_dir)
    difficulty = normalize_difficulty(difficulty)
    key = (str(root), game_speed, difficulty, map_size, stage)
    if key in _CACHE:
        return _CACHE[key]

    def _load(name: str) -> dict[str, Any]:
        with open(root / name, encoding="utf-8") as fh:
            return json.load(fh)

    const = _load("game_constants.json")
    catalog = _load("production_catalog.json")
    techs = _load("techs.json")
    civics = _load("civics.json")
    pp = _load("policies_pantheons.json")

    if game_speed not in const["game_speed"]:
        raise ValueError(f"Unknown game_speed {game_speed!r}")
    if difficulty not in const["difficulty"]:
        raise ValueError(f"Unknown difficulty {difficulty!r}")
    if map_size not in const["map_presets"]:
        raise ValueError(f"Unknown map_size {map_size!r}")

    items = sorted(catalog["items"], key=lambda x: x["slot"])
    tech_list = sorted(techs["techs"], key=lambda x: x["slot"])
    if stage != "ancient":
        overrides = techs.get("stage_overrides", {})
        ov = overrides.get(stage, [])
        if isinstance(ov, str):  # alias: "medieval" reuses the classical slot overrides
            ov = overrides.get(ov, [])
        over = {t["slot"]: t for t in ov}
        tech_list = [over.get(t["slot"], t) for t in tech_list]
    civic_list = sorted(civics["civics"], key=lambda x: x["slot"])
    if len(items) != 16 or [i["slot"] for i in items] != list(range(16)):
        raise ValueError("production_catalog must define slots 0..15")
    if len(tech_list) != 16:
        raise ValueError("techs.json must define slots 0..15")
    # tier-2 techs (CONTRACT v0.3 §2.2) live after the 16 slot techs; earlier stages have none
    tech_list = tech_list + list(techs.get("tier2_techs", {}).get(stage, []))
    if len(civic_list) != 10:
        raise ValueError("civics.json must define slots 0..9")
    if len(pp["policies"]) != 8 or len(pp["pantheons"]) != 6:
        raise ValueError("policies_pantheons.json must define 8 policies and 6 pantheons")

    # unique (replacement) items live after the 16 slot items; ancient stage has none
    inc = _INCLUDES[stage]
    items = items + [dict(it, slot=None) for st in inc for it in catalog.get("unique_items", [])
                     if it.get("stage") == st]
    item_by_key = {it["key"]: i for i, it in enumerate(items)}
    rules = Rules(
        data_dir=str(root),
        game_speed=game_speed,
        difficulty=difficulty,
        map_size=map_size,
        const=const,
        items=items,
        techs=tech_list,
        civics=civic_list,
        policies=sorted(pp["policies"], key=lambda x: x["slot"]),
        pantheons=sorted(pp["pantheons"], key=lambda x: x["slot"]),
        policy_window_max_toggles=int(pp["policy_window_max_toggles"]),
        resources=sorted(const["resources"], key=lambda x: x["id"]),
        buy_units=[item_by_key[k] for k in catalog["gold_buy_slots"]["units"]],
        gov_slots={k: int(v) for k, v in civics["governments"]["CHIEFDOM"]["slots"].items()},
        stage=stage,
        governments=civics["governments"],
        upgrades=catalog.get("upgrades", {}) if stage != "ancient" else {},
        item_by_key=item_by_key,
        tech_by_key={t["key"]: i for i, t in enumerate(tech_list)},
        civic_by_key={c["key"]: c["slot"] for c in civic_list},
        improvement_by_key={n: i for i, n in enumerate(const["improvements"]["names"])},
    )
    _CACHE[key] = rules
    return rules
