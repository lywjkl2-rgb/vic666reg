"""L1: public rule tables (data/*.json) completeness, slot layout and provenance metadata."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parents[2] / "data"
FILES = ("game_constants.json", "production_catalog.json", "techs.json", "civics.json", "policies_pantheons.json")


@pytest.mark.parametrize("name", FILES)
def test_file_has_public_sources(name: str) -> None:
    d = json.loads((DATA / name).read_text(encoding="utf-8"))
    meta = d["_meta"]
    assert meta["sources"] and all(isinstance(s, str) and s for s in meta["sources"])
    blob = json.dumps(d).lower()
    for markup in ("<gamedata", "<row ", "<types>", "insert into ", "create table "):
        assert markup not in blob, markup  # no raw game XML / SQL dumps


def test_slot_layouts_and_online_costs() -> None:
    cat = json.loads((DATA / "production_catalog.json").read_text(encoding="utf-8"))
    techs = json.loads((DATA / "techs.json").read_text(encoding="utf-8"))
    civics = json.loads((DATA / "civics.json").read_text(encoding="utf-8"))
    pp = json.loads((DATA / "policies_pantheons.json").read_text(encoding="utf-8"))
    assert [i["slot"] for i in cat["items"]] == list(range(16))
    assert [i["key"] for i in cat["items"][:6]] == ["SCOUT", "WARRIOR", "SLINGER", "SETTLER", "BUILDER", "TRADER"]
    assert cat["gold_buy_slots"]["units"] == ["SCOUT", "WARRIOR", "SLINGER", "BUILDER", "SETTLER"]
    assert [t["slot"] for t in techs["techs"]] == list(range(16))
    assert sum(t["era"] == "ANCIENT" for t in techs["techs"]) == 11
    assert [c["slot"] for c in civics["civics"]] == list(range(10))
    assert sum(c["era"] == "ANCIENT" for c in civics["civics"]) == 7
    assert [p["key"] for p in pp["policies"]] == [
        "DISCIPLINE", "SURVEY", "GOD_KING", "URBAN_PLANNING", "AGOGE", "ILKUM", "MARITIME_INDUSTRIES", "COLONIZATION"]
    assert len(pp["pantheons"]) == 6
    for row in cat["items"] + techs["techs"] + civics["civics"]:
        assert row["cost_online"] == pytest.approx(0.5 * row["cost_standard"]), row["key"]


def test_preset_values() -> None:
    gc = json.loads((DATA / "game_constants.json").read_text(encoding="utf-8"))
    std = gc["map_presets"]["STANDARD"]
    assert (std["width"], std["height"], std["major_civs"], std["city_states"]) == (84, 54, 8, 12)
    assert gc["game_speed"]["ONLINE"]["cost_multiplier"] == 0.5
    d = gc["difficulty"]["DEITY"]
    assert d["ai_start_warriors"] == 5 and d["ai_start_builders"] == 2
    assert d["ai_start_settlers_initial"] + len(d["ai_bonus_settler_on_city_founded"]) == 3
    assert d["ai_production_bonus"] == 1.0 and d["ai_gold_bonus"] == 1.0
    assert d["ai_science_bonus"] == d["ai_culture_bonus"] == d["ai_faith_bonus"] == 0.4
    assert d["ai_combat_bonus"] == 4
    assert gc["rome_trajan"]["monument_culture"] == 2.0
    assert gc["rome_trajan"]["auto_road_and_trading_post_range"] == 15
    assert gc["era"]["ancient_max_turns_online"] == 30
