"""S23: siege tower vs medieval walls (emperor) -- legal reachability and damage rules, read-only diagnostics.

Pins (1) that CITY_PRODUCE slot 9 (action 39) builds a SIEGE_TOWER and is legal once CONSTRUCTION is done
(BATTERING_RAM before), through the env's own mask; (2) the CONTRACT v0.3.5 §2.1 wall rules on a real emperor
MEDIEVAL_WALLS (200 HP) capital: plain melee and melee next to a ram x0.15 to the walls, melee next to a siege
tower 85% city / 15% walls (capture at city HP 0 with walls standing), trebuchet x1.0 to the walls; (3) escort
stacking (a stacked tower cannot be attacked until its escort dies) and the legal-move reachability probe;
(4) that the S23 probes are deterministic and leave their input snapshot untouched; and (5) the deity 90/90
fingerprints, byte-identical.
"""

from __future__ import annotations

import copy
import json
from functools import cache
from typing import Any

import pytest

from bridge.classic_policy import VICClassicConquestPolicy
from sim.env import LEGACY_OBS_LAYOUTS, Civ6EraEnv
from sim.hexgrid import dist
from sim.siege_anatomy import (
    BREACH_BASE,
    TOWER_ARMS,
    breach_expected,
    cliff_state,
    format_breach_table,
    main,
    summarize_breach,
    tower_escort_reach,
    tower_mask_check,
    tower_production_trace,
    wall_breach_probe,
)
from sim.snapshot_pool import dumps, play_to_siege_contact
from sim.world import MK_ATTACK_UNIT, PLAYER
from tests.sim.deity_fp import DeityFingerprints
from tests.sim.test_s16_medieval_walls_v035 import DEITY_FINGERPRINTS

SEED_MED = 1_600_034  # emperor: first public assembly (4 units within 2) on T72 behind medieval walls 200/200
SEED_EARLY = 1_600_017  # emperor: assembly on T37 (ancient walls), close enough for a tower to walk in


def _env() -> Civ6EraEnv:
    return Civ6EraEnv({"stage": "medieval", "difficulty": "emperor", **LEGACY_OBS_LAYOUTS})


@cache
def _assembly(seed: int) -> dict[str, Any]:
    snap = play_to_siege_contact(_env(), VICClassicConquestPolicy().select_action, seed, max_turn=79,
                                 min_units=4, max_dist=2)
    assert snap is not None
    return snap


def _world_at(seed: int) -> tuple[Civ6EraEnv, Any, dict[str, Any]]:
    env = _env()
    env.load_snapshot(dict(_assembly(seed)))
    w = env.world
    st = cliff_state(w, None, min_units=4, max_dist=2)
    assert st is not None
    return env, w, w.cities[st["city_id"]]


def _ring1_free(w: Any, city: dict[str, Any], n: int) -> list[tuple[int, int]]:
    rows, cols = w.grid.disk(city["r"], city["c"], 1)
    out = [(r, c) for r, c in zip(rows.tolist(), cols.tolist())
           if dist(r, c, city["r"], city["c"]) == 1 and w.grid.onmap[r, c] and w.passable[w.terrain[r, c]]
           and w.mil[r, c] < 0 and w.civ[r, c] < 0 and w.city_at[r, c] < 0]
    assert len(out) >= n
    return out[:n]


# ---------------------------------------------------------------- ① slot 9 mask / production
def test_slot9_builds_siege_tower_once_construction_is_done() -> None:
    snap = _assembly(SEED_MED)
    a = tower_mask_check(snap)
    assert a == tower_mask_check(snap)  # deterministic, state copy only
    assert a["turn"] == 72 and a["construction_done"] is False and a["cities"]
    for row in a["cities"]:
        assert row["before"] == {"item": "BATTERING_RAM", "legal": True}
        assert row["after"] == {"item": "SIEGE_TOWER", "legal": True}
    # the completion path produces the item the mask names
    _env0, w, _tgt = _world_at(SEED_MED)
    cap = w.cities[w.players[PLAYER]["capital"]]
    for grant, want in ((False, w.RAM), (True, w.TOWER)):
        if grant:
            w.p["tech_done"][w.r.tech_by_key["CONSTRUCTION"]] = True
        before = set(w.units_of(PLAYER))
        assert w._complete_item(cap, 9)
        new = [u for u in w.units_of(PLAYER) if u not in before]
        assert [w.units[u]["type"] for u in new] == [want]
    assert dumps(snap) == dumps(_assembly(SEED_MED))  # the cached input was not mutated


def test_conquest_line_never_reaches_construction_from_the_medieval_start() -> None:
    snap = _assembly(SEED_MED)
    tr = tower_production_trace(snap)
    assert tr == tower_production_trace(snap)
    assert tr["construction_at_start"] is False and tr["construction_turn"] is None
    assert "CONSTRUCTION" not in tr["tech_chosen"]
    assert tr["slot9_legal"] >= 1 and tr["slot9_legal_tower"] == 0 and tr["towers_produced"] == 0
    assert tr["slot9_chosen"] == tr["rams_produced"] >= 1  # slot 9 still builds rams (useless on level 2)


# ---------------------------------------------------------------- ② v0.3.5 §2.1 wall rules on 200 HP walls
@pytest.mark.parametrize("mode", ["melee", "ram", "tower", "trebuchet"])
def test_medieval_wall_damage_rules(mode: str) -> None:
    _env0, w, tgt = _world_at(SEED_MED)
    wd = w.wall_dmg
    assert w.wall_level(tgt) == 2 and tgt["wall_hp"] == 200 and tgt["hp"] == 200
    (r1, c1), = _ring1_free(w, tgt, 1)
    esc = w.spawn_unit(PLAYER, w.r.item_by_key["MAN_AT_ARMS"], r1, c1, near=False)
    assert esc >= 0
    if mode in ("ram", "tower"):
        sup = w.spawn_unit(PLAYER, w.RAM if mode == "ram" else w.TOWER, r1, c1, near=False)
        assert int(w.sup[r1, c1]) == sup and int(w.mil[r1, c1]) == esc  # stacked under the escort
    dmg = 40.0
    w._damage_city(tgt, dmg, PLAYER, ranged=mode == "trebuchet", bombard=mode == "trebuchet")
    if mode in ("melee", "ram"):  # medieval walls ignore rams: x0.15 to the walls only
        assert not w.siege_breach(PLAYER, tgt)
        assert (tgt["hp"], tgt["wall_hp"]) == (200, 200 - round(float(wd["melee"]) * dmg))
    elif mode == "tower":
        assert w.siege_breach(PLAYER, tgt)
        assert tgt["hp"] == 200 - round(float(wd["siege_tower_city_share"]) * dmg) == 166
        assert tgt["wall_hp"] == 200 - round(float(wd["siege_tower_wall_share"]) * dmg) == 194
    else:
        assert (tgt["hp"], tgt["wall_hp"]) == (200, 200 - round(float(wd["bombard"]) * dmg)) == (200, 160)


def test_ram_still_works_on_ancient_walls_for_contrast() -> None:
    _env0, w, tgt = _world_at(SEED_EARLY)
    assert w.wall_level(tgt) == 1
    tgt["wall_hp"] = 100
    (r1, c1), = _ring1_free(w, tgt, 1)
    w.spawn_unit(PLAYER, w.r.item_by_key["MAN_AT_ARMS"], r1, c1, near=False)
    w.spawn_unit(PLAYER, w.RAM, r1, c1, near=False)
    w._damage_city(tgt, 40.0, PLAYER, ranged=False)
    assert tgt["wall_hp"] == 100 - round(float(w.wall_dmg["melee_with_ram"]) * 40.0) == 60


def test_tower_capture_with_walls_standing() -> None:
    _env0, w, tgt = _world_at(SEED_MED)
    (r1, c1), = _ring1_free(w, tgt, 1)
    esc = w.spawn_unit(PLAYER, w.r.item_by_key["MAN_AT_ARMS"], r1, c1, near=False)
    w.spawn_unit(PLAYER, w.TOWER, r1, c1, near=False)
    tgt["hp"] = 10
    owner0 = int(tgt["owner"])
    w._damage = lambda sa, sd: 40.0  # instance-level, this world copy only: a fixed hit
    w._melee_city(w.units[esc], tgt)
    # 85% of 40 = 34 > 10 city HP: captured although 194 wall HP were left (walls reset by the capture)
    assert int(tgt["owner"]) == PLAYER != owner0 and tgt["wall_hp"] == 0
    assert w.p["captured_ai_capitals"] >= 1


def test_breach_expected_matches_the_rules() -> None:
    e = breach_expected(_assembly(SEED_MED))
    assert e is not None and e == breach_expected(_assembly(SEED_MED))
    assert e["wall_level"] == 2 and e["wall_hp"] == 200 and e["rand_mean"] == 1.0
    m = e["modes"]
    assert m["melee"]["wall_per_hit"] == m["melee+ram"]["wall_per_hit"] == pytest.approx(0.15 * m["melee"]["base"],
                                                                                          abs=0.01)
    assert m["melee"]["city_per_hit"] == m["melee+ram"]["city_per_hit"] == 0.0
    assert m["melee+tower"]["city_per_hit"] == pytest.approx(0.85 * m["melee+tower"]["base"], abs=0.01)
    assert m["melee+tower"]["wall_per_hit"] == pytest.approx(0.15 * m["melee+tower"]["base"], abs=0.01)
    assert m["trebuchet"]["wall_per_hit"] == m["trebuchet"]["base"] and m["trebuchet"]["counter_per_hit"] == 0.0
    assert m["melee+tower"]["city_per_hit"] > 5 * m["melee"]["wall_per_hit"]


# ---------------------------------------------------------------- ③ escort stacking and reachability
def test_escorted_tower_is_not_attackable_until_the_escort_dies() -> None:
    _env0, w, tgt = _world_at(SEED_MED)
    (r1, c1), = _ring1_free(w, tgt, 1)
    esc = w.spawn_unit(PLAYER, w.r.item_by_key["MAN_AT_ARMS"], r1, c1, near=False)
    tow = w.spawn_unit(PLAYER, w.TOWER, r1, c1, near=False)
    assert (int(w.mil[r1, c1]), int(w.sup[r1, c1])) == (esc, tow)
    ai = int(tgt["owner"])
    probe = {"id": -9, "owner": ai, "type": w.r.item_by_key["MAN_AT_ARMS"], "r": tgt["r"], "c": tgt["c"],
             "hp": 100, "mp": 2, "attacked": False}
    assert w.move_kind(probe, r1, c1) == MK_ATTACK_UNIT  # an attack on the tile hits the escort ...
    assert int(w.mil[r1, c1]) == esc  # ... the military slot holds the escort, not the tower
    w._kill(w.units[esc], ai, None)
    assert esc not in w.units and int(w.mil[r1, c1]) == tow and int(w.sup[r1, c1]) == -1  # tower exposed


def test_tower_reaches_the_target_through_legal_moves() -> None:
    snap = _assembly(SEED_EARLY)
    a = tower_escort_reach(snap, horizon=20)
    assert a is not None and a == tower_escort_reach(snap, horizon=20)
    assert a["wall_level"] == 1 and a["start_dist"] == 10
    assert a["reached_adjacent_after"] == 6 and a["min_dist"] == 1 and a["alive_end"]
    assert a["escorted_turns"] > a["alone_turns"]
    late = tower_escort_reach(_assembly(SEED_MED), horizon=20)
    assert late is not None and late["reached_adjacent_after"] is None and late["turns"] <= 9  # T72: no time


# ---------------------------------------------------------------- ④ breach probe
def test_wall_breach_probe_is_deterministic_and_separates_the_arms() -> None:
    snap = _assembly(SEED_MED)
    frozen = copy.deepcopy(snap)
    recs = [wall_breach_probe(snap, arm, horizon=8) for arm in TOWER_ARMS]
    again = [wall_breach_probe(snap, arm, horizon=8) for arm in TOWER_ARMS]
    assert json.dumps(recs, sort_keys=True) == json.dumps(again, sort_keys=True)
    assert dumps(snap) == dumps(frozen)
    by = {r["arm"]: r for r in recs if r is not None}
    assert set(by) == set(TOWER_ARMS)
    for r in by.values():
        assert r["start"]["wall_level"] == 2 and r["start"]["wall_hp"] == 200
    assert by["none"]["hits"].get("melee_siege_tower", 0) == 0 and by["ram"]["hits"].get("melee_siege_tower", 0) == 0
    assert by["ram"]["city_damage_dealt"] == by["none"]["city_damage_dealt"] == 0  # x0.15 walls only
    assert by["tower"]["hits"]["melee_siege_tower"] >= 1 and by["tower"]["city_damage_dealt"] > 0
    assert by["trebuchet"]["hits"]["bombard"] >= 1
    assert by["trebuchet"]["wall_damage_dealt"] > by["none"]["wall_damage_dealt"]
    assert by["tower"]["start"]["support_escorted"] == 1 and by["ram"]["start"]["support_escorted"] == 1
    s = summarize_breach(recs)
    assert s["tower"]["tower_hits_mean"] >= 1 and "| 함락률 |" in format_breach_table(s)
    with pytest.raises(ValueError, match="unknown arm"):
        wall_breach_probe(snap, "catapult")


def test_tower_probe_cli(capsys: pytest.CaptureFixture[str], tmp_path: Any) -> None:
    out = tmp_path / "breach.json"
    assert BREACH_BASE == (("MAN_AT_ARMS", 6),)
    assert main(["--tower-probe", "--seeds", f"{SEED_MED},{SEED_EARLY}", "--breach-horizon", "3",
                 "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert text.startswith(f"medieval-walls starts: 1 [{SEED_MED}]")  # SEED_EARLY has ancient walls: skipped
    assert "| 지표 | none | ram | tower | trebuchet | trebuchet2 | tower+trebuchet |" in text
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["seeds"] == [SEED_MED] and len(data["records"]) == len(TOWER_ARMS)


# ---------------------------------------------------------------- ⑤ deity 90/90 fingerprints
@pytest.mark.parametrize("stage", ["ancient", "classical", "medieval"])
@pytest.mark.slow
def test_deity_fingerprints_unchanged(stage: str, deity_fp: DeityFingerprints) -> None:
    n, want = DEITY_FINGERPRINTS[stage]
    digest, out = deity_fp.legacy(stage)
    assert len(out) == 2 * n
    assert digest == want
