"""S24: official difficulty ``deity`` -- collection yield and medieval-wall (200 HP) siege-tower physics baseline.

Pins that the S20-S23 read-only tools run unchanged on ``difficulty="deity"``: the countdown and assembly
collectors are deterministic and their yield tallies (``stats=``) are additive only; a deity medieval-walls start
(wall level 2, 200 wall HP, AI combat bonus +4) is read consistently by ``cliff_state`` and kept in an exact HP
ledger; the diagnostic HP hooks do not touch a deity trajectory; the S23 ``--tower-probe`` arms are deterministic,
leave their input snapshot untouched and keep the v0.3.5 §2.1 split (no city damage without a tower or a bombard,
85% to the city next to a tower); and the deity 90/90 fingerprints are byte-identical.
"""

from __future__ import annotations

import copy
import json
import math
from functools import cache
from typing import Any

import numpy as np
import pytest

from bridge.classic_policy import VICClassicConquestPolicy
from sim.env import LEGACY_OBS_LAYOUTS, Civ6EraEnv
from sim.random_agent import VICRandomPolicy
from sim.siege_anatomy import (
    TOWER_ARMS,
    breach_expected,
    cliff_rollout,
    cliff_state,
    collect_assembly_snapshots,
    collect_countdown_snapshots,
    main,
    summarize_breach,
    wall_breach_probe,
)
from sim.snapshot_pool import dumps, play_to_siege_contact
from tests.sim.deity_fp import DeityFingerprints
from tests.sim.test_s16_medieval_walls_v035 import DEITY_FINGERPRINTS

SEED_MED = 1_700_362  # deity: first public assembly (4 units within 2) on T65, behind medieval walls 200/200
SEED_EARLY = 1_700_008  # deity: first public assembly on T56, ancient walls (level 1) at 74/100
SEED_CAP = 1_700_173  # deity: one of the 2 / 1,000 seeds on which the conquest line takes an AI capital


def _env() -> Civ6EraEnv:
    return Civ6EraEnv({"stage": "medieval", "difficulty": "deity", **LEGACY_OBS_LAYOUTS})


def _pol() -> Any:
    return VICClassicConquestPolicy().select_action


@cache
def _assembly(seed: int) -> dict[str, Any]:
    snap = play_to_siege_contact(_env(), _pol(), seed, max_turn=79, min_units=4, max_dist=2)
    assert snap is not None
    return snap


def _obs_bytes(obs: Any) -> bytes:
    return b"".join(np.ascontiguousarray(obs[k]).tobytes() for k in sorted(obs))


# ---------------------------------------------------------------- ① deity starts / collection yield
def test_deity_assembly_is_deterministic_with_medieval_walls() -> None:
    snap = _assembly(SEED_MED)
    assert dumps(play_to_siege_contact(_env(), _pol(), SEED_MED, max_turn=79, min_units=4, max_dist=2)) == dumps(snap)
    assert snap["config"]["difficulty"] == "DEITY" and snap["turn"] == 65 and not snap["decision"]["done"]
    env = _env()
    env.load_snapshot(dict(snap))
    assert float(env.world.diff["ai_combat_bonus"]) == 4.0
    st = cliff_state(env.world, None, min_units=4, max_dist=2)
    assert st is not None
    assert (st["wall_level"], st["wall_hp"], st["wall_max_hp"], st["city_hp"]) == (2, 200, 200, 200)
    assert st["total_hp"] == 400 and st["siege_tower_owned"] == 0
    early = _assembly(SEED_EARLY)
    env.load_snapshot(dict(early))
    st = cliff_state(env.world, None, min_units=4, max_dist=2)
    assert early["turn"] == 56 and st is not None and (st["wall_level"], st["wall_hp"]) == (1, 74)


def test_deity_yield_stats_are_additive_and_exact() -> None:
    kw = {"difficulty": "deity", "seed_start": SEED_EARLY, "max_seeds": 3, "n": 5, "min_units": 4, "max_dist": 2}
    plain, _ = collect_assembly_snapshots(**kw)
    stats: dict[str, Any] = {}
    snaps, _ = collect_assembly_snapshots(stats=stats, **kw)
    assert {k: [dumps(s) for s in v] for k, v in plain.items()} == {k: [dumps(s) for s in v] for k, v in snaps.items()}
    assert set(stats) == {"contact", "hp150", "assembly"}
    for label, st in stats.items():
        assert st["seeds_tried"] == 3 and st["hits"] == len(snaps[label])
        assert st["hit_seeds"] == [s["seed"] for s in snaps[label]]
    assert stats["assembly"]["hit_seeds"] == [SEED_EARLY]  # 1,700,009 / 1,700,010: no deity assembly
    assert dumps(snaps["assembly"][0]) == dumps(_assembly(SEED_EARLY))


def test_deity_countdown_capture_is_deterministic() -> None:
    kw = {"difficulty": "deity", "seed_start": SEED_CAP, "max_seeds": 1, "n": 1}
    stats: dict[str, Any] = {}
    snaps, tgt = collect_countdown_snapshots(stats=stats, **kw)
    again, tgt2 = collect_countdown_snapshots(**kw)
    assert tgt == tgt2 and {k: [dumps(s) for s in v] for k, v in snaps.items()} == {
        k: [dumps(s) for s in v] for k, v in again.items()}
    cap = stats["capture"]
    assert cap["hit_seeds"] == [SEED_CAP] and cap["yield"] == 1.0
    for k in (1, 2, 4, 8):
        assert [s["turn"] for s in snaps[f"k{k}"]] == [cap["turn_mean"] - k]


# ---------------------------------------------------------------- ② hooks / ledger
@pytest.mark.parametrize("policy", ["conquest", "random"])
def test_deity_rollout_hooks_do_not_change_the_trajectory(policy: str) -> None:
    snap = _assembly(SEED_MED)

    def pol() -> Any:
        return _pol() if policy == "conquest" else VICRandomPolicy(4).select_action

    env = _env()
    seen: list[tuple[str, bytes]] = []
    fn = pol()

    def spy(obs: Any) -> int:
        seen.append((env.state_hash(), _obs_bytes(obs)))
        return int(fn(obs))

    rec = cliff_rollout(env, snap, spy, None, horizon=6, min_units=4, max_dist=2)
    assert rec is not None and rec["wall_max_hp"] == 200 and seen
    assert "_damage_city" not in vars(env.world) and "_heal_city" not in vars(env.world)
    plain = _env()
    obs, _ = plain.load_snapshot(dict(snap))
    fn2 = pol()
    for h, ob in seen:
        assert (plain.state_hash(), _obs_bytes(obs)) == (h, ob)
        obs, _r, t, tr, _ = plain.step(int(fn2(obs)))
        if t or tr:
            break


def test_deity_medieval_wall_ledger_is_exact() -> None:
    snap = _assembly(SEED_MED)
    env = _env()
    for fn in (_pol(), VICRandomPolicy(1).select_action, VICRandomPolicy(2).select_action):
        r = cliff_rollout(env, snap, fn, None, horizon=8, min_units=4, max_dist=2)
        assert r is not None and r["wall_level"] == 2
        el = max(1, r["turns_played"] + (1 if r["fell"] else 0))
        assert r["dmg_per_turn"] == round((r["player_city_dmg"] + r["player_wall_dmg"]) / el, 3)
        if r["fell"]:
            assert r["end_wall_hp"] is None
            continue
        assert r["end_total_hp"] == (r["total_hp"] - r["player_city_dmg"] - r["player_wall_dmg"]
                                     - r["other_dmg"] + r["city_heal"] + r["wall_heal"])
        assert 0 <= r["end_wall_hp"] <= 200


# ---------------------------------------------------------------- ③ siege-tower probe on deity walls
def test_deity_tower_probe_is_deterministic_and_separates_the_arms() -> None:
    snap = _assembly(SEED_MED)
    frozen = copy.deepcopy(snap)
    recs = [wall_breach_probe(snap, arm, difficulty="deity", horizon=3) for arm in TOWER_ARMS]
    again = [wall_breach_probe(snap, arm, difficulty="deity", horizon=3) for arm in TOWER_ARMS]
    assert json.dumps(recs, sort_keys=True) == json.dumps(again, sort_keys=True)
    assert dumps(snap) == dumps(frozen)
    by = {r["arm"]: r for r in recs if r is not None}
    assert set(by) == set(TOWER_ARMS)
    for r in by.values():
        assert r["difficulty"] == "deity" and r["start"]["wall_level"] == 2 and r["start"]["wall_hp"] == 200
    for arm in ("none", "ram"):
        assert by[arm]["city_damage_dealt"] == 0 and by[arm]["taken_turn"] is None  # x0.15 walls only
        assert by[arm]["hits"].get("melee_siege_tower", 0) == 0
    assert by["tower"]["taken_turn"] == 2 and by["tower"]["hits"]["melee_siege_tower"] >= 1
    assert by["tower"]["end"]["owner"] == 0 and by["tower"]["city_damage_dealt"] >= 200
    assert by["tower"]["wall_damage_dealt"] < 200  # taken at city HP 0 while the walls still stood
    assert by["trebuchet"]["hits"]["bombard"] >= 1 and by["trebuchet"]["taken_turn"] is None
    s = summarize_breach(recs)
    assert s["tower"]["captured"] == 1 and s["ram"]["captured"] == 0


def test_deity_breach_expected_carries_the_ai_bonus() -> None:
    snap = _assembly(SEED_MED)
    e = breach_expected(snap, difficulty="deity")
    assert e is not None and e == breach_expected(snap, difficulty="deity")
    m = e["modes"]
    sd, sa = e["city_strength"], m["melee"]["s_att"]
    assert m["melee"]["counter_per_hit"] == pytest.approx(30 * math.exp(0.04 * (sd - sa)), abs=0.01)
    assert m["melee"]["wall_per_hit"] == pytest.approx(0.15 * m["melee"]["base"], abs=0.01)
    assert m["melee"]["city_per_hit"] == m["melee+ram"]["city_per_hit"] == 0.0
    assert m["melee+tower"]["city_per_hit"] == pytest.approx(0.85 * m["melee+tower"]["base"], abs=0.01)
    assert m["trebuchet"]["wall_per_hit"] == m["trebuchet"]["base"] and m["trebuchet"]["counter_per_hit"] == 0.0
    assert (sd, sa, m["melee"]["base"], m["melee"]["counter_per_hit"]) == (48.0, 49.0, 31.22, 28.82)


def test_deity_tower_probe_cli(capsys: pytest.CaptureFixture[str], tmp_path: Any) -> None:
    out = tmp_path / "breach.json"
    assert main(["--tower-probe", "--difficulty", "deity", "--seeds", f"{SEED_MED},{SEED_EARLY}",
                 "--breach-horizon", "3", "--json", str(out)]) == 0
    assert capsys.readouterr().out.startswith(f"medieval-walls starts: 1 [{SEED_MED}]")  # SEED_EARLY: level 1
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["seeds"] == [SEED_MED] and len(data["records"]) == len(TOWER_ARMS)
    assert {r["difficulty"] for r in data["records"]} == {"deity"}
    assert data["summary"]["tower"]["captured"] == 1


# ---------------------------------------------------------------- ④ deity 90/90 fingerprints
@pytest.mark.parametrize("stage", ["ancient", "classical", "medieval"])
@pytest.mark.slow
def test_deity_fingerprints_unchanged(stage: str, deity_fp: DeityFingerprints) -> None:
    n, want = DEITY_FINGERPRINTS[stage]
    digest, out = deity_fp.legacy(stage)
    assert len(out) == 2 * n
    assert digest == want
