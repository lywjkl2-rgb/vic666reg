"""S22: emperor (ancient walls T35 + medieval walls T62 + free upgrades) siege anatomy and collection yield.

Pins that the S20/S21 countdown and assembly tools run unchanged on ``difficulty="emperor"`` (deterministic, exact
replay, tagged), that a medieval-walls start (wall level 2, 100 + 100 = 200 wall HP) is read consistently by
``cliff_state`` and kept in an exact HP ledger, that the diagnostic HP hooks do not touch an emperor trajectory,
that the S22 yield statistics (``stats=``) are additive only (snapshots byte-identical with / without), and that
the deity 90/90 fingerprints are byte-identical.
"""

from __future__ import annotations

import json
from functools import cache
from typing import Any

import numpy as np
import pytest

from bridge.classic_policy import VICClassicConquestPolicy
from sim.env import Civ6EraEnv
from sim.random_agent import VICRandomPolicy
from sim.siege_anatomy import (
    cliff_rollout,
    cliff_state,
    collect_assembly_snapshots,
    collect_countdown_snapshots,
    format_cliff_tables,
    main,
    run_cliff,
    seeds_needed,
)
from sim.snapshot_pool import dumps, play_to_capture_countdown, play_to_siege_contact
from tests.sim.deity_fp import DeityFingerprints
from tests.sim.test_s16_medieval_walls_v035 import DEITY_FINGERPRINTS

SEED_CAP = 1_600_010  # the conquest line takes an AI capital on T42 (emperor, medieval)
SEED_MED = 1_600_034  # first public assembly (4 units within 2) on T72, behind medieval walls 200/200

S21_PHYSICS_KEYS = {"walls_built_rate", "wall_max_hp_mean", "ram_rate", "catapult_rate", "ram_owned_rate",
                    "catapult_owned_rate", "medieval_walls_rate", "wall_hp_mean", "siege_tower_rate"}
S21_POLICY_KEYS = {"wall_dmg_per_turn_mean", "city_dmg_per_turn_mean", "wall_heal_per_turn_mean",
                   "walls_down_rate", "fall_rate", "fall_within", "dmg_per_turn_mean"}


def _env() -> Civ6EraEnv:
    return Civ6EraEnv({"stage": "medieval", "difficulty": "emperor"})


def _pol() -> Any:
    return VICClassicConquestPolicy().select_action


@cache
def _countdown(seed: int) -> tuple[dict[int, dict[str, Any] | None], dict[str, Any]]:
    info: dict[str, Any] = {}
    return play_to_capture_countdown(_env(), _pol(), seed, max_turn=79, info=info), info


@cache
def _assembly(seed: int) -> dict[str, Any]:
    snap = play_to_siege_contact(_env(), _pol(), seed, max_turn=79, min_units=4, max_dist=2)
    assert snap is not None
    return snap


def _obs_bytes(obs: Any) -> bytes:
    return b"".join(np.ascontiguousarray(obs[k]).tobytes() for k in sorted(obs))


# ---------------------------------------------------------------- ① emperor countdown
def test_emperor_countdown_is_deterministic_and_replays_exactly() -> None:
    out, info = _countdown(SEED_CAP)
    again: dict[str, Any] = {}
    b = play_to_capture_countdown(_env(), _pol(), SEED_CAP, max_turn=79, info=again)
    assert info == again and info["capture_turn"] == 42
    assert {k: dumps(v) for k, v in out.items()} == {k: dumps(v) for k, v in b.items()}
    # the plain conquest line, recorded action by action
    env = _env()
    pol = _pol()
    obs, _ = env.reset(seed=SEED_CAP)
    rows: list[tuple[int, str, int]] = []
    while not env.done:
        a = int(pol(obs))
        rows.append((int(env.world.turn), env.state_hash(), a))
        obs, *_ = env.step(a)
    assert env.won and rows[-1][0] == 42
    for k in (1, 8):
        snap = out[k]
        assert snap is not None and snap["turn"] == 42 - k
        assert snap["config"]["difficulty"].upper() == "EMPEROR" and snap["turns_before_capture"] == k
        assert snap["contract_version"] == "0.3.5" and snap["relay_mode"] == "siege_contact"
        i = next(j for j, (t, _h, _a) in enumerate(rows) if t == 42 - k)
        env = _env()
        env.load_snapshot(snap)
        for t, h, a in rows[i:]:
            assert (int(env.world.turn), env.state_hash()) == (t, h)
            env.step(a)
        assert env.won and int(env.world.turn) - snap["turn"] == k
        assert int(env.world.cities[info["city_id"]]["owner"]) == 0


# ---------------------------------------------------------------- ② medieval walls (level 2, 200 HP)
def test_emperor_medieval_walls_start_physics() -> None:
    snap = _assembly(SEED_MED)
    assert snap["turn"] == 72 and not snap["decision"]["done"]
    env = _env()
    env.load_snapshot(snap)
    st = cliff_state(env.world, None, min_units=4, max_dist=2)
    assert st is not None and st["own_combat_r3"] >= 4
    assert st["wall_level"] == 2 and st["wall_max_hp"] == 200 and st["wall_hp"] == 200
    assert st["total_hp"] == st["city_hp"] + st["wall_hp"] == 400
    assert st["city_hp"] <= st["max_total_hp"]  # S19 key: the city's own max HP (walls not included)
    for key in ("ram", "catapult", "siege_tower"):
        assert st[f"{key}_owned"] >= st[f"{key}_r3"] >= 0
    # the assembly filter is public: the same start as the S20 filter called directly, twice
    assert dumps(play_to_siege_contact(_env(), _pol(), SEED_MED, max_turn=79, min_units=4, max_dist=2)) == dumps(snap)


@pytest.mark.parametrize("policy", ["conquest", "random"])
def test_emperor_rollout_hooks_do_not_change_the_trajectory(policy: str) -> None:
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
    assert rec is not None and rec["wall_max_hp"] == 200
    assert "_damage_city" not in vars(env.world) and "_heal_city" not in vars(env.world)
    plain = _env()
    obs, _ = plain.load_snapshot(dict(snap))
    fn2 = pol()
    for h, ob in seen:
        assert (plain.state_hash(), _obs_bytes(obs)) == (h, ob)
        obs, _r, t, tr, _ = plain.step(int(fn2(obs)))
        if t or tr:
            break


def test_emperor_medieval_wall_ledger_is_exact() -> None:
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


def test_emperor_run_cliff_is_deterministic_and_additive() -> None:
    snaps = {"assembly": [_assembly(SEED_MED)]}
    specs = {"assembly": {"point": None, "min_units": 4, "max_dist": 2}}
    a = run_cliff(snaps, difficulty="emperor", random_repeats=2, horizon=6, specs=specs)
    b = run_cliff(snaps, difficulty="emperor", random_repeats=2, horizon=6, specs=specs)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    phys = a["assembly"]["physics"]
    assert S21_PHYSICS_KEYS | {"siege_tower_owned_rate"} <= set(phys)
    assert phys["medieval_walls_rate"] == 1.0 and phys["wall_max_hp_mean"] == 200 and phys["wall_hp_mean"] == 200
    assert phys["siege_tower_owned_rate"] in (0.0, 1.0)
    for p in a["assembly"]["policies"].values():
        assert S21_POLICY_KEYS <= set(p)
        assert p["wall_dmg_per_turn_mean"] + p["city_dmg_per_turn_mean"] == pytest.approx(p["dmg_per_turn_mean"],
                                                                                          abs=0.01)
    assert "| 공성탑 보유 |" in format_cliff_tables(a)


# ---------------------------------------------------------------- ③ collection yield (additive)
@pytest.mark.slow
def test_yield_stats_are_additive_and_exact() -> None:
    kw = {"difficulty": "emperor", "seed_start": 1_600_008, "max_seeds": 4}
    plain, ptgt = collect_countdown_snapshots(n=5, **kw)
    stats: dict[str, Any] = {}
    snaps, tgt = collect_countdown_snapshots(n=5, stats=stats, **kw)
    assert ptgt == tgt and {k: [dumps(s) for s in v] for k, v in plain.items()} == {
        k: [dumps(s) for s in v] for k, v in snaps.items()}
    assert stats["capture"]["seeds_tried"] == 4 and stats["capture"]["hit_seeds"] == [SEED_CAP]
    assert stats["capture"]["yield"] == 0.25 and stats["capture"]["turn_mean"] == 42
    for k in (1, 2, 4, 8):
        assert stats[f"k{k}"]["hits"] == len(snaps[f"k{k}"]) == 1 and stats[f"k{k}"]["turn_mean"] == 42 - k
    # assembly: three pools, each with its own tally; snapshots unchanged
    akw = {"difficulty": "emperor", "seed_start": 1_600_008, "max_seeds": 3, "n": 5, "min_units": 4, "max_dist": 2}
    a_plain, _ = collect_assembly_snapshots(**akw)
    astats: dict[str, Any] = {}
    a_snaps, _ = collect_assembly_snapshots(stats=astats, **akw)
    assert {k: [dumps(s) for s in v] for k, v in a_plain.items()} == {
        k: [dumps(s) for s in v] for k, v in a_snaps.items()}
    assert set(astats) == {"contact", "hp150", "assembly"}
    for label, st in astats.items():
        assert st["seeds_tried"] == 3 and st["hits"] == len(a_snaps[label])
        assert st["hit_seeds"] == [s["seed"] for s in a_snaps[label]]
    assert astats["assembly"]["hit_seeds"] == [1_600_008, 1_600_010]  # T42 / T34 assemblies, none on 1,600,009


def test_seeds_needed_budget_helper() -> None:
    assert seeds_needed(0.0, 30) is None and seeds_needed(None, 30) is None
    assert seeds_needed(1.0, 30) == 30
    m = seeds_needed(0.126, 30)
    assert m is not None and 30 / 0.126 < m < 2 * 30 / 0.126
    assert seeds_needed(0.126, 30, confidence=0.5) < m  # type: ignore[operator]


def test_yield_json_cli(tmp_path: Any, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "yield.json"
    assert main(["--cliff", "--cliff-set", "countdown", "--difficulty", "emperor", "--cliff-n", "1",
                 "--cliff-seed-start", str(SEED_CAP), "--cliff-max-seeds", "1", "--random-repeats", "1",
                 "--cliff-horizon", "2", "--yield-json", str(out)]) == 0
    assert capsys.readouterr().out.startswith("| 시작 물리 | k1 | k2 | k4 | k8 |")
    y = json.loads(out.read_text(encoding="utf-8"))
    assert y["difficulty"] == "emperor" and y["pools"]["capture"]["hit_seeds"] == [SEED_CAP]


# ---------------------------------------------------------------- ④ deity 90/90 fingerprints
@pytest.mark.parametrize("stage", ["ancient", "classical", "medieval"])
@pytest.mark.slow
def test_deity_fingerprints_unchanged(stage: str, deity_fp: DeityFingerprints) -> None:
    n, want = DEITY_FINGERPRINTS[stage]
    digest, out = deity_fp.legacy(stage)
    assert len(out) == 2 * n
    assert digest == want
