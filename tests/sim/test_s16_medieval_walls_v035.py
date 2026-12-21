"""L1: S16 -- CONTRACT v0.3.5 MEDIEVAL_WALLS public-wiki fix (🔄 의도된 변경, stage="medieval" only).

- data: MEDIEVAL_WALLS adds +100 wall HP (pool 200 = Ancient 100 + Medieval 100), GS cost 220 (online 110),
  sources recorded; the city defence bonus (+3, cumulative +6) is unchanged
- Ancient Walls 100 -> Medieval Walls 200 upgrade, wall repair capped at 200, Deity AI capitals at most 200
- observation scale: remembered / own city HP stays normalised by 200 (no wall-pool constant anywhere)
- ancient 40/40 and classical 30/30 deity fingerprints byte-identical; medieval 20/20 re-baselined (16 of 20
  episodes changed)
- T56 relay snapshot 300-step determinism and LADDER_BANDS determinism under v0.3.5; CONTRACT v0.3 checker
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import pytest

from bridge.classic_policy import VICClassicPolicy
from eval.contract_checker import verify_env_contract
from sim.env import LEGACY_OBS_LAYOUTS, Civ6EraEnv
from sim.random_agent import VICRandomPolicy
from sim.replay_inspector import builtin_policy
from sim.rules import load_rules
from sim.snapshot_pool import LADDER_BANDS, play_to_era_relay, play_to_siege_ladder
from sim.world import PLAYER
from tests.sim.deity_fp import DeityFingerprints
from tests.sim.test_rules import _settle_capital
from tests.sim.test_s03_classical import _cap, _tech

# sha256(json.dumps(sorted({"random-<s>"|"classic-<s>": per-episode fingerprint}.items())))[:24]
DEITY_FINGERPRINTS = {
    "ancient": (20, "522adbe59994506f4e863abd"),  # unchanged since S13
    "classical": (15, "4c70e4350cc987b356eb48ee"),  # unchanged since S13
    "medieval": (10, "8df6b35e20d7fa73cd062995"),  # S16 🔄 v0.3.5 (was a6db0673082f9a3b1df9a870)
}
WIKI = "https://civilization.fandom.com/wiki/Medieval_Walls_(Civ6)"


# ---------------------------------------------------------------- data tables
def test_medieval_walls_table_values_and_sources() -> None:
    r = load_rules(stage="medieval")
    it = r.items[r.item_by_key["MEDIEVAL_WALLS"]]
    assert (it["wall_hp_add"], it["cost_standard"], it["cost_online"]) == (100, 220, 110)
    assert it["cost_standard"] * r.speed == pytest.approx(110.0)  # online speed x0.5
    assert WIKI in it["source_s16"] and "Ancient_Walls_(Civ6)" in it["source_s16"]
    city = r.const["city"]
    assert (city["walls_hp"], city["medieval_walls_hp"]) == (100, 200)
    assert WIKI in city["_medieval_walls_hp_note"]
    assert (city["defense"]["ancient_walls"], city["defense"]["medieval_walls"]) == (3, 3)  # unchanged


# ---------------------------------------------------------------- ancient 100 -> medieval 200
def test_ancient_to_medieval_walls_upgrade_and_repair_cap() -> None:
    env = Civ6EraEnv({"stage": "medieval"})
    _settle_capital(env)
    w = env.world
    cap = _cap(w)
    for t in ("MASONRY", "CONSTRUCTION", "CASTLES"):
        _tech(w, t)
    s0 = w.city_strength(cap)
    w._complete_item(cap, 13)
    assert (cap["walls"], cap["wall_hp"], cap["walls_hp"], w.wall_level(cap)) == (True, 100, 100, 1)
    assert w.item_cost_for(PLAYER, 13, cap) == pytest.approx(110.0)
    w._complete_item(cap, 13)
    assert (w.wall_level(cap), cap["wall_hp"], cap["walls_hp"]) == (2, 200, 200)
    assert w.city_strength(cap) == pytest.approx(s0 + 6.0)
    assert w.city_total_hp(cap) == 400 and w.city_max_hp(cap) == 200
    # damaged ancient walls keep their damage: 70 + 100
    env2 = Civ6EraEnv({"stage": "medieval"})
    _settle_capital(env2)
    w2 = env2.world
    cap2 = _cap(w2)
    for t in ("MASONRY", "CONSTRUCTION", "CASTLES"):
        _tech(w2, t)
    w2._complete_item(cap2, 13)
    cap2["wall_hp"] = 70
    w2._complete_item(cap2, 13)
    assert (cap2["wall_hp"], cap2["walls_hp"]) == (170, 200)
    # repair after the 3-turn cooldown is capped at the 200 pool
    cap2["hp"], cap2["wall_hp"] = 200, 190
    w2._heal_city(cap2)
    assert cap2["wall_hp"] == 200
    w2._heal_city(cap2)
    assert cap2["wall_hp"] == 200


def test_deity_ai_capitals_hold_at_most_200_wall_hp() -> None:
    env = Civ6EraEnv({"stage": "medieval"})
    obs, _ = env.reset(seed=0)
    pol = VICClassicPolicy()
    seen = 0
    while not env.done and env.world.turn < 75:
        obs, *_ = env.step(pol.select_action(obs))
        w = env.world
        for city in w.cities.values():
            if city["owner"] != PLAYER and "MEDIEVAL_WALLS" in city["bld"]:
                seen += 1
                assert city["walls_hp"] == 200 and 0 <= city["wall_hp"] <= 200
        assert float(obs["cities"][:, 7].max()) <= 2.0  # total HP / 200 (city 200 + walls 200 at most)
    assert seen > 0  # the Deity AI capitals did build MEDIEVAL_WALLS (from T62)


# ---------------------------------------------------------------- determinism under v0.3.5
def _hash_run(env: Civ6EraEnv, obs: dict[str, np.ndarray], n: int, seed: int) -> list[str]:
    pol = VICRandomPolicy(seed)
    out = [env.state_hash()]
    for _ in range(n):
        if env.done:
            break
        obs, *_ = env.step(pol.select_action(obs))
        out.append(env.state_hash())
    return out


def test_t56_snapshot_replays_300_steps() -> None:
    env = Civ6EraEnv({"stage": "medieval"})
    snap = play_to_era_relay(env, VICRandomPolicy(4).select_action, 4, target_era=2)
    assert snap is not None and snap["turn"] == 56
    snap = json.loads(json.dumps(snap))
    runs = []
    for _ in range(2):
        e = Civ6EraEnv({"stage": "medieval"})
        obs, _ = e.load_snapshot(snap)
        runs.append(_hash_run(e, obs, 300, 9))
    assert runs[0] == runs[1] and len(runs[0]) > 100


def test_ladder_bands_are_deterministic() -> None:
    seed = 1_000_005
    outs = []
    for _ in range(2):
        env = Civ6EraEnv({"stage": "medieval", "difficulty": "prince"})
        lad = play_to_siege_ladder(env, builtin_policy("conquest", seed), seed, thresholds=LADDER_BANDS, max_turn=79)
        outs.append(json.dumps([[list(k), v] for k, v in lad.items()], sort_keys=True))
        assert {k: v["turn"] for k, v in lad.items()} == {(50, 100): 39, (0, 25): 40, (25, 50): 41}
    assert outs[0] == outs[1]


def test_contract_checker_medieval() -> None:
    rep = verify_env_contract(lambda: Civ6EraEnv({"stage": "medieval"}), contract_version="0.3", max_steps=2500)
    assert all(c.status.startswith("✅") for c in rep.checks), [(c.name, c.status, c.detail) for c in rep.checks]


# ---------------------------------------------------------------- deity fingerprints
def _stage_digest(stage: str, n: int) -> tuple[str, dict[str, str]]:
    env = Civ6EraEnv({"stage": stage, **LEGACY_OBS_LAYOUTS})  # S33: pinned pre-v0.4 fingerprints
    out: dict[str, str] = {}
    for name in ("random", "classic"):
        for s in range(n):
            pol: Any = VICRandomPolicy(s) if name == "random" else VICClassicPolicy()
            obs, info = env.reset(seed=s)
            h = hashlib.sha256()
            done = False
            k = 0
            while not done:
                for key in sorted(obs):
                    h.update(np.ascontiguousarray(obs[key]).tobytes())
                a = pol.select_action(obs)
                obs, r, t, tr, info = env.step(a)
                h.update(json.dumps([a, r, t, tr, info["turn"], info["l2_turn_summaries"]], sort_keys=True).encode())
                k += 1
                if k % 50 == 0:
                    h.update(env.state_hash().encode())
                done = t or tr
            h.update(env.state_hash().encode())
            h.update(json.dumps(info["episode_metrics"], sort_keys=True).encode())
            h.update(json.dumps(info["behavior_descriptor"]).encode())
            out[f"{name}-{s}"] = h.hexdigest()
    return hashlib.sha256(json.dumps(sorted(out.items())).encode()).hexdigest()[:24], out


@pytest.mark.parametrize("stage", ["ancient", "classical", "medieval"])
@pytest.mark.slow
def test_deity_fingerprints(stage: str, deity_fp: DeityFingerprints) -> None:
    n, want = DEITY_FINGERPRINTS[stage]
    digest, out = deity_fp.legacy(stage)
    assert len(out) == 2 * n
    assert digest == want
