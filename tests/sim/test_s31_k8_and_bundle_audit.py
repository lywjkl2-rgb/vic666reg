"""S31: read-only k4 -> k8 capture-countdown anatomy and v0.4 bundle baseline / own-city audit.

Pins that the countdown starts of one seed are paired (same trajectory, same target, ``k`` turns before the
capture); that ``countdown_rollout`` reproduces the Gate-G relay episode (deadline ``start + limit``, decision
count, win on capture) and changes nothing in the game (same ``state_hash`` as a plain replay, snapshot and env
untouched); that the diagnostic start state reads hidden HP while ``public_capital_hp`` equals the RL shaping's
public figure; that the no-attack / hold baselines never hit the target and the stochastic baselines are
deterministic per seed; that ``baseline_scores`` keeps its S28 result by default and runs the bundle; that
``own_city_rows_step`` counts own-city drops (none below 8 own cities, exactly one per decision at 8+ with a
known capital); and that the default env and the deity 90/90 fingerprints are untouched.
"""

from __future__ import annotations

import json
from collections import Counter
from functools import cache
from typing import Any

import numpy as np
import pytest

from rl.rewards import known_capital_hp
from sim.env import LEGACY_OBS_LAYOUTS, Civ6EraEnv
from sim.obs_audit import (
    OWN_BUCKETS,
    baseline_scores,
    city_candidates,
    layout_cities,
    own_city_rows_step,
    synthetic_own_city_probe,
)
from sim.siege_anatomy import (
    COUNTDOWN_POLICIES,
    GATE_G_SEEDS,
    K_RELAY_LIMITS,
    collect_countdown_bands,
    countdown_policy,
    countdown_rollout,
    countdown_start_state,
    public_capital_hp,
    run_countdown_anatomy,
    summarize_countdown,
)
from sim.snapshot_pool import dumps
from tests.sim.deity_fp import DeityFingerprints
from tests.sim.test_s16_medieval_walls_v035 import DEITY_FINGERPRINTS


@cache
def _bands() -> dict[str, Any]:
    return collect_countdown_bands(n_tr=3, n_va=1)


def _env() -> Civ6EraEnv:
    return Civ6EraEnv({"stage": "medieval", "difficulty": "prince", **LEGACY_OBS_LAYOUTS})


# ---------------------------------------------------------------- ① paired countdown starts
def test_countdown_starts_are_paired_on_one_trajectory() -> None:
    b = _bands()
    assert b["tr"]["stats"]["k8"]["seed_start"] == GATE_G_SEEDS["tr"] == 4_100_000
    assert b["va"]["stats"]["k8"]["seed_start"] == GATE_G_SEEDS["va"]
    tr = b["tr"]
    assert [len(tr["snaps"][k]) for k in ("k4", "k6", "k8")] == [3, 3, 3]
    for i in range(3):
        s4, s6, s8 = (tr["snaps"][k][i] for k in ("k4", "k6", "k8"))
        assert s4["seed"] == s6["seed"] == s8["seed"]
        assert s6["turn"] == s4["turn"] - 2 and s8["turn"] == s4["turn"] - 4
        assert [s["turns_before_capture"] for s in (s4, s6, s8)] == [4, 6, 8]
        assert tr["cids"]["k4"][i] == tr["cids"]["k6"][i] == tr["cids"]["k8"][i]
    assert K_RELAY_LIMITS == {1: 4, 2: 6, 4: 10, 6: 13, 8: 16}


# ---------------------------------------------------------------- ② rollout == relay episode, read only
def test_countdown_rollout_matches_a_plain_relay_replay() -> None:
    b = _bands()["tr"]
    snap, cid = b["snaps"]["k8"][0], b["cids"]["k8"][0]
    frozen = dumps(snap)
    env = _env()
    pol = countdown_policy("eps25", env, 1)
    acts: list[int] = []

    def rec(obs: Any) -> int:
        a = int(pol(obs))
        acts.append(a)
        return a

    r = countdown_rollout(env, snap, rec, cid, 16)
    assert r is not None and dumps(snap) == frozen
    h_end = env.state_hash()
    # plain replay of the same actions, with the RelayEnv deadline rule
    ref = _env()
    obs, _ = ref.load_snapshot(json.loads(frozen))
    assert known_capital_hp(obs) == r["public_hp_start"]
    n = 0
    for a in acts:
        obs, _r, t, tr, info = ref.step(a)
        n += 1
        if t or tr or info["turn"] >= snap["turn"] + 16:
            break
    assert n == len(acts) == r["decisions"]
    assert ref.state_hash() == h_end
    assert r["won"] == (ref.world.p["captured_ai_capitals"] > snap["p"]["captured_ai_capitals"])
    assert r["won"] or ref.world.turn >= snap["turn"] + 16 or ref.done
    if not r["won"]:
        assert known_capital_hp(ref.get_observation()) == r["public_hp_end"]


def test_rollouts_are_deterministic_and_conquest_wins_the_relay() -> None:
    b = _bands()["tr"]
    env = _env()
    for k in ("k4", "k8"):
        snap, cid = b["snaps"][k][0], b["cids"][k][0]
        lim = K_RELAY_LIMITS[int(k[1:])]
        a = countdown_rollout(env, snap, countdown_policy("conquest", env), cid, lim)
        c = countdown_rollout(env, snap, countdown_policy("conquest", env), cid, lim)
        assert a == c and a is not None and a["won"] and a["fell"]
        assert a["fell_turn"] is not None and a["fell_turn"] <= lim
        x = countdown_rollout(env, snap, countdown_policy("random", env, 2), cid, lim)
        y = countdown_rollout(env, snap, countdown_policy("random", env, 2), cid, lim)
        assert x == y


def test_no_attack_and_hold_never_hit_the_target() -> None:
    b = _bands()["tr"]
    env = _env()
    snap, cid = b["snaps"]["k8"][1], b["cids"]["k8"][1]
    for name in ("no_attack", "hold"):
        r = countdown_rollout(env, snap, countdown_policy(name, env), cid, 16)
        assert r is not None and not r["won"] and r["player_hits"] == 0
        assert r["player_city_dmg"] == r["player_wall_dmg"] == 0
    r = countdown_rollout(env, snap, countdown_policy("no_attack", env), cid, 16)
    assert r is not None and r["no_attack_replaced"] > 0
    with pytest.raises(ValueError):
        countdown_policy("greedy", env)


# ---------------------------------------------------------------- ③ diagnostic vs public boundary
def test_start_state_reads_hidden_hp_but_changes_nothing() -> None:
    b = _bands()["tr"]
    env = _env()
    snap, cid = b["snaps"]["k8"][0], b["cids"]["k8"][0]
    obs, _ = env.load_snapshot(dict(snap))
    h0, o0 = env.state_hash(), b"".join(np.ascontiguousarray(obs[k]).tobytes() for k in sorted(obs))
    st = countdown_start_state(env.world, cid)
    assert st is not None and st["at_war"] and st["total_hp"] == env.world.city_total_hp(env.world.cities[cid])
    assert st["melee_r2"] <= st["melee_r3"] and st["siege_r2"] <= st["siege_r3"]
    assert env.state_hash() == h0
    o1 = env.get_observation()
    assert b"".join(np.ascontiguousarray(o1[k]).tobytes() for k in sorted(o1)) == o0
    # the public figure is the RL shaping input; it ignores a change of the true HP
    assert public_capital_hp(o1) == known_capital_hp(o1)
    env.world.cities[cid]["hp"] = 1
    assert public_capital_hp(env.get_observation()) == known_capital_hp(o1)
    assert countdown_start_state(env.world, 10**6) is None


def test_run_countdown_anatomy_is_deterministic() -> None:
    sub = {"tr": {"snaps": {"k4": _bands()["tr"]["snaps"]["k4"][:2]}, "cids": {"k4": _bands()["tr"]["cids"]["k4"][:2]}}}
    pols = ("conquest", "eps50", "hold")
    a = run_countdown_anatomy(sub, random_repeats=2, policies=pols)
    b = run_countdown_anatomy(sub, random_repeats=2, policies=pols)
    assert a == b
    row = a["tr"]["k4"]
    assert set(row["policies"]) == {"conquest@10", "eps50@10", "hold@10"}
    assert row["policies"]["conquest@10"]["runs"] == 2 and row["policies"]["eps50@10"]["runs"] == 4
    assert row["physics"]["n"] == 2 and row["policies"]["hold@10"]["won"] == 0
    assert summarize_countdown([], [])["policy"]["runs"] == 0
    assert set(COUNTDOWN_POLICIES) >= set(pols)


# ---------------------------------------------------------------- ④ bundle baselines and own-city rows
def test_baseline_scores_default_is_s28_and_bundle_runs() -> None:
    a = baseline_scores(difficulty="prince", seeds=[0])
    b = baseline_scores(difficulty="prince", seeds=[0], obs_cities_layout="legacy")
    assert a == b
    assert a["conquest"]["survived"] == sum(r["survived"] for r in a["conquest"]["rows"])
    cr: Counter[str] = Counter()
    c = baseline_scores(difficulty="prince", seeds=[0], obs_units_layout="nearest_14_10",
                        obs_cities_layout="cap_reserve_1", city_rows=cr)
    assert set(c) == {"classic", "conquest"}
    steps = sum(v for k, v in cr.items() if k.endswith("|steps"))
    assert steps == c["classic"]["rows"][0]["steps"] + c["conquest"]["rows"][0]["steps"]
    for bucket in ("1-4", "5", "6", "7"):  # below 8 own cities nothing own is ever dropped
        for pol in ("classic", "conquest"):
            assert cr[f"{pol}|{bucket}|own_dropped"] == cr[f"{pol}|{bucket}|reserve_dropped"] == 0
    assert all(cr[f"{p}|{b}|active_row0"] == cr[f"{p}|{b}|city_phase"] for p in ("classic", "conquest")
               for b in OWN_BUCKETS)


def _synthetic(n_own: int, n_foreign: int, caps: int) -> dict[str, Any]:
    rows = [{"own": True, "active": i == 0, "major_capital": False, "at_war": False, "d": 2 * i,
             "f": [1.0 if i == 0 else 0.0, 1.0] + [0.0] * 14} for i in range(n_own)]
    rows += [{"own": False, "active": False, "major_capital": j < caps, "at_war": j == 0, "d": 100 + j,
              "f": [0.0, 0.0, 0.0, 1.0 if j < caps else 0.0] + [float(j)] * 12} for j in range(n_foreign)]
    return {"centre": (0, 0), "rows": rows}


@pytest.mark.parametrize("n_own", range(1, 12))
def test_cap_reserve_drops_an_own_city_only_at_eight_plus(n_own: int) -> None:
    for caps in (0, 1, 2):
        cands = _synthetic(n_own, 6, caps)
        own = {i for i, x in enumerate(cands["rows"]) if x["own"]}
        a = len(own & set(layout_cities(cands, "A")[0]))
        b = len(own & set(layout_cities(cands, "B")[0]))
        assert a == min(n_own, 8)
        assert b == (min(n_own, 7) if caps else min(n_own, 8))
        assert 0 in layout_cities(cands, "B")[0]  # the active city keeps row 0


def test_own_city_rows_step_on_a_real_state() -> None:
    env = Civ6EraEnv({"stage": "medieval", "difficulty": "prince", "obs_cities_layout": "cap_reserve_1"})
    obs, _ = env.reset(seed=3)
    out: Counter[str] = Counter()
    own_city_rows_step(env, obs, out)
    n_own = sum(x["own"] for x in city_candidates(env)["rows"])
    assert out[f"{'1-4' if n_own <= 4 else n_own}|steps"] == 1 and sum(out[f"{b}|steps"] for b in OWN_BUCKETS) == 1


@cache
def _late_deity_snapshot() -> str:
    from bridge.classic_policy import VICClassicConquestPolicy

    env = Civ6EraEnv({"stage": "medieval", "difficulty": "deity", **LEGACY_OBS_LAYOUTS})
    pol = VICClassicConquestPolicy().select_action
    obs, _ = env.reset(seed=1_700_021)  # S29 cut seed: 2 known AI capitals on T50
    while env.world.turn < 50:
        obs, *_ = env.step(int(pol(obs)))
    return dumps(env.export_snapshot())


def test_synthetic_many_city_probe_on_real_envs() -> None:
    frozen = _late_deity_snapshot()
    snap = json.loads(frozen)
    seven = synthetic_own_city_probe(snap, 7)
    eight = synthetic_own_city_probe(snap, 8)
    assert seven is not None and eight is not None and dumps(snap) == frozen  # input untouched
    for r in (seven, eight):
        assert r["legacy"]["matches_layout"] and r["cap_reserve_1"]["matches_layout"]
        assert r["legacy"]["major_capitals_known"] == 2
    assert seven["legacy"]["own_listed"] == seven["cap_reserve_1"]["own_listed"] == 7
    assert seven["cap_reserve_1"]["capitals_listed"] >= 1
    assert eight["legacy"]["own_listed"] == 8 and eight["legacy"]["capitals_listed"] == 0
    assert eight["cap_reserve_1"]["own_listed"] == 7 and eight["cap_reserve_1"]["capitals_listed"] == 1
    assert synthetic_own_city_probe(snap, 0) is None  # fewer than the player already owns


# ---------------------------------------------------------------- ⑤ default env and deity 90/90 fingerprints
def test_default_env_layouts_are_the_v04_bundle() -> None:
    # S33 🔄 (was test_default_env_layouts_are_legacy): the CONTRACT v0.4 bundle is the default and both keys are
    # always kept in env.config (S32 §3.3 plan B); an explicit "legacy" is kept too.
    env = Civ6EraEnv({"stage": "medieval"})
    assert env.obs_units_layout == "nearest_14_10" and env.obs_cities_layout == "cap_reserve_1"
    assert env.config["obs_units_layout"] == "nearest_14_10" and env.config["obs_cities_layout"] == "cap_reserve_1"
    legacy = Civ6EraEnv({"stage": "medieval", **LEGACY_OBS_LAYOUTS})
    assert legacy.config["obs_units_layout"] == legacy.config["obs_cities_layout"] == "legacy"


@pytest.mark.parametrize("stage", ["ancient", "classical", "medieval"])
@pytest.mark.slow
def test_deity_fingerprints_unchanged(stage: str, deity_fp: DeityFingerprints) -> None:
    n, want = DEITY_FINGERPRINTS[stage]
    digest, out = deity_fp.legacy(stage)
    assert len(out) == 2 * n
    assert digest == want
