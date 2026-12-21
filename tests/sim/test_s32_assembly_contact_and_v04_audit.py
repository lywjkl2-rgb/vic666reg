"""S32: read-only Gate-G ``assembly`` / ``contact`` relay anatomy and CONTRACT v0.4 default-promotion audit.

Pins that the S32 stage table equals ``rl/run_gate.py`` ``gate_g`` (pool flags, seed bands, relay deadlines,
min_best_fitness); that ``collect_relay_bands`` rebuilds exactly the ``rl.relay`` siege_contact starts; that
``relay_rollout`` reproduces the relay episode and changes nothing (same ``state_hash`` with or without the
``ObsCutTally`` wrapper, snapshot untouched, deterministic); that the tally's counterfactual rows equal the real
legacy and bundle observations byte for byte; that the summary's decision-cap rates are exact; that the v0.4 probes
report today's behaviour (layouts never in snapshot / hash, a legacy agent is not pinned by ``with_layouts``); that
no diagnostic adds an observation key; and that the default env and the deity 90/90 fingerprints are untouched.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any

import pytest

from rl.relay import load_pool
from sim.env import OBS_SPEC, Civ6EraEnv
from sim.obs_audit import (
    V04_BUNDLE,
    contact_start_regen_diff,
    v04_config_probe,
    v04_migration_inventory,
)
from sim.siege_anatomy import (
    BUNDLE_LAYOUTS,
    DECISION_CAPS,
    GATE_G_SEEDS,
    GATE_G_THRESHOLDS,
    RELAY_STAGES,
    ObsCutTally,
    collect_relay_bands,
    countdown_policy,
    gate_headroom,
    relay_env,
    relay_limit,
    relay_rollout,
    relay_start_state,
    run_relay_anatomy,
    summarize_relay,
)
from sim.snapshot_pool import dumps, siege_contact
from tests.sim.deity_fp import DeityFingerprints
from tests.sim.test_s16_medieval_walls_v035 import DEITY_FINGERPRINTS

ROOT = Path(__file__).resolve().parents[2]


@cache
def _bands() -> dict[str, Any]:
    return collect_relay_bands(n_tr=2, n_va=1)


# ---------------------------------------------------------------- ① stage table == rl/run_gate.py gate_g
def _arg(args: list[str], key: str) -> str | None:
    return args[args.index(key) + 1] if key in args else None


def test_relay_stages_match_gate_g() -> None:
    from rl.run_gate import gate_g

    steps = {s["name"]: s for s in gate_g()}
    for label, spec in RELAY_STAGES.items():
        ppo = steps[f"g20_{label}"]
        assert int(_arg(ppo["args"], "--relay-max-turns")) == spec["limit"] == relay_limit(label)
        assert ppo["min_best_fitness"] == spec["threshold"] == GATE_G_THRESHOLDS[label]
        prefix = "c15" if label == "contact" else "g20"
        for band in ("tr", "va"):
            pool = steps[f"{prefix}_{band}_{label}"]["args"]
            assert int(_arg(pool, "--seed-start")) == GATE_G_SEEDS[band] + spec["seed_offset"]
            assert _arg(pool, "--target") == "siege_contact" and _arg(pool, "--policies") == "conquest"
            # contact uses rl.relay's defaults (--min-units 2 --max-dist 3)
            assert int(_arg(pool, "--min-units") or 2) == spec["min_units"]
            assert int(_arg(pool, "--max-dist") or 3) == spec["max_dist"]
    assert relay_limit("k8") == int(_arg(steps["g20_k8"]["args"], "--relay-max-turns")) == 16
    assert steps["g20_k8"]["min_best_fitness"] == GATE_G_THRESHOLDS["k8"] == 0.40
    assert DECISION_CAPS == (155, 512, 620, 1024, 1240)
    assert BUNDLE_LAYOUTS == tuple(V04_BUNDLE.values())


# ---------------------------------------------------------------- ② starts == rl.relay generation
def test_collect_relay_bands_matches_rl_relay(tmp_path: Path) -> None:
    from rl.relay import generate

    b = _bands()
    for label, spec in RELAY_STAGES.items():
        out = tmp_path / f"{label}.jsonl"
        generate(output=out, size=2, seed_start=GATE_G_SEEDS["tr"] + spec["seed_offset"], stage="medieval",
                 policies="conquest", difficulty="prince", target="siege_contact", min_units=spec["min_units"],
                 max_dist=spec["max_dist"], max_seeds=40)
        ref = load_pool(out, "medieval", "prince")
        mine = b["tr"][label]
        assert len(mine["snaps"]) == len(ref) == 2
        env = relay_env()
        for a, r, cid in zip(mine["snaps"], ref.snaps, mine["cids"]):
            assert (a["seed"], a["turn"]) == (r["seed"], r["turn"])
            env.load_snapshot(dict(a))
            ha = env.state_hash()
            hit = siege_contact(env.world, spec["min_units"], spec["max_dist"])
            assert hit is not None and hit["city_id"] == cid
            env.load_snapshot(dict(r))
            assert env.state_hash() == ha
        assert mine["stats"]["seed_start"] == GATE_G_SEEDS["tr"] + spec["seed_offset"]


# ---------------------------------------------------------------- ③ rollout == relay replay, read only
def test_relay_rollout_matches_a_plain_relay_replay() -> None:
    b = _bands()["tr"]["assembly"]
    snap, cid = b["snaps"][0], b["cids"][0]
    frozen = dumps(snap)
    env = relay_env()
    pol = countdown_policy("eps50", env, 3)
    acts: list[int] = []

    def rec(obs: Any) -> int:
        a = int(pol(obs))
        acts.append(a)
        return a

    r = relay_rollout(env, snap, rec, cid, 22, cut=True)
    assert r is not None and dumps(snap) == frozen
    h_end = env.state_hash()
    ref = relay_env()
    ref.load_snapshot(json.loads(frozen))
    n = 0
    for a in acts:
        _o, _r, t, tr, info = ref.step(a)
        n += 1
        if t or tr or info["turn"] >= snap["turn"] + 22:
            break
    assert n == len(acts) == r["decisions"] == r["cut"]["decisions"]
    assert ref.state_hash() == h_end
    assert r["won"] == (ref.world.p["captured_ai_capitals"] > snap["p"]["captured_ai_capitals"])
    assert r["won"] + r["deadline_reached"] + r["horizon_cut"] <= 1


def test_cut_tally_is_read_only_and_rollouts_deterministic() -> None:
    b = _bands()["tr"]["contact"]
    snap, cid = b["snaps"][0], b["cids"][0]
    env = relay_env()
    plain = relay_rollout(env, snap, countdown_policy("eps25", env, 1), cid, 30)
    h_plain = env.state_hash()
    cut = relay_rollout(env, snap, countdown_policy("eps25", env, 1), cid, 30, cut=True)
    assert env.state_hash() == h_plain
    assert cut is not None and plain is not None
    assert {k: v for k, v in cut.items() if k != "cut"} == plain
    again = relay_rollout(env, snap, countdown_policy("eps25", env, 1), cid, 30, cut=True)
    assert again == cut
    c = countdown_policy("conquest", env)
    x = relay_rollout(env, snap, c, cid, 30)
    y = relay_rollout(env, snap, countdown_policy("conquest", env), cid, 30)
    assert x == y


@pytest.mark.parametrize("layouts", ["legacy", "bundle"])
def test_cut_tally_rows_equal_the_real_observation(layouts: str) -> None:
    b = _bands()["tr"]["assembly"]
    env = relay_env(layouts)
    assert (env.obs_units_layout, env.obs_cities_layout) == (("legacy", "legacy") if layouts == "legacy"
                                                             else BUNDLE_LAYOUTS)
    for snap, cid in zip(b["snaps"], b["cids"]):
        r = relay_rollout(env, snap, countdown_policy("eps50", env, 0), cid, 6, cut=True)
        assert r is not None
        c = r["cut"]
        assert c["decisions"] > 0
        assert c["units_match"] == c["cities_match"] == c["decisions"]
        assert c["near_visible"] <= c["hostile_visible"] <= c["foreign_visible"]
        assert c["bundle:hostile_cut"] <= c["hostile_visible"]


def test_tally_wrapper_calls_the_policy_with_the_same_observation() -> None:
    b = _bands()["tr"]["contact"]
    env = relay_env()
    obs, _ = env.load_snapshot(dict(b["snaps"][0]))
    seen: list[Any] = []
    t = ObsCutTally(env, lambda o: (seen.append(o), 7)[1], b["cids"][0])
    assert t(obs) == 7 and seen[0] is obs and t.c["decisions"] == 1


# ---------------------------------------------------------------- ④ start state / summary arithmetic
def test_start_state_reads_hidden_state_but_changes_nothing() -> None:
    b = _bands()["va"]["assembly"]
    env = relay_env()
    obs, _ = env.load_snapshot(dict(b["snaps"][0]))
    h = env.state_hash()
    st = relay_start_state(env.world, b["cids"][0])
    assert st is not None and env.state_hash() == h
    assert st["city_rows"] == st["own_cities"] + st["known_foreign_cities"]
    assert st["melee_r2"] + st["ranged_r2"] + st["siege_r2"] >= RELAY_STAGES["assembly"]["min_units"]
    assert set(obs) == set(OBS_SPEC)  # no diagnostic key ever enters the observation
    assert set(env.get_observation()) == set(OBS_SPEC)


def _run(won: bool, dec: int, drop: int | None = 0, max_drop: int = 0, adj: int | None = 1,
         horizon: bool = False) -> dict[str, Any]:
    return {"won": won, "decisions": dec, "fell_turn": 3 if won else None, "true_hp_drop": None if won else drop,
            "public_hp_drop": None if won else 0, "end_total_hp": None if won else 200, "max_total_hp": 200,
            "max_true_drop": max_drop, "player_hits": int(max_drop > 0), "first_adjacent_turn": adj,
            "dmg_per_turn": 0.0, "heal_per_turn": 0.0, "horizon_cut": horizon}


def test_summarize_relay_decision_caps_and_failure_split() -> None:
    runs = [_run(True, 100), _run(True, 700), _run(True, 1300), _run(False, 600, 0, 40),
            _run(False, 520, 0, 0, None), _run(False, 50, 30, 30, horizon=True), None]
    starts = [relay_start_state(_start_world(), _bands()["va"]["contact"]["cids"][0])]
    s = summarize_relay(starts, runs)["policy"]
    assert s["runs"] == 6 and s["won"] == 3 and s["decisions_max"] == 1300 and s["win_decisions_max"] == 1300
    assert s["over_512_rate"] == round(4 / 6, 4) and s["over_620_rate"] == round(2 / 6, 4)
    assert s["win_over_620_rate"] == round(2 / 3, 4) and s["win_over_1024_rate"] == round(1 / 3, 4)
    assert s["win_over_1240_rate"] == round(1 / 3, 4) and s["over_155_rate"] == round(4 / 6, 4)
    assert s["fail_zero_drop"] == 2
    assert s["fail_zero_recovered_rate"] == 0.5 and s["fail_zero_never_hit_rate"] == 0.5
    assert s["fail_zero_never_adjacent_rate"] == 0.5 and s["fail_horizon_cut_rate"] == round(1 / 3, 4)
    assert s["cut"] is None


def _start_world() -> Any:
    env = relay_env()
    env.load_snapshot(dict(_bands()["va"]["contact"]["snaps"][0]))
    return env.world


def test_run_relay_anatomy_is_deterministic_and_headroom() -> None:
    bands = {"va": {"contact": _bands()["va"]["contact"]}}
    kw = {"random_repeats": 1, "policies": ("conquest", "random"), "layouts": ("legacy", "bundle")}
    a = run_relay_anatomy(bands, **kw)
    b = run_relay_anatomy(bands, **kw)
    assert a["va"]["contact"]["policies"] == b["va"]["contact"]["policies"]
    assert set(a["va"]["contact"]["policies"]) == {f"{p}@30/{lay}" for p in ("conquest", "random")
                                                   for lay in ("legacy", "bundle")}
    cut = a["va"]["contact"]["policies"]["random@30/legacy"]["cut"]
    assert cut["units_match_rate"] == cut["cities_match_rate"] == 1.0
    assert gate_headroom({"k8": 0.2, "assembly": 0.25, "contact": None}) == {"k8": 0.5, "assembly": 1.0,
                                                                             "contact": None}


# ---------------------------------------------------------------- ⑤ CONTRACT v0.4 promotion probes (read only)
def test_v04_config_probe_reports_todays_behaviour() -> None:
    # S33 🔄: after A31 (explicit legacy in rl.obs_layout) and the S33 default promotion (plan B: keys always kept)
    p = v04_config_probe(steps=120)
    assert (p["default"]["units_layout"], p["default"]["cities_layout"]) == ("nearest_14_10", "cap_reserve_1")
    assert (p["legacy"]["units_layout"], p["legacy"]["cities_layout"]) == ("legacy", "legacy")
    keys = ["obs_cities_layout", "obs_units_layout"]
    assert p["default"]["config_layout_keys"] == p["legacy"]["config_layout_keys"] == keys
    assert p["bundle"]["config_layout_keys"] == keys
    assert p["state_hash_equal"] and p["snapshot_config_equal"] and p["snapshot_config_layout_keys"] == []
    assert p["default_equals_bundle_obs"] and not p["default_equals_legacy_obs"]
    assert p["legacy_obs_keys_differ"] == ["units"] and p["bundle_obs_keys_differ"] == []
    assert p["with_layouts_legacy_keys"] == keys and p["legacy_agent_pinned"]  # A31: was False (H33 finding)
    assert p["with_layouts_bundle_keys"] == keys


def test_v04_inventory_finds_the_known_sites() -> None:
    inv = v04_migration_inventory(str(ROOT))
    by_file = inv["by_file"]
    assert by_file["sim/env.py"]["layout_key_pop"] == 2
    assert "layout_key_pop" not in by_file.get("rl/obs_layout.py", {})  # S33 🔄: A31 stopped popping "legacy"
    assert by_file["rl/ppo.py"]["legacy_fallback"] >= 3
    assert by_file["rl/run_gate.py"]["legacy_fallback"] >= 1
    assert by_file["tests/sim/test_s16_medieval_walls_v035.py"]["fingerprint_pin"] == 1
    # S33 🔄 (was >= 2): only the snapshot-config check remains (env.config now always keeps the keys)
    assert by_file["tests/sim/test_s30_obs_cities_layout.py"]["layout_key_absent_check"] >= 1
    assert {h["owner"] for h in inv["hits"] if h["path"].startswith("rl/")} == {"A"}
    assert {h["owner"] for h in inv["hits"] if h["path"].startswith("tests/sim/")} == {"S"}
    assert not any(h["path"] == "sim/obs_audit.py" for h in inv["hits"])


def test_contact_start_regen_diff_is_deterministic() -> None:
    seeds = range(GATE_G_SEEDS["tr"] + RELAY_STAGES["contact"]["seed_offset"], GATE_G_SEEDS["tr"] + 20_002)
    a = contact_start_regen_diff(seeds)
    assert a == contact_start_regen_diff(seeds)
    assert a["seeds"] == 2
    assert sum(a[k] for k in ("identical", "different", "neither", "legacy_only", "bundle_only")) == 2


# ---------------------------------------------------------------- ⑥ default env and deity 90/90 fingerprints
def test_default_env_layouts_are_the_v04_bundle() -> None:
    # S33 🔄 (was test_default_env_layouts_are_legacy): bundle default, keys always kept in env.config (plan B)
    env = Civ6EraEnv({"stage": "medieval"})
    assert env.obs_units_layout == "nearest_14_10" and env.obs_cities_layout == "cap_reserve_1"
    assert env.config["obs_units_layout"] == "nearest_14_10" and env.config["obs_cities_layout"] == "cap_reserve_1"
    assert relay_env().config["obs_units_layout"] == relay_env().config["obs_cities_layout"] == "legacy"


@pytest.mark.parametrize("stage", ["ancient", "classical", "medieval"])
@pytest.mark.slow
def test_deity_fingerprints_unchanged(stage: str, deity_fp: DeityFingerprints) -> None:
    n, want = DEITY_FINGERPRINTS[stage]
    digest, out = deity_fp.legacy(stage)
    assert len(out) == 2 * n
    assert digest == want
