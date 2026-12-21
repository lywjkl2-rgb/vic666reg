"""S40: read-only Gate-H (king) ``contact`` table and the CONTRACT v0.5 ``horizon`` filter what-if
(``sim/siege_anatomy.py``).

① king ``contact``: :func:`contact_rollout` keeps the per-step ``state_hash`` trajectory and hands the policy the very
   same public observation objects; start physics are read only; the new opt-in knobs (``max_turn`` of
   :func:`collect_gate_pool`, ``with_yield`` of :func:`run_contact_anatomy`) leave the defaults byte-identical (S39
   backward compatibility); the filtered pool search is prefix-consistent with the Gate pool.
② what-if arithmetic: gate = full + short (starts, runs, wins), the filter keeps exactly ``turns_left >= limit``, the
   yield / seed estimates, the measured filtered pools (no short start, prefix seeds and runs equal), $h_s$, the pass
   line proposal, the prince -> king comparison, the pooled band and ``jobs`` determinism.
③ Rules, reward, mask and the deity 90/90 fingerprints (legacy 60 + v0.4 default bundle 3) are untouched.
④ CLI JSON equals the library result and its byte digest is CRLF safe (Windows).
"""

from __future__ import annotations

import hashlib
import json
from functools import cache
from math import ceil
from pathlib import Path
from typing import Any

import pytest

from sim import siege_anatomy
from sim.siege_anatomy import (
    HORIZON_SCHEMA,
    HORIZON_SUBSETS,
    WALL_CLASSES,
    collect_gate_pool,
    contact_rollout,
    contact_stage_runs,
    contact_start_physics,
    countdown_policy,
    fisher_exact_two_sided,
    format_horizon_tables,
    gate_stage_limit,
    gate_start_state,
    gate_thresholds,
    headroom,
    horizon_max_turn,
    horizon_recommend,
    horizon_yield,
    relay_env,
    relay_rollout,
    run_contact_anatomy,
    run_horizon_whatif,
    seeds_needed,
)
from sim.snapshot_pool import dumps
from tests.sim.deity_fp import DeityFingerprints


def _sha(b: bytes) -> str:
    """Byte digest with Windows CRLF normalised to LF (H38 / S34 pattern)."""
    return hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()[:24]


@cache
def _king_contact() -> dict[str, Any]:
    return collect_gate_pool("king", "va", "contact", 2)["contact"]


@cache
def _small() -> dict[str, Any]:
    return run_horizon_whatif(stages=("assembly", "contact"), n_tr=1, n_va=3, policies=("conquest", "eps50"),
                              random_repeats=2)


def _trace(env: Any, snap: Any, cid: int, wrap: bool, policy: str, rep: int = 1, limit: int = 30) -> list[str]:
    pol = countdown_policy(policy, env, rep)
    hs: list[str] = []

    def step(obs: Any) -> int:
        hs.append(env.state_hash())
        return int(pol(obs))

    if wrap:
        contact_rollout(env, snap, step, cid, limit)
    else:
        relay_rollout(env, snap, step, cid, limit)
    hs.append(env.state_hash())
    return hs


# ---------------------------------------------------------------- ① king contact: read only, no leak, compatible
@pytest.mark.parametrize("policy", ["conquest", "eps50"])
def test_king_contact_rollout_keeps_trajectory_and_observation(policy: str) -> None:
    pool = _king_contact()
    snap, cid = pool["snaps"][0], pool["cids"][0]
    frozen = dumps(snap)
    env = relay_env(difficulty="king")
    plain = _trace(env, snap, cid, False, policy)
    assert len(plain) > 5
    assert _trace(env, snap, cid, True, policy) == plain
    assert _trace(env, snap, cid, False, policy) == plain  # nothing leaks into a later real rollout
    assert dumps(snap) == frozen
    hooks = {"_melee_city", "_melee_unit", "ranged_attack", "_strike", "_kill", "_city_turn", "siege_breach"}
    assert not hooks & set(env.world.__dict__)
    keys = set(env.get_observation())
    seen: list[Any] = []
    inner = countdown_policy(policy, env, 1)

    def spy(obs: Any) -> int:
        seen.append(obs)
        return int(inner(obs))

    got: list[Any] = []

    def outer(obs: Any) -> int:
        got.append(obs)
        return spy(obs)

    contact_rollout(env, snap, outer, cid, 30)
    assert seen and len(seen) == len(got) and all(a is b for a, b in zip(seen, got))
    assert all(set(o) == keys for o in seen)  # public observation only, no diagnostic key


def test_king_start_physics_read_only_and_stage_constants() -> None:
    pool = _king_contact()
    env = relay_env(difficulty="king")
    assert gate_stage_limit("king", "contact") == 30 and gate_thresholds("king")["contact"] == 0.08
    assert gate_stage_limit("king", "assembly") == 22 and gate_thresholds("king")["assembly"] == 0.14
    for snap, cid in zip(pool["snaps"], pool["cids"]):
        env.load_snapshot(dict(snap))
        h0 = env.state_hash()
        st = contact_start_physics(env.world, cid, 30)
        assert env.state_hash() == h0
        base = gate_start_state(env.world, cid)
        assert st is not None and base is not None and {k: st[k] for k in base} == base
        assert st["wall_class"] in WALL_CLASSES and st["wall_class"] == WALL_CLASSES[st["wall_level"]]
        assert st["turns_left"] == 80 - st["turn"] + 1 and st["horizon_short"] == (st["turns_left"] < 30)
    runs = contact_stage_runs(pool, "contact", difficulty="king", policies=("conquest",))
    assert runs["limit"] == 30 and len(runs["starts"]) == 2 and len(runs["runs"]["conquest"]) == 2


def test_default_knobs_are_byte_identical_to_s39() -> None:
    a = collect_gate_pool("king", "va", "contact", 2)["contact"]
    b = collect_gate_pool("king", "va", "contact", 2, max_turn=79)["contact"]
    assert [dumps(s) for s in a["snaps"]] == [dumps(s) for s in b["snaps"]]
    assert a["spec"] == b["spec"] and "max_turn" not in a["spec"] and a["stats"] == b["stats"]
    kw: dict[str, Any] = {"stages": ("contact",), "n_tr": 0, "n_va": 2, "difficulty": "king",
                          "policies": ("conquest",)}
    plain = run_contact_anatomy(**kw)
    rich = run_contact_anatomy(**kw, with_yield=True)
    y = rich["bands"]["va"]["contact"].pop("yield")
    assert json.dumps(plain, sort_keys=True) == json.dumps(rich, sort_keys=True)
    assert y["hits"] == 2 == len(y["hit_turns"]) and y["max_turn"] == 79 and y["budget"] == 600
    assert y["seeds_tried"] >= 2 and y["yield"] == round(2 / y["seeds_tried"], 4)


@pytest.mark.parametrize("difficulty", ["prince", "king"])
def test_filtered_search_is_prefix_consistent(difficulty: str) -> None:
    cap = horizon_max_turn(30)
    assert cap == 51 and horizon_max_turn(22) == 59
    gate = collect_gate_pool(difficulty, "va", "contact", 4)["contact"]
    filt = collect_gate_pool(difficulty, "va", "contact", 4, max_turn=cap)["contact"]
    assert filt["spec"]["max_turn"] == cap and all(s["turn"] <= cap for s in filt["snaps"])
    keep = [i for i, s in enumerate(gate["snaps"]) if s["turn"] <= cap]
    head = filt["snaps"][:len(keep)]
    assert [dumps(s) for s in head] == [dumps(gate["snaps"][i]) for i in keep]
    assert filt["cids"][:len(keep)] == [gate["cids"][i] for i in keep]
    assert filt["stats"]["hit_seeds"][:len(keep)] == [gate["stats"]["hit_seeds"][i] for i in keep]


# ---------------------------------------------------------------- ② horizon what-if arithmetic
@pytest.mark.slow
def test_horizon_split_and_yield_arithmetic() -> None:
    res = _small()
    assert res["schema"] == HORIZON_SCHEMA and res["whatif_stages"] == ["assembly", "contact"]
    assert set(res["whatif"]) == set(res["base"]) == {"prince", "king"}
    for d, per in res["whatif"].items():
        th = gate_thresholds(d)
        for lab, rows in per.items():
            limit = gate_stage_limit(d, lab)
            assert set(rows) == {"tr", "va", "all"}
            for band, row in rows.items():
                assert row["limit"] == limit and row["max_turn"] == 81 - limit and row["theta"] == th[lab]
                sp = row["split"]
                table = res["base"][d]["bands"][band][lab]["start_table"]
                assert sp["gate"]["starts"] == len(table) == sp["full"]["starts"] + sp["short"]["starts"]
                assert all(table[i]["turns_left"] >= limit for i in sp["full"]["start_index"])
                assert all(table[i]["turns_left"] < limit for i in sp["short"]["start_index"])
                assert sorted(sp["full"]["start_index"] + sp["short"]["start_index"]) == list(range(len(table)))
                for pol, g in sp["gate"]["policies"].items():
                    f, s = sp["full"]["policies"][pol], sp["short"]["policies"][pol]
                    assert (g["runs"], g["won"]) == (f["runs"] + s["runs"], f["won"] + s["won"])
                    assert g == res["base"][d]["bands"][band][lab]["policies"][pol]  # gate = the S39 table
                    for x in (g, f, s):
                        assert x["h"] == headroom(x["win_rate"], th[lab])
                        assert sum(x["split"]["causes"].values()) == x["fails"] == sum(x["s35"]["causes"].values())
                    hz = g["strata"]["horizon"]
                    assert hz.get("full", {"runs": 0})["runs"] == f["runs"]
                    assert hz.get("short", {"runs": 0})["runs"] == s["runs"]
                if band == "all":
                    assert "yield" not in row
                    continue
                y = row["yield"]
                assert y["full_hits"] == sum(1 for t in res["base"][d]["bands"][band][lab]["yield"]["hit_turns"]
                                             if t <= row["max_turn"]) >= sp["full"]["starts"]
                assert y["yield_full"] == round(y["full_hits"] / y["seeds_tried"], 4)
                assert y["pass_rate"] == round(y["full_hits"] / y["hits"], 4)
                if y["full_hits"]:
                    assert y["seeds_mean"] == ceil(round(y["n"] * y["seeds_tried"] / y["full_hits"], 9))
                    assert y["seeds_95"] == seeds_needed(y["full_hits"] / y["seeds_tried"], y["n"])
                    assert y["fits_budget"] == (y["seeds_95"] <= y["budget"])
            for pol in sp["gate"]["policies"]:  # pooled band = tr + va for every subset
                for sub in HORIZON_SUBSETS:
                    a, b, c = (rows[x]["split"][sub]["policies"][pol] for x in ("tr", "va", "all"))
                    assert (c["runs"], c["won"]) == (a["runs"] + b["runs"], a["won"] + b["won"])


def test_measured_filtered_pools_and_prefix() -> None:
    res = _small()
    for d, per in res["whatif"].items():
        for lab, rows in per.items():
            filt = res["filtered"][d][lab]
            for band, row in rows.items():
                m = row["measured"]
                assert m["short_starts"] == 0 and m["physics"]["horizon_short_rate"] == 0
                assert m["policies"] == filt["bands"][band][lab]["policies"]
                if band == "all":
                    continue
                assert m["yield"]["max_turn"] == row["max_turn"]
                assert filt["bands"][band][lab]["spec"]["max_turn"] == row["max_turn"]
                pre = row["prefix"]
                assert pre["seeds_match"] and pre["runs_match"]
                assert pre["shared"] == row["split"]["full"]["starts"] <= pre["measured"] == m["starts"]
                assert m["starts"] == res["sizes"][band]  # the small pools fill within the Gate budget
            r = res["recommend"][d][lab]
            al = rows["all"]
            assert r["teacher_gate"] == al["split"]["gate"]["policies"]["conquest"]["win_rate"]
            assert r["teacher_full"] == al["measured"]["policies"]["conquest"]["win_rate"]
            assert r["teacher_full_subset"] == al["split"]["full"]["policies"]["conquest"]["win_rate"]
            assert r["source"] == "measured"
            assert r == {**horizon_recommend(gate_thresholds(d)[lab], r["teacher_gate"], r["teacher_full"]),
                         "teacher_full_subset": r["teacher_full_subset"], "source": "measured"}


def test_recommend_yield_and_compare_helpers() -> None:
    r = horizon_recommend(0.1875, 0.4375, 0.6)
    assert (r["theta_keep_h"], r["need_va32"], r["need_va32_keep_h"]) == (0.25, 6, 8)
    assert r["h_gate"] == headroom(0.4375, 0.1875) and r["h_full"] == headroom(0.6, 0.1875)
    assert horizon_recommend(0.08, None, 0.5)["theta_keep_h"] == 0.08
    assert horizon_recommend(0.25, 0.5, 0.25)["theta_keep_h"] == 0.12  # lowers too
    y = horizon_yield({"seeds_tried": 40, "hits": 32, "hit_turns": [10] * 20 + [60] * 12, "budget": 640}, 30, 32)
    assert (y["full_hits"], y["yield_full"], y["pass_rate"], y["seeds_mean"]) == (20, 0.5, 0.625, 64)
    assert y["seeds_95"] == seeds_needed(0.5, 32) and y["fits_budget"] is True
    none = horizon_yield({"seeds_tried": 5, "hits": 1, "hit_turns": [70], "budget": 50}, 30, 32)
    assert none["full_hits"] == 0 and none["seeds_mean"] is None and none["fits_budget"] is None
    res = _small()
    cmp_ = res["compare"]["prince->king"]
    for band, per in cmp_.items():
        for lab, row in per.items():
            pb = res["base"]["prince"]["bands"][band][lab]
            pk = res["base"]["king"]["bands"][band][lab]
            assert row["limit"] == [pb["limit"], pk["limit"]] and row["theta"] == [pb["theta"], pk["theta"]]
            assert row["physics"]["horizon_short_rate"] == [pb["physics"]["horizon_short_rate"],
                                                            pk["physics"]["horizon_short_rate"]]
            assert sum(row["physics"][f"wall_{c}"][1] for c in WALL_CLASSES) == pytest.approx(1.0, abs=1e-3)
            for pol, c in row["policies"].items():
                x, y2 = pb["policies"][pol], pk["policies"][pol]
                assert c["win"] == [x["win_rate"], y2["win_rate"]]
                assert c["fisher_p"] == float(
                    f"{fisher_exact_two_sided(x['won'], x['runs'], y2['won'], y2['runs']):.3g}")
    out = format_horizon_tables(res)
    for needle in ("### king (Gate gate_h)", "### prince->king", "horizon what-if (수율)", "| king contact va |",
                   "통과선 (교사 tr+va 기준)", "| contact va conquest |"):
        assert needle in out


def test_horizon_whatif_deterministic_across_jobs_and_validates() -> None:
    kw: dict[str, Any] = {"difficulties": ("king",), "stages": ("contact",), "n_tr": 0, "n_va": 2,
                          "policies": ("conquest",)}
    a = run_horizon_whatif(**kw)
    assert set(a["whatif"]["king"]["contact"]) == {"va"} and a["compare"] == {}
    assert json.dumps(a, sort_keys=True) == json.dumps(run_horizon_whatif(**kw, jobs=2), sort_keys=True)
    b = run_horizon_whatif(**kw, measure=False)
    assert b["filtered"] == {} and "measured" not in b["whatif"]["king"]["contact"]["va"]
    assert b["recommend"]["king"]["contact"]["source"] == "full_subset"
    assert b["whatif"]["king"]["contact"]["va"]["split"] == a["whatif"]["king"]["contact"]["va"]["split"]
    with pytest.raises(ValueError):
        run_horizon_whatif(difficulties=("deity",), n_tr=0, n_va=1)


# ---------------------------------------------------------------- ③ rules / fingerprints untouched
@pytest.mark.parametrize("stage", ["ancient", "classical", "medieval"])
@pytest.mark.slow
def test_deity_fingerprints_legacy_and_default_bundle_unchanged(stage: str, deity_fp: DeityFingerprints) -> None:
    from tests.sim.test_s16_medieval_walls_v035 import DEITY_FINGERPRINTS
    from tests.sim.test_s33_v04_default_bundle import DEFAULT_FINGERPRINTS

    n, want = DEITY_FINGERPRINTS[stage]
    digest, out = deity_fp.legacy(stage)
    assert len(out) == 2 * n and digest == want  # legacy: 2 policies x n seeds
    assert deity_fp.bundle(stage) == DEFAULT_FINGERPRINTS[stage]  # v0.4 default bundle


# ---------------------------------------------------------------- ④ CLI + CRLF-safe digest
def _crlf_safe(b: bytes) -> None:
    lf = b.replace(b"\r\n", b"\n")
    assert _sha(lf) == _sha(lf.replace(b"\n", b"\r\n"))


@pytest.mark.slow
def test_horizon_cli_smoke_and_crlf_safe_digest(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "horizon.json"
    assert siege_anatomy.main(["--horizon-whatif", "--contact-stages", "assembly,contact", "--gate-n-tr", "1",
                               "--gate-n-va", "3", "--gate-policies", "conquest,eps50", "--gate-repeats", "2",
                               "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "| king contact va |" in text and "θ ($h$ 유지)" in text and "### prince->king" in text
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data == json.loads(json.dumps(_small()))
    _crlf_safe(out.read_bytes())
    for bad in (["--horizon-difficulties", "deity"], ["--contact-stages", "k9"]):
        with pytest.raises(SystemExit):
            siege_anatomy.main(["--horizon-whatif", *bad])
