"""S39: read-only prince ``contact`` anatomy (``sim/siege_anatomy.py``).

① :func:`contact_rollout` (AssemblyLedger -> FailureSplit -> TacticalGeometry) keeps the per-step ``state_hash``
   trajectory, hands the policy the very same observation objects (no new key), leaves no hook on the world and
   gives exactly the :func:`split_rollout` + :func:`assembly_failure_rollout` records; the stage summaries equal
   :func:`run_failure_split` / :func:`run_assembly_failures` on the same pool (backward compatible reuse);
   start physics are read only and arithmetically consistent; summaries, strata, the cross table, the pooled
   band and the minimum condition add up.
② Rules, reward, mask and the deity 90/90 fingerprints (legacy 60 + v0.4 default bundle 3) are untouched.
③ CLI JSON equals the library result and its byte digest is CRLF safe (Windows).
"""

from __future__ import annotations

import hashlib
import json
from functools import cache
from pathlib import Path
from typing import Any

import pytest

from sim import siege_anatomy
from sim.siege_anatomy import (
    CONTACT_SCHEMA,
    CONTACT_STAGES,
    CONTACT_STRATA,
    FAIL_CAUSES,
    SPLIT_CAUSES,
    WALL_CLASSES,
    assembly_failure_rollout,
    collect_gate_pool,
    contact_rollout,
    contact_stage_runs,
    contact_start_physics,
    contact_stratum,
    countdown_policy,
    format_contact_tables,
    gate_start_state,
    headroom,
    min_condition,
    relay_env,
    relay_rollout,
    run_assembly_failures,
    run_contact_anatomy,
    run_failure_split,
    split_rollout,
    summarize_contact,
    wall_class,
)
from sim.snapshot_pool import dumps
from tests.sim.deity_fp import DeityFingerprints


def _sha(b: bytes) -> str:
    """Byte digest with Windows CRLF normalised to LF (H38 / S34 pattern)."""
    return hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()[:24]


@cache
def _contact() -> dict[str, Any]:
    return collect_gate_pool("prince", "va", "contact", 2)["contact"]


@cache
def _small() -> dict[str, Any]:
    return run_contact_anatomy(stages=("assembly", "contact"), n_tr=1, n_va=2, policies=("conquest", "eps50"),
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


# ---------------------------------------------------------------- ① read only, no leak, backward compatible
@pytest.mark.parametrize("policy", ["conquest", "eps50", "random"])
def test_contact_rollout_keeps_trajectory_and_observation(policy: str) -> None:
    pool = _contact()
    snap, cid = pool["snaps"][0], pool["cids"][0]
    frozen = dumps(snap)
    env = relay_env(difficulty="prince")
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


def test_contact_rollout_equals_split_plus_assembly_records() -> None:
    pool = _contact()
    env = relay_env(difficulty="prince")
    for snap, cid in zip(pool["snaps"], pool["cids"]):
        for rep in range(2):
            c = contact_rollout(env, snap, countdown_policy("eps50", env, rep), cid, 30)
            s = split_rollout(env, snap, countdown_policy("eps50", env, rep), cid, 30)
            a = assembly_failure_rollout(env, snap, countdown_policy("eps50", env, rep), cid, 30)
            assert c is not None and s is not None and a is not None
            assert set(c) == set(s) | set(a)
            assert {k: c[k] for k in s} == s
            assert {k: c[k] for k in a} == a
            assert (c["cause"] is None) == (c["split"]["cause"] is None) == c["won"]
            if c["cause"] is not None:
                assert c["cause"] in FAIL_CAUSES and c["split"]["cause"] in SPLIT_CAUSES


def test_stage_summaries_equal_existing_s35_s37_tools() -> None:
    pool = _contact()
    pols = ("conquest", "eps50")
    runs = contact_stage_runs(pool, "contact", policies=pols, random_repeats=2)
    fs = run_failure_split(pool, "contact", policies=pols, random_repeats=2)
    af = run_assembly_failures(pool, "contact", difficulty="prince", policies=pols, random_repeats=2)
    assert runs["limit"] == fs["limit"] == af["limit"] == 30
    assert len(runs["starts"]) == fs["starts"] == af["starts"] == 2
    for name in pols:
        sm = summarize_contact(runs["starts"], runs["runs"][name], 0.1875)
        p = fs["policies"][name]
        assert sm["split"] == p["split"]
        assert sm["tactics"] == {k: v for k, v in p.items() if k not in ("runs", "won", "win_rate", "split",
                                                                        "failed_starts")}
        assert sm["s35"] == af["arms"][f"{name}/none"]
        assert (sm["runs"], sm["won"], sm["win_rate"]) == (p["runs"], p["won"], p["win_rate"])
        lost = [i for i in range(2) if i not in sm["won_starts"]]
        assert lost == p["failed_starts"]


def test_start_physics_read_only_and_consistent() -> None:
    pool = _contact()
    env = relay_env(difficulty="prince")
    for snap, cid in zip(pool["snaps"], pool["cids"]):
        env.load_snapshot(dict(snap))
        h0 = env.state_hash()
        st = contact_start_physics(env.world, cid, 30)
        assert env.state_hash() == h0
        base = gate_start_state(env.world, cid)
        assert st is not None and base is not None and {k: st[k] for k in base} == base
        assert st["wall_class"] == WALL_CLASSES[st["wall_level"]] and st["wall_class"] == wall_class(st["wall_level"])
        assert st["melee_front"] + st["melee_follow"] + st["melee_rear"] == st["melee_total"]
        assert st["melee_front"] == st["melee_r3"]  # front = melee + cavalry within 3 hexes
        assert st["breach_r3"] == st["ram_r3"] + st["tower_r3"]
        assert st["turns_left"] == 80 - st["turn"] + 1 and st["horizon_short"] == (st["turns_left"] < 30)
        assert st["force_ratio_r3"] == round(st["force_r3"] / max(1, st["ai_combat_r3"]), 3)
        if st["melee_dist_min"] is not None:
            assert st["melee_dist_min"] <= st["melee_dist_mean"]
        for key in CONTACT_STRATA:
            assert isinstance(contact_stratum(st, key), str)
    with pytest.raises(ValueError):
        contact_stratum(st, "nope")


@pytest.mark.slow
def test_summary_arithmetic_pooled_band_and_min_condition() -> None:
    res = _small()
    assert res["schema"] == CONTACT_SCHEMA and res["stages"] == ["assembly", "contact"]
    assert set(res["bands"]) == {"tr", "va", "all"}
    for lab in res["stages"]:
        tr, va, al = (res["bands"][b][lab] for b in ("tr", "va", "all"))
        assert al["physics"]["starts"] == tr["physics"]["starts"] + va["physics"]["starts"]
        assert tr["spec"]["seed_start"] == siege_anatomy.gate_pool_seed("prince", "tr", lab)
        for name, s in al["policies"].items():
            a, b = tr["policies"][name], va["policies"][name]
            assert (s["runs"], s["won"]) == (a["runs"] + b["runs"], a["won"] + b["won"])
            assert s["h"] == headroom(s["win_rate"], s["theta"])
        for band in ("tr", "va", "all"):
            for s in res["bands"][band][lab]["policies"].values():
                assert sum(s["split"]["causes"].values()) == s["fails"] == sum(s["cross"].values())
                assert sum(s["s35"]["causes"].values()) == s["fails"]
                for key in CONTACT_STRATA:
                    assert sum(c["runs"] for c in s["strata"][key].values()) == s["runs"]
                    assert sum(c["won"] for c in s["strata"][key].values()) == s["won"]
                assert s["starts_won"] == len(s["won_starts"]) <= res["bands"][band][lab]["physics"]["starts"]
                for key in siege_anatomy.OUTCOME_BINS:
                    assert sum(c["runs"] for c in s["outcome"][key].values()) == s["runs"]
                    assert sum(c["won"] for c in s["outcome"][key].values()) == s["won"]
            rows = res["bands"][band][lab]["start_table"]
            assert len(rows) == res["bands"][band][lab]["physics"]["starts"]
            for name, s in res["bands"][band][lab]["policies"].items():
                assert sum(r["wins"][name][0] for r in rows) == s["won"]
                assert sum(r["wins"][name][1] for r in rows) == s["runs"]
                assert [r["start"] for r in rows if r["wins"][name][0]] == s["won_starts"]
        va = res["bands"]["va"][lab]
        seeds = [r["seed"] for r in va["start_table"]]
        assert seeds == sorted(seeds) and all(isinstance(x, int) and x >= va["spec"]["seed_start"] for x in seeds)
    cmp_ = res["compare"]["va"]["assembly->contact"]
    assert set(cmp_["policies"]) == {"conquest", "eps50"}
    mc = min_condition(0.1875, 32, list(range(14)), list(range(20)))
    assert (mc["need_wins"], mc["teacher_margin"], mc["union_won"]) == (6, 8, 20)
    assert min_condition(0.25, 32, [], [])["need_wins"] == 8 and min_condition(0.40, 31, [1], [1])["need_wins"] == 13
    assert res["min_condition"]["va"]["contact"]["need_wins"] == 1  # ceil(0.1875 x 2)
    out = format_contact_tables(res)
    assert "| contact va conquest |" in out and "| va contact |" in out and "| assembly all |" in out
    assert CONTACT_STAGES == ("k8", "assembly", "contact")


def test_run_contact_anatomy_is_deterministic_across_jobs() -> None:
    kw: dict[str, Any] = {"stages": ("contact",), "n_tr": 0, "n_va": 2, "policies": ("conquest",)}
    a = run_contact_anatomy(**kw)
    assert set(a["bands"]) == {"va"}
    assert json.dumps(a, sort_keys=True) == json.dumps(run_contact_anatomy(**kw, jobs=2), sort_keys=True)
    assert a["bands"]["va"]["contact"]["policies"]["conquest"]["split"] == \
        _small()["bands"]["va"]["contact"]["policies"]["conquest"]["split"]
    with pytest.raises(ValueError):
        run_contact_anatomy(stages=("k9",), n_tr=0, n_va=1)


# ---------------------------------------------------------------- ② rules / fingerprints untouched
@pytest.mark.parametrize("stage", ["ancient", "classical", "medieval"])
@pytest.mark.slow
def test_deity_fingerprints_legacy_and_default_bundle_unchanged(stage: str, deity_fp: DeityFingerprints) -> None:
    from tests.sim.test_s16_medieval_walls_v035 import DEITY_FINGERPRINTS
    from tests.sim.test_s33_v04_default_bundle import DEFAULT_FINGERPRINTS

    n, want = DEITY_FINGERPRINTS[stage]
    digest, out = deity_fp.legacy(stage)
    assert len(out) == 2 * n and digest == want  # legacy: 2 policies x n seeds
    assert deity_fp.bundle(stage) == DEFAULT_FINGERPRINTS[stage]  # v0.4 default bundle


# ---------------------------------------------------------------- ③ CLI + CRLF-safe digest
def _crlf_safe(b: bytes) -> None:
    lf = b.replace(b"\r\n", b"\n")
    assert _sha(lf) == _sha(lf.replace(b"\n", b"\r\n"))


@pytest.mark.slow
def test_contact_cli_smoke_and_crlf_safe_digest(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "contact.json"
    assert siege_anatomy.main(["--contact-anatomy", "--contact-stages", "assembly,contact", "--gate-n-tr", "1",
                               "--gate-n-va", "2", "--gate-policies", "conquest,eps50", "--gate-repeats", "2",
                               "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "| contact va eps50 |" in text and "S37 `1`/`2`/`12`/`3`/`0`" in text and "교사 여유" in text
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data == json.loads(json.dumps(_small()))
    _crlf_safe(out.read_bytes())
    with pytest.raises(SystemExit):
        siege_anatomy.main(["--contact-anatomy", "--contact-stages", "k9"])
