"""S37: read-only k8 failure split, CONTRACT v0.5 pass-line table and Gate-I budget sync helpers
(``sim/siege_anatomy.py``).

① :class:`FailureSplit` / :func:`split_rollout` keep the per-step ``state_hash`` trajectory, hand the policy the very
   same observation, leave no attribute on the world, keep :func:`tactical_rollout`'s output (``"split"`` is the only
   new key) and classify failures arithmetically (causes = ① x ② cells, shares sum to 1).
② v0.5 table arithmetic (headroom, line crossing, headroom-keeping pass line, bottleneck) and, after the
   ``l2_v05_bundle`` hooks are removed, an unchanged ``state_hash`` trajectory; the emperor budgets equal the A36
   ``rl/run_gate.gate_i`` values (S38) and the pre-A36 fixed-offset seed-range overlap stays computable read only.
③ Rules, reward, mask and the deity 90/90 fingerprints (legacy 60 + v0.4 default bundle 3) are untouched.
④ CLI JSON byte digests normalise CRLF (Windows).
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
    SPLIT_CAUSES,
    SPLIT_FLAGS,
    TACTICS_SCHEMA,
    V05_ARMS,
    V05_GATE_STAGES,
    FailureSplit,
    collect_gate_pool,
    countdown_policy,
    format_split_table,
    format_v05_table,
    gate_pool_budget,
    gate_thresholds,
    headroom,
    l2_relay_rollout,
    pool_seed_ranges,
    proposed_emperor_budget,
    recommend_threshold,
    relay_env,
    relay_rollout,
    run_failure_split,
    run_tactical_geometry,
    run_v05_gate_table,
    split_rollout,
    summarize_split,
    tactical_rollout,
    v05_recommendations,
)
from sim.snapshot_pool import dumps
from tests.sim.deity_fp import DeityFingerprints


def _sha(b: bytes) -> str:
    """Byte digest with Windows CRLF normalised to LF (H38 / S34 pattern)."""
    return hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()[:24]


@cache
def _prince_k8() -> dict[str, Any]:
    return collect_gate_pool("prince", "va", "cd", 2)["k8"]


def _trace(env: Any, snap: Any, cid: int, wrap: bool, policy: str, rep: int = 1) -> list[str]:
    pol = countdown_policy(policy, env, rep)
    hs: list[str] = []

    def step(obs: Any) -> int:
        hs.append(env.state_hash())
        return int(pol(obs))

    fn: Any = FailureSplit(env, siege_anatomy.TacticalGeometry(env, step), cid) if wrap else step
    relay_rollout(env, snap, fn, cid, 16)
    hs.append(env.state_hash())
    return hs


# ---------------------------------------------------------------- ① failure split: read only, backward compatible
@pytest.mark.parametrize("policy", ["conquest", "eps50", "random"])
@pytest.mark.slow
def test_split_keeps_the_trajectory_and_the_observation(policy: str) -> None:
    pool = _prince_k8()
    snap, cid = pool["snaps"][0], pool["cids"][0]
    frozen = dumps(snap)
    env = relay_env(difficulty="prince")
    plain = _trace(env, snap, cid, False, policy)
    assert len(plain) > 5
    assert _trace(env, snap, cid, True, policy) == plain
    assert _trace(env, snap, cid, False, policy) == plain  # nothing leaks into a later real rollout
    assert dumps(snap) == frozen
    assert not {"_damage_city", "_heal_city"} & set(env.world.__dict__)
    seen: list[Any] = []
    inner = countdown_policy(policy, env, 1)

    def spy(obs: Any) -> int:
        seen.append(obs)
        return int(inner(obs))

    fs = FailureSplit(env, spy, cid)
    got: list[Any] = []

    def outer(obs: Any) -> int:
        got.append(obs)
        return fs(obs)

    relay_rollout(env, snap, outer, cid, 16)
    assert len(seen) == len(got) and all(a is b for a, b in zip(seen, got))  # same observation objects


def test_split_rollout_extends_tactical_rollout_only_by_split() -> None:
    pool = _prince_k8()
    env = relay_env(difficulty="prince")
    for snap, cid in zip(pool["snaps"], pool["cids"]):
        for rep in range(2):
            a = tactical_rollout(env, snap, countdown_policy("eps50", env, rep), cid, 16)
            b = split_rollout(env, snap, countdown_policy("eps50", env, rep), cid, 16)
            assert set(b) - set(a) == {"split"}
            assert {k: v for k, v in b.items() if k != "split"} == a
            s = b["split"]
            assert set(s["flags"]) == set(SPLIT_FLAGS)
            assert (s["cause"] is None) == s["won"] == a["won"]
            assert s["follow_joined"] <= s["follow_start"] and s["front_losses"] <= s["melee_losses"]
            if s["cause"] is not None:
                assert s["cause"] in SPLIT_CAUSES


@pytest.mark.slow
def test_run_failure_split_is_run_tactical_geometry_plus_split() -> None:
    pool = _prince_k8()
    pols = ("conquest", "eps50")
    a = run_tactical_geometry(pool, "k8", policies=pols, random_repeats=2)
    b = run_failure_split(pool, "k8", policies=pols, random_repeats=2)
    assert b["tactics_schema"] == a["schema"] == TACTICS_SCHEMA
    assert (b["limit"], b["starts"]) == (a["limit"], a["starts"]) == (16, 2)
    for name in pols:
        pa, pb = a["policies"][name], b["policies"][name]
        assert {k: v for k, v in pb.items() if k not in ("split", "failed_starts")} == pa
        sp = pb["split"]
        assert sp["runs"] == pa["runs"] and sp["won"] == pa["won"] and sp["fails"] == pa["runs"] - pa["won"]
        assert sum(sp["causes"].values()) == sp["fails"]
        assert sum(sp["matrix"].values()) == sp["fails"] - sp["causes"]["0_no_melee"]
    assert "| va eps50 |" in format_split_table({"va": b})


def _fake(turns: list[tuple[int, int, int]], losses: list[tuple[str, int, int, bool]], follow: int, joined: int,
          ) -> FailureSplit:
    fs = FailureSplit.__new__(FailureSplit)
    fs.turns = [{"t": i, "front": f, "follow": fo, "rear": re, "support_r2": 0, "support_exposed": 0}
                for i, (f, fo, re) in enumerate(turns)]
    fs.losses = [{"uid": 100 + i, "group": g, "dist": d, "turn": t, "band": siege_anatomy._split_band(d),
                  "after_atk": aa} for i, (g, d, t, aa) in enumerate(losses)]
    fs.start_follow = set(range(follow))
    fs.joined = set(range(joined))
    from collections import Counter

    fs.c = Counter({"pp_moves:follow": 10, "pingpong:follow": 4})
    return fs


def test_split_classification_arithmetic() -> None:
    # front 2 -> 0 by two front deaths while the 4 follow-ups never arrive: ① and ②
    both = _fake([(2, 4, 0), (1, 4, 0), (0, 4, 0)], [("melee", 1, 0, True), ("melee", 2, 1, False)], 4, 0)
    s = both.summary(False, True, False)
    assert s["cause"] == "12_both" and s["collapse_turn"] == 2 and s["front_losses"] == 2
    assert s["losses_after_atk"] == 1 and s["flags"]["deadline_reached"] and s["pingpong"]["follow"]["pp"] == 4
    # front emptied by deaths but 3 / 4 follow-ups joined: ① only
    burnt = _fake([(3, 4, 0), (4, 1, 0), (0, 1, 0)], [("melee", 1, 1, True)] * 4, 4, 3)
    assert burnt.summary(False, True, False)["cause"] == "1_vanguard_burnt"
    # front left by moving away (no death): no collapse; follow-ups stuck: ② only
    stall = _fake([(2, 5, 0), (0, 5, 0), (0, 5, 0)], [], 5, 1)
    assert stall.summary(False, True, False)["cause"] == "2_followup_stall"
    # neither: contact held, capital not taken
    held = _fake([(3, 2, 0), (3, 0, 0)], [("melee", 5, 0, False)], 2, 2)
    assert held.summary(False, True, False)["cause"] == "3_contact_no_capture"
    assert held.summary(True, False, False)["cause"] is None
    none = _fake([(0, 0, 0)], [], 0, 0)
    assert none.summary(False, True, False)["cause"] == "0_no_melee"
    runs = [{"split": x.summary(False, True, False)} for x in (both, burnt, stall, held, none)]
    runs.append({"split": held.summary(True, False, False)})
    sm = summarize_split(runs)
    assert (sm["runs"], sm["won"], sm["fails"]) == (6, 1, 5)
    assert sm["causes"] == {"0_no_melee": 1, "1_vanguard_burnt": 1, "2_followup_stall": 1, "12_both": 1,
                            "3_contact_no_capture": 1}
    assert sm["matrix"] == {"BF": 1, "B-": 1, "-F": 1, "--": 1}
    assert abs(sum(sm["cause_share"].values()) - 1.0) < 1e-9
    assert sm["flags"]["vanguard_burn"] == 0.4 and sm["flags"]["followup_fail"] == 0.6
    assert sm["pingpong_by_band"]["follow"] == {"moves": 60, "rate": 0.4}


# ---------------------------------------------------------------- ② v0.5 pass-line table
def test_v05_table_arithmetic() -> None:
    assert headroom(0.958, 0.40) == 2.395 and headroom(None, 0.4) is None
    assert recommend_threshold(0.40, 0.958, 0.832) == 0.34  # floor(0.40 x 0.832 / 0.958, 0.01)
    assert recommend_threshold(0.14, 0.141, 0.125) == 0.12
    assert recommend_threshold(0.25, 0.5, 0.6) == 0.25 and recommend_threshold(0.25, None, 0.1) == 0.25
    th = gate_thresholds("king")
    assert (th["k8"], th["assembly"], th["contact"]) == (0.47, 0.14, 0.08)
    assert ("emperor", "hp150") in V05_GATE_STAGES and V05_ARMS == ("none", "l2_v05_bundle")

    def row(d: str, lab: str, pol: str, w0: float, w1: float) -> dict[str, Any]:
        t = gate_thresholds(d)[lab]
        return {"difficulty": d, "gate": siege_anatomy.GATE_LADDERS[d]["gate"], "stage": lab, "theta": t,
                "probe": False, "policy": pol, "bands": {"all": {
                    "win_none": w0, "win_v05": w1, "h_none": headroom(w0, t), "h_v05": headroom(w1, t),
                    "below_line_v05": w1 < t, "crosses_line": w0 >= t > w1, "runs": 10, "delta": w1 - w0,
                    "fisher_p": 1.0, "gained": 0, "lost": 1}}}

    rows = [row("king", "k8", "conquest", 0.9, 0.8), row("king", "assembly", "conquest", 0.15, 0.12),
            row("king", "assembly", "eps25", 0.12, 0.10)]
    rec = v05_recommendations(rows)
    a = rec["stages"]["king/assembly"]
    assert a["conquest"]["crosses_line"] and a["conquest"]["h_v05"] == 0.857 and a["theta_v05"] == 0.11
    assert rec["bottleneck"]["gate_h"] == "king/assembly"
    rows[0]["bands"]["tr"] = rows[0]["bands"]["all"]
    out = format_v05_table({"rows": rows})
    assert "| gate_h assembly (0.14) | conquest |" in out and "| gate_h k8 (0.47) |" in out


@pytest.mark.slow
def test_v05_bundle_uninstalls_and_keeps_the_state_hash() -> None:
    pool = _prince_k8()
    snap, cid = pool["snaps"][1], pool["cids"][1]
    env = relay_env(difficulty="prince")
    plain = _trace(env, snap, cid, False, "eps25", 0)
    for arm in V05_ARMS:
        r = l2_relay_rollout(env, snap, countdown_policy("eps25", env, 0), cid, 16, arm)
        assert r is not None and r["what_if"] == arm
        w = env.world
        assert not {"_units_heal_reset", "_heal_city", "wall_repair_ready"} & set(w.__dict__)
        assert w.C is w.r.const and w.r.const["heal"]["enemy"] == 10
        assert _trace(env, snap, cid, False, "eps25", 0) == plain


@pytest.mark.slow
def test_run_v05_gate_table_small_is_deterministic() -> None:
    kw: dict[str, Any] = {"stages": (("prince", "k8"),), "sizes": {"prince": (1, 1)}, "policies": ("conquest",)}
    a = run_v05_gate_table(**kw)
    assert a == run_v05_gate_table(**kw)
    (r,) = a["rows"]
    assert (r["gate"], r["stage"], r["theta"], r["limit"]) == ("gate_g", "k8", 0.40, 16)
    assert set(r["bands"]) == {"tr", "va", "all"} and r["bands"]["all"]["runs"] == 2
    b = r["bands"]["all"]
    assert b["h_none"] == headroom(b["win_none"], 0.40) and b["h_v05"] == headroom(b["win_v05"], 0.40)
    assert a["recommend"]["bottleneck"] == {"gate_g": "prince/k8"}


# ---------------------------------------------------------------- ② Gate-I budget sync (read only)
def test_emperor_budget_synced_and_a36_proposal_overlap() -> None:
    assert gate_pool_budget("emperor", "tr", "cd", 32) == 4200  # S38: synced with A36 (rl/run_gate.gate_i)
    assert gate_pool_budget("emperor", "va", "hp150", 16) == 1000
    for pool in ("cd", "hp150", "assembly", "contact"):
        for n in (16, 32, 64, 128):
            assert gate_pool_budget("emperor", "tr", pool, n) == proposed_emperor_budget(pool, n)
    assert proposed_emperor_budget("cd", 32) == 4200 and proposed_emperor_budget("cd", 64) == 8320
    assert proposed_emperor_budget("cd", 128) == 16640 and proposed_emperor_budget("hp150", 16) == 1000
    assert proposed_emperor_budget("assembly", 64) == 1920
    for n in (32, 64):
        for band in ("tr", "va"):
            rng = pool_seed_ranges("emperor", band, n)
            assert not any(x["overlaps_next"] or x["overlaps_va"] for x in rng)
            rng = pool_seed_ranges("emperor", band, n, proposed_emperor_budget)
            assert not any(x["overlaps_next"] or x["overlaps_va"] for x in rng)
    big = pool_seed_ranges("emperor", "tr", 128, proposed_emperor_budget, dynamic=False)  # pre-A36 fixed offsets
    assert [x["pool"] for x in big] == ["cd", "hp150"]
    assert big[0]["overlaps_next"] and big[0]["end"] == 6_116_640 > big[1]["start"] == 6_110_000
    assert not big[0]["overlaps_va"]
    big = pool_seed_ranges("emperor", "tr", 128, proposed_emperor_budget)  # S38: A36 dynamic stride
    assert not big[0]["overlaps_next"] and big[0]["end"] == big[1]["start"] == 6_116_640
    assert [x["pool"] for x in pool_seed_ranges("emperor", "va", 16)] == ["cd", "hp150", "assembly", "contact"]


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
def test_split_cli_smoke_and_crlf_safe_digest(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "split.json"
    assert siege_anatomy.main(["--failure-split", "--tactics-stage", "k8", "--gate-n-tr", "0", "--gate-n-va", "2",
                               "--gate-policies", "conquest,eps50", "--gate-repeats", "2", "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "| va conquest |" in text and "①∧② `12`" in text
    data = json.loads(out.read_text(encoding="utf-8"))
    ref = run_failure_split(_prince_k8(), "k8", policies=("conquest", "eps50"), random_repeats=2)
    assert data["va"] == json.loads(json.dumps(ref))
    _crlf_safe(out.read_bytes())
    with pytest.raises(SystemExit):
        siege_anatomy.main(["--failure-split", "--tactics-stage", "k9"])


@pytest.mark.slow
def test_v05_cli_smoke_and_crlf_safe_digest(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "v05.json"
    assert siege_anatomy.main(["--v05-gate-table", "--v05-stages", "prince/k8", "--v05-sizes-from-gate-n",
                               "--gate-n-tr", "1", "--gate-n-va", "1", "--v05-policies", "conquest",
                               "--json", str(out)]) == 0
    assert "| gate_g k8 (0.40) | conquest |" in capsys.readouterr().out
    data = json.loads(out.read_text(encoding="utf-8"))
    ref = run_v05_gate_table(stages=(("prince", "k8"),), sizes={"prince": (1, 1)}, policies=("conquest",))
    assert data == json.loads(json.dumps(ref))
    _crlf_safe(out.read_bytes())
    with pytest.raises(SystemExit):
        siege_anatomy.main(["--v05-gate-table", "--v05-stages", "prince/k16"])
