"""S41: ``--pool-cache`` (P2), the opt-in ``max_turn`` of :func:`run_v05_gate_table` and the read-only CONTRACT v0.5
(R16 + R18) x ``horizon`` filter table (P0), the ``slow`` marker and the shared deity 90/90 fixture (P3 / P4).

① ``--pool-cache``: the reports are byte for byte the same without a cache, while it is written and when it is
   reused; a reused snapshot loads into the very same state (``state_hash``, observation) and the cache holds only
   what :func:`collect_gate_pool` returns; keys resolve the budget; a file of other code is ignored and rebuilt.
② ``run_v05_gate_table(max_turn=79)`` is the S37 result byte for byte; ``max_turn`` / ``"horizon"`` arithmetic; the
   v0.5 x horizon cells add up (gate / none = the S37 ``win_none``, all = tr + va, h, Fisher p, causes, new walls,
   no short start in a filtered pool, ratios, va need) and do not depend on ``jobs``.
③ Rules, reward, mask and the deity 90/90 fingerprints (legacy 60 + v0.4 default bundle 3) are untouched; the
   session fixture memoises them and the ``slow`` marker is registered.
④ CLI JSON equals the library result, is the same with a reused cache and its byte digest is CRLF safe (Windows).
"""

from __future__ import annotations

import gzip
import hashlib
import json
from functools import cache
from math import ceil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sim import siege_anatomy
from sim.siege_anatomy import (
    FAIL_CAUSES,
    POOL_CACHE_SCHEMA,
    V05_HORIZON_FILTERS,
    V05_HORIZON_SCHEMA,
    PoolCache,
    _lf_sha256,
    collect_gate_pool,
    collect_gate_pools,
    fisher_exact_two_sided,
    format_v05_horizon_tables,
    gate_pool_budget,
    gate_stage_limit,
    gate_thresholds,
    headroom,
    horizon_max_turn,
    parse_max_turn,
    pool_cache_code_digest,
    pool_cache_key,
    relay_env,
    run_contact_anatomy,
    run_v05_gate_table,
    run_v05_horizon_table,
    v05_max_turns,
)
from sim.snapshot_pool import dumps
from tests.sim.deity_fp import DeityFingerprints

SMALL = {"stages": ("contact",), "n_tr": 1, "n_va": 3, "policies": ("conquest", "eps25"), "random_repeats": 1}


def _sha(b: bytes) -> str:
    """Byte digest with Windows CRLF normalised to LF (H38 / S34 pattern)."""
    return hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()[:24]


def _crlf_safe(b: bytes) -> None:
    lf = b.replace(b"\r\n", b"\n")
    assert _sha(lf) == _sha(lf.replace(b"\n", b"\r\n"))


def _bytes(res: Any) -> bytes:
    """The CLI's ``--json`` serialisation."""
    return json.dumps(res, ensure_ascii=False, indent=1, sort_keys=True).encode("utf-8")


@cache
def _small_plain() -> dict[str, Any]:
    return run_v05_horizon_table(**SMALL)


@cache
def _small_va_pool() -> dict[str, Any]:
    return collect_gate_pool("king", "va", "contact", 3)


# ---------------------------------------------------------------- ① --pool-cache
def test_pool_cache_reports_are_byte_identical_without_create_and_reuse(tmp_path: Path) -> None:
    path = tmp_path / "pools.json.gz"
    plain = _bytes(_small_plain())
    created = PoolCache(str(path))
    assert not path.exists() and created.pools == {}
    b_create = _bytes(run_v05_horizon_table(pool_cache=created, **SMALL))
    assert path.exists() and created.misses == 4 and created.hits == 0  # 2 bands x (gate, horizon) contact pools
    reused = PoolCache(str(path))
    assert sorted(reused.pools) == sorted(created.pools)
    b_reuse = _bytes(run_v05_horizon_table(pool_cache=reused, **SMALL))
    assert reused.hits == 4 and reused.misses == 0
    assert plain == b_create == b_reuse
    assert _sha(plain) == _sha(b_create) == _sha(b_reuse)
    _crlf_safe(b_reuse)
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        doc = json.load(fh)
    assert doc["schema"] == POOL_CACHE_SCHEMA and doc["code"] == pool_cache_code_digest()
    assert sorted(doc["pools"]) == sorted(created.pools)


def test_pool_cache_contact_anatomy_and_plain_json_file(tmp_path: Path) -> None:
    kw: dict[str, Any] = {"stages": ("contact",), "n_tr": 0, "n_va": 2, "difficulty": "king",
                          "policies": ("conquest",), "random_repeats": 1, "with_yield": True}
    plain = _bytes(run_contact_anatomy(**kw))
    path = tmp_path / "pools.json"  # no .gz: plain JSON
    assert _bytes(run_contact_anatomy(pool_cache=str(path), **kw)) == plain
    assert json.loads(path.read_text(encoding="utf-8"))["schema"] == POOL_CACHE_SCHEMA
    again = PoolCache(str(path))
    assert _bytes(run_contact_anatomy(pool_cache=again, **kw)) == plain
    assert again.hits == 1 and again.misses == 0


def test_reused_snapshots_restore_the_same_state_and_observation(tmp_path: Path) -> None:
    fresh = _small_va_pool()
    path = tmp_path / "pools.json.gz"
    collect_gate_pools([("king", "va", "contact", 3, None, 79)], pool_cache=str(path))
    reused = collect_gate_pools([("king", "va", "contact", 3, None, 79)], pool_cache=str(path))[0]
    assert set(reused) == set(fresh) == {"contact"}
    assert set(reused["contact"]) == {"snaps", "cids", "stats", "spec"}  # nothing but the collected part
    assert reused["contact"]["cids"] == fresh["contact"]["cids"]
    assert reused["contact"]["stats"] == fresh["contact"]["stats"]
    assert reused["contact"]["spec"] == fresh["contact"]["spec"]
    a, b = relay_env(difficulty="king"), relay_env(difficulty="king")
    for s0, s1 in zip(fresh["contact"]["snaps"], reused["contact"]["snaps"], strict=True):
        assert dumps(s0) == dumps(s1) and list(s0) == list(s1)  # same bytes, same key order
        o0, _ = a.load_snapshot(dict(s0))
        o1, _ = b.load_snapshot(dict(s1))
        assert a.state_hash() == b.state_hash()
        assert sorted(o0) == sorted(o1)
        for k in o0:
            assert np.array_equal(o0[k], o1[k]), k


def test_pool_cache_keys_dedup_and_stale_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    budget = gate_pool_budget("king", "va", "contact", 3)
    assert pool_cache_key("king", "va", "contact", 3) == pool_cache_key("king", "va", "contact", 3, budget)
    assert pool_cache_key("king", "va", "contact", 3) != pool_cache_key("king", "va", "contact", 3, max_turn=51)
    assert pool_cache_key("king", "va", "contact", 3).endswith(f"/budget={budget}/max_turn=79")
    c = PoolCache(None)  # in memory only: save() is a no-op
    parts = collect_gate_pools([("king", "va", "contact", 3, None), ("king", "va", "contact", 3, budget, 79)],
                               pool_cache=c)
    assert c.misses == 1 and c.hits == 0 and parts[0] is parts[1]  # one key, collected once
    assert json.dumps(parts[0], sort_keys=True) == json.dumps(_small_va_pool(), sort_keys=True)
    path = tmp_path / "stale.json"
    path.write_text(json.dumps({"schema": POOL_CACHE_SCHEMA, "code": "other", "pools": {"x": 1}}), encoding="utf-8")
    stale = PoolCache(str(path))
    assert stale.stale and stale.pools == {} and "ignored and rebuilt" in capsys.readouterr().err
    collect_gate_pools([("king", "va", "contact", 3, None)], pool_cache=stale)
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["code"] == pool_cache_code_digest() and "x" not in doc["pools"]
    assert _lf_sha256(b"a\r\nb\n") == _lf_sha256(b"a\nb\n")  # the code digest is CRLF safe
    assert len(pool_cache_code_digest()) == 24


# ---------------------------------------------------------------- ② max_turn + v0.5 x horizon arithmetic
def test_v05_gate_table_max_turn_79_is_the_s37_result() -> None:
    kw: dict[str, Any] = {"stages": (("king", "contact"),), "sizes": {"king": (0, 2)}, "policies": ("conquest",),
                          "random_repeats": 1}
    base = run_v05_gate_table(**kw)
    assert "max_turn" not in base and all("max_turn" not in r for r in base["rows"])
    assert _bytes(run_v05_gate_table(max_turn=79, **kw)) == _bytes(base)
    assert _bytes(run_v05_gate_table(max_turn={"assembly": 59}, **kw)) == _bytes(base)  # contact keeps 79
    filt = run_v05_gate_table(max_turn="horizon", **kw)
    assert filt["max_turn"] == {"king/contact": 51} and [r["max_turn"] for r in filt["rows"]] == [51]
    assert filt["yield"]["king/va/contact"]["contact"]["seeds_tried"] >= 2


def test_max_turn_arithmetic_and_parsing() -> None:
    st = [("king", "k8"), ("king", "assembly"), ("king", "contact"), ("prince", "contact")]
    assert v05_max_turns(st) == {("king", "cd"): 79, ("king", "assembly"): 79, ("king", "contact"): 79,
                                 ("prince", "contact"): 79}
    hz = v05_max_turns(st, "horizon")
    assert hz == {("king", "cd"): 79, ("king", "assembly"): 59, ("king", "contact"): 51, ("prince", "contact"): 51}
    for (d, p), cap in hz.items():
        if p != "cd":
            assert cap == horizon_max_turn(gate_stage_limit(d, p)) == 80 - gate_stage_limit(d, p) + 1
    assert v05_max_turns(st, {"contact": 40})[("king", "contact")] == 40
    assert v05_max_turns(st, 60)[("king", "cd")] == 60
    with pytest.raises(ValueError):
        v05_max_turns(st, "soon")
    assert parse_max_turn("79") == 79 and parse_max_turn("horizon") == "horizon"
    assert parse_max_turn("assembly:59, contact:51") == {"assembly": 59, "contact": 51}
    for bad in ("x", "contact:y"):
        with pytest.raises(ValueError):
            parse_max_turn(bad)


def test_v05_horizon_cells_add_up() -> None:
    res = _small_plain()
    assert res["schema"] == V05_HORIZON_SCHEMA and res["filters"] == list(V05_HORIZON_FILTERS)
    theta, limit = gate_thresholds("king")["contact"], gate_stage_limit("king", "contact")
    assert res["max_turn"]["contact"] == {"gate": 79, "horizon": 51}
    gate = run_v05_gate_table(stages=(("king", "contact"),), sizes={"king": (1, 3)}, policies=SMALL["policies"],
                              random_repeats=1, keep_runs=True)
    cells = res["cells"]["contact"]
    for pol in SMALL["policies"]:
        row = next(r for r in gate["rows"] if r["policy"] == pol)
        for band in ("tr", "va", "all"):
            g0, g1 = cells["gate"]["none"][pol][band], cells["gate"]["l2_v05_bundle"][pol][band]
            assert g0["win_rate"] == row["bands"][band]["win_none"] and g1["win_rate"] == row["bands"][band]["win_v05"]
            assert "delta_vs_v04" not in g0 and g1["delta_vs_v04"] == row["bands"][band]["delta"]
        for f in V05_HORIZON_FILTERS:
            for arm in ("none", "l2_v05_bundle"):
                c = cells[f][arm][pol]
                assert c["all"]["runs"] == c["tr"]["runs"] + c["va"]["runs"]
                assert c["all"]["won"] == c["tr"]["won"] + c["va"]["won"]
                for band in ("tr", "va", "all"):
                    x = c[band]
                    assert x["h"] == headroom(x["win_rate"], theta)
                    assert x["fails"] == x["runs"] - x["won"] == sum(x["causes"][k] for k in FAIL_CAUSES)
                    assert x["new_walls"] <= x["open_start_fails"] <= x["fails"]
                    if f == "horizon":
                        assert x["short"] == 0  # the filter keeps exactly turns_left >= limit
                    if (f, arm) != ("gate", "none"):
                        b = cells["gate"]["none"][pol][band]
                        assert x["fisher_p_vs_v04"] == fisher_exact_two_sided(b["won"], b["runs"], x["won"], x["runs"])
    rec = res["recommend"]["contact"]
    assert rec["theta"] == theta and rec["limit"] == limit
    t = {k: v["teacher"] for k, v in rec["cells"].items()}
    assert t["gate/none"] == cells["gate"]["none"]["conquest"]["all"]["win_rate"]
    for k, v in rec["va"].items():
        assert v["need_wins"] == ceil(round(theta * v["starts"], 9))
        assert v["teacher_margin"] == v["teacher_won"] - v["need_wins"]
        f, arm = k.split("/")
        assert v["teacher_won"] == cells[f][arm]["conquest"]["va"]["won"]
    ra = rec["ratio"]
    if t["gate/none"]:
        assert ra["measured"] == round(t["horizon/l2_v05_bundle"] / t["gate/none"], 4)
    text = format_v05_horizon_tables(res)
    assert "### king `contact`" in text and "horizon · v0.5" in text and "θ′" in text


def test_v05_horizon_table_is_jobs_independent_and_validates() -> None:
    assert _bytes(run_v05_horizon_table(jobs=2, **SMALL)) == _bytes(_small_plain())
    for bad in ({"difficulty": "deity"}, {"stages": ("k8",)}, {"stages": ("k9",)}):
        with pytest.raises(ValueError):
            run_v05_horizon_table(**{**SMALL, **bad})


# ---------------------------------------------------------------- ③ fingerprints, fixture, marker
def test_slow_marker_is_registered(request: pytest.FixtureRequest) -> None:
    assert any(m.startswith("slow:") for m in request.config.getini("markers"))


def test_deity_fixture_memoises_and_copies(monkeypatch: pytest.MonkeyPatch) -> None:
    import tests.sim.test_s16_medieval_walls_v035 as s16

    calls: list[tuple[str, int]] = []

    def fake(stage: str, n: int) -> tuple[str, dict[str, str]]:
        calls.append((stage, n))
        return f"d-{stage}", {f"random-{i}": "x" for i in range(n)}

    monkeypatch.setattr(s16, "_stage_digest", fake)
    fp = DeityFingerprints()
    d1, o1 = fp.legacy("ancient")
    o1["mutated"] = "y"
    d2, o2 = fp.legacy("ancient")
    assert (d1, d2) == ("d-ancient", "d-ancient") and "mutated" not in o2
    assert calls == [("ancient", s16.DEITY_FINGERPRINTS["ancient"][0])] and fp.computed == ["legacy/ancient"]


@pytest.mark.slow
@pytest.mark.parametrize("stage", ["ancient", "classical", "medieval"])
def test_deity_fingerprints_legacy_and_default_bundle_unchanged(stage: str, deity_fp: DeityFingerprints) -> None:
    from tests.sim.test_s16_medieval_walls_v035 import DEITY_FINGERPRINTS
    from tests.sim.test_s33_v04_default_bundle import DEFAULT_FINGERPRINTS

    n, want = DEITY_FINGERPRINTS[stage]
    digest, out = deity_fp.legacy(stage)
    assert len(out) == 2 * n and digest == want  # legacy: 2 policies x n seeds
    assert deity_fp.bundle(stage) == DEFAULT_FINGERPRINTS[stage]  # v0.4 default bundle
    assert deity_fp.legacy(stage)[0] == want  # memoised: same value, computed once per session / worker
    assert deity_fp.computed.count(f"legacy/{stage}") == 1


# ---------------------------------------------------------------- ④ CLI + CRLF-safe digest
@pytest.mark.slow
def test_v05_horizon_cli_with_pool_cache_and_crlf_safe_digest(tmp_path: Path,
                                                               capsys: pytest.CaptureFixture[str]) -> None:
    cache_path = tmp_path / "pools.json.gz"
    args = ["--v05-horizon-table", "--v05-horizon-stages", "contact", "--gate-n-tr", "1", "--gate-n-va", "3",
            "--v05-horizon-policies", "conquest,eps25", "--gate-repeats", "1"]
    outs = []
    for i, extra in enumerate(([], ["--pool-cache", str(cache_path)], ["--pool-cache", str(cache_path)])):
        out = tmp_path / f"v05h{i}.json"
        assert siege_anatomy.main([*args, *extra, "--json", str(out)]) == 0
        outs.append(out.read_bytes())
    text = capsys.readouterr().out
    assert "### king `contact`" in text and "규칙 배율" in text
    assert outs[0] == outs[1] == outs[2] and cache_path.exists()
    assert json.loads(outs[0]) == json.loads(_bytes(_small_plain()))
    _crlf_safe(outs[2])
    for bad in (["--v05-horizon-stages", "k8"], ["--difficulty", "deity"]):
        with pytest.raises(SystemExit):
            siege_anatomy.main(["--v05-horizon-table", *bad])


@pytest.mark.slow
def test_v05_gate_table_cli_max_turn_and_pool_cache(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = ["--v05-gate-table", "--v05-stages", "king/contact", "--v05-sizes-from-gate-n", "--gate-n-tr", "0",
            "--gate-n-va", "2", "--v05-policies", "conquest", "--gate-repeats", "1"]
    a, b, c = (tmp_path / f"v05_{k}.json" for k in "abc")
    assert siege_anatomy.main([*args, "--json", str(a)]) == 0
    assert siege_anatomy.main([*args, "--v05-max-turn", "79", "--pool-cache", str(tmp_path / "p.json"),
                               "--json", str(b)]) == 0
    assert a.read_bytes() == b.read_bytes()  # explicit 79 + cache = the S37 CLI output, byte for byte
    assert siege_anatomy.main([*args, "--v05-max-turn", "horizon", "--json", str(c)]) == 0
    capsys.readouterr()
    assert json.loads(c.read_text(encoding="utf-8"))["max_turn"] == {"king/contact": 51}
    _crlf_safe(c.read_bytes())
    for bad in ("soon", "contact:x"):
        with pytest.raises(SystemExit):
            siege_anatomy.main([*args, "--v05-max-turn", bad])
