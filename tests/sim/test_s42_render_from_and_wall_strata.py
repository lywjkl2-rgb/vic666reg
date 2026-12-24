"""S42: read-only ``--render-from <json>`` (P1a) and the opt-in start-wall strata of the S41 v0.5 x horizon cells (P1b).

① ``--render-from``: for every supported schema (``v05_horizon_table/1``, ``v05_gate_table/1``, ``gate_anatomy/1``,
   ``horizon_whatif/1``, ``contact_anatomy/1``) the tables re-rendered from the saved ``--json`` report are the CLI's
   own stdout byte for byte, although ``sort_keys`` lost the insertion order (non-alphabetical policies /
   difficulties, extra limits, both layouts); no pool is collected and no run is played; ``.gz`` and CRLF files
   render the same; missing / broken / list / unknown-schema / damaged reports are refused with ``SystemExit``.
② ``wall_strata``: ``wall_standing`` + ``wall_open`` add up to every cell (games and wins, tr + va = all), the
   standing share is the S41 ``walls_standing_start``, h and Fisher p follow; off, the report is the S41 one byte for
   byte and on, no S41 key or value changes; the gate filter keeps ``max_turn`` 79 and its v0.4 cell is the S37 one.
③ The CLI JSON / Markdown byte digests are CRLF safe (Windows).
④ Rules, reward, mask and the deity 90/90 fingerprints (legacy 60 + v0.4 default bundle 3) are untouched.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import time
from functools import cache
from pathlib import Path
from typing import Any

import pytest

from sim import siege_anatomy
from sim.siege_anatomy import (
    CONTACT_SCHEMA,
    GATE_ANATOMY_SCHEMA,
    HORIZON_SCHEMA,
    RENDER_SCHEMAS,
    V05_ARMS,
    V05_HORIZON_FILTERS,
    V05_HORIZON_SCHEMA,
    V05_SCHEMA,
    WALL_STRATA,
    fisher_exact_two_sided,
    format_contact_tables,
    format_gate_tables,
    format_horizon_tables,
    format_v05_horizon_tables,
    format_v05_table,
    headroom,
    load_report,
    render_report,
    run_horizon_whatif,
    run_v05_gate_table,
    run_v05_horizon_table,
    wall_strata_cell,
    wall_stratum,
)
from tests.sim.deity_fp import DeityFingerprints

SMALL = {"stages": ("contact",), "n_tr": 1, "n_va": 3, "policies": ("conquest", "eps25"), "random_repeats": 1}
V05H_ARGS = ["--v05-horizon-table", "--v05-horizon-stages", "contact", "--gate-n-tr", "1", "--gate-n-va", "3",
             "--v05-horizon-policies", "conquest,eps25", "--gate-repeats", "1"]


def _sha(b: bytes) -> str:
    """Byte digest with Windows CRLF normalised to LF (H38 / S34 pattern)."""
    return hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()[:24]


def _crlf_safe(b: bytes) -> None:
    lf = b.replace(b"\r\n", b"\n")
    assert _sha(lf) == _sha(lf.replace(b"\n", b"\r\n"))


def _bytes(res: Any) -> bytes:
    """The CLI's ``--json`` serialisation."""
    return json.dumps(res, ensure_ascii=False, indent=1, sort_keys=True).encode("utf-8")


def _saved(res: Any) -> dict[str, Any]:
    """``res`` as :func:`load_report` reads it back from a ``--json`` file (sorted keys, lists for tuples)."""
    return json.loads(_bytes(res))


def _strip_strata(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _strip_strata(v) for k, v in x.items() if k != "wall_strata"}
    if isinstance(x, list):
        return [_strip_strata(v) for v in x]
    return x


@cache
def _small_plain() -> dict[str, Any]:
    return run_v05_horizon_table(**SMALL)


@cache
def _small_strata() -> dict[str, Any]:
    return run_v05_horizon_table(wall_strata=True, **SMALL)


@cache
def _small_horizon() -> dict[str, Any]:
    # default difficulties ("prince", "king") and policies ("eps50", "conquest") are both non-alphabetical
    return run_horizon_whatif(stages=("assembly", "contact"), n_tr=1, n_va=1, policies=("eps50", "conquest"),
                              random_repeats=1)


def _no_play(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every pool collection / rollout entry point fail: rendering must not need any of them."""
    def boom(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("--render-from collected a pool or played a run")

    for name in ("collect_gate_pool", "collect_gate_pools", "run_gate_stage", "gate_rollout", "contact_rollout",
                 "run_v05_gate_table", "run_v05_horizon_table", "run_gate_anatomy", "run_contact_anatomy",
                 "run_horizon_whatif", "relay_env"):
        monkeypatch.setattr(siege_anatomy, name, boom)


# ---------------------------------------------------------------- ① --render-from
def test_supported_schemas_are_the_documented_five() -> None:
    assert set(RENDER_SCHEMAS) == {V05_HORIZON_SCHEMA, V05_SCHEMA, GATE_ANATOMY_SCHEMA, HORIZON_SCHEMA, CONTACT_SCHEMA}
    assert set(RENDER_SCHEMAS) == set(siege_anatomy.RENDERERS)


@pytest.mark.slow
def test_render_from_v05_horizon_cli_is_byte_identical(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    outs = {}
    for tag, extra in (("plain", []), ("strata", ["--v05-wall-strata"])):
        js = tmp_path / f"{tag}.json"
        assert siege_anatomy.main([*V05H_ARGS, *extra, "--json", str(js)]) == 0
        outs[tag] = (js, capsys.readouterr().out)
    js_plain, txt_plain = outs["plain"]
    js_strata, txt_strata = outs["strata"]
    assert json.loads(js_plain.read_bytes()) == json.loads(_bytes(_small_plain()))
    assert json.loads(js_strata.read_bytes()) == json.loads(_bytes(_small_strata()))
    gz = tmp_path / "strata.json.gz"
    gz.write_bytes(gzip.compress(js_strata.read_bytes()))
    crlf = tmp_path / "strata_crlf.json"
    crlf.write_bytes(js_strata.read_bytes().replace(b"\n", b"\r\n"))
    _no_play(monkeypatch)
    t0 = time.perf_counter()
    for path, want in ((js_plain, txt_plain), (js_strata, txt_strata), (gz, txt_strata), (crlf, txt_strata)):
        assert siege_anatomy.main(["--render-from", str(path)]) == 0
        got = capsys.readouterr().out
        assert got.encode("utf-8") == want.encode("utf-8")
        _crlf_safe(got.encode("utf-8"))
    assert time.perf_counter() - t0 < 2.0
    # other options are ignored: --render-from never plays (run_* are patched to fail) and writes no JSON
    assert siege_anatomy.main(["--render-from", str(js_plain), "--v05-horizon-table", "--json",
                               str(tmp_path / "unused.json")]) == 0
    assert capsys.readouterr().out == txt_plain and not (tmp_path / "unused.json").exists()


@pytest.mark.slow
def test_render_from_v05_gate_table_is_byte_identical(monkeypatch: pytest.MonkeyPatch) -> None:
    res = run_v05_gate_table(stages=(("king", "contact"),), sizes={"king": (0, 2)}, policies=("eps25", "conquest"),
                             random_repeats=1)
    want = format_v05_table(res)
    _no_play(monkeypatch)
    assert render_report(_saved(res)) == want


@pytest.mark.slow
def test_render_from_gate_anatomy_restores_the_insertion_order(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    js = tmp_path / "gate.json"
    assert siege_anatomy.main(["--gate-anatomy", "--difficulty", "king", "--gate-pools", "assembly,contact",
                               "--gate-n-tr", "1", "--gate-n-va", "1", "--gate-policies", "eps50,conquest",
                               "--gate-layouts", "legacy,bundle", "--gate-repeats", "1",
                               "--gate-extra-limits", "assembly:30,26;contact:40", "--json", str(js)]) == 0
    want = capsys.readouterr().out
    saved = json.loads(js.read_bytes())
    assert format_gate_tables(saved) != want  # sort_keys lost the order: a plain re-format is not the CLI text
    keys = list(saved["tr"]["assembly"]["policies"])
    assert keys == sorted(keys) and "eps50@22/legacy" in keys and "conquest@30/bundle" in keys
    _no_play(monkeypatch)
    assert siege_anatomy.main(["--render-from", str(js)]) == 0
    assert capsys.readouterr().out.encode("utf-8") == want.encode("utf-8")


@pytest.mark.slow
def test_render_from_horizon_whatif_and_contact_anatomy(monkeypatch: pytest.MonkeyPatch) -> None:
    res = _small_horizon()
    want = format_horizon_tables(res)
    base = res["base"]["king"]
    assert base["schema"] == CONTACT_SCHEMA
    want_contact = format_contact_tables(base)
    saved, saved_contact = _saved(res), _saved(base)
    assert format_horizon_tables(saved) != want and format_contact_tables(saved_contact) != want_contact
    _no_play(monkeypatch)
    assert render_report(saved) == want
    assert render_report(saved_contact) == want_contact
    assert render_report(res) == want  # the in-memory report renders the same (it is copied, not modified)
    assert _bytes(res) == _bytes(_small_horizon())


def test_render_from_refuses_unreadable_and_unsupported_reports(tmp_path: Path) -> None:
    cases: dict[str, tuple[bytes | None, str]] = {
        "missing.json": (None, "cannot read"),
        "broken.json": (b'{"schema": "vic666reg.v05_horizon_table/1", ', "not a JSON report"),
        "bad.json.gz": (b"not gzip", "not a JSON report"),
        "latin1.json": ('{"schema": "é"}'.encode("latin-1"), "not a JSON report"),
        "list.json": (b"[]", "a JSON list"),
        "noschema.json": (b'{"cells": {}}', "unsupported report None"),
        "records.json": (json.dumps([{"schema": "vic666reg.siege_anatomy/1"}]).encode(), "a JSON list"),
        "cache.json": (b'{"schema": "vic666reg.gate_pool_cache/1", "pools": {}}', "gate_pool_cache/1"),
        "future.json": (b'{"schema": "vic666reg.v05_horizon_table/2"}', "supported schemas"),
    }
    for name, (data, msg) in cases.items():
        path = tmp_path / name
        if data is not None:
            path.write_bytes(data)
        with pytest.raises(SystemExit) as ei:
            siege_anatomy.main(["--render-from", str(path)])
        assert "--render-from" in str(ei.value) and msg in str(ei.value), (name, str(ei.value))
    with pytest.raises(SystemExit, match="unsupported report schema"):
        render_report({"schema": "vic666reg.l2_whatif/1"})


@pytest.mark.slow
def test_render_from_refuses_damaged_reports(tmp_path: Path) -> None:
    good = _saved(_small_strata())
    damaged = [
        {k: v for k, v in good.items() if k != "cells"},  # a whole section gone
        {**good, "stages": ["k9"]},  # a stage the cells do not hold
        {**good, "policies": 7},  # wrong type
        {**good, "sizes": {"tr": 1}},  # a band size gone
    ]
    stripped = json.loads(json.dumps(good))
    del stripped["cells"]["contact"]["gate"]["none"]["conquest"]["all"]["wall_strata"]
    damaged.append(stripped)  # wall_strata flag set but a cell lacks the strata
    for i, res in enumerate(damaged):
        path = tmp_path / f"damaged{i}.json"
        path.write_bytes(_bytes(res))
        with pytest.raises(SystemExit, match=f"damaged {V05_HORIZON_SCHEMA} report"):
            siege_anatomy.main(["--render-from", str(path)])
    path = tmp_path / "gate_damaged.json"
    path.write_text(json.dumps({"schema": GATE_ANATOMY_SCHEMA, "difficulty": "king"}), encoding="utf-8")
    with pytest.raises(SystemExit, match=f"damaged {GATE_ANATOMY_SCHEMA} report"):
        siege_anatomy.main(["--render-from", str(path)])
    assert load_report(str(tmp_path / "damaged0.json"))["schema"] == V05_HORIZON_SCHEMA  # loads; the render refuses


# ---------------------------------------------------------------- ② wall strata
def test_wall_stratum_and_cell_arithmetic() -> None:
    runs = [{"wall_hp": 100, "won": True}, {"wall_hp": 50, "won": False}, {"wall_hp": 0, "won": True},
            {"wall_hp": 0, "won": False}, {"wall_hp": 0, "won": False}, None]
    assert [wall_stratum(r) for r in runs[:5]] == ["wall_standing"] * 2 + ["wall_open"] * 3
    c = wall_strata_cell(runs, 0.25)
    assert c["wall_standing"] == {"runs": 2, "won": 1, "win_rate": 0.5, "h": 2.0}
    assert c["wall_open"]["runs"] == 3 and c["wall_open"]["won"] == 1
    assert c["wall_open"]["h"] == headroom(c["wall_open"]["win_rate"], 0.25)
    assert c["standing_share"] == 0.4 and c["fisher_p"] == fisher_exact_two_sided(1, 2, 1, 3)
    empty = wall_strata_cell([{"wall_hp": 0, "won": False}], 0.1)
    assert empty["wall_standing"] == {"runs": 0, "won": 0, "win_rate": None, "h": None}
    assert empty["fisher_p"] is None and empty["standing_share"] == 0.0


@pytest.mark.slow
def test_wall_strata_add_up_to_every_cell() -> None:
    res = _small_strata()
    assert res["wall_strata"] is True and tuple(WALL_STRATA) == ("wall_standing", "wall_open")
    th = res["recommend"]["contact"]["theta"]
    n = 0
    for f in V05_HORIZON_FILTERS:
        for arm in V05_ARMS:
            for pol in SMALL["policies"]:
                per = res["cells"]["contact"][f][arm][pol]
                for c in per.values():
                    ws = c["wall_strata"]
                    a, b = ws["wall_standing"], ws["wall_open"]
                    assert a["runs"] + b["runs"] == c["runs"] and a["won"] + b["won"] == c["won"]
                    assert ws["standing_share"] == c["walls_standing_start"]
                    for s in (a, b):
                        assert s["won"] <= s["runs"] and s["h"] == headroom(s["win_rate"], th)
                    want_p = fisher_exact_two_sided(a["won"], a["runs"], b["won"], b["runs"]) \
                        if a["runs"] and b["runs"] else None
                    assert ws["fisher_p"] == want_p
                    n += 1
                for key in WALL_STRATA:  # pooled = tr + va
                    for k in ("runs", "won"):
                        assert per["all"]["wall_strata"][key][k] == sum(per[b]["wall_strata"][key][k]
                                                                       for b in ("tr", "va"))
    assert n == len(V05_HORIZON_FILTERS) * len(V05_ARMS) * len(SMALL["policies"]) * 3
    txt = format_v05_horizon_tables(res)
    assert "| 셀 · 정책 (합산) | 성벽 서 있음 | 성벽 열림 |" in txt
    assert txt.count("| horizon · v0.5 `eps25` |") == 1


@pytest.mark.slow
def test_wall_strata_is_opt_in_and_keeps_the_s41_report() -> None:
    plain, strata = _small_plain(), _small_strata()
    assert "wall_strata" not in plain and "wall_strata" not in json.dumps(plain)
    assert _bytes(run_v05_horizon_table(wall_strata=False, **SMALL)) == _bytes(plain)  # S41 byte for byte
    assert _bytes(_strip_strata(strata)) == _bytes(plain)  # on: no S41 key or value changes
    a, b = format_v05_horizon_tables(plain), format_v05_horizon_tables(strata)
    assert "성벽 서 있음 |" not in a and b != a
    extra = [x for x in b.splitlines() if x not in a.splitlines()]
    assert b.splitlines()[:len(a.splitlines()) - 1] == a.splitlines()[:-1]  # the S41 text, then the strata table
    assert all(x == "" or x.startswith("|") for x in extra)


@pytest.mark.slow
def test_gate_filter_is_max_turn_79_and_the_s37_cell() -> None:
    res = _small_strata()
    assert res["max_turn"]["contact"] == {"gate": 79, "horizon": 51}
    s37 = run_v05_gate_table(stages=(("king", "contact"),), sizes={"king": (1, 3)}, policies=SMALL["policies"],
                             random_repeats=1, keep_runs=True)
    assert "max_turn" not in s37  # the S37 default (max_turn 79) report
    th = res["recommend"]["contact"]["theta"]
    for pol in SMALL["policies"]:
        row = next(r for r in s37["rows"] if r["policy"] == pol)
        for band in ("tr", "va", "all"):
            assert res["cells"]["contact"]["gate"]["none"][pol][band]["win_rate"] == row["bands"][band]["win_none"]
        for arm in V05_ARMS:
            for band in ("tr", "va"):
                runs = s37["runs"][f"king/contact/{band}/{pol}/{arm}"]
                assert res["cells"]["contact"]["gate"][arm][pol][band]["wall_strata"] == wall_strata_cell(runs, th)


@pytest.mark.slow
def test_v05_wall_strata_cli_json_and_crlf(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    js = tmp_path / "s.json"
    assert siege_anatomy.main([*V05H_ARGS, "--v05-wall-strata", "--json", str(js)]) == 0
    txt = capsys.readouterr().out
    assert js.read_bytes().replace(b"\r\n", b"\n") == _bytes(_small_strata()) and txt == format_v05_horizon_tables(_small_strata())
    _crlf_safe(js.read_bytes())
    _crlf_safe(txt.encode("utf-8"))


# ---------------------------------------------------------------- ④ deity 90/90 unchanged
@pytest.mark.slow
@pytest.mark.parametrize("stage", ["ancient", "classical", "medieval"])
def test_deity_fingerprints_legacy_and_default_bundle_unchanged(stage: str, deity_fp: DeityFingerprints) -> None:
    from tests.sim.test_s16_medieval_walls_v035 import DEITY_FINGERPRINTS
    from tests.sim.test_s33_v04_default_bundle import DEFAULT_FINGERPRINTS

    n, want = DEITY_FINGERPRINTS[stage]
    digest, out = deity_fp.legacy(stage)
    assert len(out) == 2 * n and digest == want  # legacy: 2 policies x n seeds
    assert deity_fp.bundle(stage) == DEFAULT_FINGERPRINTS[stage]  # v0.4 default bundle
