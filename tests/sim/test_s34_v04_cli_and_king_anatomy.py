"""S34: opt-in CONTRACT v0.4 layout flags for ``sim/l2_runner.py`` / ``sim/replay_inspector.py`` and the read-only
Gate-H (king) relay ladder anatomy in ``sim/siege_anatomy.py``.

① CLI: with no layout flag (or explicit ``legacy legacy``) both CLIs write the same bytes as before S34 (digests of
   the pre-S34 ``main`` output are pinned); ``--obs-units-layout nearest_14_10 --obs-cities-layout cap_reserve_1``
   runs a v0.4 bundle env, records the two layout names and still has zero forbidden keys.
② Gate table: ``GATE_LADDERS`` / pool flags / budgets / SIL constants equal ``rl/run_gate.py`` (``gate_g``,
   ``gate_h``, ``training_args``), ``rl/sil.py`` and ``rl/vec_env.RelayEnv`` (read only).
③ Starts: ``collect_gate_pool`` rebuilds exactly the ``rl.relay`` king pools (countdown and contact kinds).
④ Rollouts: ``gate_rollout`` is ``relay_rollout`` plus counters; it changes nothing, is deterministic, its SIL bytes
   are the ``rl/sil.py`` charge, and burst / sustained follow ``RelayEnv``.
⑤ Summary / ladder arithmetic, ``jobs`` independence, CLI smoke, no observation key added, fingerprints untouched.
"""

from __future__ import annotations

import hashlib
import json
import zlib
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sim import l2_runner, replay_inspector, siege_anatomy
from sim.env import (
    LEGACY_OBS_LAYOUTS,
    OBS_CITIES_LAYOUTS,
    OBS_SPEC,
    OBS_UNITS_LAYOUTS,
    Civ6EraEnv,
)
from sim.replay_inspector import builtin_policy, forbidden_keys_in, record_episode_trace
from sim.siege_anatomy import (
    BURST_MAX_TURNS,
    GATE_LADDERS,
    GATE_POOL_FLAGS,
    SIL_ENVS,
    SIL_MAX_PER_EPISODE,
    SIL_OVERHEAD,
    SIL_PENDING_BYTES,
    SilMeter,
    collect_gate_pool,
    compare_difficulties,
    countdown_policy,
    countdown_rollout,
    format_gate_tables,
    gate_cliff,
    gate_pool_budget,
    gate_pool_seed,
    gate_rollout,
    gate_stage_limit,
    gate_start_state,
    gate_thresholds,
    parse_extra_limits,
    relay_env,
    relay_rollout,
    run_gate_anatomy,
    summarize_gate,
)
from sim.snapshot_pool import dumps, siege_contact
from tests.sim.deity_fp import DeityFingerprints

BUNDLE_ARGS = ["--obs-units-layout", "nearest_14_10", "--obs-cities-layout", "cap_reserve_1"]
# sha256[:24] of the pre-S34 (main 3e0825e) CLI outputs for the argv below: the default must stay byte-identical.
PRE_S34 = {
    "l2": "b45ab4a87ad07ce7abc500af",
    "inspector_card": "ef51e595f4956c89a6a78f11",
    "inspector_json": "1645b4dd9b16fa2c985f9123",
}
L2_ARGV = ["--stage", "ancient", "--policy", "classic", "--seed", "0", "--max-turns", "12"]
RI_ARGV = ["--stage", "ancient", "--policy", "conquest", "--seed", "1", "--max-steps", "300"]


def _sha(b: bytes) -> str:
    return hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()[:24]


def _l2(tmp_path: Path, extra: list[str], name: str) -> bytes:
    out = tmp_path / name
    assert l2_runner.main([*L2_ARGV, *extra, "--out", str(out)]) == 0
    return out.read_bytes()


def _inspect(tmp_path: Path, capsys: pytest.CaptureFixture[str], argv: list[str], name: str) -> tuple[str, bytes]:
    out = tmp_path / name
    capsys.readouterr()
    assert replay_inspector.main([*argv, "--json", str(out)]) == 0
    return capsys.readouterr().out, out.read_bytes()


# ---------------------------------------------------------------- ① CLI opt-in layouts
def test_l2_runner_default_is_byte_identical_to_pre_s34(tmp_path: Path) -> None:
    plain = _l2(tmp_path, [], "a.json")
    explicit = _l2(tmp_path, ["--obs-units-layout", "legacy", "--obs-cities-layout", "LEGACY"], "b.json")
    assert plain == explicit
    assert _sha(plain) == PRE_S34["l2"]
    payload = json.loads(plain)
    assert "obs_units_layout" not in payload and "obs_cities_layout" not in payload
    ref = l2_runner.run_l2_trajectory(Civ6EraEnv({"stage": "ancient", "difficulty": "deity", **LEGACY_OBS_LAYOUTS}),
                                      builtin_policy("classic", 0), 0, policy_name="classic", max_turns=12)
    assert payload == json.loads(json.dumps(ref))


def test_l2_runner_v04_bundle_opt_in(tmp_path: Path) -> None:
    payload = json.loads(_l2(tmp_path, BUNDLE_ARGS, "v04.json"))
    assert payload["obs_units_layout"] == "nearest_14_10"
    assert payload["obs_cities_layout"] == "cap_reserve_1"
    assert forbidden_keys_in(payload) == []
    l2_runner.check_public(payload)  # simulator + bridge forbidden lists
    env = Civ6EraEnv({"stage": "ancient", "difficulty": "deity", "obs_units_layout": "nearest_14_10",
                      "obs_cities_layout": "cap_reserve_1"})
    ref = l2_runner.run_l2_trajectory(env, builtin_policy("classic", 0), 0, policy_name="classic", max_turns=12)
    rest = {k: v for k, v in payload.items() if k not in ("obs_units_layout", "obs_cities_layout")}
    assert rest == json.loads(json.dumps(ref))  # the run really used the bundle env


def test_l2_runner_partial_opt_in_names_both_layouts(tmp_path: Path) -> None:
    payload = json.loads(_l2(tmp_path, ["--obs-units-layout", "nearest_14_10"], "u.json"))
    assert (payload["obs_units_layout"], payload["obs_cities_layout"]) == ("nearest_14_10", "legacy")
    with pytest.raises(SystemExit):
        l2_runner.main([*L2_ARGV, "--obs-units-layout", "nearest_99"])
    with pytest.raises(SystemExit):
        replay_inspector.main([*RI_ARGV, "--obs-cities-layout", "bogus"])


def test_layout_flags_offer_exactly_the_env_layouts() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    replay_inspector.add_layout_args(ap)
    acts = {a.dest: a for a in ap._actions}
    assert tuple(acts["obs_units_layout"].choices) == OBS_UNITS_LAYOUTS
    assert tuple(acts["obs_cities_layout"].choices) == OBS_CITIES_LAYOUTS
    assert acts["obs_units_layout"].default == acts["obs_cities_layout"].default == "legacy"
    ns = ap.parse_args([])
    assert replay_inspector.layout_config(ns) == LEGACY_OBS_LAYOUTS
    assert replay_inspector.layout_tag(ns) == {}


def test_replay_inspector_default_is_byte_identical_to_pre_s34(tmp_path: Path,
                                                               capsys: pytest.CaptureFixture[str]) -> None:
    card, raw = _inspect(tmp_path, capsys, RI_ARGV, "a.json")
    card2, raw2 = _inspect(tmp_path, capsys, [*RI_ARGV, "--obs-units-layout", "legacy",
                                              "--obs-cities-layout", "legacy"], "b.json")
    assert (card, raw) == (card2, raw2)
    assert _sha(card.encode()) == PRE_S34["inspector_card"]
    assert _sha(raw) == PRE_S34["inspector_json"]
    assert "obs layouts" not in card and "obs_units_layout" not in json.loads(raw)


def test_replay_inspector_v04_bundle_opt_in(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    card, raw = _inspect(tmp_path, capsys, [*RI_ARGV, *BUNDLE_ARGS], "v04.json")
    trace = json.loads(raw)
    assert (trace["obs_units_layout"], trace["obs_cities_layout"]) == ("nearest_14_10", "cap_reserve_1")
    assert forbidden_keys_in(trace) == []
    assert "- obs layouts: units `nearest_14_10`, cities `cap_reserve_1`" in card
    env = Civ6EraEnv({"stage": "ancient", "difficulty": "deity", "obs_units_layout": "nearest_14_10",
                      "obs_cities_layout": "cap_reserve_1"})
    ref = record_episode_trace(env, builtin_policy("conquest", 1), 1, policy_name="conquest", max_steps=300)
    rest = {k: v for k, v in trace.items() if k not in ("obs_units_layout", "obs_cities_layout")}
    assert rest == json.loads(json.dumps(ref))
    # multi-seed summary and comparison card paths carry the tag as well
    _card, raw = _inspect(tmp_path, capsys, ["--stage", "ancient", "--policy", "random", "--seeds", "0:2",
                                             "--max-steps", "40", *BUNDLE_ARGS], "sum.json")
    summ = json.loads(raw)
    assert summ["obs_units_layout"] == "nearest_14_10" and forbidden_keys_in(summ) == []
    _card, raw = _inspect(tmp_path, capsys, ["--stage", "ancient", "--compare", "classic,random", "--seed", "0",
                                             "--max-steps", "40", *BUNDLE_ARGS], "cmp.json")
    assert json.loads(raw)["obs_cities_layout"] == "cap_reserve_1"


# ---------------------------------------------------------------- ② Gate table == rl (read only)
def _arg(args: list[str], key: str) -> str | None:
    return args[args.index(key) + 1] if key in args else None


@pytest.mark.parametrize("difficulty", ["prince", "king"])
def test_gate_ladders_match_rl_run_gate(difficulty: str) -> None:
    from rl import run_gate

    lad = GATE_LADDERS[difficulty]
    steps = {s["name"]: s for s in getattr(run_gate, lad["gate"])()}
    ppo = [s for s in steps.values() if s["module"] == "ppo"]
    assert [s["name"] for s in ppo] == [f"{lad['tag']}_{lab}" for lab, _, _ in lad["stages"]]
    for s, (lab, lim, thr) in zip(ppo, lad["stages"]):
        assert int(_arg(s["args"], "--relay-max-turns")) == lim == gate_stage_limit(difficulty, lab)
        assert s["min_best_fitness"] == thr == gate_thresholds(difficulty)[lab]
        assert _arg(s["args"], "--difficulty") == difficulty
    for band, n in (("tr", 32), ("va", 16)):
        pools = [s for s in steps.values() if s["module"] == "relay" and f"_{band}_" in s["name"]]
        assert [s["name"].split(f"_{band}_")[1] for s in pools] == list(lad["pools"])
        for s, pool in zip(pools, lad["pools"]):
            a = s["args"]
            assert int(_arg(a, "--seed-start")) == gate_pool_seed(difficulty, band, pool)
            assert int(_arg(a, "--size")) == n
            budget = _arg(a, "--max-seeds")
            if difficulty == "king":
                assert int(budget) == gate_pool_budget(difficulty, band, pool, n)
            if pool == "cd":
                assert _arg(a, "--target") == "capture_countdown" and _arg(a, "--turns-before-capture") == "1,2,4,8"
                continue
            mu, md, hp = GATE_POOL_FLAGS[pool]
            assert (int(_arg(a, "--min-units") or 2), int(_arg(a, "--max-dist") or 3)) == (mu, md)
            assert (None if _arg(a, "--max-known-hp") is None else float(_arg(a, "--max-known-hp"))) == hp


def test_sil_and_relay_constants_match_rl() -> None:
    import inspect

    from rl import sil, vec_env
    from rl.run_gate import training_args

    assert SIL_PENDING_BYTES == sil.PENDING_BYTES and SIL_OVERHEAD == sil.OVERHEAD
    assert inspect.signature(sil.SILBuffer).parameters["max_per_episode"].default == SIL_MAX_PER_EPISODE
    ppo_src = (Path(__file__).resolve().parents[2] / "rl" / "ppo.py").read_text(encoding="utf-8")
    assert f"sil_max_per_episode={SIL_MAX_PER_EPISODE}," in ppo_src  # train() default (rl.ppo needs psutil)
    a = training_args([], 16)
    assert int(_arg(a, "--workers")) * int(_arg(a, "--envs-per-worker")) == SIL_ENVS
    src = inspect.getsource(vec_env.RelayEnv.step)
    assert f"burst_conquest=won and elapsed <= {BURST_MAX_TURNS}" in src
    assert f"sustained_conquest=won and elapsed >= {BURST_MAX_TURNS + 1}" in src


def test_prince_budgets_follow_the_unscaled_and_scaled_rules() -> None:
    assert gate_pool_budget("prince", "tr", "cd", 32) == 200 and gate_pool_budget("prince", "va", "cd", 16) == 200
    assert gate_pool_budget("prince", "tr", "cd", 128) == 800 and gate_pool_budget("prince", "va", "cd", 32) == 400
    assert gate_pool_budget("prince", "tr", "contact", 64) == 640
    assert gate_pool_budget("king", "tr", "cd", 64) == 1280 and gate_pool_budget("king", "va", "hp150", 16) == 600


# ---------------------------------------------------------------- ③ starts == rl.relay king pools
@cache
def _pool(pool: str, n: int = 1) -> dict[str, Any]:
    return collect_gate_pool("king", "tr", pool, n)


@cache
def _contact_pool() -> dict[str, Any]:
    return _pool("contact", 2)["contact"]


@pytest.mark.parametrize("pool", ["hp150", "assembly", "contact"])
@pytest.mark.slow
def test_king_contact_pools_match_rl_relay(tmp_path: Path, pool: str) -> None:
    from rl.relay import generate, load_pool

    mu, md, hp = GATE_POOL_FLAGS[pool]
    out = tmp_path / f"{pool}.jsonl"
    generate(output=out, size=1, seed_start=gate_pool_seed("king", "tr", pool), stage="medieval",
             policies="conquest", difficulty="king", target="siege_contact", min_units=mu, max_dist=md,
             max_known_hp=hp, max_seeds=gate_pool_budget("king", "tr", pool, 1))
    ref = load_pool(out, "medieval", "king")
    mine = _pool(pool)[pool]
    assert len(mine["snaps"]) == len(ref) == 1
    env = relay_env(difficulty="king")
    env.load_snapshot(dict(mine["snaps"][0]))
    h = env.state_hash()
    hit = siege_contact(env.world, mu, md, hp)
    assert hit is not None and hit["city_id"] == mine["cids"][0]
    env.load_snapshot(dict(ref.snaps[0]))
    assert env.state_hash() == h
    assert mine["spec"]["seed_start"] == gate_pool_seed("king", "tr", pool) == mine["stats"]["seed_start"]


@pytest.mark.slow
def test_king_countdown_pool_matches_rl_relay(tmp_path: Path) -> None:
    from rl.relay import generate, load_pool

    generate(output_prefix=tmp_path / "cd", size=1, seed_start=gate_pool_seed("king", "tr", "cd"), stage="medieval",
             policies="conquest", difficulty="king", target="capture_countdown", turns_before_capture="1,2,4,8",
             max_seeds=gate_pool_budget("king", "tr", "cd", 1))
    mine = _pool("cd")
    assert list(mine) == ["k1", "k2", "k4", "k8"]
    env = relay_env(difficulty="king")
    for k in (1, 2, 4, 8):
        ref = load_pool(tmp_path / f"cd_k{k}.jsonl", "medieval", "king")
        snap = mine[f"k{k}"]["snaps"][0]
        assert (snap["seed"], snap["turn"], snap["turns_before_capture"]) == \
            (ref.snaps[0]["seed"], ref.snaps[0]["turn"], k)
        env.load_snapshot(dict(snap))
        h = env.state_hash()
        env.load_snapshot(dict(ref.snaps[0]))
        assert env.state_hash() == h
        assert env.config["difficulty"] == "KING"


# ---------------------------------------------------------------- ④ rollouts: read only, SIL bytes, burst
def test_gate_start_state_is_read_only_and_consistent() -> None:
    p = _contact_pool()
    env = relay_env(difficulty="king")
    obs, _ = env.load_snapshot(dict(p["snaps"][0]))
    h = env.state_hash()
    st = gate_start_state(env.world, p["cids"][0])
    assert st is not None and env.state_hash() == h
    assert st["walls_standing"] == (st["wall_hp"] > 0) and st["walls_built"] == (st["wall_max_hp"] > 0)
    assert st["bombard_owned"] >= st["catapult_owned"]
    assert (st["ram_nearest"] is None) == (st["ram_owned"] == 0)
    assert set(obs) == set(OBS_SPEC) and set(env.get_observation()) == set(OBS_SPEC)


@pytest.mark.parametrize("layouts", ["legacy", "bundle"])
def test_gate_rollout_extends_relay_rollout_and_changes_nothing(layouts: str) -> None:
    p = _contact_pool()
    snap, cid = p["snaps"][0], p["cids"][0]
    frozen = dumps(snap)
    env = relay_env(layouts, difficulty="king")
    plain = relay_rollout(env, snap, countdown_policy("eps50", env, 2), cid, 12, cut=True)
    h_plain = env.state_hash()
    r = gate_rollout(env, snap, countdown_policy("eps50", env, 2), cid, 12, cut=True)
    assert env.state_hash() == h_plain and dumps(snap) == frozen
    assert r is not None and plain is not None
    assert {k: v for k, v in r.items() if k in plain} == plain
    assert r == gate_rollout(env, snap, countdown_policy("eps50", env, 2), cid, 12, cut=True)
    assert r["burst"] + r["sustained"] == int(r["won"])
    assert r["cut"]["units_match"] == r["cut"]["cities_match"] == r["decisions"]
    assert r["sil_front_cut"] == (r["sil_bytes"] > SIL_PENDING_BYTES // SIL_ENVS)


def test_sil_meter_charges_the_rl_sil_bytes() -> None:
    from rl.sil import OVERHEAD

    p = _contact_pool()
    env = relay_env("bundle", difficulty="king")
    obs, _ = env.load_snapshot(dict(p["snaps"][1]))
    names = np.dtype([(k, v.dtype, v.shape) for k, v in obs.items()]).names  # rl/sil.SILBuffer.layout order
    seen: list[Any] = []
    m = SilMeter(lambda o: (seen.append(o), 5)[1])
    assert m(obs) == 5 and seen[0] is obs and m.n == 1
    assert m.bytes == len(zlib.compress(b"".join(obs[k].tobytes() for k in names), 1)) + OVERHEAD


def test_countdown_wins_are_burst_or_sustained_by_elapsed_turns() -> None:
    cd = _pool("cd")
    env = relay_env(difficulty="king")
    for lab, k in (("k1", 1), ("k8", 8)):
        snap, cid = cd[lab]["snaps"][0], cd[lab]["cids"][0]
        base = countdown_rollout(env, snap, countdown_policy("conquest", env), cid, gate_stage_limit("king", lab))
        r = gate_rollout(env, snap, countdown_policy("conquest", env), cid, gate_stage_limit("king", lab))
        assert base is not None and r is not None and r["won"] == base["won"]
        if r["won"]:
            assert r["elapsed"] == r["fell_turn"]
            assert r["burst"] == (r["elapsed"] <= BURST_MAX_TURNS) and r["sustained"] == (not r["burst"])
        assert k == snap["turns_before_capture"]


# ---------------------------------------------------------------- ⑤ summary / ladder arithmetic, jobs, CLI
def _run(won: bool, dec: int, elapsed: int, *, standing: bool = True, sil: int = 100_000,
         end_wall: int | None = 0) -> dict[str, Any]:
    return {"won": won, "decisions": dec, "elapsed": elapsed, "fell_turn": elapsed if won else None,
            "burst": won and elapsed <= BURST_MAX_TURNS, "sustained": won and elapsed > BURST_MAX_TURNS,
            "true_hp_drop": None if won else 0, "public_hp_drop": None if won else 0,
            "end_total_hp": None if won else 200, "end_wall_hp": None if won else end_wall, "max_total_hp": 250,
            "max_true_drop": 0, "player_hits": 0, "first_adjacent_turn": 1, "dmg_per_turn": 0.0,
            "heal_per_turn": 0.0, "horizon_cut": False, "walls_standing": standing,
            "walls_down": won or (end_wall is not None and end_wall <= 0), "sil_bytes": sil,
            "sil_front_cut": sil > SIL_PENDING_BYTES // SIL_ENVS}


def _start(walls: bool, ram: int, bombard: int) -> dict[str, Any]:
    return {"turn": 40, "total_hp": 250, "max_total_hp": 250, "walls": walls, "wall_hp": 50 if walls else 0,
            "at_war": True, "known_hp": 250.0, "nearest_own_combat": 2, "own_units_total": 20,
            "own_combat_total": 18, "ai_combat_r3": 2, "under_siege": False, "city_rows": 6,
            "known_foreign_cities": 4, "own_cities": 2, "ai_combat_r2": 1, "ai_combat_total": 5,
            "walls_standing": walls, "walls_built": walls, "ram_owned": ram, "bombard_owned": bombard,
            "trebuchet_owned": 0, "ram_r3": ram, "bombard_r3": 0, "ram_nearest": 2 if ram else None,
            "bombard_nearest": 5 if bombard else None,
            **{f"{g}_r{rad}": 1 for g in ("melee", "ranged", "siege") for rad in (2, 3)}}


def test_summarize_gate_arithmetic() -> None:
    starts = [_start(True, 1, 0), _start(False, 0, 1)]
    runs = [_run(True, 40, 2), _run(True, 200, 9, sil=3_000_000), _run(False, 300, 22, end_wall=30),
            _run(False, 500, 22, standing=False), None]
    s = summarize_gate(starts, runs)
    ph, p = s["physics"], s["policy"]
    assert ph["walls_standing_rate"] == 0.5 and ph["ram_owned_rate"] == 0.5 and ph["bombard_owned_rate"] == 0.5
    assert ph["ram_nearest_median"] == 2 and ph["bombard_nearest_median"] == 5 and ph["wall_hp_standing_mean"] == 50
    assert p["runs"] == 4 and p["won"] == 2
    assert (p["burst_rate"], p["sustained_rate"], p["burst_share_of_wins"]) == (0.25, 0.25, 0.5)
    assert p["win_elapsed_median"] == 5.5 and p["win_decisions_p50"] == 120 and p["win_decisions_max"] == 200
    assert p["win_sil_front_cut_rate"] == 0.5  # 3.0 MB > 32 MB / 12
    per = (100_000 * 3 + 3_000_000) / (40 + 200 + 300 + 500)
    assert p["sil_bytes_per_decision"] == round(per, 1)
    assert p["sil_fit_decisions"] == int(SIL_PENDING_BYTES // SIL_ENVS // per)
    assert p["win_keep_ratio_median"] == pytest.approx((1.0 + 64 / 200) / 2)
    assert p["walls_standing_runs"] == 3 and p["walls_down_rate"] == round(2 / 3, 4)
    assert p["fail_walls_up_end_rate"] == 1.0 and p["walls_fallen_win_rate"] == 0.0


def _fake_res(rates: dict[str, tuple[int, int]], difficulty: str = "king") -> dict[str, Any]:
    def pol(won: int, runs: int) -> dict[str, Any]:
        return {"won": won, "runs": runs, "win_rate": round(won / runs, 4)}

    band = {lab: {"limit": gate_stage_limit(difficulty, lab),
                  "policies": {f"conquest@{gate_stage_limit(difficulty, lab)}/legacy": pol(*wr)}}
            for lab, wr in rates.items()}
    return {"difficulty": difficulty, "layouts": ["legacy"], "policies": ["conquest"], "tr": band}


def test_gate_cliff_finds_bottleneck_and_largest_drop() -> None:
    res = _fake_res({"k4": (60, 64), "k8": (50, 64), "hp150": (10, 64), "assembly": (8, 64), "contact": (3, 64)})
    c = gate_cliff(res)["tr/legacy/conquest"]
    by = {r["stage"]: r for r in c["rows"]}
    assert by["k8"]["headroom"] == round((50 / 64) / 0.47, 3)
    assert c["cliff"] == "hp150"  # k8 1.66x -> hp150 0.78x
    assert c["bottleneck"] == min(by, key=lambda k: by[k]["headroom"])
    assert 0 <= by["hp150"]["fisher_p_prev"] < 1e-6
    prince = _fake_res({"k4": (64, 64), "k8": (60, 64)}, "prince")
    rows = compare_difficulties(prince, res)["tr/conquest"]
    assert [r["stage"] for r in rows] == ["k4", "k8"] and rows[1]["delta"] == pytest.approx(50 / 64 - 60 / 64, abs=1e-4)


@cache
def _tiny(jobs: int) -> dict[str, Any]:
    return run_gate_anatomy(difficulty="king", n_tr=1, n_va=0, pools=("contact",), policies=("conquest", "eps50"),
                            layouts=("legacy", "bundle"), random_repeats=1, jobs=jobs)


def test_run_gate_anatomy_is_deterministic_and_jobs_independent() -> None:
    a = _tiny(1)
    assert json.dumps(a, sort_keys=True) == json.dumps(_tiny(2), sort_keys=True)
    c = a["tr"]["contact"]
    assert c["limit"] == 30 and c["physics"]["n"] == 1
    assert set(c["policies"]) == {f"{p}@30/{lay}" for p in ("conquest", "eps50") for lay in ("legacy", "bundle")}
    for p in c["policies"].values():
        assert p["cut"]["units_match_rate"] == p["cut"]["cities_match_rate"] == 1.0
    assert forbidden_keys_in({k: v for k, v in a.items() if k != "cliff"}) == []
    md = format_gate_tables(a)
    assert "`contact` conquest@30/legacy" in md and "통과선 대비 여유" in md


def test_extra_limits_add_deadlines_without_moving_the_gate_one() -> None:
    assert parse_extra_limits("assembly:30,38; contact:38") == {"assembly": [30, 38], "contact": [38]}
    assert parse_extra_limits(None) == {}
    res = run_gate_anatomy(difficulty="king", n_tr=1, n_va=0, pools=("contact",), policies=("conquest",),
                           layouts=("legacy",), random_repeats=1, extra_limits={"contact": [30, 12]})
    c = res["tr"]["contact"]
    assert c["limit"] == 30 and set(c["policies"]) == {"conquest@30/legacy", "conquest@12/legacy"}
    base = _tiny(1)["tr"]["contact"]["policies"]["conquest@30/legacy"]
    assert c["policies"]["conquest@30/legacy"] == base
    short = c["policies"]["conquest@12/legacy"]
    assert short["won"] <= base["won"]
    assert [r["stage"] for r in res["cliff"]["tr/legacy/conquest"]["rows"]] == ["contact"]


def test_gate_anatomy_cli_smoke(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "gate.json"
    assert siege_anatomy.main(["--gate-anatomy", "--difficulty", "king", "--gate-n-tr", "1", "--gate-n-va", "0",
                               "--gate-pools", "contact", "--gate-policies", "conquest,eps50",
                               "--gate-repeats", "1", "--json", str(out)]) == 0
    assert "### king · tr" in capsys.readouterr().out
    assert json.loads(out.read_text()) == json.loads(json.dumps(_tiny(1)))
    with pytest.raises(SystemExit):
        siege_anatomy.main(["--gate-anatomy", "--difficulty", "king", "--gate-pools", "hp75"])
    with pytest.raises(SystemExit):
        siege_anatomy.main(["--gate-anatomy", "--difficulty", "deity"])


# ---------------------------------------------------------------- invariants: rules / fingerprints untouched
@pytest.mark.slow
def test_default_and_legacy_fingerprints_unchanged(deity_fp: DeityFingerprints) -> None:
    from tests.sim.test_s16_medieval_walls_v035 import DEITY_FINGERPRINTS
    from tests.sim.test_s33_v04_default_bundle import DEFAULT_FINGERPRINTS

    _n, want = DEITY_FINGERPRINTS["ancient"]
    assert deity_fp.legacy("ancient")[0] == want
    assert deity_fp.bundle("ancient") == DEFAULT_FINGERPRINTS["ancient"]
