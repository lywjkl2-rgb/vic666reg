"""S35: read-only tactical geometry audit and the Gate-H (king) ``assembly`` failure decomposition in
``sim/siege_anatomy.py``.

① Hooks change nothing: ``TacticalGeometry`` and ``AssemblyLedger`` leave the per-step ``state_hash`` trajectory and
   the relay result identical, uninstall cleanly and draw no random numbers.
② ``conquest`` on a prince ``k8`` start fills ``capture_cap_rate`` / ``melee_adj_cap_rate`` / ``march_by_dist``;
   counters follow the H39 definitions on hand-built states (capture, melee next to a capital, march bands,
   ping-pong, a1..a6 histogram) and accept any ``policy_fn``.
③ Failure causes: every failed run gets exactly one ``FAIL_CAUSES`` entry; the what-if arms only touch the probe.
④ Rules, reward, mask and the deity 90/90 fingerprints (legacy 60 + v0.4 default bundle 3) are untouched; byte
   digests normalise CRLF (Windows).
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from functools import cache
from pathlib import Path
from typing import Any

import pytest

from sim import siege_anatomy
from sim.env import A_FORTIFY, A_MOVE, A_PASS, PH_UNIT
from sim.hexgrid import DIRS, dist
from sim.replay_inspector import forbidden_keys_in
from sim.siege_anatomy import (
    FAIL_CAUSES,
    MARCH_BANDS,
    WHAT_IF_ARMS,
    AssemblyLedger,
    TacticalGeometry,
    assembly_failure_rollout,
    collect_gate_pool,
    countdown_policy,
    format_failure_table,
    format_tactics_table,
    known_capital_target,
    ram_ring_slots,
    relay_env,
    relay_rollout,
    run_assembly_failures,
    run_tactical_geometry,
    summarize_failures,
    summarize_tactics,
    tactical_episode,
    tactical_rollout,
)
from sim.snapshot_pool import dumps
from sim.world import PLAYER
from tests.sim.deity_fp import DeityFingerprints


def _sha(b: bytes) -> str:
    """Byte digest with Windows CRLF normalised to LF (H38 / S34 pattern)."""
    return hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()[:24]


@cache
def _prince_k8() -> dict[str, Any]:
    return collect_gate_pool("prince", "tr", "cd", 2)["k8"]


@cache
def _king_assembly() -> dict[str, Any]:
    return collect_gate_pool("king", "tr", "assembly", 2)["assembly"]


def _hash_trace(env: Any, snap: Any, cid: int, wrap: str, limit: int, policy: str = "conquest") -> list[str]:
    pol = countdown_policy(policy, env, 1)
    fn: Any = pol
    if wrap == "tactics":
        fn = TacticalGeometry(env, pol)
    elif wrap == "ledger":
        fn = AssemblyLedger(env, pol, cid)
    hs: list[str] = []

    def step(obs: Any) -> int:
        hs.append(env.state_hash())
        return int(fn(obs))

    try:
        relay_rollout(env, snap, step, cid, limit)
    finally:
        if wrap == "ledger":
            fn.uninstall()
    hs.append(env.state_hash())
    return hs


# ---------------------------------------------------------------- ① hooks change nothing
@pytest.mark.parametrize(("difficulty", "policy"), [("prince", "conquest"), ("king", "eps50")])
def test_tactical_and_ledger_hooks_keep_the_state_hash_trajectory(difficulty: str, policy: str) -> None:
    pool = _prince_k8() if difficulty == "prince" else _king_assembly()
    snap, cid = pool["snaps"][0], pool["cids"][0]
    frozen = dumps(snap)
    env = relay_env(difficulty=difficulty)
    limit = 16 if difficulty == "prince" else 22
    plain = _hash_trace(env, snap, cid, "none", limit, policy)
    assert len(plain) > 10
    assert _hash_trace(env, snap, cid, "tactics", limit, policy) == plain
    assert _hash_trace(env, snap, cid, "ledger", limit, policy) == plain
    assert dumps(snap) == frozen
    w = env.world
    assert w._ai_cls_walls is (difficulty == "king")  # restored after any what-if
    assert not {"_melee_city", "_melee_unit", "ranged_attack", "_strike", "_kill", "_city_turn", "siege_breach",
                "_damage_city", "_heal_city"} & set(w.__dict__)


def test_rollout_wrappers_extend_relay_rollout() -> None:
    pool = _king_assembly()
    snap, cid = pool["snaps"][1], pool["cids"][1]
    env = relay_env(difficulty="king")
    plain = relay_rollout(env, snap, countdown_policy("conquest", env, 0), cid, 22)
    h = env.state_hash()
    t = tactical_rollout(env, snap, countdown_policy("conquest", env, 0), cid, 22)
    assert env.state_hash() == h
    f = assembly_failure_rollout(env, snap, countdown_policy("conquest", env, 0), cid, 22)
    assert env.state_hash() == h
    assert plain is not None and t is not None and f is not None
    assert {k: v for k, v in t.items() if k in plain} == plain
    assert {k: v for k, v in f.items() if k in plain} == plain
    assert f == assembly_failure_rollout(env, snap, countdown_policy("conquest", env, 0), cid, 22)  # deterministic
    assert forbidden_keys_in(f) == [] and forbidden_keys_in(t) == []


# ---------------------------------------------------------------- ② tactical geometry
def test_conquest_prince_k8_fills_the_h39_metrics() -> None:
    res = run_tactical_geometry(_prince_k8(), "k8", difficulty="prince", policies=("conquest",))
    assert res["limit"] == 16 and res["starts"] == 2
    p = res["policies"]["conquest"]
    assert p["runs"] == 2 and p["decisions"] > 0
    assert p["melee_adj_opp"] > 0 and p["melee_adj_cap_rate"] is not None
    assert 0.0 <= p["melee_adj_cap_rate"] <= 1.0
    assert sum(v or 0.0 for v in p["melee_adj"].values()) == pytest.approx(1.0, abs=1e-3)
    # MK_CAPTURE_CITY needs a city already at 0 HP when the unit decides (a melee hit that zeroes it captures in
    # the same action), so the chance is rare: the rate is undefined (None) without one, never a fake 0.
    assert (p["capture_opp"] == 0) == (p["capture_cap_rate"] is None)
    assert p["ranged_opp"] > 0 and p["ranged_atk_rate"] is not None
    mb = p["march_by_dist"]
    assert set(mb) == {b for b, _l, _h in MARCH_BANDS} | {"all"}
    assert mb["all"]["n"] == sum(mb[b]["n"] for b, _l, _h in MARCH_BANDS) > 0
    for b in mb.values():
        if b["n"]:
            assert b["closer_of_moves"] is None or b["CLOSER"] <= b["closer_of_moves"] <= 1.0
            assert sum(b[k] for k in ("CLOSER", "SAME", "FARTHER", "ATTACK", "PASS", "FORT", "OTHER")) == \
                pytest.approx(1.0, abs=1e-3)
    assert sum(p["dir_hist"].values()) == pytest.approx(1.0, abs=1e-3)
    assert p["pingpong_rate"] is not None and 0.0 <= p["pingpong_rate"] <= 1.0
    assert forbidden_keys_in(res) == []
    md = format_tactics_table({"tr": res})
    assert "| tr conquest |" in md and "pingpong" in md


def test_any_policy_fn_and_seed_list_mode() -> None:
    calls = Counter()

    def factory(env: Any, rep: int) -> Any:
        inner = countdown_policy("conquest", env, rep)

        def act(obs: Any) -> int:
            calls["n"] += 1
            return int(inner(obs))

        return act

    res = run_tactical_geometry(_prince_k8(), "k8", difficulty="prince", policies=(), extra={"mine": factory})
    ref = run_tactical_geometry(_prince_k8(), "k8", difficulty="prince", policies=("conquest",))
    assert calls["n"] > 0
    assert res["policies"]["mine"] == ref["policies"]["conquest"]  # same play, same counters
    env = relay_env(difficulty="prince")
    ep = tactical_episode(env, 3, countdown_policy("conquest", env, 0))
    assert ep["seed"] == 3 and summarize_tactics(ep["tactics"])["decisions"] > 0


class _Stub:
    """Fixed-action policy that also exposes the env state the grader sees."""

    def __init__(self, a: int) -> None:
        self.a = a

    def __call__(self, obs: Any) -> int:
        return self.a


def _unit_decision(env: Any) -> tuple[Any, Any]:
    """Step the conquest line until the active decision is a player combat unit with a legal move."""
    pol = countdown_policy("conquest", env, 0)
    obs, _ = env.reset(seed=11)
    for _ in range(4000):
        w = env.world
        if env.phase == PH_UNIT and env.active_unit in w.units and w.is_combat(w.units[env.active_unit]["type"]) \
                and obs["action_mask"][A_MOVE:A_MOVE + 6].any():
            return obs, w.units[env.active_unit]
        obs, *_ = env.step(int(pol(obs)))
    raise AssertionError("no unit decision found")


def test_counters_follow_the_h39_definitions() -> None:
    env = relay_env(difficulty="prince")
    obs, u = _unit_decision(env)
    d = int(next(i for i in range(6) if obs["action_mask"][A_MOVE + i]))
    tg = TacticalGeometry(env, _Stub(A_MOVE + d))
    st = tg.grade(obs)
    assert st is not None and st["uid"] == u["id"] and d in st["kinds"]
    h = env.state_hash()
    assert tg(obs) == A_MOVE + d and env.state_hash() == h  # grading + recording only
    assert tg.c["decisions"] == 1 and tg.c[f"dir:a{d + 1}"] == 1 and tg.c["dir_n"] == 1
    # synthetic march bands and the ping-pong trail (record() only reads the graded state)
    r, c = st["pos"]
    tgt = (999, r, c + 6)  # 6 hexes east -> band 4..8
    tg2 = TacticalGeometry(env, _Stub(A_PASS))
    east = DIRS.index((0, 1))
    west = DIRS.index((0, -1))
    kinds = {east: 1, west: 1}
    tg2.record({"uid": 7, "pos": (r, c), "kinds": kinds, "cities": {}, "target": tgt, "ranged": False}, A_MOVE + east)
    tg2.record({"uid": 7, "pos": (r, c + 1), "kinds": kinds, "cities": {}, "target": tgt, "ranged": False},
               A_MOVE + west)
    tg2.record({"uid": 7, "pos": (r, c), "kinds": kinds, "cities": {}, "target": tgt, "ranged": True}, A_PASS)
    tg2.record({"uid": 7, "pos": (r, c), "kinds": kinds, "cities": {}, "target": tgt, "ranged": False}, A_FORTIFY)
    s = summarize_tactics(tg2.c)
    m = s["march_by_dist"]["4..8"]
    assert m["n"] == 4 and (m["CLOSER"], m["FARTHER"], m["PASS"], m["FORT"]) == (0.25, 0.25, 0.25, 0.25)
    assert m["closer_of_moves"] == 0.5
    assert s["pingpong_moves"] == 1 and s["pingpong_rate"] == 1.0  # c -> c+1 -> c
    assert s["ranged_opp"] == 1 and s["ranged_atk_rate"] == 0.0
    assert s["dir_hist"][f"a{east + 1}"] == s["dir_hist"][f"a{west + 1}"] == 0.5
    assert s["capture_cap_rate"] is None and s["melee_adj_cap_rate"] is None  # no chance -> undefined, not 0


def test_known_capital_target_uses_public_memory_only() -> None:
    env = relay_env(difficulty="prince")
    env.load_snapshot(dict(_prince_k8()["snaps"][0]))
    w = env.world
    u = next(x for x in w.units_of(PLAYER).values() if w.is_combat(x["type"]))
    t = known_capital_target(w, u["r"], u["c"])
    assert t is not None and t[0] in w.known_cities
    kc = w.known_cities[t[0]]
    assert (kc["r"], kc["c"]) == (t[1], t[2]) and kc["capital"] and 1 <= kc["owner"] < w.n_major
    saved = dict(w.known_cities)
    w.known_cities.clear()
    assert known_capital_target(w, u["r"], u["c"]) is None  # an unseen capital is never a target
    w.known_cities.update(saved)


# ---------------------------------------------------------------- ③ failure causes / what-if probes
def test_failure_decomposition_assigns_one_cause_per_failure() -> None:
    res = run_assembly_failures(_king_assembly(), policies=("conquest", "eps50"), what_ifs=WHAT_IF_ARMS,
                                random_repeats=1, keep_runs=True)
    assert res["limit"] == 22 and res["starts"] == 2
    assert set(res["arms"]) == {f"{p}/{w}" for p in ("conquest", "eps50") for w in WHAT_IF_ARMS}
    for arm, s in res["arms"].items():
        runs = [r for r in res["runs"][arm] if r is not None]
        fails = [r for r in runs if not r["won"]]
        assert s["fails"] == len(fails) and sum(s["causes"].values()) == len(fails)
        assert all(r["cause"] in FAIL_CAUSES for r in fails) and all(r["cause"] is None for r in runs if r["won"])
        assert sum(sum(v.values()) for v in s["cause_by_end"].values()) == len(fails)
        for r in fails:
            if r["cause"].startswith(("1", "2")):
                assert r["walls_up_end"]
            else:
                assert not r["walls_up_end"]
    nw = [r for r in res["runs"]["conquest/no_walls"] if r is not None]
    assert all(r["hits"]["melee_walls"] == r["hits"]["melee_ram"] == 0 for r in nw)  # no wall pool to hit
    assert all(not r["walls_up_end"] for r in nw)
    assert forbidden_keys_in(res) == []
    md = format_failure_table({"tr": res})
    assert "conquest/none" in md and "80턴 지평" in md


def test_what_if_arms_do_not_leak_into_real_rollouts() -> None:
    pool = _king_assembly()
    snap, cid = pool["snaps"][0], pool["cids"][0]
    env = relay_env(difficulty="king")
    base = assembly_failure_rollout(env, snap, countdown_policy("conquest", env, 0), cid, 22)
    for arm in WHAT_IF_ARMS[1:]:
        assembly_failure_rollout(env, snap, countdown_policy("conquest", env, 0), cid, 22, what_if=arm)
        assert assembly_failure_rollout(env, snap, countdown_policy("conquest", env, 0), cid, 22) == base
        assert env.world._ai_cls_walls is True and "_ai_cls_walls" in vars(env.world)
    with pytest.raises(ValueError):
        AssemblyLedger(env, countdown_policy("conquest", env, 0), cid, "walls300")


def test_ram_ring_slots_and_summary_arithmetic() -> None:
    env = relay_env(difficulty="king")
    env.load_snapshot(dict(_king_assembly()["snaps"][0]))
    w = env.world
    city = w.cities[_king_assembly()["cids"][0]]
    h = env.state_hash()
    n = ram_ring_slots(w, city)
    assert 0 <= n <= 6 and env.state_hash() == h
    fake = [{"won": True, "cause": None, "horizon_cut": False, "deadline_reached": False, "ledger": {}, "hits": {},
             "hit_wall_dmg": {}, "hit_city_dmg": {}, "losses_by_cause": {}, "losses_by_group": {}},
            {"won": False, "cause": "2b_ram_never_adjacent", "horizon_cut": True, "deadline_reached": False,
             "walls_up_end": True, "support_units": 1, "support_lost": 0, "breach_turns": 0, "ram_nearest_min": 4,
             "ram_slots_zero_turns": 1, "turns_seen": 4, "losses": 3, "melee_lost_r3": 2, "lost_to_target_strike": 1,
             "sieged_turn_starts": 0, "dmg_per_turn": 5.0, "heal_per_turn": 4.0, "min_total_hp": 250,
             "ledger": {"ram_dec_far": 10, "ram_dec_closer_open": 4, "ram_dec_closer_taken": 4,
                        "ram_block:friendly_full": 6},
             "hits": {"melee_walls": 4}, "hit_wall_dmg": {"melee_walls": 20}, "hit_city_dmg": {},
             "losses_by_cause": {"city_strike": 1}, "losses_by_group": {"melee": 3}}]
    s = summarize_failures(fake)
    assert (s["runs"], s["won"], s["fails"], s["win_rate"]) == (2, 1, 1, 0.5)
    assert s["causes"]["2b_ram_never_adjacent"] == 1 and s["cause_by_end"]["horizon"]["2b_ram_never_adjacent"] == 1
    assert s["horizon_share_of_fails"] == 1.0 and s["wall_dmg_per_hit"]["melee_walls"] == 5.0
    assert s["ram_closer_open_rate"] == 0.4 and s["ram_block_share"]["friendly_full"] == 1.0


def test_tactical_cli_smoke(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "tac.json"
    assert siege_anatomy.main(["--tactical-geometry", "--difficulty", "king", "--tactics-stage", "assembly",
                               "--gate-n-tr", "2", "--gate-n-va", "0", "--gate-policies", "conquest",
                               "--assembly-failures", "--what-ifs", "none,no_walls", "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "| tr conquest |" in text and "conquest/no_walls" in text
    data = json.loads(out.read_text(encoding="utf-8"))
    ref = run_tactical_geometry(_king_assembly(), "assembly", difficulty="king", policies=("conquest",))
    assert data["tr"]["policies"] == json.loads(json.dumps(ref["policies"]))
    lf = out.read_bytes().replace(b"\r\n", b"\n")  # Windows write_text already wrote CRLF
    assert _sha(lf) == _sha(lf.replace(b"\n", b"\r\n"))  # CRLF-safe digest
    with pytest.raises(SystemExit):
        siege_anatomy.main(["--tactical-geometry", "--tactics-stage", "hp75"])
    with pytest.raises(SystemExit):
        siege_anatomy.main(["--tactical-geometry", "--difficulty", "deity"])


# ---------------------------------------------------------------- ④ rules / fingerprints untouched
@pytest.mark.parametrize("stage", ["ancient", "classical", "medieval"])
@pytest.mark.slow
def test_deity_fingerprints_legacy_and_default_bundle_unchanged(stage: str, deity_fp: DeityFingerprints) -> None:
    from tests.sim.test_s16_medieval_walls_v035 import DEITY_FINGERPRINTS
    from tests.sim.test_s33_v04_default_bundle import DEFAULT_FINGERPRINTS

    n, want = DEITY_FINGERPRINTS[stage]
    digest, out = deity_fp.legacy(stage)
    assert len(out) == 2 * n and digest == want  # legacy: 2 policies x n seeds
    assert deity_fp.bundle(stage) == DEFAULT_FINGERPRINTS[stage]  # v0.4 default bundle


def test_siege_rules_constants_are_the_contract_values() -> None:
    """The L2 audit (S35 §1) reads these values; S35 changes none of them."""
    env = relay_env(difficulty="king")
    env.reset(seed=0)
    w = env.world
    cc = w.C["city"]
    wd = cc["wall_damage"]
    assert (cc["walls_hp"], cc["medieval_walls_hp"], cc["heal_per_turn"], cc["wall_repair_cooldown_turns"]) == \
        (100, 200, 20, 3)
    assert (wd["melee"], wd["ranged"], wd["melee_with_ram"], wd["ram_radius"], wd["bombard"]) == \
        (0.15, 0.5, 1.0, 1, 1.0)
    assert (wd["rams_work_on_wall_level"], wd["siege_tower_works_on_wall_level"]) == (1, 2)
    assert (wd["siege_tower_city_share"], wd["siege_tower_wall_share"], wd["bombard_vs_units_penalty"]) == \
        (0.85, 0.15, 17)
    assert (cc["strike_range"], cc["strike_needs_walls"]) == (2, True)
    assert dict(w.C["heal"]) == {"enemy": 10, "neutral": 10, "friendly": 15, "city": 20}
    assert w.diff["ai_classical_capital_walls"] is True and w.diff["ai_medieval_capital_walls"] is False
    assert dist(0, 0, 1, -1) == 1  # axial hex distance used by ram adjacency


def test_wall_damage_and_repair_follow_the_contract() -> None:
    """Code-vs-contract check behind the S35 L2 table (throwaway world; the rules themselves are unchanged)."""
    env = relay_env(difficulty="king")
    env.reset(seed=0)
    w = env.world
    city = next(ct for ct in w.cities.values() if 1 <= ct["owner"] < w.n_major and ct["capital"])
    w._add_walls(city)
    assert (city["walls_hp"], city["wall_hp"], w.city_max_hp(city), w.wall_level(city)) == (100, 100, 200, 1)

    def hit(dmg: float, *, ranged: bool = False, bombard: bool = False) -> tuple[int, int]:
        city["wall_hp"], city["hp"] = 100, 200
        w._damage_city(city, dmg, PLAYER, ranged=ranged, bombard=bombard)
        return 100 - city["wall_hp"], 200 - city["hp"]

    assert not w.siege_breach(PLAYER, city)
    assert hit(40.0) == (6, 0)  # melee x0.15 on the wall pool, nothing spills into the city
    assert hit(40.0, ranged=True) == (20, 0)  # ranged x0.5
    assert hit(40.0, ranged=True, bombard=True) == (40, 0)  # bombard x1.0
    w.siege_breach = lambda owner, ct: True  # type: ignore[method-assign]  # an adjacent ram (probe only)
    try:
        assert hit(40.0) == (40, 0)  # ram breach: full melee damage to the walls
    finally:
        del w.siege_breach
    city["wall_hp"], city["hp"] = 0, 200
    w._damage_city(city, 40.0, PLAYER, ranged=False)
    assert city["hp"] == 160  # walls down: melee hits the city HP
    # repair: city HP first, walls only after 3 undamaged turns
    city["wall_hp"], city["hp"] = 50, 150
    city["last_damaged_turn"] = w.turn
    w._heal_city(city)
    assert (city["hp"], city["wall_hp"]) == (170, 50) or w.under_siege(city)
    city["hp"] = 200
    city["last_damaged_turn"] = w.turn - 3
    w._heal_city(city)
    assert city["wall_hp"] == 70
