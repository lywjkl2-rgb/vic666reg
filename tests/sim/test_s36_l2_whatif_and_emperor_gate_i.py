"""S36: read-only R18 / R16 L2 counterfactuals and the Gate-I (emperor) ladder in ``sim/siege_anatomy.py``.

① R18 (``enemy_heal_5``) / R16 (``no_siege_wall_repair``) / both (``l2_v05_bundle``) hooks change the rule only on the
   probe world: the ``none`` arm keeps the per-step ``state_hash`` trajectory, every arm uninstalls cleanly (no
   instance attribute left, ``w.C`` back to the shared v0.4 constants), a later plain replay is identical and the
   snapshot is not mutated. The arms do change the two rules on a hand-built state.
② ``GATE_LADDERS["emperor"]`` equals ``rl/run_gate.gate_i`` (tag, seed bands, per-band pools, flags, budgets, five
   stages); the probe stages never decide the bottleneck / cliff.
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
    FAIL_CAUSES,
    GATE_LADDERS,
    GATE_POOL_FLAGS,
    L2_ARMS,
    L2_COUNT_KEYS,
    L2_ENEMY_HEAL,
    L2_WHAT_IFS,
    WHAT_IF_ARMS,
    AssemblyLedger,
    L2Probe,
    L2RuleHooks,
    assembly_failure_rollout,
    collect_gate_pool,
    countdown_policy,
    format_gate_tables,
    format_l2_tables,
    gate_cliff,
    gate_pool_budget,
    gate_pool_seed,
    gate_pool_stride,
    gate_stage_limit,
    gate_stages,
    gate_thresholds,
    is_probe_stage,
    l2_episode,
    l2_relay_rollout,
    pool_seed_ranges,
    relay_env,
    relay_rollout,
    run_l2_whatif,
    summarize_l2_arm,
)
from sim.snapshot_pool import dumps
from sim.world import PLAYER
from tests.sim.deity_fp import DeityFingerprints

HOOK_NAMES = {"_units_heal_reset", "_heal_city", "wall_repair_ready"}


def _sha(b: bytes) -> str:
    """Byte digest with Windows CRLF normalised to LF (H38 / S34 pattern)."""
    return hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()[:24]


@cache
def _king_assembly() -> dict[str, Any]:
    return collect_gate_pool("king", "tr", "assembly", 2)["assembly"]


def _trace(env: Any, snap: Any, cid: int, limit: int, arm: str | None, policy: str = "conquest") -> list[str]:
    """Per-step state_hash of one relay episode; ``arm`` None = plain, else under ``L2Probe(arm)``."""
    pol = countdown_policy(policy, env, 1)
    fn: Any = pol if arm is None else L2Probe(env, pol, arm)
    hs: list[str] = []

    def step(obs: Any) -> int:
        hs.append(env.state_hash())
        return int(fn(obs))

    try:
        relay_rollout(env, snap, step, cid, limit)
    finally:
        if arm is not None:
            fn.uninstall()
    hs.append(env.state_hash())
    return hs


def _clean(w: Any) -> None:
    assert not HOOK_NAMES & set(w.__dict__)
    assert w.C is w.r.const and w.r.const["heal"]["enemy"] == 10


# ---------------------------------------------------------------- ① R18 / R16 hooks: no leak
@pytest.mark.parametrize("policy", ["conquest", "eps50"])
@pytest.mark.slow
def test_none_arm_keeps_the_state_hash_trajectory_and_arms_do_not_leak(policy: str) -> None:
    pool = _king_assembly()
    snap, cid = pool["snaps"][0], pool["cids"][0]
    frozen = dumps(snap)
    env = relay_env(difficulty="king")
    plain = _trace(env, snap, cid, 22, None, policy)
    assert len(plain) > 10
    assert _trace(env, snap, cid, 22, "none", policy) == plain  # counting hooks are read only
    _clean(env.world)
    for arm in L2_WHAT_IFS:
        _trace(env, snap, cid, 22, arm, policy)
        _clean(env.world)
        assert _trace(env, snap, cid, 22, None, policy) == plain  # nothing leaks into a later real rollout
    assert dumps(snap) == frozen


def test_ledger_l2_arms_uninstall_and_report_exposure() -> None:
    pool = _king_assembly()
    snap, cid = pool["snaps"][1], pool["cids"][1]
    env = relay_env(difficulty="king")
    plain = relay_rollout(env, snap, countdown_policy("conquest", env, 0), cid, 22)
    h = env.state_hash()
    base = assembly_failure_rollout(env, snap, countdown_policy("conquest", env, 0), cid, 22)
    assert env.state_hash() == h and base["won"] == plain["won"]
    assert set(base["l2"]) == set(L2_COUNT_KEYS)
    for arm in L2_WHAT_IFS:
        r = l2_relay_rollout(env, snap, countdown_policy("conquest", env, 0), cid, 22, arm)
        assert r is not None and r["what_if"] == arm and isinstance(r["survived"], bool)
        assert r["cause"] is None if r["won"] else r["cause"] in FAIL_CAUSES
        _clean(env.world)
        assert not {"_melee_city", "_melee_unit", "ranged_attack", "_strike", "_kill", "_city_turn"} & \
            set(env.world.__dict__)
    assert relay_rollout(env, snap, countdown_policy("conquest", env, 0), cid, 22) == plain
    assert env.state_hash() == h
    with pytest.raises(ValueError):
        AssemblyLedger(env, countdown_policy("conquest", env, 0), cid, "heal_0")
    assert set(WHAT_IF_ARMS) & set(L2_WHAT_IFS) == set()  # S35 arms unchanged


def test_deity_episode_none_arm_equals_plain_and_arms_restore() -> None:
    from sim.replay_inspector import builtin_policy

    env = relay_env(difficulty="deity")
    pol = builtin_policy("conquest", 3)
    obs, info = env.reset(seed=3)
    done = False
    while not done:
        obs, _r, term, trunc, info = env.step(int(pol(obs)))
        done = bool(term or trunc)
    h, m = env.state_hash(), info["episode_metrics"]
    r = l2_episode(env, 3, "conquest", "none")
    assert env.state_hash() == h
    assert (r["won"], r["survived"], r["losses"]) == (m["captured_ai_capitals"] >= 1, m["survived"], m["units_lost"])
    assert r["l2"]["enemy_heal_events:player"] > 0  # the R18 case does occur on deity
    for arm in L2_WHAT_IFS:
        l2_episode(env, 3, "conquest", arm)
        _clean(env.world)
    assert l2_episode(env, 3, "conquest", "none") == r and env.state_hash() == h


def test_arms_change_exactly_the_two_rules_on_a_hand_built_state() -> None:
    env = relay_env(difficulty="king")
    env.reset(seed=0)
    w = env.world
    u = next(x for x in w.units_of(PLAYER).values() if w.is_combat(x["type"]))
    foreign = next((r, c) for r in range(w.grid.rows) for c in range(w.grid.cols)
                   if w.grid.onmap[r, c] and int(w.tile_owner[r, c]) not in (-1, PLAYER) and w.city_at[r, c] < 0)

    def healed(arm: str) -> int:
        hooks = L2RuleHooks(arm)
        hooks.install(w)
        try:
            u["r"], u["c"], u["hp"], u["acted"] = foreign[0], foreign[1], 50, False
            w._units_heal_reset(PLAYER)
            assert hooks.counts()["enemy_heal_events:player"] >= 1
            assert hooks.counts()["enemy_heal_hp_at_stake:player"] >= 5
            return int(u["hp"]) - 50
        finally:
            hooks.uninstall()

    assert healed("none") == 10 and healed("no_siege_wall_repair") == 10
    assert healed("enemy_heal_5") == L2_ENEMY_HEAL == healed("l2_v05_bundle") == 5
    _clean(w)

    # R16: a medieval walled AI capital, repair due (3 undamaged turns) and Under Siege (forced on the instance)
    city = next(ct for ct in w.cities.values() if 1 <= ct["owner"] < w.n_major and ct["capital"])
    w._add_walls(city)

    def repaired(arm: str, sieged: bool) -> int:
        hooks = L2RuleHooks(arm)
        hooks.install(w)
        w.under_siege = lambda ct: sieged  # type: ignore[method-assign]  # test-only state
        try:
            city["wall_hp"], city["hp"] = 50, w.city_max_hp(city)
            city["last_damaged_turn"] = w.turn - 3
            w._heal_city(city)
            c = hooks.counts()
            assert c["wall_repair_due:other"] == 1 and c["wall_repair_sieged:other"] == int(sieged)
            return int(city["wall_hp"]) - 50
        finally:
            del w.under_siege
            hooks.uninstall()

    assert repaired("none", True) == 20 and repaired("enemy_heal_5", True) == 20  # v0.4: sieged walls repair
    assert repaired("no_siege_wall_repair", True) == 0 == repaired("l2_v05_bundle", True)  # R16 candidate
    assert repaired("no_siege_wall_repair", False) == 20  # not besieged: the 3-turn rule alone
    _clean(w)
    hooks = L2RuleHooks("none")
    hooks.install(w)
    with pytest.raises(RuntimeError):
        hooks.install(w)
    hooks.uninstall()
    with pytest.raises(ValueError):
        L2RuleHooks("heal_0")


def test_summarize_l2_arm_arithmetic_and_flips() -> None:
    z = dict.fromkeys(L2_COUNT_KEYS, 0)
    base = [{"won": True, "survived": True, "losses": 2, "l2": z}, {"won": False, "survived": False, "losses": 4,
                                                                    "l2": z}, None]
    arm = [{"won": False, "survived": True, "losses": 3, "l2": {**z, "enemy_heal_events:player": 2}},
           {"won": False, "survived": False, "losses": 5, "l2": z}, None]
    s = summarize_l2_arm(arm, base)
    assert (s["runs"], s["won"], s["win_rate"], s["delta"], s["gained"], s["lost"]) == (2, 0, 0.0, -0.5, 0, 1)
    assert s["losses_mean"] == 4.0 and s["losses_delta"] == 1.0 and s["survival_delta"] == 0.0
    assert s["exposure"]["enemy_heal_events:player"] == 2 and s["exposure_per_run"]["enemy_heal_events:player"] == 1
    assert s["fisher_p"] == 1.0
    assert "delta" not in summarize_l2_arm(base)


@pytest.mark.slow
def test_run_l2_whatif_is_deterministic_and_jobs_independent() -> None:
    kw: dict[str, Any] = {"scenarios": ("king_assembly", "deity_t80"), "n_tr": 1, "n_va": 0,
                          "relay_policies": ("conquest",), "deity_policies": ("conquest",), "deity_seeds": [0]}
    a = run_l2_whatif(**kw)
    b = run_l2_whatif(**kw, jobs=2)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert set(a["king_assembly"]["tr"]["arms"]) == {f"conquest/{x}" for x in L2_ARMS}
    assert set(a["deity_t80"]["all"]["arms"]) == {f"conquest/{x}" for x in L2_ARMS}
    assert "fisher_p" in a["king_assembly"]["tr"]["arms"]["conquest/l2_v05_bundle"]
    assert "| king_assembly tr | conquest/none |" in format_l2_tables(a)
    with pytest.raises(ValueError):
        run_l2_whatif(arms=("enemy_heal_5",), scenarios=())


# ---------------------------------------------------------------- ② Gate-I (emperor) ladder == rl/run_gate.gate_i
def _arg(args: list[str], key: str) -> str | None:
    return args[args.index(key) + 1] if key in args else None


@pytest.mark.parametrize(("n_tr", "n_va"), [(32, 16), (64, 32), (128, 32)])
def test_emperor_ladder_matches_rl_run_gate_gate_i(n_tr: int, n_va: int) -> None:
    from rl import run_gate

    lad = GATE_LADDERS["emperor"]
    assert (lad["gate"], lad["tag"], lad["seeds"]) == ("gate_i", "i22", {"tr": 6_100_000, "va": 6_200_000})
    steps = run_gate.gate_i(train_size=n_tr, val_size=n_va)
    tag = run_gate.size_tag(lad["tag"], n_tr, n_va)
    ppo = [s for s in steps if s["module"] == "ppo"]
    assert [s["name"] for s in ppo] == [f"{tag}_{lab}" for lab, _, _ in lad["stages"]]
    assert [lab for lab, _, _ in lad["stages"]] == ["k1", "k2", "k4", "k8", "hp150"]
    for s, (lab, lim, thr) in zip(ppo, lad["stages"]):
        assert int(_arg(s["args"], "--relay-max-turns")) == lim == gate_stage_limit("emperor", lab)
        assert s["min_best_fitness"] == thr == gate_thresholds("emperor")[lab]
        assert _arg(s["args"], "--difficulty") == "emperor"
    for band, n in (("tr", n_tr), ("va", n_va)):
        pools = [s for s in steps if s["module"] == "relay" and f"_{band}_" in s["name"]]
        assert tuple(s["name"].split(f"_{band}_")[1] for s in pools) == lad["band_pools"][band]
        assert lad["band_pools"][band] == lad["pools"][:len(pools)]  # tr is a prefix: same seed offsets
        for s, pool in zip(pools, lad["band_pools"][band]):
            a = s["args"]
            assert int(_arg(a, "--seed-start")) == gate_pool_seed("emperor", band, pool, n)
            assert int(_arg(a, "--size")) == n
            assert int(_arg(a, "--max-seeds")) == gate_pool_budget("emperor", band, pool, n)
            assert _arg(a, "--difficulty") == "emperor"
            if pool == "cd":
                assert _arg(a, "--target") == "capture_countdown" and _arg(a, "--turns-before-capture") == "1,2,4,8"
                continue
            mu, md, hp = GATE_POOL_FLAGS[pool]
            assert (int(_arg(a, "--min-units") or 2), int(_arg(a, "--max-dist") or 3)) == (mu, md)
            assert (None if _arg(a, "--max-known-hp") is None else float(_arg(a, "--max-known-hp"))) == hp
    # S38: A36 budgets (countdown max(130 n, 4200), other pools max(30 n, 1000)) and dynamic pool spacing.
    assert gate_pool_budget("emperor", "tr", "cd", 32) == 4200 and gate_pool_budget("emperor", "va", "cd", 16) == 4200
    assert gate_pool_budget("emperor", "va", "contact", 16) == 1000 and gate_pool_budget("emperor", "tr", "hp150", 64) \
        == 1920
    assert gate_pool_budget("emperor", "tr", "cd", 64) == 8320 and gate_pool_budget("emperor", "tr", "cd", 128) == 16640
    assert gate_pool_seed("emperor", "tr", "hp150", n_tr) == 6_100_000 + max(10_000, 130 * n_tr)


def test_emperor_n128_pool_offsets_disjoint() -> None:
    """S38: at n = 128 the A36 stride keeps every pool range disjoint (tr cd [6100000, 6116640), hp150
    [6116640, 6120480)) and inside its band; default sizes keep the fixed 10000 offsets."""
    tr = pool_seed_ranges("emperor", "tr", 128)
    assert [(x["pool"], x["start"], x["end"]) for x in tr] == [("cd", 6_100_000, 6_116_640),
                                                                ("hp150", 6_116_640, 6_120_480)]
    assert gate_pool_stride("emperor", "tr", 128) == 16_640
    for band, n in (("tr", 128), ("va", 32), ("va", 128), ("tr", 32), ("va", 16)):
        rng = pool_seed_ranges("emperor", band, n)
        assert not any(x["overlaps_next"] or x["overlaps_va"] for x in rng)
        assert [x["start"] for x in rng] == [gate_pool_seed("emperor", band, x["pool"], n) for x in rng]
    for diff in GATE_LADDERS:
        for band in ("tr", "va"):
            for pool in GATE_LADDERS[diff]["pools"]:
                assert gate_pool_seed(diff, band, pool) == gate_pool_seed(diff, band, pool, 32 if band == "tr" else 16)


@pytest.mark.slow
def test_emperor_hp150_pool_matches_rl_relay(tmp_path: Path) -> None:
    from rl.relay import generate, load_pool
    from sim.snapshot_pool import siege_contact

    mu, md, hp = GATE_POOL_FLAGS["hp150"]
    out = tmp_path / "hp150.jsonl"
    seed = gate_pool_seed("emperor", "tr", "hp150")
    generate(output=out, size=1, seed_start=seed, stage="medieval", policies="conquest", difficulty="emperor",
             target="siege_contact", min_units=mu, max_dist=md, max_known_hp=hp,
             max_seeds=gate_pool_budget("emperor", "tr", "hp150", 1))
    ref = load_pool(out, "medieval", "emperor")
    mine = collect_gate_pool("emperor", "tr", "hp150", 1)["hp150"]
    assert len(mine["snaps"]) == len(ref) == 1 and mine["spec"]["seed_start"] == seed == 6_110_000
    env = relay_env(difficulty="emperor")
    env.load_snapshot(dict(mine["snaps"][0]))
    h = env.state_hash()
    hit = siege_contact(env.world, mu, md, hp)
    assert hit is not None and hit["city_id"] == mine["cids"][0]
    env.load_snapshot(dict(ref.snaps[0]))
    assert env.state_hash() == h


def test_probe_stages_are_read_only_extras() -> None:
    assert [lab for lab, _, _ in gate_stages("emperor")] == ["k1", "k2", "k4", "k8", "hp150", "assembly", "contact"]
    assert is_probe_stage("emperor", "assembly") and not is_probe_stage("king", "assembly")
    assert gate_stages("king") == GATE_LADDERS["king"]["stages"]  # king / prince ladders unchanged
    assert (gate_stage_limit("emperor", "assembly"), gate_stage_limit("emperor", "contact")) == (22, 30)
    pol = {"conquest@4/legacy": 1.0, "conquest@6/legacy": 1.0, "conquest@10/legacy": 0.9,
           "conquest@16/legacy": 0.8, "conquest@18/legacy": 0.2, "conquest@22/legacy": 0.0, "conquest@30/legacy": 0.0}

    def stage(lim: int) -> dict[str, Any]:
        wr = pol[f"conquest@{lim}/legacy"]
        return {"limit": lim, "physics": None, "policies": {f"conquest@{lim}/legacy": {
            "won": int(wr * 10), "runs": 10, "win_rate": wr}}}

    res = {"difficulty": "emperor", "layouts": ["legacy"], "policies": ["conquest"],
           "tr": {lab: stage(lim) for lab, lim, _ in gate_stages("emperor")}}
    c = gate_cliff(res)["tr/legacy/conquest"]
    assert [r["stage"] for r in c["rows"]] == [lab for lab, _, _ in gate_stages("emperor")]
    assert c["rows"][-1]["probe"] is True and "probe" not in c["rows"][4]
    assert c["bottleneck"] == "hp150" and c["cliff"] == "hp150"  # probe zeros (drop 1.18) never decide either
    res["cliff"] = gate_cliff(res)
    assert "assembly*" in format_gate_tables({**res, "tr": {}})  # header marks the probe stages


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


def test_heal_and_wall_repair_constants_stay_v04() -> None:
    env = relay_env(difficulty="king")
    env.reset(seed=0)
    w = env.world
    assert dict(w.C["heal"]) == {"enemy": 10, "neutral": 10, "friendly": 15, "city": 20}
    assert (w.C["city"]["heal_per_turn"], w.C["city"]["wall_repair_cooldown_turns"]) == (20, 3)


# ---------------------------------------------------------------- ④ CLI + CRLF-safe digest
def test_l2_cli_smoke_and_crlf_safe_digest(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "l2.json"
    assert siege_anatomy.main(["--l2-whatif", "--l2-scenarios", "king_assembly", "--gate-n-tr", "1",
                               "--gate-n-va", "0", "--l2-relay-policies", "conquest", "--json", str(out)]) == 0
    assert "| king_assembly tr | conquest/l2_v05_bundle |" in capsys.readouterr().out
    data = json.loads(out.read_text(encoding="utf-8"))
    ref = run_l2_whatif(scenarios=("king_assembly",), n_tr=1, n_va=0, relay_policies=("conquest",))
    assert data == json.loads(json.dumps(ref))
    b = out.read_bytes()
    lf = b.replace(b"\r\n", b"\n")
    assert _sha(lf) == _sha(lf.replace(b"\n", b"\r\n"))  # CRLF-safe digest
    with pytest.raises(SystemExit):
        siege_anatomy.main(["--l2-whatif", "--l2-scenarios", "emperor_k8"])
    with pytest.raises(SystemExit):
        siege_anatomy.main(["--l2-whatif", "--l2-arms", "enemy_heal_5"])
