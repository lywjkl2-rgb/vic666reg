"""L1: S08 -- hot-loop caches stay exact, and the read-only strategy replay inspector.

Performance work must not change a single bit (fingerprints are checked outside pytest, see S08.md); these
tests pin the invariants the caches rely on:
- per-owner unit index / per-owner city list == brute-force filtering of ``units`` / ``cities``
- memoised work tiles + worked-tile sums in ``city_yields`` == a cold recomputation
- per-tile yield refresh == full ``_recompute_tile_yields``
- memoised disks are read-only, nearest-camp memo == a fresh scan
Inspector: deterministic traces, no effect on the trajectory, Markdown card, no hidden / AI-private keys.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sim.env import Civ6EraEnv
from sim.random_agent import VICRandomPolicy
from sim.replay_inspector import (
    FORBIDDEN_KEYS,
    TRACE_SCHEMA,
    builtin_policy,
    format_strategy_card,
    main,
    record_episode_trace,
)
from sim.world import PLAYER, World


# ------------------------------------------------------------------ cache invariants
def _check_indices(w: World) -> None:
    for pid in {u["owner"] for u in w.units.values()} | set(w.uidx):
        brute = {uid: u for uid, u in sorted(w.units.items()) if u["owner"] == pid}
        assert list(w.units_of(pid)) == list(brute), pid  # same members, same (ascending uid) order
        assert w.owner_units(pid) == sorted(brute)
    for pid in {ct["owner"] for ct in w.cities.values()} | {PLAYER}:
        assert w.owner_alive_cities(pid) == sorted(cid for cid, ct in w.cities.items() if ct["owner"] == pid)


def _cold_city_yields(w: World, city: dict) -> dict:
    caches = (w._work_cache, w._wsum_cache)
    saved = [dict(c) for c in caches]
    for c in caches:
        c.clear()
    try:
        return w.city_yields(city)
    finally:
        for c, s in zip(caches, saved):
            c.clear()
            c.update(s)


@pytest.mark.parametrize("stage,seed", [("ancient", 1), ("classical", 2), ("medieval", 3)])
def test_caches_match_brute_force_during_random_play(stage: str, seed: int) -> None:
    env = Civ6EraEnv({"stage": stage})
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    for step in range(900):
        if env.done:
            break
        obs, *_ = env.step(int(rng.choice(np.flatnonzero(obs["action_mask"]))))
        if step % 60 == 0:
            w = env.world
            _check_indices(w)
            for city in w.cities.values():
                assert w.city_yields(city) == _cold_city_yields(w, city)
            y = (w.y_food.copy(), w.y_prod.copy(), w.y_gold.copy(), w.y_sci.copy(), w.res_vis_class.copy())
            if not w._ytiles_dirty:  # nothing pending: a full recompute must reproduce the arrays bit for bit
                w._recompute_tile_yields()
                for a, b in zip(y, (w.y_food, w.y_prod, w.y_gold, w.y_sci, w.res_vis_class)):
                    assert a.dtype == b.dtype and np.array_equal(a, b)
            pos = (w.cities[w.owner_alive_cities(PLAYER)[0]]["r"], w.cities[w.owner_alive_cities(PLAYER)[0]]["c"]) \
                if w.owner_alive_cities(PLAYER) else (30, 30)
            assert w._nearest_camp(pos, 12) == w._nearest_camp_scan(pos, 12)


def test_tile_refresh_equals_full_recompute() -> None:
    env = Civ6EraEnv({"stage": "classical"})
    env.reset(seed=4)
    w = env.world
    rng = np.random.default_rng(0)
    land = np.argwhere(w.grid.onmap & w.passable[w.terrain])
    for k in rng.choice(len(land), size=40, replace=False):
        r, c = (int(x) for x in land[k])
        w.improvement[r, c] = int(rng.integers(0, 4))
        if rng.random() < 0.5:
            w.feature[r, c] = 0
        w._tile_changed(r, c)
    w._refresh_tile_yields()
    fast = (w.y_food.copy(), w.y_prod.copy(), w.y_gold.copy(), w.y_sci.copy(), w.res_vis_class.copy())
    w._recompute_tile_yields()
    for a, b in zip(fast, (w.y_food, w.y_prod, w.y_gold, w.y_sci, w.res_vis_class)):
        assert a.dtype == b.dtype and np.array_equal(a, b)


def test_memoised_disks_are_shared_and_read_only() -> None:
    env = Civ6EraEnv()
    env.reset(seed=0)
    g = env.world.grid
    rows, cols = g.disk(30, 30, 3)
    assert g.disk(30, 30, 3)[0] is rows
    assert np.array_equal(rows, g._disk(30, 30, 3)[0]) and np.array_equal(cols, g._disk(30, 30, 3)[1])
    with pytest.raises(ValueError):
        rows[0] = 0
    env2 = Civ6EraEnv()
    env2.reset(seed=1)
    assert env2.world.grid is g  # one static geometry per map size


def test_restored_snapshot_rebuilds_caches() -> None:
    env = Civ6EraEnv({"stage": "classical"})
    obs, _ = env.reset(seed=4)
    rng = np.random.default_rng(5)
    for _ in range(250):
        if env.done:
            break
        obs, *_ = env.step(int(rng.choice(np.flatnonzero(obs["action_mask"]))))
    snap = json.loads(json.dumps(env.export_snapshot()))
    env2 = Civ6EraEnv({"stage": "classical"})
    env2.load_snapshot(snap)
    _check_indices(env2.world)
    assert env2.state_hash() == env.state_hash()


# ------------------------------------------------------------------ replay inspector
def _walk_keys(x: Any) -> set[str]:
    out: set[str] = set()
    if isinstance(x, dict):
        for k, v in x.items():
            out.add(str(k))
            out |= _walk_keys(v)
    elif isinstance(x, list):
        for v in x:
            out |= _walk_keys(v)
    return out


@pytest.mark.parametrize("stage,policy,seed", [("ancient", "random", 1), ("classical", "classic", 0)])
def test_trace_is_deterministic(stage: str, policy: str, seed: int) -> None:
    traces = [record_episode_trace(Civ6EraEnv({"stage": stage}), builtin_policy(policy, seed), seed,
                                   policy_name=policy) for _ in range(2)]
    assert json.dumps(traces[0], sort_keys=True) == json.dumps(traces[1], sort_keys=True)
    t = traces[0]
    assert t["schema"] == TRACE_SCHEMA and t["complete"] and t["stage"] == stage
    assert t["outcome"]["ended_turn"] >= 1 and len(t["outcome"]["behavior_descriptor"]) == 4


def test_recording_does_not_change_the_trajectory() -> None:
    seed = 3
    hashes_plain: list[str] = []
    env = Civ6EraEnv()
    pol = VICRandomPolicy(seed)
    obs, _ = env.reset(seed=seed)
    k = 0
    while not env.done:
        if k % 10 == 0:
            hashes_plain.append(env.state_hash())
        obs, *_ = env.step(pol.select_action(obs))
        k += 1
    hashes_plain.append(env.state_hash())

    env2 = Civ6EraEnv()
    pol2 = VICRandomPolicy(seed)
    hashes_rec: list[str] = []
    calls = [0]

    def watched(o):  # type: ignore[no-untyped-def]
        if calls[0] % 10 == 0:
            hashes_rec.append(env2.state_hash())
        calls[0] += 1
        return pol2.select_action(o)

    trace = record_episode_trace(env2, watched, seed)
    hashes_rec.append(env2.state_hash())
    assert hashes_rec == hashes_plain
    assert trace["steps"] == k


def test_trace_has_only_public_own_information() -> None:
    env = Civ6EraEnv({"stage": "classical"})
    trace = record_episode_trace(env, builtin_policy("conquest", 0), 0, policy_name="conquest")
    assert not (_walk_keys(trace) & FORBIDDEN_KEYS)
    json.dumps(trace)  # JSON-safe
    own_ids = {c["city"] for c in trace["cities_founded"]} | {c["city"] for c in trace["cities_captured"]}
    first_capital = min(own_ids) if own_ids else None
    for b in trace["build_order"]:
        assert b["via"] in ("produced", "bought")
        if "city" in b:
            assert b["city"] in own_ids or b["city"] == first_capital
    w = env.world
    keys = {it["key"] for it in w.r.items}
    assert set(trace["units_produced"]) <= keys | {"PALACE"}
    # the counts match the agent's own public counters
    assert trace["chops"] == trace["action_counts"].get("chop", 0)
    assert trace["war_declarations"] == w.p["wars_declared"]


def test_trace_counts_and_orders_are_consistent() -> None:
    env = Civ6EraEnv({"stage": "classical"})
    t = record_episode_trace(env, builtin_policy("classic", 0), 0)
    w = env.world
    assert [e["tech"] for e in t["tech_order"]] == [e["tech"] for e in sorted(t["tech_order"], key=lambda e: e["turn"])]
    assert len(t["tech_order"]) == sum(w.p["tech_done"]) - 0  # every completed tech appears once
    assert len({e["tech"] for e in t["tech_order"]}) == len(t["tech_order"])
    assert len(t["civic_order"]) == sum(w.p["civic_done"])
    n_items = sum(t["units_produced"].values()) + sum(t["units_bought"].values())
    assert n_items == len(t["build_order"])
    turns = [c["turn"] for c in t["cities_founded"]]
    assert turns == sorted(turns)
    if len(turns) > 1:
        assert t["second_city_turn"] == turns[1]


def test_strategy_card_format() -> None:
    env = Civ6EraEnv({"stage": "classical"})
    t = record_episode_trace(env, builtin_policy("classic", 0), 0, policy_name="classic")
    card = format_strategy_card(t)
    assert card.startswith("### 전략 카드 — classic · classical · seed 0\n")
    for label in ("| 결과 |", "| BD (확장·군사·벌목·탐험) |", "| 도시 |", "| 첫 선전포고 |", "| 벌목 |",
                  "| 생산 집계 |", "| 구매 집계 |", "| 업그레이드 |", "**빌드 순서**", "**기술 순서**",
                  "**사회제도 순서**"):
        assert label in card, label
    assert card == format_strategy_card(t)
    assert len(card.splitlines()) <= 20  # one screen


def test_cli_writes_card_and_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "trace.json"
    assert main(["--stage", "ancient", "--policy", "random", "--seed", "2", "--json", str(out), "--max-steps", "50"]) == 0
    card = capsys.readouterr().out
    assert "### 전략 카드 — random · ancient · seed 2" in card
    t = json.loads(out.read_text(encoding="utf-8"))
    assert t["steps"] == 50 and t["complete"] is False
    with pytest.raises(ValueError):
        builtin_policy("alphazero", 0)
