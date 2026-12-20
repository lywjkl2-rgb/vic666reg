"""L1: S09 -- second hot-loop pass stays exact, and the multi-seed strategy summariser.

Bit-identity of whole episodes is checked outside pytest (fingerprints, see S09.md). These tests compare each
S09 fast path with the straightforward S08 formulation it replaced, step by step during random play:
- ``World._perm6`` == ``rng.permutation(6).tolist()`` (same orders and the same bit-generator state afterwards)
- channel-first ``_obs_local`` == the S08 channel-last build, byte for byte
- ``_obs_units`` (owner-index filter, list-literal rows) == the S08 build, byte for byte
- memoised vision union + ``visible_flat`` == a fresh disk scatter / ``np.flatnonzero``
- ``_threat_map`` / ``_border_candidates`` / building yields table == their S08 loops
Summariser: deterministic, exact aggregates, refuses traces with hidden keys, compact card, ``--seeds`` CLI.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sim.env import _ONEHOT3, LEGACY_OBS_LAYOUTS, PH_UNIT, Civ6EraEnv
from sim.hexgrid import DIRS, DISKS, HALF, PATCH
from sim.random_agent import VICRandomPolicy
from sim.replay_inspector import (
    FORBIDDEN_KEYS,
    SUMMARY_SCHEMA,
    TRACE_SCHEMA,
    builtin_policy,
    forbidden_keys_in,
    format_multi_seed_card,
    main,
    parse_seeds,
    record_episode_trace,
    summarize_traces,
)
from sim.world import PLAYER, World


# ------------------------------------------------------------------ S08 reference formulations
def _ref_obs_local(env: Civ6EraEnv, cr: int, cc: int) -> np.ndarray:
    w = env._w()
    sl = (slice(cr - HALF, cr + HALF + 1), slice(cc - HALF, cc + HALF + 1))
    out = np.empty((PATCH, PATCH, 14), dtype=np.float32)
    ex = w.explored[sl]
    out[:, :, 0] = ex
    out[:, :, 1] = w.visible[sl]
    out[:, :, 2] = env._t_terrain_norm[sl]
    out[:, :, 3] = w.hills[sl]
    out[:, :, 4:7] = _ONEHOT3[w.feature[sl]]
    out[:, :, 7] = w.river[sl]
    out[:, :, 8:11] = _ONEHOT3[w.res_vis_class[sl]]
    out[:, :, 11] = w.mem_owner[sl]
    out[:, :, 12] = w.mem_village[sl]
    out[:, :, 13] = w.mem_camp[sl]
    out[:, :, 1:] *= ex[:, :, None]
    return out


def _ref_obs_units(env: Civ6EraEnv, cr: int, cc: int) -> tuple[np.ndarray, np.ndarray]:
    w = env._w()
    arr = np.zeros((env.MAX_UNITS, 16), dtype=np.float32)
    msk = np.zeros(env.MAX_UNITS, dtype=np.bool_)
    own = list(w.units_of(PLAYER).values())
    foreign = []
    seen = w.visible.astype(bool) & ((w.mil >= 0) | (w.civ >= 0) | (w.sup >= 0))
    for uid in w.visible_unit_ids(np.flatnonzero(seen)):
        u = w.units[uid]
        if u["owner"] != PLAYER:
            d = abs(u["r"] - cr) + abs(u["c"] - cc) + abs(u["r"] - cr + u["c"] - cc)
            foreign.append((d, uid, u))
    active = env.active_unit if env.phase == PH_UNIT else -1
    own.sort(key=lambda u: (0 if u["id"] == active else 1, u["id"]))
    foreign.sort(key=lambda x: (x[0], x[1]))
    rows = []
    for u in own:
        if len(rows) >= env.MAX_UNITS:
            break
        ut = u["type"]
        row = [0.0] * 16
        row[0] = 1.0 if u["id"] == active else 0.0
        row[1] = 1.0
        row[2 + w.it_class[ut]] = 1.0
        row[9] = (u["r"] - cr) / 16.0
        row[10] = (u["c"] - cc) / 16.0
        row[11] = u["hp"] / 100.0
        row[12] = u["mp"] / 4.0
        row[13] = max(w.it_combat[ut], w.it_ranged[ut]) / 50.0
        row[14] = u["charges"] / 5.0
        row[15] = 1.0 if w.can_promote(u) else 0.0
        rows.append(row)
    for _, _, u in foreign:
        if len(rows) >= env.MAX_UNITS:
            break
        ut = u["type"]
        row = [0.0] * 16
        row[1] = -1.0 if u["owner"] == w.BARB else -0.5
        row[2 + w.it_class[ut]] = 1.0
        row[9] = (u["r"] - cr) / 16.0
        row[10] = (u["c"] - cc) / 16.0
        row[11] = u["hp"] / 100.0
        row[13] = max(w.it_combat[ut], w.it_ranged[ut]) / 50.0
        rows.append(row)
    for i, row in enumerate(rows):
        arr[i] = row
        msk[i] = True
    return arr, msk


def _ref_visible(w: World) -> np.ndarray:
    vis = np.zeros(w.grid.shape, dtype=np.uint8)
    for u in w.units.values():
        if u["owner"] == PLAYER:
            off = DISKS[w.unit_vision]
            vis[np.clip(off[:, 0] + u["r"], 0, w.grid.rows - 1), np.clip(off[:, 1] + u["c"], 0, w.grid.cols - 1)] = 1
    for ct in w.cities.values():
        if ct["owner"] == PLAYER:
            off = DISKS[w.city_vision]
            vis[np.clip(off[:, 0] + ct["r"], 0, w.grid.rows - 1),
                np.clip(off[:, 1] + ct["c"], 0, w.grid.cols - 1)] = 1
    vis[w.tile_owner == PLAYER] = 1
    vis &= w.grid.onmap.astype(np.uint8)
    return vis


def _ref_threat_map(w: World) -> np.ndarray:
    t = np.zeros(w.grid.shape, dtype=bool)
    off = DISKS[2]
    war = any(p["at_war"] for p in w.players)
    for u in w.units.values():
        if u["owner"] == w.BARB or (war and u["owner"] == PLAYER):
            t[np.clip(off[:, 0] + u["r"], 0, w.grid.rows - 1), np.clip(off[:, 1] + u["c"], 0, w.grid.cols - 1)] = True
    return t


def _ref_border_candidates(w: World, city: dict) -> list[tuple[int, int]]:
    rows, cols = w.grid.disk(city["r"], city["c"], int(w.C["border"]["max_radius"]))
    out = []
    for r, c in zip(rows.tolist(), cols.tolist()):
        if w.tile_owner[r, c] >= 0:
            continue
        if any(w.tile_city[r + dr, c + dc] == city["id"] for dr, dc in DIRS):
            out.append((r, c))
    return out


# ------------------------------------------------------------------ fast paths == references
def test_perm6_is_the_numpy_permutation_stream() -> None:
    env = Civ6EraEnv({"stage": "ancient"})
    env.reset(seed=0)
    w = env._w()
    ref = np.random.default_rng(12345)
    w.rng = np.random.default_rng(12345)
    for i in range(3000):
        assert w._perm6() == ref.permutation(6).tolist()
        if i % 7 == 0:  # interleave other draws: the streams must stay aligned
            assert w.rng.random() == ref.random()
    assert w.rng.bit_generator.state == ref.bit_generator.state


@pytest.mark.parametrize("stage,seed", [("ancient", 5), ("classical", 6), ("medieval", 7)])
def test_fast_paths_match_s08_formulations_during_play(stage: str, seed: int) -> None:
    env = Civ6EraEnv({"stage": stage, **LEGACY_OBS_LAYOUTS})
    obs, _ = env.reset(seed=seed)
    pol = VICRandomPolicy(seed)
    w = env._w()
    done = False
    k = 0
    hits = 0
    while not done and k < 700:
        if k % 3 == 0:
            cr, cc = env._center()
            assert env._obs_local(cr, cc).tobytes() == _ref_obs_local(env, cr, cc).tobytes()
            a_new, m_new = env._obs_units(cr, cc)
            a_ref, m_ref = _ref_obs_units(env, cr, cc)
            assert a_new.tobytes() == a_ref.tobytes() and m_new.tobytes() == m_ref.tobytes()
            assert np.array_equal(w.visible, _ref_visible(w))
            assert np.array_equal(w.visible_flat(), np.flatnonzero(w.visible))
            assert np.array_equal(w._threat_map(), _ref_threat_map(w))
            for ct in w.cities.values():
                assert w._border_candidates(ct) == _ref_border_candidates(w, ct)
            # a second refresh with nothing moved takes the memoised union; it still re-reads the live arrays
            # (tile ownership may have changed since the last refresh), exactly like a cold recomputation
            key = w._vis_base_key
            w.refresh_vision()
            hits += int(w._vis_base_key is key)
            assert np.array_equal(w.visible, _ref_visible(w))
            idx = np.flatnonzero(w.visible)
            lut = np.array([0, 1] + [-1] * 62, dtype=np.int8)
            assert np.array_equal(w.mem_owner.reshape(-1)[idx], lut[w.tile_owner.reshape(-1)[idx] + 1])
            assert np.array_equal(w.mem_camp.reshape(-1)[idx], (w.camp.reshape(-1)[idx] >= 0).astype(np.uint8))
        obs, _, term, trunc, _ = env.step(pol.select_action(obs))
        done = term or trunc
        k += 1
    assert hits > 0


def test_building_yield_table_matches_rules() -> None:
    env = Civ6EraEnv({"stage": "medieval"})
    env.reset(seed=0)
    w = env._w()
    for key, idx in w.r.item_by_key.items():
        ys = w.r.items[idx].get("yields", {})
        assert w._bld_yields[key] == tuple(ys.get(k, 0) for k in ("food", "production", "science", "culture", "faith"))


def test_visible_flat_follows_a_replaced_visible_array() -> None:
    env = Civ6EraEnv({"stage": "classical"})
    env.reset(seed=1)
    w = env._w()
    vis = np.zeros_like(w.visible)
    vis[10, 10] = 1
    w.visible = vis  # e.g. arrays decoded by a snapshot restore: the cached indices must not be reused
    assert w.visible_flat().tolist() == [10 * w.grid.cols + 10]


# ------------------------------------------------------------------ summariser
def _fake_trace(seed: int, *, second: int | None = None, third: int | None = None, war: int | None = None,
                builds: tuple[str, ...] = ("SCOUT", "WARRIOR"), techs: tuple[str, ...] = ("MINING",),
                chops: int = 0, produced: dict[str, int] | None = None, bought: dict[str, int] | None = None,
                survived: bool = True, captured: int = 0, capitals: int = 0, stage: str = "classical") -> dict:
    return {
        "schema": TRACE_SCHEMA, "stage": stage, "seed": seed, "policy": "fake", "steps": 10, "complete": True,
        "build_order": [{"turn": i + 1, "item": b, "category": "unit", "via": "produced"} for i, b in enumerate(builds)],
        "tech_order": [{"turn": i + 3, "tech": t} for i, t in enumerate(techs)],
        "civic_order": [], "pantheon": None,
        "cities_founded": [], "second_city_turn": second, "third_city_turn": third,
        "cities_captured": [{"turn": 30, "city": 100 + i, "capital": i < capitals} for i in range(captured)],
        "first_war_declared_turn": war, "war_declarations": 0 if war is None else 1, "chops": chops,
        "units_produced": dict(produced or {}), "units_bought": dict(bought or {}), "upgrades": [],
        "action_counts": {},
        "outcome": {"won": False, "survived": survived, "ended_turn": 55, "terminal_reward": 0.0,
                    "behavior_descriptor": [0.0, 0.5, 0.0, 0.5], "cities_count": 1 + captured,
                    "captured_ai_capitals": capitals, "techs_completed": len(techs), "civics_completed": 0,
                    "era_score": 0, "military_strength": 100},
    }


def test_summary_aggregates_are_exact() -> None:
    traces = [
        _fake_trace(0, second=12, third=30, war=15, chops=2, produced={"LEGION": 2}, bought={"LEGION": 1},
                    captured=1, capitals=1),
        _fake_trace(1, second=20, war=25, produced={"TREBUCHET": 1, "SIEGE_TOWER": 1}, survived=False),
        _fake_trace(2, builds=("SCOUT", "SLINGER"), techs=("POTTERY",)),
        _fake_trace(3, second=16, war=8, chops=1),
    ]
    s = summarize_traces(traces, opening_len=2, tech_opening_len=1)
    assert s["schema"] == SUMMARY_SCHEMA and s["episodes"] == 4 and s["seeds"] == [0, 1, 2, 3]
    assert s["second_city_turn"] == {"n": 3, "rate": 0.75, "mean": 16.0, "median": 16.0, "min": 12.0, "max": 20.0}
    assert s["third_city_turn"]["n"] == 1 and s["third_city_turn"]["median"] == 30.0
    war = s["first_war_declared_turn"]
    assert war["n"] == 3 and war["median"] == 15.0 and war["histogram"] == {"T1-10": 1, "T11-20": 1, "T21-30": 1}
    assert s["top_build_openings"][0] == {"opening": ["SCOUT", "WARRIOR"], "count": 3, "share": 0.75}
    assert s["top_build_openings"][1]["opening"] == ["SCOUT", "SLINGER"]
    assert s["top_tech_openings"][0] == {"opening": ["MINING"], "count": 3, "share": 0.75}
    m = s["per_episode_mean"]
    assert m["chops"] == 0.75 and m["trained_legion"] == 0.75
    assert m["trained_trebuchet"] == 0.25 and m["trained_siege_tower"] == 0.25
    assert s["rates"] == {"survived": 0.75, "won": 0.0, "conquest": 0.25, "ai_capital_captured": 0.25,
                          "declared_war": 0.75, "pantheon": 0.0}
    assert s["forbidden_keys"] == 0 and forbidden_keys_in(s) == []
    # order of the input traces does not matter
    assert summarize_traces(list(reversed(traces)), opening_len=2, tech_opening_len=1) == s


def test_summary_rejects_hidden_keys_and_bad_input() -> None:
    leaky = _fake_trace(0)
    leaky["outcome"]["known_cities"] = {}  # anything AI-private / hidden must never be summarised
    with pytest.raises(ValueError, match="forbidden"):
        summarize_traces([_fake_trace(1), leaky])
    with pytest.raises(ValueError):
        summarize_traces([])
    with pytest.raises(ValueError):
        summarize_traces([{"schema": "something-else"}])
    assert "known_cities" in FORBIDDEN_KEYS


def test_real_traces_summary_is_deterministic_and_public() -> None:
    env = Civ6EraEnv({"stage": "classical"})
    traces = [record_episode_trace(env, builtin_policy("conquest", sd), sd, policy_name="conquest")
              for sd in range(3)]
    again = [record_episode_trace(env, builtin_policy("conquest", sd), sd, policy_name="conquest")
             for sd in range(3)]
    s1, s2 = summarize_traces(traces), summarize_traces(again)
    assert json.dumps(s1, sort_keys=True) == json.dumps(s2, sort_keys=True)
    assert s1["forbidden_keys"] == 0 and forbidden_keys_in(s1) == []
    assert s1["policies"] == ["conquest"] and s1["stages"] == ["classical"]
    assert s1["episodes"] == 3 and len(s1["top_build_openings"]) <= 5
    json.dumps(s1)  # JSON-safe


def test_multi_seed_card_format() -> None:
    s = summarize_traces([_fake_trace(sd, second=10 + sd, war=20) for sd in range(10)])
    card = format_multi_seed_card(s)
    assert card.startswith("### 다중 시드 전략 요약 — fake · classical · seeds 0–9 (10판)")
    for label in ("| 결과 |", "| 2번째 도시 |", "| 3번째 도시 |", "| 첫 선전포고 |", "| 판당 평균 |",
                  "**빌드 오프닝 상위", "**기술 오프닝 상위", "금지 키 0건"):
        assert label in card, label
    assert "없음 (0/10판)" in card  # no third city in any episode
    assert len(card.splitlines()) <= 20  # one screen, ready for eval/discovery_report.py --strategy-card
    assert card == format_multi_seed_card(s)


def test_parse_seeds() -> None:
    assert parse_seeds("0:10") == list(range(10))
    assert parse_seeds("3:5") == [3, 4]
    assert parse_seeds("0,3,7") == [0, 3, 7]
    with pytest.raises(ValueError):
        parse_seeds("5:5")


def test_cli_multi_seed(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "summary.json"
    assert main(["--stage", "ancient", "--policy", "random", "--seeds", "0:3", "--max-steps", "40",
                 "--json", str(out)]) == 0
    card = capsys.readouterr().out
    assert card.startswith("### 다중 시드 전략 요약 — random · ancient · seeds 0–2 (3판)")
    s: dict[str, Any] = json.loads(out.read_text(encoding="utf-8"))
    assert s["schema"] == SUMMARY_SCHEMA and s["seeds"] == [0, 1, 2] and s["complete_rate"] == 0.0
    assert forbidden_keys_in(s) == []
