"""S21: king (ancient capital walls from T35) countdown / assembly anatomy and ``--compare-json`` cross-check.

Pins that the S20 reverse k-turn countdown works unchanged on ``difficulty="king"`` (deterministic, exact replay,
walls visible in the start physics), that the S21 wall/siege metrics are consistent with the HP ledger and are
additive only (S19/S20 keys unchanged), that the diagnostic HP hooks do not touch a king trajectory, that real
king medieval ``classic``/``conquest`` summaries pass ``replay_inspector --compare-json`` and
``eval/discovery_report.py --strategy-diff`` with 0 forbidden keys, and that the deity 90/90 fingerprints are
byte-identical.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from bridge.classic_policy import VICClassicConquestPolicy
from sim import replay_inspector
from sim.env import LEGACY_OBS_LAYOUTS, Civ6EraEnv
from sim.random_agent import VICRandomPolicy
from sim.siege_anatomy import (
    cliff_rollout,
    cliff_state,
    collect_assembly_snapshots,
    format_cliff_tables,
    run_cliff,
)
from sim.snapshot_pool import dumps, play_to_capture_countdown, play_to_siege_contact
from tests.sim.deity_fp import DeityFingerprints
from tests.sim.test_s16_medieval_walls_v035 import DEITY_FINGERPRINTS

SEED_WALL = 1_500_002  # conquest takes an AI capital on T65 through level-1 walls (king, medieval)
SEED_EARLY = 1_500_000  # capture on T37, before the T35-queued walls exist
WALLS_BY_K = {8: 100, 4: 73, 2: 50, 1: 11}  # wall HP at the start of T_cap - k for SEED_WALL

S19_PHYSICS_KEYS = {"n", "turn_mean", "remaining_turns_mean", "known_hp_mean", "known_rate", "total_hp_mean",
                    "total_hp_median", "city_hp_mean", "wall_hp_mean", "walls_standing_rate",
                    "medieval_walls_rate", "known_vs_true_gap_mean", "own_combat_r3_mean",
                    "own_melee_adjacent_mean", "under_siege_rate", "siege_tower_rate", "bombard_rate",
                    "ai_combat_r3_mean", "ai_combat_total_mean"}
S21_PHYSICS_KEYS = {"walls_built_rate", "wall_max_hp_mean", "ram_rate", "catapult_rate", "ram_owned_rate",
                    "catapult_owned_rate"}
S19_POLICY_KEYS = {"runs", "fell", "fall_rate", "fall_within", "fall_turn_median", "dmg_per_turn_mean",
                   "heal_per_turn_mean", "net_per_turn_mean", "sieged_turn_share", "fall_rate_by_start",
                   "wall_dmg_share"}
S21_POLICY_KEYS = {"wall_dmg_per_turn_mean", "city_dmg_per_turn_mean", "wall_heal_per_turn_mean",
                   "walls_down_rate"}


def _env() -> Civ6EraEnv:
    return Civ6EraEnv({"stage": "medieval", "difficulty": "king", **LEGACY_OBS_LAYOUTS})


def _pol() -> Any:
    return VICClassicConquestPolicy().select_action


@cache
def _countdown(seed: int) -> tuple[dict[int, dict[str, Any] | None], dict[str, Any]]:
    info: dict[str, Any] = {}
    return play_to_capture_countdown(_env(), _pol(), seed, max_turn=79, info=info), info


@cache
def _trace(seed: int) -> tuple[list[tuple[int, str, int]], int]:
    env = _env()
    pol = _pol()
    obs, _ = env.reset(seed=seed)
    w = env.world
    rows: list[tuple[int, str, int]] = []
    while not env.done:
        a = int(pol(obs))
        rows.append((int(w.turn), env.state_hash(), a))
        before = int(w.p["captured_ai_capitals"])
        obs, *_ = env.step(a)
        if int(w.p["captured_ai_capitals"]) > before:
            return rows, rows[-1][0]
    raise AssertionError("expected a capture")


def _state(snap: dict[str, Any], cid: int) -> dict[str, Any]:
    env = _env()
    env.load_snapshot(snap)
    st = cliff_state(env.world, None, city_id=cid)
    assert st is not None
    return st


# ---------------------------------------------------------------- ① king countdown
@pytest.mark.slow
def test_king_countdown_is_deterministic_and_tagged() -> None:
    a, ia = _countdown(SEED_WALL)
    info: dict[str, Any] = {}
    b = play_to_capture_countdown(_env(), _pol(), SEED_WALL, max_turn=79, info=info)
    assert ia == info and info["capture_turn"] == _trace(SEED_WALL)[1] == 65
    assert {k: dumps(v) for k, v in a.items()} == {k: dumps(v) for k, v in b.items()}
    for k, snap in a.items():
        assert snap is not None and snap["turn"] == 65 - k
        assert snap["config"]["difficulty"].upper() == "KING"
        assert snap["contract_version"] == "0.3.5"
        assert snap["relay_mode"] == "siege_contact" and snap["turns_before_capture"] == k


def test_king_countdown_wall_physics() -> None:
    out, info = _countdown(SEED_WALL)
    for k, snap in out.items():
        assert snap is not None
        st = _state(snap, info["city_id"])
        assert st["wall_level"] == 1 and st["wall_max_hp"] == 100  # ancient walls only on king (no medieval)
        assert st["wall_hp"] == WALLS_BY_K[k] and 0 <= st["wall_hp"] <= st["wall_max_hp"]
        assert st["total_hp"] == st["city_hp"] + st["wall_hp"]
        assert st["ram_owned"] >= st["ram_r3"] and st["catapult_owned"] >= st["catapult_r3"]
        assert st["bombard_r3"] >= st["catapult_r3"]
    # before T35 no walls exist: the early capture never meets a wall
    early, einfo = _countdown(SEED_EARLY)
    assert einfo["capture_turn"] == 37
    for snap in early.values():
        assert snap is not None
        st = _state(snap, einfo["city_id"])
        assert st["wall_level"] == 0 and st["wall_hp"] == st["wall_max_hp"] == 0


def test_king_replaying_actions_captures_exactly_k_turns_later() -> None:
    rows, t_cap = _trace(SEED_WALL)
    out, info = _countdown(SEED_WALL)
    for k in (1, 8):
        snap = out[k]
        assert snap is not None
        i = next(j for j, (t, _h, _a) in enumerate(rows) if t == t_cap - k)
        env = _env()
        env.load_snapshot(snap)
        assert env.state_hash() == rows[i][1]
        w = env.world
        for t, h, a in rows[i:]:
            assert (int(w.turn), env.state_hash()) == (t, h)
            env.step(a)
        assert env.done and env.won and int(w.turn) - snap["turn"] == k
        assert int(w.cities[info["city_id"]]["owner"]) == 0


# ---------------------------------------------------------------- ② wall metrics / ledger / hooks
def _replay(snap: dict[str, Any], policy_fn: Any, steps: int) -> list[tuple[str, bytes]]:
    env = _env()
    obs, _ = env.load_snapshot(dict(snap))
    out = []
    for _ in range(steps):
        out.append((env.state_hash(), b"".join(np.ascontiguousarray(obs[k]).tobytes() for k in sorted(obs))))
        obs, _r, t, tr, _ = env.step(int(policy_fn(obs)))
        if t or tr:
            break
    out.append((env.state_hash(), b""))
    return out


@pytest.mark.parametrize("policy", ["conquest", "random"])
def test_king_rollout_hooks_do_not_change_the_trajectory(policy: str) -> None:
    out, info = _countdown(SEED_WALL)
    snap = out[8]
    assert snap is not None

    def pol() -> Any:
        return VICClassicConquestPolicy().select_action if policy == "conquest" else VICRandomPolicy(5).select_action

    env = _env()
    seen: list[tuple[str, bytes]] = []
    fn = pol()

    def spy(obs: Any) -> int:
        seen.append((env.state_hash(), b"".join(np.ascontiguousarray(obs[k]).tobytes() for k in sorted(obs))))
        return int(fn(obs))

    rec = cliff_rollout(env, snap, spy, None, horizon=10, city_id=info["city_id"])
    assert rec is not None
    assert "_damage_city" not in vars(env.world) and "_heal_city" not in vars(env.world)
    assert seen == _replay(snap, pol(), len(seen))[: len(seen)]


def test_king_wall_ledger_is_exact() -> None:
    out, info = _countdown(SEED_WALL)
    env = _env()
    checked = fell = 0
    for snap in out.values():
        assert snap is not None
        for fn in (VICClassicConquestPolicy().select_action, VICRandomPolicy(2).select_action):
            r = cliff_rollout(env, snap, fn, None, horizon=12, city_id=info["city_id"])
            assert r is not None and r["wall_max_hp"] == 100
            el = max(1, r["turns_played"] + (1 if r["fell"] else 0))
            assert r["dmg_per_turn"] == round((r["player_city_dmg"] + r["player_wall_dmg"]) / el, 3)
            assert r["heal_per_turn"] == round((r["city_heal"] + r["wall_heal"]) / el, 3)
            if r["fell"]:
                fell += 1
                assert r["end_total_hp"] is None and r["end_wall_hp"] is None
                continue
            assert r["end_total_hp"] == (r["total_hp"] - r["player_city_dmg"] - r["player_wall_dmg"]
                                         - r["other_dmg"] + r["city_heal"] + r["wall_heal"])
            assert 0 <= r["end_wall_hp"] <= r["wall_max_hp"] and r["end_wall_hp"] <= r["end_total_hp"]
            checked += 1
    assert checked >= 2 and fell >= 1


def test_king_run_cliff_metrics_are_additive_and_consistent() -> None:
    out, info = _countdown(SEED_WALL)
    snaps = {f"k{k}": [out[k]] for k in (1, 8)}
    targets = {f"k{k}": [info["city_id"]] for k in (1, 8)}
    a = run_cliff(snaps, difficulty="king", random_repeats=2, horizon=8, targets=targets)
    b = run_cliff(snaps, difficulty="king", random_repeats=2, horizon=8, targets=targets)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    for label, res in a.items():
        phys = res["physics"]
        assert S19_PHYSICS_KEYS | S21_PHYSICS_KEYS <= set(phys)
        assert phys["walls_built_rate"] == 1.0 and phys["wall_max_hp_mean"] == 100
        assert phys["wall_hp_mean"] == WALLS_BY_K[int(label[1:])]
        assert phys["medieval_walls_rate"] == 0.0 and phys["ram_owned_rate"] == 1.0
        assert phys["ram_rate"] <= phys["ram_owned_rate"] and phys["catapult_rate"] <= phys["catapult_owned_rate"]
        for p in res["policies"].values():
            assert S19_POLICY_KEYS | S21_POLICY_KEYS <= set(p)
            assert p["walls_down_rate"] is not None and p["walls_down_rate"] >= p["fall_rate"]
            assert p["wall_dmg_per_turn_mean"] + p["city_dmg_per_turn_mean"] == pytest.approx(
                p["dmg_per_turn_mean"], abs=0.01)
            assert p["wall_heal_per_turn_mean"] <= p["heal_per_turn_mean"] + 1e-9
    table = format_cliff_tables(a)
    for row in ("성벽 건설됨", "성벽 최대 HP 평균", "공성추 보유", "턴당 성벽 피해", "성벽 붕괴율 (성벽 있던 시작)"):
        assert f"| {row} |" in table


def test_king_assembly_is_deterministic_and_public_filtered() -> None:
    a, sa = collect_assembly_snapshots(difficulty="king", n=1, seed_start=1_500_000, max_seeds=12, min_units=4,
                                       max_dist=2)
    b, sb = collect_assembly_snapshots(difficulty="king", n=1, seed_start=1_500_000, max_seeds=12, min_units=4,
                                       max_dist=2)
    assert sa == sb == {"assembly": {"point": None, "min_units": 4, "max_dist": 2}}
    assert {k: [dumps(s) for s in v] for k, v in a.items()} == {k: [dumps(s) for s in v] for k, v in b.items()}
    assert set(a) == {"contact", "assembly", "hp150"} and len(a["assembly"]) == 1
    snap = a["assembly"][0]
    direct = play_to_siege_contact(_env(), _pol(), snap["seed"], max_turn=79, min_units=4, max_dist=2)
    assert direct is not None and dumps(direct) == dumps(snap)
    res = run_cliff({"assembly": a["assembly"]}, difficulty="king", random_repeats=1, horizon=4, specs=sa)
    assert res == run_cliff({"assembly": a["assembly"]}, difficulty="king", random_repeats=1, horizon=4, specs=sa)
    assert res["assembly"]["physics"]["n"] == 1


# ---------------------------------------------------------------- ③ real king summaries through --compare-json
@pytest.fixture(scope="module")
def king_summaries(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    d = tmp_path_factory.mktemp("s21_king")
    paths = {}
    for name in ("classic", "conquest"):
        paths[name] = d / f"king_medieval_{name}.json"
        assert replay_inspector.main(["--stage", "medieval", "--difficulty", "king", "--policy", name,
                                      "--seeds", "0:5", "--json", str(paths[name])]) == 0
    return paths


def test_king_compare_json_is_public_and_deterministic(king_summaries: dict[str, Path], tmp_path: Path,
                                                       capsys: pytest.CaptureFixture[str]) -> None:
    capsys.readouterr()
    sums = {k: json.loads(p.read_text(encoding="utf-8")) for k, p in king_summaries.items()}
    for s in sums.values():
        assert s["schema"] == "vic666reg.strategy_summary/1" and s["episodes"] == 5
        assert s["forbidden_keys"] == 0 and replay_inspector.forbidden_keys_in(s) == []
    outs, cards = [], []
    for i in range(2):
        out = tmp_path / f"diff{i}.json"
        assert replay_inspector.main(["--compare-json", str(king_summaries["classic"]),
                                      str(king_summaries["conquest"]), "--json", str(out)]) == 0
        cards.append(capsys.readouterr().out)
        outs.append(out.read_bytes())
    assert outs[0] == outs[1] and cards[0] == cards[1]
    diff = json.loads(outs[0])
    assert diff["forbidden_keys"] == 0 and replay_inspector.forbidden_keys_in(diff) == []
    assert "king" in cards[0] and "medieval" in cards[0] and "금지 키 0건" in cards[0]


def test_king_summaries_pass_discovery_report_strategy_diff(king_summaries: dict[str, Path], tmp_path: Path) -> None:
    from eval import discovery_report
    from tests.eval.test_discovery_report import _make_payload

    base = json.loads(king_summaries["classic"].read_text(encoding="utf-8"))
    cand = json.loads(king_summaries["conquest"].read_text(encoding="utf-8"))
    md = discovery_report.build_strategy_diff_markdown(base, cand, baseline_name="classic",
                                                       candidate_name="conquest")
    want = replay_inspector.format_comparison_card(
        replay_inspector.compare_summary_cards(base, cand, baseline_name="classic", candidate_name="conquest"))
    assert md == want
    payload = tmp_path / "eval_compare.json"
    payload.write_text(json.dumps(_make_payload("medieval")), encoding="utf-8")
    reports = []
    for i in range(2):
        out = tmp_path / f"report{i}.md"
        assert discovery_report.main([str(payload), "--strategy-diff", str(king_summaries["classic"]),
                                      str(king_summaries["conquest"]), "--out", str(out)]) == 0
        reports.append(out.read_text(encoding="utf-8"))
    assert reports[0] == reports[1] and "전략 비교" in reports[0] and "king" in reports[0]


# ---------------------------------------------------------------- ④ deity 90/90 fingerprints
@pytest.mark.parametrize("stage", ["ancient", "classical", "medieval"])
@pytest.mark.slow
def test_deity_fingerprints_unchanged(stage: str, deity_fp: DeityFingerprints) -> None:
    n, want = DEITY_FINGERPRINTS[stage]
    digest, out = deity_fp.legacy(stage)
    assert len(out) == 2 * n
    assert digest == want
