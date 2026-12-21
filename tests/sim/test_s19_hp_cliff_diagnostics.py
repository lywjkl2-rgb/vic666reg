"""S19: hp75 -> contact cliff physics diagnostic (sim/siege_anatomy.py, read-only).

The cliff helpers read hidden state for the developer report only. These tests pin that they (1) rebuild the
same reverse-curriculum starts as ``rl.relay`` (byte-identical snapshots), (2) leave every trajectory untouched
(state hash and observation bytes per step identical with / without the HP hooks), (3) keep an exact HP ledger,
(4) are deterministic, and (5) leave the deity 90/90 fingerprints unchanged.
"""

from __future__ import annotations

import json
from functools import cache
from typing import Any

import numpy as np
import pytest

from bridge.classic_policy import VICClassicConquestPolicy
from sim.env import Civ6EraEnv
from sim.random_agent import VICRandomPolicy
from sim.siege_anatomy import (
    CLIFF_POINTS,
    CLIFF_WINDOWS,
    cliff_label,
    cliff_rollout,
    cliff_state,
    collect_cliff_snapshots,
    format_cliff_tables,
    main,
    run_cliff,
)
from sim.snapshot_pool import dumps, play_to_siege_contact, siege_contact
from tests.sim.deity_fp import DeityFingerprints
from tests.sim.test_s16_medieval_walls_v035 import DEITY_FINGERPRINTS

POINTS = (150, None)


@cache
def _snaps() -> dict[str, list[dict[str, Any]]]:
    return collect_cliff_snapshots(n=2, points=POINTS, max_seeds=60)


def _env() -> Civ6EraEnv:
    return Civ6EraEnv({"stage": "medieval", "difficulty": "prince"})


def test_points_and_labels() -> None:
    assert CLIFF_POINTS == (75, 100, 125, 150, None)
    assert [cliff_label(t) for t in CLIFF_POINTS] == ["hp75", "hp100", "hp125", "hp150", "contact"]
    assert CLIFF_WINDOWS == (10, 14, 18, 22, 30)


def test_starts_match_rl_relay_generation() -> None:
    """Each start is byte-identical to the per-threshold ``play_to_siege_contact`` that ``rl.relay`` runs."""
    snaps = _snaps()
    assert [len(snaps[k]) for k in ("hp150", "contact")] == [2, 2]
    env = _env()
    for label, point in (("hp150", 150), ("contact", None)):
        for snap in snaps[label]:
            assert snap["seed"] >= 1_400_000 and snap["turn"] <= 79 and not snap["decision"]["done"]
            assert snap["relay_mode"] == "siege_contact"
            again = play_to_siege_contact(env, VICClassicConquestPolicy().select_action, snap["seed"],
                                          max_known_hp=point, max_turn=79)
            assert dumps(again) == dumps(snap)


def test_start_physics_uses_the_public_contact_target() -> None:
    env = _env()
    for label, point in (("hp150", 150), ("contact", None)):
        for snap in _snaps()[label]:
            env.load_snapshot(snap)
            st = cliff_state(env.world, point)
            assert st is not None
            hit = siege_contact(env.world, 2, 3, point)
            assert st["city_id"] == hit["city_id"] and st["own_combat_r3"] >= hit["units"] >= 2
            if point is not None:
                assert st["known_hp"] <= point
            assert st["total_hp"] == st["city_hp"] + st["wall_hp"] <= st["max_total_hp"]
            assert 0 <= st["own_melee_adjacent"] <= st["own_combat_r3"] <= st["own_combat_total"]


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
def test_rollout_hooks_do_not_change_the_trajectory(policy: str) -> None:
    snap = _snaps()["hp150"][0]

    def pol() -> Any:
        return VICClassicConquestPolicy().select_action if policy == "conquest" else VICRandomPolicy(3).select_action

    env = _env()
    seen: list[tuple[str, bytes]] = []
    fn = pol()

    def spy(obs: Any) -> int:
        seen.append((env.state_hash(), b"".join(np.ascontiguousarray(obs[k]).tobytes() for k in sorted(obs))))
        return int(fn(obs))

    rec = cliff_rollout(env, snap, spy, 150, horizon=6)
    assert rec is not None
    assert "_damage_city" not in vars(env.world) and "_heal_city" not in vars(env.world)  # hooks removed
    plain = _replay(snap, pol(), len(seen))
    assert seen == plain[: len(seen)]


def test_hp_ledger_is_exact() -> None:
    env = _env()
    checked = 0
    for label, point in (("hp150", 150), ("contact", None)):
        for snap in _snaps()[label]:
            for fn in (VICClassicConquestPolicy().select_action, VICRandomPolicy(1).select_action):
                r = cliff_rollout(env, snap, fn, point, horizon=8)
                assert r is not None
                if r["fell"]:
                    assert r["fell_turn"] is not None and r["end_total_hp"] is None
                    continue
                assert r["end_total_hp"] == (r["total_hp"] - r["player_city_dmg"] - r["player_wall_dmg"]
                                             - r["other_dmg"] + r["city_heal"] + r["wall_heal"])
                assert r["hp_by_turn"][0] == r["total_hp"] and r["turns_played"] <= 8
                assert 0 <= r["sieged_turns"] <= r["heal_turns"]
                checked += 1
    assert checked >= 4


def test_run_cliff_is_deterministic_and_well_formed() -> None:
    snaps = {k: v[:1] for k, v in _snaps().items()}
    a = run_cliff(snaps, random_repeats=2, horizon=6)
    b = run_cliff(snaps, random_repeats=2, horizon=6)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    for res in a.values():
        assert res["physics"]["n"] == 1
        assert res["policies"]["conquest"]["runs"] == 1 and res["policies"]["random"]["runs"] == 2
        for pol in res["policies"].values():
            within = [pol["fall_within"][str(k)] for k in CLIFF_WINDOWS]
            assert within == sorted(within)  # cumulative
    table = format_cliff_tables(a)
    assert "| 시작 물리 | hp150 | contact |" in table and "| conquest | hp150 | contact |" in table


def test_cliff_cli_smoke(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--cliff", "--cliff-n", "1", "--random-repeats", "1", "--cliff-horizon", "3",
                 "--cliff-max-seeds", "40"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("| 시작 물리 | hp75 | hp100 | hp125 | hp150 | contact |")


@pytest.mark.parametrize("stage", ["ancient", "classical", "medieval"])
@pytest.mark.slow
def test_deity_fingerprints_unchanged(stage: str, deity_fp: DeityFingerprints) -> None:
    n, want = DEITY_FINGERPRINTS[stage]
    digest, out = deity_fp.legacy(stage)
    assert len(out) == 2 * n
    assert digest == want


def test_compare_accepts_discovery_report_summary_aliases() -> None:
    """S19 fix: ``eval/discovery_report.py --strategy-diff`` fixtures use ``bd_mean`` / ``openings[kind]``."""
    from sim.replay_inspector import (
        compare_summary_cards,
        record_episode_trace,
        summarize_traces,
    )

    env = _env()
    real = summarize_traces([record_episode_trace(env, VICClassicConquestPolicy().select_action, s,
                                                  policy_name="conquest") for s in (0, 1)])
    alias = {k: v for k, v in real.items()
             if k not in ("behavior_descriptor_mean", "top_build_openings", "top_tech_openings",
                          "top_civic_openings")}
    alias["bd_mean"] = real["behavior_descriptor_mean"]
    alias["openings"] = {k: real[f"top_{k}_openings"] for k in ("build", "tech", "civic")}
    assert compare_summary_cards(real, alias) == compare_summary_cards(real, real)
    with pytest.raises(ValueError, match="bd_mean"):
        compare_summary_cards(real, {k: v for k, v in alias.items() if k != "bd_mean"})
