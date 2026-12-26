"""S53: ``sim/l2_runner.py`` with the CONTRACT v0.6 rules (v0.6a, b1 ~ b5) and 20 city columns as opt-ins.

The byte-identical default is also pinned by ``test_s34_v04_cli_and_king_anatomy.py`` (ancient, T12); here the
medieval default is compared with the pre-S53 payload construction. No simulator rule is touched by S53.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from bridge.classic_policy import VICClassicConquestPolicy
from sim import l2_runner
from sim.env import LEGACY_OBS_LAYOUTS, V06_DEFAULTS, Civ6EraEnv
from sim.replay_inspector import builtin_policy
from sim.world import PLAYER, World
from tests.sim.test_s44_v06a_optin import _add_city, _capital
from tests.sim.test_s48_v06b_b2 import _war
from tests.sim.test_s50_v06b_b4_amenities import WIDE, _clear_luxuries
from tests.sim.test_s51_v06b_b5_war_weariness import WEARY, _set
from tests.sim.test_s52_weariness_cap_and_countdown import LOYAL, _conquer

# sha256[:24] of the CLI output of main ce17657 (before S53) for DEFAULT_ARGV
PRE_S53 = "a01fd9e7b260ba9c53fb5149"
DEFAULT_ARGV = ["--stage", "medieval", "--difficulty", "prince", "--policy", "conquest"]
DEFAULT_ARGV += ["--seed", "0", "--max-turns", "30"]
RULES = [
    "--ai-noncapital-walls",
    "--continue-after-capital",
    "--conquest-edge-fixes",
    "--rome-capture-effects",
    "--peace-treaty",
    "--loyalty",
    "--amenities",
    "--war-weariness",
]
ALL_ARGV = ["--stage", "medieval", "--difficulty", "prince", "--policy", "conquest"]
ALL_ARGV += ["--seed", "3", *RULES, "--victory-capitals", "2"]
ALL_ARGV += ["--timeout-reward-mode", "yield_gap", "--obs-cities-columns", "20"]
NEW_KEYS = {"v06_options", "l2_v06", "obs_cities_columns"}


def _cli(tmp_path: Path, argv: list[str], name: str = "out.json") -> bytes:
    out = tmp_path / name
    assert l2_runner.main([*argv, "--out", str(out)]) == 0
    return out.read_bytes()


def _sample(w: World) -> dict[str, Any]:
    check = l2_runner.V06Checklist(w)
    check.sample()
    out = check.result()
    l2_runner.check_public(out)
    return out


# ---------------------------------------------------------------- ① defaults
def test_the_default_output_is_unchanged(tmp_path: Path) -> None:
    plain = _cli(tmp_path, DEFAULT_ARGV)
    digest = hashlib.sha256(plain.replace(b"\r\n", b"\n")).hexdigest()[:24]
    assert digest == PRE_S53
    named = ["--victory-capitals", "ALL", "--timeout-reward-mode", "sparse"]
    named += ["--obs-cities-columns", "16"]
    assert _cli(tmp_path, [*DEFAULT_ARGV, *named], "named.json") == plain
    assert not NEW_KEYS & set(json.loads(plain))


def test_every_v06_rule_has_a_flag_that_is_off() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    l2_runner.add_v06_args(ap)
    args = ap.parse_args([])
    assert {k: getattr(args, k) for k in V06_DEFAULTS} == V06_DEFAULTS
    args.stage = "ancient"  # nothing switched on: ancient stays allowed
    env = Civ6EraEnv({"stage": "ancient", **l2_runner.v06_config(args)})
    assert env.config == Civ6EraEnv({"stage": "ancient"}).config


def test_only_medieval_120_sets_the_horizon(tmp_path: Path) -> None:
    base = ["--policy", "random", "--seed", "0"]
    cut = json.loads(_cli(tmp_path, ["--stage", "medieval", *base, "--max-turns", "3"]))
    assert (cut["max_turns"], cut["turn_limit"]) == (80, 3)
    argv = ["--stage", "ancient", *base, "--max-turns", "120"]  # as before S53
    old = json.loads(_cli(tmp_path, argv))
    assert (old["max_turns"], old["turn_limit"]) == (30, 120)


# ---------------------------------------------------------------- ② everything on
@pytest.mark.slow
def test_all_rules_t120(tmp_path: Path) -> None:
    raw = _cli(tmp_path, [*ALL_ARGV, "--max-turns", "120"])
    got = json.loads(raw)
    l2_runner.check_public(got)
    assert (got["max_turns"], got["turn_limit"], got["complete"]) == (120, None, True)
    assert got["obs_cities_columns"] == 20
    on = {k: True for k, v in V06_DEFAULTS.items() if v is False}
    assert got["v06_options"] == {
        **on,
        "victory_capitals": 2,
        "timeout_reward_mode": "yield_gap",
    }
    assert "reward" not in raw.decode().replace("timeout_reward_mode", "")

    # the same game without the runner: same end, and the counters are the env's own
    cfg = {"stage": "medieval", "difficulty": "prince", "max_turns": 120}
    env = Civ6EraEnv({**cfg, **LEGACY_OBS_LAYOUTS, **WIDE, **got["v06_options"]})
    pol = VICClassicConquestPolicy()
    obs, info = env.reset(seed=3)
    while not env.done:
        obs, *_, info = env.step(pol.select_action(obs))
    end = info["episode_metrics"]
    assert got["outcome"] == {k: end[k] for k in l2_runner.OUTCOME_FIELDS}
    counts = got["l2_v06"]["counts"]
    assert counts["captured_cities"] == end["captured_enemy_cities"] > 0
    assert counts["wars_declared"] == end["wars_declared_by_player"]
    for k in (
        "peace_count",
        "peace_refusals",
        "war_turns",
        "loyalty_cities_gained",
        "loyalty_cities_lost",
    ):
        assert counts[k] == end[k]

    v06 = got["l2_v06"]
    amen = v06["amenities"]
    city_turns = sum(r["city_turns"] for r in amen["by_level"].values())
    by_pop = amen["by_pop"].values()
    assert city_turns == sum(n for row in by_pop for n in row["surplus"].values())
    assert city_turns == sum(r["city_turns"] for r in v06["loyalty"].values())
    assert amen["by_pop"]["3"]["need"] == 1  # S52 §6 #1
    for row in v06["war_weariness"]["at_war_by_origin_and_pop"].values():
        assert all(int(n) <= r["limit"] for r in row.values() for n in r["lost"])
    trace = v06["war_weariness"]["trace"]
    assert [r["turn"] for r in trace] == sorted({r["turn"] for r in trace})
    for r in trace:
        assert r["points"] == sum(r["points_by_opponent"])
        assert r["amenities_before_limits"] == r["points"] // 400
        assert r["amenities_lost"] <= r["amenities_before_limits"]


def test_the_checklist_does_not_change_the_game() -> None:
    cfg = {"stage": "medieval", "difficulty": "prince", **WEARY, **LOYAL}
    cfg["peace_treaty"] = True
    env, plain = Civ6EraEnv(cfg), Civ6EraEnv(cfg)
    l2_runner.run_l2_trajectory(env, builtin_policy("conquest", 1), 1, max_turns=35)
    pol = builtin_policy("conquest", 1)
    obs, _ = plain.reset(seed=1)
    while plain.world.turn <= 35:
        obs, *_ = plain.step(pol(obs))
    assert env.state_hash() == plain.state_hash()


def test_sections_follow_the_rules_that_are_on(tmp_path: Path) -> None:
    base = ["--stage", "classical", "--difficulty", "prince", "--max-turns", "2"]
    for flags, sections in {
        ("--conquest-edge-fixes",): set(),
        ("--loyalty",): {"loyalty"},
        ("--amenities",): {"amenities"},
        ("--amenities", "--war-weariness"): {"amenities", "war_weariness"},
    }.items():
        got = json.loads(_cli(tmp_path, [*base, *flags]))
        assert set(got["l2_v06"]) == {"sampled_turns", "counts"} | sections
        assert set(got["v06_options"]) == {f[2:].replace("-", "_") for f in flags}
        assert "obs_cities_columns" not in got
        assert got["l2_v06"]["sampled_turns"] == 3  # the starts of T1, T2 and T3


# ---------------------------------------------------------------- ③ the numbers of S52 §6
def test_weariness_by_origin_population_and_place() -> None:
    env = _war(**WEARY, **LOYAL)
    w = env.world
    _clear_luxuries(w)
    _capital(w, PLAYER)["pop"] = 4  # need 1
    _conquer(w, 1, 3)  # limit 4
    _conquer(w, 1, 2)  # no need, no loss (#4)
    joined = _add_city(w, 1, pop=3)
    w._defect_city(joined, PLAYER)
    _set(w, 6 * 400, 100)
    w.p["weary_at"] = [joined["r"], joined["c"]]
    out = _sample(w)
    war = out["war_weariness"]
    assert war["at_war_by_origin_and_pop"] == {
        "founded": {"4": {"limit": 1, "lost": {"0": 1}}},
        "conquered": {
            "3": {"limit": 4, "lost": {"2": 1}},
            "2": {"limit": 0, "lost": {"0": 1}},
        },
        "joined_by_loyalty": {"3": {"limit": 4, "lost": {"4": 1}}},
    }
    assert war["equal_pop_pairs"] == {
        "pairs": 1,
        "nearer_first": 1,
        "farther_first": 0,
        "same_distance": 0,
    }
    assert war["trace"] == [
        {
            "turn": w.turn,
            "wars": 1,
            "points": 2500,
            "points_by_opponent": [2400, 100],
            "amenities_before_limits": 6,
            "amenities_lost": 6,
            "latest_combat_place": "own_city",
        }
    ]
    assert out["amenities"]["by_pop"]["4"] == {"need": 1, "surplus": {"1": 1}}
    assert out["counts"]["loyalty_cities_gained"] == 1


# ---------------------------------------------------------------- ④ refusals
@pytest.mark.parametrize(
    "argv",
    [
        *(["--stage", "ancient", flag] for flag in RULES),
        ["--stage", "ancient", "--amenities", "--war-weariness"],
        ["--stage", "ancient", "--timeout-reward-mode", "yield_gap"],
        ["--stage", "ancient", "--victory-capitals", "1"],
        ["--stage", "medieval", "--war-weariness"],
        ["--stage", "medieval", "--victory-capitals", "1"],
        ["--stage", "medieval", "--continue-after-capital", "--victory-capitals", "8"],
        ["--stage", "medieval", "--timeout-reward-mode", "dense"],
        ["--stage", "medieval", "--obs-cities-columns", "18"],
    ],
    ids=" ".join,
)
def test_illegal_combinations_are_refused(
    argv: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "no.json"
    with pytest.raises(SystemExit) as e:
        l2_runner.main([*argv, "--max-turns", "2", "--out", str(out)])
    assert e.value.code == 2 and not out.exists()
    assert "error:" in capsys.readouterr().err


# ---------------------------------------------------------------- ⑤ public knowledge only
def test_what_happens_in_the_fog_does_not_show() -> None:
    env = _war(**WEARY, **LOYAL, peace_treaty=True, conquest_edge_fixes=True)
    w = env.world
    _capital(w, PLAYER)["pop"] = 5
    _set(w, 3 * 400)
    before = _sample(w)
    hidden = _add_city(w, 2, pop=20)
    assert not w.visible[hidden["r"], hidden["c"]]
    hidden["orig_owner"] = 3  # conquered out of sight
    for a, b in ((2, 3), (4, 5)):  # a war of two other civs
        w._fight_end(w._fight_begin(a, b, hidden["r"], hidden["c"]))
    # the opponent is eliminated out of sight: still an enemy as far as the player knows
    foe = next(pid for pid in range(1, w.n_major) if w.players[pid]["at_war"])
    w.players[foe]["alive"] = False
    assert w.players[foe]["defeat_known"] is False
    w.yields_dirty = True
    assert _sample(w) == before


def test_no_identity_or_place_of_another_civ_is_written(tmp_path: Path) -> None:
    argv = [*ALL_ARGV, "--max-turns", "40"]
    got = json.loads(_cli(tmp_path, argv))["l2_v06"]

    def keys(x: Any) -> set[str]:
        if isinstance(x, dict):
            return set(x) | {k for v in x.values() for k in keys(v)}
        return {k for v in x for k in keys(v)} if isinstance(x, list) else set()

    hidden = {"id", "city_id", "owner", "orig_owner", "pid", "r", "c", "weary_at"}
    hidden |= {"yield_gap", "alive", "defeat_mil", "defeat_known"}
    assert got["war_weariness"]["trace"] and not keys(got) & hidden
