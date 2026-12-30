"""S69: opt-in ``ai_capital_wall_overflow_cap`` (CONTRACT v0.7 §9): no one-turn wall from the bank of an AI capital."""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest

from bridge.classic_policy import VICClassicConquestPolicy
from sim import t1_anatomy as t1
from sim.env import (
    _NOT_STATE_CONFIG,
    CONTRACT_VERSION_V06,
    V06_DEFAULTS,
    Civ6EraEnv,
)
from sim.l2_runner import check_public
from tests.sim.deity_fp import DeityFingerprints
from tests.sim.test_s16_medieval_walls_v035 import DEITY_FINGERPRINTS
from tests.sim.test_s33_v04_default_bundle import DEFAULT_FINGERPRINTS
from tests.sim.test_s44_v06a_optin import _add_city, _capital
from tests.sim.test_s47_v06b_b1 import EDGE, ROME, V06A, _digest
from tests.sim.test_s48_v06b_b2 import B1_DIGESTS
from tests.sim.test_s51_v06b_b5_war_weariness import B4, WEARY
from tests.sim.test_s52_weariness_cap_and_countdown import B5_DIGESTS
from tests.sim.test_s62_capital_walls_and_siege_anatomy import MAIN_HASHES

RULE = "ai_capital_wall_overflow_cap"
OFF, ON = {RULE: False}, {RULE: True}
CONFIG: dict[str, Any] = {"stage": "medieval", "max_turns": 120, "difficulty": "prince"}
KING = {**CONFIG, **t1.PRESETS["b1"], "difficulty": "king"}
BANK = 5000.0
SEEDS = {"seed_start": 210000, "episodes": 4, "jobs": 2}


def _play(env: Civ6EraEnv, obs: Any, turn: int = 999) -> Any:
    policy = VICClassicConquestPolicy()
    while not env.done and env.world.turn < turn:
        obs = env.step(policy.select_action(obs))[0]
    return obs


# ---------------------------------------------------------------- ① off = main
@pytest.mark.parametrize("difficulty", list(MAIN_HASHES))
def test_off_is_the_game_of_main(difficulty: str) -> None:
    env = Civ6EraEnv({**KING, "difficulty": difficulty, **OFF})
    _play(env, env.reset(seed=200001)[0])
    assert env.state_hash() == MAIN_HASHES[difficulty]


@pytest.mark.parametrize("base", [{}, t1.PRESETS["b1"], t1.PRESETS["b5"]])
def test_off_leaves_no_trace(base: dict[str, Any]) -> None:
    assert V06_DEFAULTS[RULE] is False and RULE not in _NOT_STATE_CONFIG
    envs = [Civ6EraEnv({**CONFIG, **base, **extra}) for extra in ({}, OFF)]
    for env in envs:
        env.reset(seed=1)
        assert RULE not in env.config and RULE not in env.v06
        assert env.world.ai_capital_wall_overflow_cap is False
    a, b = (json.dumps(e.export_snapshot()) for e in envs)
    assert a == b
    assert envs[0].state_hash() == envs[1].state_hash()


@pytest.mark.slow
@pytest.mark.parametrize("stage", ["ancient", "classical", "medieval"])
def test_deity_fingerprints_unchanged(stage: str, deity_fp: DeityFingerprints) -> None:
    assert deity_fp.legacy(stage)[0] == DEITY_FINGERPRINTS[stage][1]
    assert deity_fp.bundle(stage) == DEFAULT_FINGERPRINTS[stage]


@pytest.mark.slow
@pytest.mark.parametrize("difficulty", ["prince", "deity"])
@pytest.mark.parametrize(("preset", "want"), [("b1", B1_DIGESTS), ("b5", B5_DIGESTS)])
def test_v06_digests_unchanged(
    preset: str, want: dict[str, str], difficulty: str
) -> None:
    rules = {**V06A, **EDGE, **ROME} if preset == "b1" else {**B4, **WEARY}
    assert _digest({**rules, "difficulty": difficulty, **OFF}) == want[difficulty]


def test_invalid_values_are_refused() -> None:
    with pytest.raises(ValueError, match="must be a bool"):
        Civ6EraEnv({"stage": "medieval", RULE: 1})
    with pytest.raises(ValueError, match="needs stage"):
        Civ6EraEnv({"stage": "ancient", **ON})
    assert Civ6EraEnv({"stage": "ancient", **OFF}).config.get(RULE) is None


# ---------------------------------------------------------------- ② on: the bank of the capital
def _ai_turn_with_bank(
    cfg: dict[str, Any], turn: int, walled: bool
) -> dict[str, tuple[int, float, float, bool]]:
    """One AI turn in which every city of major 1 is idle with ``BANK``: (item, bank, production, walls after)."""
    env = Civ6EraEnv({**CONFIG, **cfg})
    env.reset(seed=0)
    w = env.world
    cap, other = _capital(w, 1), _add_city(w, 1)
    if walled:
        w._add_walls(cap)
    w.turn = turn
    names = {cap["id"]: "capital", other["id"]: "other"}
    for c in (cap, other):
        c["prod"], c["overflow"] = -1, BANK
    seen: dict[str, tuple[int, float, float]] = {}
    inner = w._city_turn

    def spy(c: dict[str, Any], y: dict[str, float]) -> None:
        if c["id"] in names:
            seen[names[c["id"]]] = (c["prod"], c["overflow"], y["prod"])
        inner(c, y)

    w._city_turn = spy  # type: ignore[method-assign]
    w._ai_turn()
    done = ("MEDIEVAL_WALLS" in cap["bld"]) if walled else bool(cap["walls"])
    return {k: (*v, done and k == "capital") for k, v in seen.items()}


@pytest.mark.parametrize(
    ("cfg", "turn", "walled"),
    [
        ({"difficulty": "king"}, 40, False),
        ({"difficulty": "prince", "ai_capital_walls": True}, 40, False),
        ({"difficulty": "deity"}, 40, False),
        ({"difficulty": "deity"}, 62, True),  # MEDIEVAL_WALLS, as ai_noncapital_walls
    ],
)
def test_the_bank_is_cut_to_one_turn_of_production(
    cfg: dict[str, Any], turn: int, walled: bool
) -> None:
    slot = Civ6EraEnv(CONFIG)
    slot.reset(seed=0)
    wall = slot.world.WALLS
    off = _ai_turn_with_bank({**cfg, **OFF}, turn, walled)
    on = _ai_turn_with_bank({**cfg, **ON}, turn, walled)
    assert off["capital"][:2] == (wall, BANK) and off["capital"][3]  # one-turn wall
    item, bank, production, done = on["capital"]
    assert item == wall and bank == production > 0.0 and not done
    # the bank of a city that does not start a wall is left alone
    assert on["other"][0] != wall and on["other"] == off["other"]
    assert on["other"][1] == BANK


@pytest.mark.parametrize("turn", [34, 40])
def test_only_a_wall_cuts_the_bank(turn: int) -> None:
    """Before T35, and on PRINCE without ``ai_capital_walls``, the capital keeps its bank."""
    difficulty = "king" if turn < 35 else "prince"
    off, on = (
        _ai_turn_with_bank({"difficulty": difficulty, **x}, turn, False)
        for x in (OFF, ON)
    )
    assert on == off and on["capital"][1] == BANK


def test_a_smaller_bank_is_kept() -> None:
    env = Civ6EraEnv({**KING, **ON})
    env.reset(seed=0)
    w, cap = env.world, _capital(env.world, 1)
    w.turn, cap["prod"], cap["overflow"] = 40, -1, 0.5
    bank = []
    inner = w._city_turn
    w._city_turn = lambda c, y: (  # type: ignore[method-assign]
        bank.append(c["overflow"]) if c["id"] == cap["id"] else None,
        inner(c, y),
    )
    w._ai_turn()
    assert bank == [0.5]


def test_ai_noncapital_walls_already_has_the_cap() -> None:
    """With ``ai_noncapital_walls`` (S43 §1.2) the switch changes nothing but its own config key."""
    snaps = []
    for extra in (OFF, ON):
        env = Civ6EraEnv({**KING, "ai_noncapital_walls": True, **extra})
        _play(env, env.reset(seed=210001)[0], 60)
        snap = env.export_snapshot()
        assert snap["config"].pop(RULE, False) is extra[RULE]
        snaps.append(json.dumps(snap))
    assert snaps[0] == snaps[1]


# ---------------------------------------------------------------- ③ whole games, snapshots, the tool
@pytest.fixture(scope="module")
def reports() -> dict[str, dict[str, Any]]:
    return {
        name: t1.run_anatomy(difficulty="king", rules_on=rules, **SEEDS)
        for name, rules in (("off", []), ("on", [RULE]))
    }


def test_no_king_capital_finishes_a_wall_in_one_turn(
    reports: dict[str, dict[str, Any]],
) -> None:
    turns = {
        k: [n for g in r["games"] for n in g["ai_walls"]["build_turns"]]
        for k, r in reports.items()
    }
    assert 1 in turns["off"] and min(turns["on"]) >= 2
    assert len(turns["on"]) == len(turns["off"]) > 0


def test_rule_switch(reports: dict[str, dict[str, Any]]) -> None:
    assert RULE in t1.ABLATION_RULES
    assert not any(RULE in p for p in t1.PRESETS.values())
    assert reports["on"]["v06_options"] == {**t1.PRESETS["b1"], **ON}
    assert reports["off"]["v06_options"] == t1.PRESETS["b1"]
    assert f"b1 +{RULE}" in t1.render([reports["on"]])
    check_public(reports["on"])


def test_snapshots_carry_the_rule_and_continue_the_same_game() -> None:
    env = Civ6EraEnv({**KING, **ON})
    obs = _play(env, env.reset(seed=210001)[0], 34)  # before the first wall
    snap = json.loads(json.dumps(env.export_snapshot()))
    assert snap["config"][RULE] is True and env.v06[RULE] is True
    assert snap["contract_version"] == CONTRACT_VERSION_V06
    twin = Civ6EraEnv({**KING, **ON})
    obs2, _ = twin.reset(options={"snapshot": copy.deepcopy(snap)})
    assert twin.world.ai_capital_wall_overflow_cap is True
    assert twin.state_hash() == env.state_hash()
    _play(env, obs, 60)
    _play(twin, obs2, 60)
    assert twin.state_hash() == env.state_hash()

    for cfg, taken in ((KING, snap), ({**KING, **ON}, None)):
        other = Civ6EraEnv(cfg)
        if taken is None:  # a snapshot of the other rules, the other way round
            plain = Civ6EraEnv(KING)
            plain.reset(seed=1)
            taken = plain.export_snapshot()
        with pytest.raises(ValueError, match=RULE):
            other.reset(options={"snapshot": taken})
