"""S44: opt-in CONTRACT v0.6a rules (S43 design, H49 §3 decisions).

Four config switches, all off by default: ``ai_noncapital_walls``, ``continue_after_capital`` (with the five S43
§2.2 fixes and the fogged-razing memory fix), ``victory_capitals`` and ``timeout_reward_mode``. With every switch at
its default -- omitted or explicit -- the config, state hash, snapshot tag and deity 90/90 fingerprints are pre-S44.
"""

from __future__ import annotations

import copy
import json
from typing import Any

import numpy as np
import pytest

from sim.env import (
    CONTRACT_VERSION,
    CONTRACT_VERSION_V06,
    V06_DEFAULTS,
    Civ6EraEnv,
)
from sim.random_agent import VICRandomPolicy
from sim.snapshot_pool import SnapshotPool
from sim.world import PLAYER, World
from tests.sim.deity_fp import DeityFingerprints
from tests.sim.test_s16_medieval_walls_v035 import DEITY_FINGERPRINTS

WALLS_SLOT = 13
CONT: dict[str, Any] = {"stage": "medieval", "continue_after_capital": True}
ALL_ON: dict[str, Any] = {
    **CONT,
    "ai_noncapital_walls": True,
    "victory_capitals": 2,
    "timeout_reward_mode": "yield_gap",
}


def _start(seed: int = 0, **cfg: Any) -> Civ6EraEnv:
    """A fresh game in which the player has founded its capital."""
    env = Civ6EraEnv({**CONT, **cfg})
    env.reset(seed=seed)
    w = env.world
    u = next(u for u in w.units_of(PLAYER).values() if u["type"] == w.SETTLER)
    r, c = u["r"], u["c"]
    w.remove_unit(u["id"])
    w.found_city(PLAYER, r, c)
    w.refresh_vision()
    return env


def _capital(w: World, pid: int) -> dict[str, Any]:
    return w.cities[w.players[pid]["capital"]]


def _add_city(w: World, pid: int, pop: int = 1) -> dict[str, Any]:
    """Found one more city of ``pid`` on the first legal tile (row-major order)."""
    for r, c in np.argwhere((w.settle_block == 0) & w.grid.onmap):
        if (
            w.can_settle(pid, int(r), int(c))
            and w.mil[r, c] < 0
            and w.civ[r, c] < 0
            and not w.visible[r, c]
        ):
            ct = w.cities[w.found_city(pid, int(r), int(c))]
            ct["pop"] = pop
            return ct
    raise AssertionError("no free tile")


def _play(
    env: Civ6EraEnv, obs: dict[str, np.ndarray], policy: VICRandomPolicy, n: int
) -> list[str]:
    out = []
    for i in range(n):
        if env.done:
            break
        obs, *_ = env.step(policy.select_action(obs))
        if i % 25 == 0:
            out.append(env.state_hash())
    return [*out, env.state_hash()]


# ---------------------------------------------------------------- ① defaults are pre-S44
@pytest.mark.parametrize("stage", ["ancient", "classical", "medieval"])
@pytest.mark.slow
def test_deity_fingerprints_unchanged(stage: str, deity_fp: DeityFingerprints) -> None:
    n, want = DEITY_FINGERPRINTS[stage]
    digest, out = deity_fp.legacy(stage)
    assert len(out) == 2 * n and digest == want


def test_defaults_leave_no_trace_in_config_state_or_tag() -> None:
    plain, explicit = (
        Civ6EraEnv({"stage": "medieval"}),
        Civ6EraEnv({"stage": "medieval", **V06_DEFAULTS}),
    )
    assert plain.config == explicit.config and not set(V06_DEFAULTS) & set(plain.config)
    assert plain.v06 == explicit.v06
    assert plain.v06.items() <= V06_DEFAULTS.items()  # S47 keys appear only when on
    obs, _ = plain.reset(seed=3)
    obs2, _ = explicit.reset(seed=3)
    assert _play(plain, obs, VICRandomPolicy(3), 400) == _play(
        explicit, obs2, VICRandomPolicy(3), 400
    )
    a, b = plain.export_snapshot(), explicit.export_snapshot()
    assert json.dumps(a) == json.dumps(b)
    assert a["contract_version"] == CONTRACT_VERSION == "0.3.5" and "yield_gap" not in a


@pytest.mark.parametrize(
    "opt",
    [
        {"ai_noncapital_walls": True},
        {"continue_after_capital": True},
        {"continue_after_capital": True, "victory_capitals": 3},
        {"timeout_reward_mode": "yield_gap"},
    ],
)
def test_switched_on_options_enter_config_and_tag(opt: dict[str, Any]) -> None:
    env = Civ6EraEnv({"stage": "medieval", **opt})
    env.reset(seed=0)
    snap = env.export_snapshot()
    assert {k: v for k, v in snap["config"].items() if k in V06_DEFAULTS} == opt
    assert (
        snap["contract_version"]
        == env.contract_version
        == CONTRACT_VERSION_V06
        == "0.6"
    )
    assert env.get_observation()["cities"].shape == (
        8,
        16,
    )  # H49 §3 #4: 20 columns are v0.6b only


@pytest.mark.parametrize(
    "bad",
    [
        {"ai_noncapital_walls": 1},
        {"continue_after_capital": "yes"},
        {"victory_capitals": 2},  # without continue_after_capital
        {"continue_after_capital": True, "victory_capitals": 0},
        {"continue_after_capital": True, "victory_capitals": 8},
        {"continue_after_capital": True, "victory_capitals": True},
        {"continue_after_capital": True, "victory_capitals": "some"},
        {"timeout_reward_mode": "dense"},
        {"timeout_reward_mode": "yield_gap", "reward_mode": "stage1_neutral_end"},
        {"stage": "ancient", "continue_after_capital": True},
        {"stage": "ancient", "ai_noncapital_walls": True},
    ],
)
def test_invalid_options_are_refused(bad: dict[str, Any]) -> None:
    with pytest.raises(
        ValueError,
        match="victory_capitals|timeout_reward_mode|must be a bool|needs stage",
    ):
        Civ6EraEnv({"stage": "medieval", **bad})


# ---------------------------------------------------------------- ② ai_noncapital_walls
def _wall_starts(
    difficulty: str, seed: int, until: int = 78
) -> tuple[list[dict[str, Any]], str]:
    """Every wall an AI major starts, seen at the moment its city turn runs (concurrency is checked there)."""
    env = Civ6EraEnv(
        {"stage": "medieval", "difficulty": difficulty, "ai_noncapital_walls": True}
    )
    obs, _ = env.reset(seed=seed)
    w = env.world
    starts: list[dict[str, Any]] = []
    inner = w._city_turn

    def spy(city: dict[str, Any], y: dict[str, float]) -> None:
        if 1 <= city["owner"] < w.n_major and city["prod"] == WALLS_SLOT:
            building = [
                c
                for c in w.owner_alive_cities(city["owner"])
                if w.cities[c]["prod"] == WALLS_SLOT
            ]
            assert building == [city["id"]]  # one wall per civ at a time
            if city["prog"][WALLS_SLOT] == 0.0:
                assert city["overflow"] <= y["prod"] + 1e-9
                starts.append(
                    {
                        "turn": w.turn,
                        "capital": city["capital"],
                        "medieval": city["walls"],
                    }
                )
        inner(city, y)

    w._city_turn = spy  # type: ignore[method-assign]
    pol = VICRandomPolicy(seed)
    while not env.done and w.turn < until:
        obs, *_ = env.step(pol.select_action(obs))
    return starts, env.state_hash()


@pytest.mark.parametrize(
    ("difficulty", "ancient", "medieval"),
    [
        ("prince", None, None),
        ("king", 50, None),
        ("emperor", 45, None),
        ("deity", 40, 70),
    ],
)
def test_noncapital_wall_unlock_turns_by_difficulty(
    difficulty: str, ancient: int | None, medieval: int | None
) -> None:
    starts: list[dict[str, Any]] = []
    for seed in (0, 2):
        starts += _wall_starts(difficulty, seed)[0]
    for level, turn in ((False, ancient), (True, medieval)):
        got = [s["turn"] for s in starts if not s["capital"] and s["medieval"] is level]
        assert (min(got) >= turn if turn is not None else True) and bool(got) is (
            turn is not None
        )
    assert all(
        s["turn"] >= (62 if s["medieval"] else 35) for s in starts if s["capital"]
    )


def test_noncapital_walls_are_deterministic() -> None:
    assert _wall_starts("deity", 2) == _wall_starts("deity", 2)


def _deity_civ(
    turn: int,
) -> tuple[World, dict[str, Any], dict[str, Any], dict[str, Any]]:
    w = _start(ai_noncapital_walls=True).world
    a, b = _add_city(w, 1), _add_city(w, 1)
    w.turn = turn
    return w, _capital(w, 1), a, b


def test_wall_order_is_capital_then_city_id_one_at_a_time() -> None:
    w, cap, a, b = _deity_civ(40)
    ids = w.owner_alive_cities(1)
    assert w._ai_wall_turn(1, cap, ids)
    assert not w._ai_wall_turn(1, a, ids)  # the capital's own wall is still missing
    cap["prod"] = WALLS_SLOT
    assert not w._ai_wall_turn(1, a, ids)
    cap["prod"] = -1
    w._add_walls(cap)
    assert w._ai_wall_turn(1, a, ids) and w._ai_wall_turn(1, b, ids)
    a["prod"] = WALLS_SLOT  # the lower id comes first in the AI loop
    assert not w._ai_wall_turn(1, b, ids)
    w.turn = (
        62  # a new capital wall level waits for the running wall, then goes first again
    )
    assert not w._ai_wall_turn(1, cap, ids)
    a["prod"] = -1
    assert w._ai_wall_turn(1, cap, ids) and not w._ai_wall_turn(1, a, ids)


@pytest.mark.parametrize("is_capital", [True, False])
def test_banked_production_is_capped_when_a_wall_starts(is_capital: bool) -> None:
    w, cap, a, _ = _deity_civ(40)
    city = cap if is_capital else a
    for ct in (w.cities[i] for i in w.owner_alive_cities(1)):
        ct["prod"] = w.WARRIOR
    if not is_capital:
        w._add_walls(cap)
    city["prod"], city["overflow"] = -1, 5000.0
    seen = []
    inner = w._city_turn

    def spy(ct: dict[str, Any], y: dict[str, float]) -> None:
        if ct["id"] == city["id"]:
            seen.append((ct["prod"], ct["overflow"], y["prod"]))
        inner(ct, y)

    w._city_turn = spy  # type: ignore[method-assign]
    w._ai_turn()
    assert (
        len(seen) == 1 and seen[0][0] == WALLS_SLOT and seen[0][1] == seen[0][2] > 0.0
    )


# ---------------------------------------------------------------- ③ S43 §2.2: the five fixes
def test_fix1_banked_production_is_not_captured() -> None:
    for on in (True, False):
        env = _start(continue_after_capital=on)
        city = _add_city(env.world, 1)
        city["overflow"] = 77.0
        env.world._capture_city(PLAYER, city)
        assert city["overflow"] == (
            0.0 if on else 77.0
        )  # off: the pre-S44 behaviour is kept


def test_fix2_capital_count_is_what_the_player_holds_now() -> None:
    for on in (True, False):
        env = _start(continue_after_capital=on)
        w = env.world
        cap = _capital(w, 1)
        _add_city(w, 1)
        counts = []
        for owner in (PLAYER, 1, PLAYER):  # taken, lost, retaken
            w._capture_city(owner, cap)
            counts.append(w.p["captured_ai_capitals"])
        assert counts == ([1, 0, 1] if on else [1, 1, 2])
    env = _start()
    w = env.world
    _add_city(w, 1)
    cap = _capital(w, 1)
    w._capture_city(PLAYER, cap)
    w._capture_city(w.BARB, cap)  # razed while held
    assert (
        w.p["captured_ai_capitals"] == 0 and cap["id"] not in w.ai_original_capitals()
    )


def test_fix3_only_the_first_city_is_an_original_capital() -> None:
    for on in (True, False):
        w = _start(continue_after_capital=on).world
        w._destroy_city(_capital(w, 1))
        while w.owner_alive_cities(1):
            w._destroy_city(w.cities[w.owner_alive_cities(1)[0]])
        again = _add_city(w, 1)
        assert (
            again["capital"] and "PALACE" in again["bld"]
        )  # it is the seat of government ...
        assert again["orig_capital"] is (not on)  # ... but not a new conquest target
        assert (again["id"] in w.ai_original_capitals()) is (not on)


@pytest.mark.parametrize("razed", [False, True])
def test_fix4_palace_moves_to_the_most_populous_city(razed: bool) -> None:
    w = _start().world
    small, big, tie = _add_city(w, 1, 2), _add_city(w, 1, 6), _add_city(w, 1, 6)
    cap = _capital(w, 1)
    w._capture_city(w.BARB if razed else PLAYER, cap)
    assert (
        w.players[1]["capital"] == big["id"]
        and big["capital"]
        and big["bld"].count("PALACE") == 1
    )
    assert not big["orig_capital"] and not small["capital"] and not tie["capital"]
    assert not cap["capital"] or razed
    w.turn = 40  # the AI goes on from its new capital (walls, retreat point)
    assert w._ai_next_wall_open(big)
    off = _start(continue_after_capital=False).world
    _add_city(off, 1, 6)
    off._capture_city(PLAYER, _capital(off, 1))
    assert off.players[1]["capital"] == -1


def test_fix5_an_eliminated_civ_leaves_no_units() -> None:
    for on in (True, False):
        w = _start(continue_after_capital=on).world
        w.spawn_unit(1, w.RAM, *w.players[1]["start"], near=True, radius=3)
        assert w.owner_units(1)
        n_other = len(w.units) - len(w.owner_units(1))
        for cid in w.owner_alive_cities(1):
            w._capture_city(PLAYER, w.cities[cid])
        assert not w.players[1]["alive"]
        assert bool(w.owner_units(1)) is (not on)
        if on:
            assert len(w.units) == n_other
            for layer in (w.mil, w.civ, w.sup):  # no dangling occupancy
                assert set(layer[layer >= 0].tolist()) <= set(w.units)


# ---------------------------------------------------------------- ③ victory condition
def test_first_capital_no_longer_ends_the_game_and_k2_does() -> None:
    env = _start(victory_capitals=2)
    w = env.world
    w._capture_city(PLAYER, _capital(w, 1))
    env._check_defeat(after_end_turn=False)
    assert not env.done
    w._capture_city(PLAYER, _capital(w, 2))
    env._check_defeat(after_end_turn=False)
    assert env.done and env.won and env.terminated and env._reward() == 1.0
    assert env.episode_metrics()["captured_ai_capitals"] == 2


def test_all_needs_every_existing_original_capital() -> None:
    env = _start()
    w = env.world
    caps = w.ai_original_capitals()
    assert len(caps) == w.n_major - 1 == 7
    w._capture_city(
        w.BARB, w.cities[caps[0]]
    )  # razed by barbarians: no longer required
    for cid in caps[1:]:
        env._check_defeat(after_end_turn=False)
        assert not env.done
        w._capture_city(PLAYER, w.cities[cid])
    env._check_defeat(after_end_turn=False)
    assert env.done and env.won


def test_razed_capitals_alone_never_win_and_lost_capital_loses() -> None:
    env = _start()
    w = env.world
    for cid in w.ai_original_capitals():
        w._capture_city(w.BARB, w.cities[cid])
    env._check_defeat(after_end_turn=False)
    assert not env.done and not w.conquest_victory("all")
    env = _start(victory_capitals=1)
    w = env.world
    w._capture_city(PLAYER, _capital(w, 1))
    w._capture_city(2, _capital(w, PLAYER))  # the own original capital must be kept
    env._check_defeat(after_end_turn=False)
    assert env.done and not env.won and env._reward() == -1.0


# ---------------------------------------------------------------- ③ yield-gap time-out reward
def _roll_out(
    env: Civ6EraEnv, seed: int
) -> list[tuple[float, bool, bool, dict[str, Any], dict[str, np.ndarray]]]:
    obs, _ = env.reset(seed=seed)
    pol = VICRandomPolicy(seed)
    out = []
    while not env.done:
        obs, r, term, trunc, info = env.step(pol.select_action(obs))
        out.append((r, term, trunc, info, obs))
    return out


def test_yield_gap_is_paid_once_at_the_time_out_and_never_shown() -> None:
    cfg = {"stage": "medieval", "difficulty": "prince", "max_turns": 25}
    runs = {}
    for mode in ("sparse", "yield_gap"):
        env = Civ6EraEnv({**cfg, "timeout_reward_mode": mode})
        runs[mode] = (_roll_out(env, 1), env)
    (sparse, _), (gap, env) = runs["sparse"], runs["yield_gap"]
    assert len(sparse) == len(gap) and gap[-1][2] and sparse[-1][0] == 0.0
    assert all(r == 0.0 for r, *_ in gap[:-1])
    tot, ai = env.world.yield_gap["total"], env.world.yield_gap["ai"]
    mean = sum(tot[i] for i in ai) / len(ai)
    assert (
        gap[-1][0]
        == pytest.approx(0.5 * (tot[PLAYER] - mean) / (tot[PLAYER] + mean))
        != 0.0
    )
    assert -0.5 <= gap[-1][0] <= 0.5 and min(tot) > 0.0
    for x, y in zip(
        sparse, gap, strict=True
    ):  # observation and info are identical with and without the mode
        assert json.dumps(x[3], sort_keys=True) == json.dumps(y[3], sort_keys=True)
        assert all(np.array_equal(x[4][k], y[4][k]) for k in x[4])


def test_yield_gap_bounds_and_undefined_cases() -> None:
    w = _start(timeout_reward_mode="yield_gap").world
    gap = w.yield_gap
    n = len(gap["ai"])
    for player, ai, want in (
        (0.0, 0.0, 0.0),
        (9.0, 0.0, 0.5),
        (0.0, 9.0, -0.5),
        (30.0, 10.0, 0.25),
    ):
        gap["total"] = [player] + [ai] * n
        assert w.yield_gap_reward(0.5) == pytest.approx(want)
    gap["ai"] = []
    assert w.yield_gap_reward(0.5) == 0.0


def test_yield_gap_survives_a_restore_and_can_restart_at_a_relay() -> None:
    env = Civ6EraEnv({"stage": "medieval", "timeout_reward_mode": "yield_gap"})
    obs, _ = env.reset(seed=2)
    pol = VICRandomPolicy(2)
    while env.world.turn < 10:
        obs, *_ = env.step(pol.select_action(obs))
    snap = json.loads(json.dumps(env.export_snapshot()))
    env.load_snapshot(snap)
    assert env.world.yield_gap == snap["yield_gap"] and snap["yield_gap"]["t0"] == 1
    env.reset(options={"snapshot": snap, "restart_yield_gap": True})
    assert env.world.yield_gap["t0"] == 10 and not any(env.world.yield_gap["total"])


# ---------------------------------------------------------------- P1: a city razed in the fog (FoW)
def _city_rows(env: Civ6EraEnv) -> int:
    return int(env._build_obs()["cities_mask"].sum())


@pytest.mark.parametrize("on", [True, False])
def test_city_razed_out_of_sight_stays_remembered(on: bool) -> None:
    env = _start(continue_after_capital=on)
    w = env.world
    city = _add_city(w, 1)
    w._update_known_cities([city["id"]])  # seen earlier, in the fog now
    assert not w.visible[city["r"], city["c"]]
    before, obs = _city_rows(env), env._build_obs()["cities"]
    w._destroy_city(city)
    w.refresh_vision()
    if not on:
        assert (
            _city_rows(env) == before - 1
        )  # reproduces the leak: the row vanishes although nobody saw it
        return
    assert np.array_equal(env._build_obs()["cities"], obs)
    env2 = Civ6EraEnv(CONT)
    env2.load_snapshot(json.loads(json.dumps(env.export_snapshot())))
    assert (
        city["id"] in env2.world.known_cities and env2.state_hash() == env.state_hash()
    )
    w.spawn_unit(
        PLAYER, w.SCOUT, city["r"], city["c"], near=False
    )  # a scout finds the empty tile
    w.refresh_vision()
    assert city["id"] not in w.known_cities and _city_rows(env) == before - 1


def test_city_razed_in_sight_is_forgotten_and_own_cities_never_double() -> None:
    env = _start()
    w = env.world
    seen, taken = _add_city(w, 1), _add_city(w, 1)
    w.visible[seen["r"], seen["c"]] = 1
    w._update_known_cities([seen["id"], taken["id"]])
    w._destroy_city(seen)
    assert seen["id"] not in w.known_cities
    w._capture_city(PLAYER, taken)
    assert taken["id"] not in w.known_cities and taken["owner"] == PLAYER
    w._capture_city(1, taken)  # lost again: remembered as last seen
    assert w.known_cities[taken["id"]]["owner"] == 1


# ---------------------------------------------------------------- ④ determinism, snapshots, pools
def test_all_on_t120_is_deterministic_and_restores_exactly() -> None:
    cfg = {**ALL_ON, "max_turns": 120}
    env = Civ6EraEnv(cfg)
    obs, _ = env.reset(seed=4)
    pol = VICRandomPolicy(4)
    while not env.done and env.world.turn < 78:
        obs, *_ = env.step(pol.select_action(obs))
    assert not env.done
    snap = json.loads(json.dumps(env.export_snapshot()))
    h0 = env.state_hash()
    runs = []
    for e in (env, Civ6EraEnv(cfg), Civ6EraEnv(cfg)):
        obs, _ = e.load_snapshot(copy.deepcopy(snap), require_version=True)
        assert e.state_hash() == h0
        runs.append(_play(e, obs, VICRandomPolicy(9), 4000))
        assert all(np.isfinite(v).all() for v in e.get_observation().values())
    assert runs[0] == runs[1] == runs[2] and env.done and env.world.turn > 80


def test_pools_of_another_horizon_or_option_set_are_refused() -> None:
    envs = {
        "t80": Civ6EraEnv({"stage": "medieval"}),
        "t120": Civ6EraEnv({"stage": "medieval", "max_turns": 120}),
        "walls": Civ6EraEnv({"stage": "medieval", "ai_noncapital_walls": True}),
        "cont": Civ6EraEnv(CONT),
        "k2": Civ6EraEnv({**CONT, "victory_capitals": 2}),
        "gap": Civ6EraEnv({"stage": "medieval", "timeout_reward_mode": "yield_gap"}),
    }
    snaps = {}
    for name, e in envs.items():
        e.reset(seed=0)
        snaps[name] = e.export_snapshot()
    for a, snap in snaps.items():
        pool = SnapshotPool([snap])
        for b, e in envs.items():
            if a == b:
                pool.check_env(e)
                e.load_snapshot(snap, require_version=True)
                continue
            with pytest.raises(ValueError, match="mismatch"):
                e.load_snapshot(snap)
            with pytest.raises(ValueError, match="snapshot pool"):
                pool.check_env(e)


def test_rule_table_is_crlf_safe_and_ordered() -> None:
    from pathlib import Path

    raw = (
        (Path(__file__).resolve().parents[2] / "data" / "game_constants.json")
        .read_bytes()
        .replace(b"\r\n", b"\n")
    )
    table = json.loads(raw)["ai_behaviour"]["noncapital_walls"]
    assert (
        json.loads(raw.replace(b"\n", b"\r\n"))["ai_behaviour"]["noncapital_walls"]
        == table
    )
    assert table["ancient_walls_turn"] == {
        "PRINCE": None,
        "KING": 50,
        "EMPEROR": 45,
        "DEITY": 40,
    }
    assert table["medieval_walls_turn"] == {
        "PRINCE": None,
        "KING": None,
        "EMPEROR": None,
        "DEITY": 70,
    }
