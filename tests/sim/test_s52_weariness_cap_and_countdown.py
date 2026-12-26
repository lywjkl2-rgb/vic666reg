"""S52: war weariness fills the cities by priority, conquered ones up to 4 times their need; long countdowns.

Only ``war_weariness=True`` games change (S51 §1.2, H57 §1). That it is unchanged when off is checked by
``test_s51_v06b_b5_war_weariness.py`` (deity 90/90 fingerprints, pinned v0.6a / b1 / b2 / b3 / b4 games).
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from bridge.classic_policy import VICClassicConquestPolicy
from sim.env import Civ6EraEnv
from sim.hexgrid import dist
from sim.snapshot_pool import play_to_capture_countdown
from sim.world import MK_ATTACK_UNIT, PLAYER, World
from tests.sim.test_s44_v06a_optin import _add_city, _capital
from tests.sim.test_s47_v06b_b1 import EDGE, ROME, V06A, _digest, _view
from tests.sim.test_s48_v06b_b2 import _war
from tests.sim.test_s50_v06b_b4_amenities import WIDE, _clear_luxuries
from tests.sim.test_s51_v06b_b5_war_weariness import ALL_ON, B4, WEARY, _pair, _set

LOYAL: dict[str, Any] = {"loyalty": True}
# _digest of 8 VIC-Classic-Conquest games each with b1..b5 on, S52 rule (pinned for the next change)
B5_DIGESTS = {
    "prince": "79df6f7dfb790e5ddfc9f18d3cce7965a5ff3d438ef037ad92293fbcc58fd230",
    "deity": "124caee4e71d9248dc89f1495bb5504a65d1eaca8ccfd5f09de76d41ac8b3768",
}


def _conquer(w: World, pid: int, pop: int) -> dict[str, Any]:
    """A new city of ``pid`` that the player takes by force, with ``pop`` citizens afterwards."""
    ct = _add_city(w, pid, pop=pop + 1)
    w._capture_city(PLAYER, ct)
    assert ct["owner"] == PLAYER and ct["pop"] == pop
    return ct


def _lost(w: World, points: int, *cities: dict[str, Any]) -> tuple[int, ...]:
    _set(w, points)
    got = w.city_weariness()
    assert set(got) <= {ct["id"] for ct in cities}
    return tuple(got.get(ct["id"], 0) for ct in cities)


# ---------------------------------------------------------------- ① order and limits
def test_a_conquered_city_takes_four_times_its_need_first() -> None:
    w = _war(**WEARY).world
    _clear_luxuries(w)
    cap = _capital(w, PLAYER)
    cap["pop"] = 9  # need 4, and more populous than the conquered city
    ct = _conquer(w, 1, 5)  # need 2, limit 8
    for points, want in {
        399: (0, 0),
        400: (1, 0),
        8 * 400 - 1: (7, 0),
        8 * 400: (8, 0),  # the own city is spared until the conquered one is full
        9 * 400: (8, 1),
        12 * 400: (8, 4),
        99999: (8, 4),
    }.items():
        assert _lost(w, points, ct, cap) == want
    assert w.amenity_surplus() == {cap["id"]: 2 - 4 - 4, ct["id"]: -2 - 8}


def test_conquered_cities_by_population_and_without_need() -> None:
    w = _war(**WEARY).world
    cap = _capital(w, PLAYER)
    cap["pop"] = 3  # need 1
    small, big, tiny = (_conquer(w, 1, pop) for pop in (3, 5, 2))
    cities = (big, small, tiny, cap)
    assert _lost(w, 8 * 400, *cities) == (8, 0, 0, 0)
    assert _lost(w, 10 * 400, *cities) == (8, 2, 0, 0)
    assert _lost(w, 99999, *cities) == (8, 4, 0, 1)  # 4 times no need is no need


def test_the_founder_decides_not_the_way_the_city_changed_hands() -> None:
    w = _war(**WEARY, **LOYAL).world
    cap = _capital(w, PLAYER)
    cap["pop"] = 1
    joined = _add_city(w, 1, pop=3)
    w._defect_city(joined, PLAYER)  # by loyalty, not occupied by force
    back = _add_city(w, PLAYER, pop=9)
    w._capture_city(1, back)
    back["pop"] = 10
    w._capture_city(PLAYER, back)  # retaken: own city again, need 4
    assert back["orig_owner"] == PLAYER and joined["orig_owner"] == 1
    assert _lost(w, 4 * 400, joined, back) == (4, 0)
    assert _lost(w, 99999, joined, back) == (4, 4)


def test_equal_cities_the_nearest_to_the_latest_combat_first() -> None:
    w = _war(**WEARY).world
    _clear_luxuries(w)
    _capital(w, PLAYER)["pop"] = 1
    cities = [_add_city(w, PLAYER, pop=3) for _ in range(4)]
    assert w.p["weary_at"] is None
    assert _lost(w, 400, *cities) == (1, 0, 0, 0)  # no combat yet: the lowest id
    seen = set()
    for target in cities:
        w.p["weary_at"] = [target["r"], target["c"]]
        assert w.city_weariness() == {target["id"]: 1}
        seen.add(target["id"])
    assert len(seen) == 4
    cities[-1]["pop"] = 5  # population comes before the distance
    w.p["weary_at"] = [cities[0]["r"], cities[0]["c"]]
    assert w.city_weariness() == {cities[-1]["id"]: 1}
    del w.p["weary_at"]  # a snapshot taken before S52
    cities[-1]["pop"] = 3
    assert w.city_weariness() == {cities[0]["id"]: 1}


def test_a_combat_moves_the_place_and_refreshes_the_yields() -> None:
    w = _war(**WEARY).world
    _clear_luxuries(w)
    _capital(w, PLAYER)["pop"] = 1
    cities = [_add_city(w, PLAYER, pop=3) for _ in range(4)]
    own, foe = _pair(w, -1, 1)
    at = [foe["r"], foe["c"]]
    near = min(cities, key=lambda ct: (dist(ct["r"], ct["c"], *at), ct["id"]))
    far = max(cities, key=lambda ct: dist(ct["r"], ct["c"], *at))
    _set(w, 400)
    w.p["weary_at"] = [far["r"], far["c"]]
    assert w.player_yields()["per"][far["id"]]["amenity"] == -2
    w.do_move(own, *at, MK_ATTACK_UNIT)  # 432 points: still 1, but in another city
    assert w.p["weary_at"] == at and w.weariness_amenities() == 1
    per = w.player_yields()["per"]
    assert (per[near["id"]]["amenity"], per[far["id"]]["amenity"]) == (-2, -1)
    # barbarians neither tire nor move the place
    own, _barb = _pair(w, -1, w.BARB)
    w.do_move(own, own["r"], own["c"] + 1, MK_ATTACK_UNIT)
    assert w.p["weary_at"] == at


def test_the_total_is_kept_and_no_limit_is_passed() -> None:
    w = _war(**WEARY).world
    rng = np.random.default_rng(0)
    cities = [_capital(w, PLAYER), *(_add_city(w, PLAYER) for _ in range(2))]
    cities += [_conquer(w, pid, 1) for pid in (1, 1, 2)]
    for _ in range(300):
        for ct in cities:
            ct["pop"] = int(rng.integers(1, 12))
        _set(w, int(rng.integers(0, 40000)))
        lost = w.city_weariness()
        caps = {
            ct["id"]: w._amenity_need(ct) * (1 if ct["orig_owner"] == PLAYER else 4)
            for ct in cities
        }
        assert sum(lost.values()) == min(w.weariness_amenities(), sum(caps.values()))
        assert all(0 < n <= caps[cid] for cid, n in lost.items())
        if any(lost.get(ct["id"], 0) for ct in cities[:3]):  # own cities last
            assert all(lost.get(ct["id"], 0) == caps[ct["id"]] for ct in cities[3:])


# ---------------------------------------------------------------- ② public knowledge only
def test_unseen_cities_and_combats_change_nothing() -> None:
    """Only own cities with their founder and own combats count, whatever happens in the fog."""
    env = _war(**WEARY, **WIDE)
    w = env.world
    _capital(w, PLAYER)["pop"] = 9
    _conquer(w, 1, 5)
    _set(w, 9 * 400)
    before, lost = _view(env), w.city_weariness()
    hidden = _add_city(w, 2, pop=20)
    assert not w.visible[hidden["r"], hidden["c"]]
    hidden["orig_owner"] = 3  # conquered out of sight
    w._fight_end(w._fight_begin(2, 3, hidden["r"], hidden["c"]))
    w.yields_dirty = True
    after = _view(env)
    assert w.city_weariness() == lost and w.p["weary_at"] is None
    assert np.array_equal(before["cities"], after["cities"])


def test_column_19_stays_in_its_range_for_a_full_conquered_city() -> None:
    env = _war(**WEARY, **WIDE)
    w = env.world
    ct = _conquer(w, 1, 9)  # limit 16
    for points, want in ((5 * 400, 1.0), (99999, 2.0)):
        _set(w, points)
        assert env.city_extra_features(own=ct)[3] == pytest.approx(want)
        rows = _view(env)["cities"]
        assert rows[:, 19].max() == pytest.approx(want)


# ---------------------------------------------------------------- ③ snapshots
def test_the_place_is_state_only_with_the_option() -> None:
    cfg = {**ALL_ON, "difficulty": "prince"}
    env = Civ6EraEnv(cfg)
    obs, _ = env.reset(seed=3)
    pol = VICClassicConquestPolicy()
    while env.world.p["weary_at"] is None:
        obs, *_ = env.step(pol.select_action(obs))
        assert not env.done
    snap = json.loads(json.dumps(env.export_snapshot()))
    at = snap["p"]["weary_at"]
    assert at == env.world.p["weary_at"] and [type(x) for x in at] == [int, int]
    other = Civ6EraEnv(cfg)
    other.load_snapshot(snap)
    assert other.state_hash() == env.state_hash()
    off = Civ6EraEnv({**cfg, "war_weariness": False})
    off.reset(seed=3)
    assert "weary_at" not in off.world.p


@pytest.mark.slow
@pytest.mark.parametrize("difficulty", ["prince", "deity"])
def test_b5_games_are_pinned(difficulty: str) -> None:
    assert _digest({**B4, **WEARY, "difficulty": difficulty}) == B5_DIGESTS[difficulty]


# ---------------------------------------------------------------- ④ long countdowns at T120
@pytest.mark.slow
@pytest.mark.parametrize(
    "cfg",
    [
        {**V06A, **EDGE, **ROME, "victory_capitals": 1, "difficulty": "prince"},
        {**ALL_ON, "victory_capitals": 1, "difficulty": "prince"},
        {"stage": "medieval", "max_turns": 120, "difficulty": "emperor"},
    ],
    ids=["b1", "b5", "emperor"],
)
def test_long_countdowns_replay_to_the_same_capture(cfg: dict[str, Any]) -> None:
    """Every k comes from one playthrough and the recorded actions from T_cap - k lead to the same capture."""
    ks = (8, 16, 24, 36)
    for seed in range(40):
        env, log, info = Civ6EraEnv(cfg), [], {}
        pol = VICClassicConquestPolicy()

        def play(
            obs: dict[str, np.ndarray],
            env: Civ6EraEnv = env,
            pol: VICClassicConquestPolicy = pol,
            log: list[tuple[int, int]] = log,
        ) -> int:
            log.append((env.world.turn, pol.select_action(obs)))
            return log[-1][1]

        out = play_to_capture_countdown(
            env, play, seed, turns_before_capture=ks, info=info
        )
        if info and info["capture_turn"] > 36:
            break
    else:
        raise AssertionError("no capture in 40 seeds")
    end = env.state_hash()
    for k in ks:
        snap = out[k]
        assert snap is not None
        assert snap["turn"] == info["capture_turn"] - k
        assert snap["turns_before_capture"] == k
        again = Civ6EraEnv(cfg)
        again.load_snapshot(snap, require_version=True)
        for turn, action in log:
            if turn >= snap["turn"]:
                again.step(action)
        assert again.state_hash() == end and again.won
