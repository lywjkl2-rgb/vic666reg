"""L1: S14 -- single-pass reverse-curriculum ladder (CONTRACT v0.3.3 §5.4) and the hot-loop change.

- ``play_to_siege_ladder``: one legal T1 play-through returns, for every ``max_known_hp`` threshold, the very
  snapshot ``play_to_siege_contact(..., max_known_hp=t)`` returns (JSON bytes, ``state_hash`` after loading and
  a 100-step replay identical); missing thresholds are left out
- monotone turn order ``turn(None) <= turn(100) <= turn(50) <= turn(25)``
- the ladder reads public information only (hidden AI units / true city owners do not change any threshold)
- duplicate thresholds, ``max_turn`` and a no-contact seed; same-turn snapshots are independent copies
- the S14 ``ndarray.item()`` reads in ``World._ai_turn`` keep the 90 deity fingerprints (ancient 40, classical
  30, medieval 20) equal to the stored pre-S13 digests
"""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any

import numpy as np
import pytest

from bridge.classic_policy import VICClassicPolicy
from sim.env import LEGACY_OBS_LAYOUTS, Civ6EraEnv
from sim.random_agent import VICRandomPolicy
from sim.replay_inspector import builtin_policy
from sim.snapshot_pool import (
    LADDER_THRESHOLDS,
    RELAY_MODE_SIEGE_CONTACT,
    SnapshotPool,
    play_to_siege_contact,
    play_to_siege_ladder,
    siege_contact,
)
from sim.world import PLAYER

# prince / medieval, VICClassicConquestPolicy (measured on S14):
#   1_000_005 -> {None: T29, 100: T39, 50: T40, 25: T40}; 1_000_007 -> {None: T23, 100: T55, 50: T58, 25: T58}
LADDER_SEED = 1_000_005
NO_CONTACT_SEED = 1_000_003

# sha256(json.dumps(sorted({"random-<s>"|"classic-<s>": per-episode fingerprint}.items())))[:24], pre-S13 main
DEITY_FINGERPRINTS = {
    "ancient": (20, "522adbe59994506f4e863abd"),
    "classical": (15, "4c70e4350cc987b356eb48ee"),
    "medieval": (10, "8df6b35e20d7fa73cd062995"),  # S16 🔄 v0.3.5 MEDIEVAL_WALLS 200 / 220 (was a6db0673082f9a3b1df9a870)
}


def _env(difficulty: str = "prince") -> Civ6EraEnv:
    return Civ6EraEnv({"stage": "medieval", "difficulty": difficulty})


def _ladder(seed: int = LADDER_SEED, **kw: Any) -> dict[int | None, dict[str, Any]]:
    return play_to_siege_ladder(_env(), builtin_policy("conquest", seed), seed, **kw)


def _dump(snap: dict[str, Any]) -> bytes:
    return json.dumps(snap, sort_keys=True).encode()


def _replay(snap: dict[str, Any], steps: int = 100) -> list[str]:
    env = _env()
    obs, _ = env.load_snapshot(snap)
    pol = VICRandomPolicy(0)
    out = [env.state_hash()]
    for _ in range(steps):
        if env.done:
            break
        obs, *_ = env.step(pol.select_action(obs))
        out.append(env.state_hash())
    return out


@pytest.fixture(scope="module")
def ladder() -> dict[int | None, dict[str, Any]]:
    return _ladder()


# ---------------------------------------------------------------- byte identity with the single-threshold calls
def test_ladder_equals_single_threshold_calls(ladder: dict[int | None, dict[str, Any]]) -> None:
    assert list(LADDER_THRESHOLDS) == [None, 100, 50, 25]
    assert set(ladder) == set(LADDER_THRESHOLDS)
    for t in LADDER_THRESHOLDS:
        single = play_to_siege_contact(_env(), builtin_policy("conquest", LADDER_SEED), LADDER_SEED, max_known_hp=t)
        assert single is not None
        assert _dump(ladder[t]) == _dump(single), t
        assert ladder[t]["relay_mode"] == RELAY_MODE_SIEGE_CONTACT
        a, b = _env(), _env()
        a.load_snapshot(ladder[t])
        b.load_snapshot(single)
        assert a.state_hash() == b.state_hash()


def test_ladder_snapshots_replay_bit_for_bit(ladder: dict[int | None, dict[str, Any]]) -> None:
    single = play_to_siege_contact(_env(), builtin_policy("conquest", LADDER_SEED), LADDER_SEED, max_known_hp=25)
    assert single is not None
    assert _replay(ladder[25]) == _replay(single)


# ---------------------------------------------------------------- turn order / thresholds really hold
@pytest.mark.parametrize("seed", [LADDER_SEED, 1_000_007])
def test_ladder_turns_are_monotone(seed: int) -> None:
    lad = _ladder(seed)
    assert set(lad) == {None, 100, 50, 25}
    turns = [lad[t]["turn"] for t in (None, 100, 50, 25)]
    assert turns == sorted(turns)
    assert turns[0] < turns[-1]  # the tighter thresholds are reached later on these seeds
    for t, snap in lad.items():
        env = _env()
        env.load_snapshot(snap)
        hit = siege_contact(env.world, max_known_hp=t)
        assert hit is not None
        if t is not None:
            assert env.world.known_cities[hit["city_id"]]["hp"] <= t


def test_same_turn_snapshots_are_independent_copies(ladder: dict[int | None, dict[str, Any]]) -> None:
    assert ladder[50]["turn"] == ladder[25]["turn"]
    assert ladder[50] is not ladder[25] and _dump(ladder[50]) == _dump(ladder[25])
    before = _dump(ladder[25])
    mutated = copy.deepcopy(ladder)
    mutated[50]["turn"] = -1
    mutated[50]["players"][0]["gold"] = -1
    assert _dump(mutated[25]) == before


# ---------------------------------------------------------------- public information only
def test_ladder_reads_public_information_only(ladder: dict[int | None, dict[str, Any]]) -> None:
    env = _env()
    env.load_snapshot(ladder[25])
    w = env.world
    want = {t: siege_contact(w, max_known_hp=t) for t in LADDER_THRESHOLDS}
    assert all(v is not None for v in want.values())
    # hidden state: delete every AI unit, hand every true city to the barbarians -> every threshold unchanged
    w2 = copy.deepcopy(w)
    for uid in [u for u, x in w2.units.items() if x["owner"] != PLAYER]:
        del w2.units[uid]
    w2.uidx = {PLAYER: w2.uidx[PLAYER]}
    for ct in w2.cities.values():
        if ct["owner"] != PLAYER:
            ct["owner"] = w2.BARB
            ct["capital"] = False
            ct["hp"] = 999
    assert {t: siege_contact(w2, max_known_hp=t) for t in LADDER_THRESHOLDS} == want
    # the remembered (public) HP is what the thresholds read
    cid = want[25]["city_id"]
    w3 = copy.deepcopy(w)
    w3.known_cities[cid]["hp"] = 101
    assert siege_contact(w3, max_known_hp=100) is None or siege_contact(w3, max_known_hp=100)["city_id"] != cid
    assert siege_contact(w3) is not None


# ---------------------------------------------------------------- edge cases
def test_ladder_duplicates_max_turn_and_no_contact(ladder: dict[int | None, dict[str, Any]]) -> None:
    dup = _ladder(thresholds=(50, 50, None))
    assert list(dup) == [None, 50]  # reached in turn order; duplicates collapse
    assert _dump(dup[50]) == _dump(ladder[50]) and _dump(dup[None]) == _dump(ladder[None])
    t_none, t_100 = ladder[None]["turn"], ladder[100]["turn"]
    part = _ladder(max_turn=t_100 - 1)
    assert set(part) == {None} and part[None]["turn"] == t_none
    assert _ladder(max_turn=t_none - 1) == {}
    assert _ladder(NO_CONTACT_SEED) == {}
    assert _ladder(thresholds=()) == {}


def test_ladder_snapshots_enter_the_pool(ladder: dict[int | None, dict[str, Any]]) -> None:
    pool = SnapshotPool(ladder[t] for t in LADDER_THRESHOLDS)
    assert len(pool) == 4 and pool.relay_mode == RELAY_MODE_SIEGE_CONTACT
    assert pool.difficulty is not None and pool.difficulty.lower() == "prince"


# ---------------------------------------------------------------- deity 90/90
@pytest.mark.parametrize("stage", ["ancient", "classical", "medieval"])
def test_deity_fingerprints_unchanged(stage: str) -> None:
    n, want = DEITY_FINGERPRINTS[stage]
    env = Civ6EraEnv({"stage": stage, **LEGACY_OBS_LAYOUTS})  # S33: pinned pre-v0.4 fingerprints
    out = {}
    for name in ("random", "classic"):
        for s in range(n):
            pol = VICRandomPolicy(s) if name == "random" else VICClassicPolicy()
            obs, info = env.reset(seed=s)
            h = hashlib.sha256()
            done = False
            k = 0
            while not done:
                for key in sorted(obs):
                    h.update(np.ascontiguousarray(obs[key]).tobytes())
                a = pol.select_action(obs)
                obs, r, t, tr, info = env.step(a)
                h.update(json.dumps([a, r, t, tr, info["turn"], info["l2_turn_summaries"]], sort_keys=True).encode())
                k += 1
                if k % 50 == 0:
                    h.update(env.state_hash().encode())
                done = t or tr
            h.update(env.state_hash().encode())
            h.update(json.dumps(info["episode_metrics"], sort_keys=True).encode())
            h.update(json.dumps(info["behavior_descriptor"]).encode())
            out[f"{name}-{s}"] = h.hexdigest()
    assert len(out) == 2 * n
    assert hashlib.sha256(json.dumps(sorted(out.items())).encode()).hexdigest()[:24] == want
