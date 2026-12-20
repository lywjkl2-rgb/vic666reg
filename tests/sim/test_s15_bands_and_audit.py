"""L1: S15 -- disjoint public HP bands (``min_known_hp``, CONTRACT v0.3.4 §5.4) and the read-only siege audit.

- ``siege_contact`` / ``play_to_siege_contact``: ``min_known_hp < known_hp <= max_known_hp`` on the player's
  remembered capital HP only; ``None`` keeps the S13/S14 behaviour
- ``play_to_siege_ladder``: the default call is byte-identical to the pre-S15 helper (stored digest); band
  entries ``(min, max)`` equal the single ``play_to_siege_contact(min_known_hp=, max_known_hp=)`` calls and may
  mix with plain upper bounds; bad bands raise ``ValueError``
- the hidden-state siege probe (``sim.siege_anatomy.siege_probe``) is deterministic, its what-if switches stay
  on the probe's own World, and the new anatomy fields are filled
- the 90 deity fingerprints (ancient 40, classical 30, medieval 20) equal the stored pre-S13 digests
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from bridge.classic_policy import VICClassicPolicy
from sim import siege_anatomy
from sim.env import LEGACY_OBS_LAYOUTS, Civ6EraEnv
from sim.random_agent import VICRandomPolicy
from sim.replay_inspector import builtin_policy
from sim.snapshot_pool import (
    LADDER_BANDS,
    RELAY_MODE_SIEGE_CONTACT,
    play_to_siege_contact,
    play_to_siege_ladder,
    siege_contact,
)
from sim.world import PLAYER

# prince / medieval, VICClassicConquestPolicy (S15 measurement): first turn per band
#   1_000_005 -> (50,100] T39, (0,25] T40, (25,50] T41  (the remembered HP drops through (25,50] in one turn)
#   1_000_008 -> (50,100] T28, (25,50] T29, (0,25] T32
BAND_SEED = 1_000_005
ORDERED_SEED = 1_000_008
# sha256(json.dumps([[str(k), snap] ...], sort_keys=True))[:24] of the default ladder of BAND_SEED on pre-S15 main
DEFAULT_LADDER_DIGEST = "8b64c3024fd3c1bf590a3b8d"

# sha256(json.dumps(sorted({"random-<s>"|"classic-<s>": per-episode fingerprint}.items())))[:24], pre-S13 main
DEITY_FINGERPRINTS = {
    "ancient": (20, "522adbe59994506f4e863abd"),
    "classical": (15, "4c70e4350cc987b356eb48ee"),
    "medieval": (10, "8df6b35e20d7fa73cd062995"),  # S16 🔄 v0.3.5 MEDIEVAL_WALLS 200 / 220 (was a6db0673082f9a3b1df9a870)
}


def _env(difficulty: str = "prince") -> Civ6EraEnv:
    return Civ6EraEnv({"stage": "medieval", "difficulty": difficulty})


def _dump(snap: dict[str, Any]) -> bytes:
    return json.dumps(snap, sort_keys=True).encode()


def _ladder(seed: int = BAND_SEED, **kw: Any) -> dict[Any, dict[str, Any]]:
    return play_to_siege_ladder(_env(), builtin_policy("conquest", seed), seed, **kw)


@pytest.fixture(scope="module")
def bands() -> dict[Any, dict[str, Any]]:
    return _ladder(thresholds=LADDER_BANDS)


@pytest.fixture(scope="module")
def contact_world(bands: dict[Any, dict[str, Any]]) -> Any:
    env = _env()
    env.load_snapshot(bands[(0, 25)])
    return env.world


def _only_capital(w: Any, hp: float) -> tuple[Any, int]:
    """Copy of ``w`` whose single qualifying remembered capital has public HP ``hp`` (others forgotten)."""
    hit = siege_contact(w)
    assert hit is not None
    w2 = copy.deepcopy(w)
    cid = hit["city_id"]
    w2.known_cities = {cid: dict(w2.known_cities[cid], hp=hp)}
    return w2, cid


# ---------------------------------------------------------------- min_known_hp boundaries
@pytest.mark.parametrize(("hp", "inside"), [
    (0, {(None, 25), (None, 50)}),
    (1, {(0, 25), (None, 25), (None, 50)}),
    (25, {(0, 25), (None, 25), (None, 50)}),
    (25.5, {(25, 50), (None, 50)}),
    (26, {(25, 50), (None, 50)}),
    (50, {(25, 50), (None, 50)}),
    (51, {(50, 100)}),
    (100, {(50, 100)}),
    (101, set()),
])
def test_min_known_hp_is_exclusive_and_max_inclusive(contact_world: Any, hp: float, inside: set[Any]) -> None:
    w, cid = _only_capital(contact_world, hp)
    for lo, hi in [(0, 25), (25, 50), (50, 100), (None, 25), (None, 50)]:
        got = siege_contact(w, max_known_hp=hi, min_known_hp=lo)
        assert (got is not None) == ((lo, hi) in inside), (hp, lo, hi)
        if got is not None:
            assert got["city_id"] == cid
    assert siege_contact(w) is not None  # no bounds: plain contact (S13)
    assert siege_contact(w, min_known_hp=None, max_known_hp=None) == siege_contact(w)


def test_bands_read_public_information_only(contact_world: Any) -> None:
    w = contact_world
    want = {b: siege_contact(w, max_known_hp=b[1], min_known_hp=b[0]) for b in LADDER_BANDS}
    assert want[(0, 25)] is not None
    hidden = copy.deepcopy(w)
    for uid in [u for u, x in hidden.units.items() if x["owner"] != PLAYER]:
        del hidden.units[uid]
    hidden.uidx = {PLAYER: hidden.uidx[PLAYER]}
    for ct in hidden.cities.values():
        if ct["owner"] != PLAYER:
            ct["hp"], ct["wall_hp"], ct["owner"], ct["capital"] = 999, 999, hidden.BARB, False
    assert {b: siege_contact(hidden, max_known_hp=b[1], min_known_hp=b[0]) for b in LADDER_BANDS} == want


# ---------------------------------------------------------------- ladder: default mode unchanged, band mode
def test_default_ladder_is_byte_identical_to_pre_s15() -> None:
    lad = _ladder()
    assert list(lad) == [None, 100, 50, 25]
    # S17 🔄: snapshots now carry a top-level "contract_version" tag (not part of the state); the stored pre-S15
    # digest covers the state, so the tag is checked and set aside before hashing
    assert {v.pop("contract_version") for v in lad.values()} == {"0.3.5"}
    digest = hashlib.sha256(json.dumps([[str(k), v] for k, v in lad.items()], sort_keys=True).encode()).hexdigest()
    assert digest[:24] == DEFAULT_LADDER_DIGEST


def test_band_ladder_equals_single_calls(bands: dict[Any, dict[str, Any]]) -> None:
    assert list(LADDER_BANDS) == [(0, 25), (25, 50), (50, 100)]
    assert set(bands) == set(LADDER_BANDS)
    assert [bands[b]["turn"] for b in ((50, 100), (0, 25), (25, 50))] == [39, 40, 41]  # bands carry no order
    for lo, hi in LADDER_BANDS:
        single = play_to_siege_contact(_env(), builtin_policy("conquest", BAND_SEED), BAND_SEED,
                                       max_known_hp=hi, min_known_hp=lo)
        assert single is not None and _dump(single) == _dump(bands[(lo, hi)])
        assert single["relay_mode"] == RELAY_MODE_SIEGE_CONTACT
        env = _env()
        env.load_snapshot(single)
        hit = siege_contact(env.world, max_known_hp=hi, min_known_hp=lo)
        assert hit is not None and lo < env.world.known_cities[hit["city_id"]]["hp"] <= hi


def test_mixed_ladder_and_band_equivalences(bands: dict[Any, dict[str, Any]]) -> None:
    lad = _ladder(ORDERED_SEED, thresholds=[None, 25, (None, 25), (0, 25), (25, 50), (50, 100), (25, 50)])
    assert set(lad) == {None, 25, (None, 25), (0, 25), (25, 50), (50, 100)}
    assert _dump(lad[25]) == _dump(lad[(None, 25)])  # (None, t) is the plain upper bound t
    assert lad[(50, 100)]["turn"] <= lad[(25, 50)]["turn"] <= lad[(0, 25)]["turn"]  # ORDERED_SEED: 28 / 29 / 32
    assert lad[None]["turn"] <= lad[25]["turn"]
    single = play_to_siege_contact(_env(), builtin_policy("conquest", ORDERED_SEED), ORDERED_SEED, max_known_hp=25)
    assert single is not None and _dump(single) == _dump(lad[25])
    assert lad[(25, 50)] is not lad[(0, 25)]


def test_bad_bands_raise() -> None:
    env = _env()
    pol = builtin_policy("conquest", BAND_SEED)
    for bad in [(50, 25), (25, 25), (0, 25, 50)]:
        with pytest.raises(ValueError):
            play_to_siege_ladder(env, pol, BAND_SEED, thresholds=[bad])
    assert _ladder(max_turn=38, thresholds=LADDER_BANDS) == {}


# ---------------------------------------------------------------- read-only siege audit
def test_siege_probe_is_deterministic_and_reports_causes() -> None:
    army = siege_anatomy.parse_army("A")
    assert army == [("TREBUCHET", 4), ("MAN_AT_ARMS", 8), ("SIEGE_TOWER", 1)]
    a = siege_anatomy.siege_probe(0, army=army, start_turn=65, horizon=6)
    b = siege_anatomy.siege_probe(0, army=army, start_turn=65, horizon=6)
    assert a == b and a is not None and a["diagnostic_only"]
    assert a["start"]["wall_level"] == 2 and a["start"]["player_army"] == 12
    assert set(a["hp_lost_by_cause"]) == set(siege_anatomy.LOSS_CAUSES)
    assert a["disbanded"] == 0 and a["cover_upkeep"]
    s = siege_anatomy.summarize_probe([a, b, None])
    assert s["episodes"] == 2
    with pytest.raises(ValueError):
        siege_anatomy.siege_probe(0, army=army, what_if=("teleport",))


def test_probe_what_ifs_stay_on_the_probe_world() -> None:
    army = siege_anatomy.parse_army("A")
    r = siege_anatomy.siege_probe(1, army=army, start_turn=60, horizon=4, what_if=("flanking", "walls200"))
    assert r is not None and r["what_if"] == ["flanking", "walls200"]
    # a fresh env afterwards plays the unchanged rules: same trajectory as before the probe ran
    env = _env("deity")
    obs, _ = env.reset(seed=3)
    pol = VICRandomPolicy(3)
    hashes = []
    for _ in range(40):
        obs, *_ = env.step(pol.select_action(obs))
        hashes.append(env.state_hash())
    assert "unit_strength" not in vars(env.world) and "_melee_unit" not in vars(env.world)
    env2 = _env("deity")
    obs, _ = env2.reset(seed=3)
    pol = VICRandomPolicy(3)
    for h in hashes:
        obs, *_ = env2.step(pol.select_action(obs))
        assert env2.state_hash() == h


def test_anatomy_record_has_s15_fields(tmp_path: Path) -> None:
    env = _env("deity")
    rec = siege_anatomy.record_siege_anatomy(env, builtin_policy("conquest", 0), 0, policy_name="conquest")
    assert set(rec["hp_lost_by_cause"]) == set(siege_anatomy.LOSS_CAUSES)
    assert rec["peak_player_army"] >= 1 and rec["peak_ai_army"] >= 1 and rec["disbanded"] >= 0
    for cap in rec["ai_capitals_attacked"]:
        for k in ("ai_army_total_at_first_hit", "ai_army_near_at_first_hit", "player_army_near_at_first_hit",
                  "peak_player_near", "exhausted_turn"):
            assert k in cap
    out = tmp_path / "probe.json"
    assert siege_anatomy.main(["--probe", "A", "--seeds", "0", "--horizon", "3", "--what-if", "pillage",
                               "--json", str(out)]) == 0
    assert json.loads(out.read_text())[0]["what_if"] == ["pillage"]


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
