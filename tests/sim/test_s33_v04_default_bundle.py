"""S33: CONTRACT v0.4 observation bundle promoted to the ``sim/env.py`` default (S32 §3.3 plan B, §3.5 step 2).

Pins that a key-less ``Civ6EraEnv`` now builds ``nearest_14_10`` + ``cap_reserve_1`` observations (deity 90/90
fingerprints = the S29/S30 bundle values), that both layout keys are always kept in ``env.config`` (default or
explicit, ``"legacy"`` included) and never reach a snapshot or ``state_hash()``, that an explicit ``"legacy"``
still gives the S26 layout ``A`` rows and round-trips through snapshots with a default env, and that the legacy
audit / L2 entry points name ``"legacy"`` explicitly. Rules, rewards and masks are untouched: only the ``units`` /
``cities`` rows differ between the two layouts.
"""
from __future__ import annotations

import copy
import hashlib
import json
from typing import Any

import numpy as np
import pytest

from bridge.classic_policy import VICClassicConquestPolicy, VICClassicPolicy
from sim import benchmark
from sim.env import (
    _NOT_STATE_CONFIG,
    DEFAULT_OBS_CITIES_LAYOUT,
    DEFAULT_OBS_UNITS_LAYOUT,
    LEGACY_OBS_LAYOUTS,
    Civ6EraEnv,
)
from sim.obs_audit import (
    V04_BUNDLE,
    CitiesLayoutEnv,
    city_candidates,
    layout_cities,
    layout_units,
    stage_fingerprint,
    unit_candidates,
)
from sim.random_agent import VICRandomPolicy
from sim.snapshot_pool import dumps
from tests.sim.deity_fp import DeityFingerprints
from tests.sim.test_s16_medieval_walls_v035 import DEITY_FINGERPRINTS

# deity 90/90 digests of a key-less env (= S29 §4 expected bundle values, S30 BUNDLE_FINGERPRINTS)
DEFAULT_FINGERPRINTS = {
    "ancient": "c4f8b37074ed2bb6cd5752e8",
    "classical": "a504c9e069b33e570fb9f669",
    "medieval": "2c4bbae21c3eb18ce322b16c",
}
LEGACY_FINGERPRINTS = {  # the pre-v0.4 default; now reproduced only by an explicit "legacy"
    "ancient": "522adbe5",
    "classical": "4c70e435",
    "medieval": "8df6b35e",
}
KEYS = ("obs_cities_layout", "obs_units_layout")


def _keyless_env(stage: str) -> Civ6EraEnv:
    """No layout key at all (``Civ6EraEnv()`` for the ancient default stage)."""
    return Civ6EraEnv() if stage == "ancient" else Civ6EraEnv({"stage": stage})


def _digest(env: Civ6EraEnv, n: int) -> str:
    """The ``tests/sim/test_s16_medieval_walls_v035._stage_digest`` hash, on a given env."""
    out: dict[str, str] = {}
    for name in ("random", "classic"):
        for s in range(n):
            pol: Any = VICRandomPolicy(s) if name == "random" else VICClassicPolicy()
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
    return hashlib.sha256(json.dumps(sorted(out.items())).encode()).hexdigest()[:24]


def _obs_bytes(obs: Any, skip: tuple[str, ...] = ()) -> bytes:
    return b"".join(np.ascontiguousarray(obs[k]).tobytes() for k in sorted(obs) if k not in skip)


# ---------------------------------------------------------------- ① the default is the v0.4 bundle
def test_default_constants_are_the_v04_bundle() -> None:
    assert {"obs_units_layout": DEFAULT_OBS_UNITS_LAYOUT, "obs_cities_layout": DEFAULT_OBS_CITIES_LAYOUT} == V04_BUNDLE
    assert LEGACY_OBS_LAYOUTS == {"obs_units_layout": "legacy", "obs_cities_layout": "legacy"}
    assert set(KEYS) <= set(_NOT_STATE_CONFIG)


@pytest.mark.parametrize("stage", ["ancient", "classical", "medieval"])
def test_keyless_env_is_the_bundle_and_keeps_both_keys(stage: str) -> None:
    env = _keyless_env(stage)
    assert (env.obs_units_layout, env.obs_cities_layout) == ("nearest_14_10", "cap_reserve_1")
    assert {k: env.config[k] for k in KEYS} == {"obs_units_layout": "nearest_14_10",
                                                "obs_cities_layout": "cap_reserve_1"}
    explicit = Civ6EraEnv({"stage": stage, **V04_BUNDLE})
    assert explicit.config == env.config  # plan B: a default and an explicit bundle env have the same config


@pytest.mark.parametrize("stage", ["ancient", "classical", "medieval"])
@pytest.mark.slow
def test_keyless_deity_fingerprints_are_the_bundle_values(stage: str, deity_fp: DeityFingerprints) -> None:
    assert deity_fp.bundle(stage) == DEFAULT_FINGERPRINTS[stage]


@pytest.mark.parametrize("stage", ["ancient", "classical", "medieval"])
@pytest.mark.slow
def test_explicit_legacy_keeps_the_pre_v04_fingerprints(stage: str, deity_fp: DeityFingerprints) -> None:
    n, want = DEITY_FINGERPRINTS[stage]
    assert want.startswith(LEGACY_FINGERPRINTS[stage])
    assert _digest(Civ6EraEnv({"stage": stage, **LEGACY_OBS_LAYOUTS}), n) == want
    assert deity_fp.legacy(stage)[0] == want  # the shared helper names "legacy" explicitly (S41: session fixture)


@pytest.mark.slow
def test_stage_fingerprint_names_both_layouts() -> None:
    n, want = DEITY_FINGERPRINTS["ancient"]
    assert stage_fingerprint("ancient", n) == want  # default arguments: legacy + legacy
    assert stage_fingerprint("ancient", n, **V04_BUNDLE) == DEFAULT_FINGERPRINTS["ancient"]
    assert stage_fingerprint("ancient", n, cities_layout="B", obs_units_layout="nearest_14_10") == \
        DEFAULT_FINGERPRINTS["ancient"]  # the S29 audit-only env still gives the same expected value
    with pytest.raises(ValueError, match="cities_layout"):
        stage_fingerprint("ancient", n, cities_layout="B", obs_cities_layout="cap_reserve_1")


# ---------------------------------------------------------------- ② explicit legacy, config and snapshots
@pytest.mark.parametrize("value", ["legacy", "LEGACY", "Legacy"])
def test_explicit_legacy_is_kept_in_config(value: str) -> None:
    env = Civ6EraEnv({"stage": "medieval", "obs_units_layout": value, "obs_cities_layout": value})
    assert (env.obs_units_layout, env.obs_cities_layout) == ("legacy", "legacy")
    assert {k: env.config[k] for k in KEYS} == {k: "legacy" for k in KEYS}
    again = Civ6EraEnv(env.config)  # a config read back from an env rebuilds the same env
    assert again.config == env.config and again.obs_units_layout == "legacy"
    mixed = Civ6EraEnv({"stage": "medieval", "obs_units_layout": "legacy"})  # only one key named
    assert (mixed.obs_units_layout, mixed.obs_cities_layout) == ("legacy", "cap_reserve_1")


@pytest.mark.slow
def test_default_and_legacy_share_the_game_and_differ_only_in_units_and_cities() -> None:
    a = Civ6EraEnv({"stage": "medieval", "difficulty": "deity", **LEGACY_OBS_LAYOUTS})
    b = Civ6EraEnv({"stage": "medieval", "difficulty": "deity"})
    oa, _ = a.reset(seed=1_700_021)  # S29 cut seed: > 8 candidate city rows from T50
    ob, _ = b.reset(seed=1_700_021)
    pol = VICClassicConquestPolicy().select_action
    skip = ("cities", "cities_mask", "units", "units_mask")
    n = differ_u = differ_c = 0
    while not a.done and n < 1500:
        assert a.state_hash() == b.state_hash()
        assert _obs_bytes(oa, skip) == _obs_bytes(ob, skip)  # incl. the action mask
        assert np.array_equal(oa["units"], layout_units(unit_candidates(a), "A")[1])
        assert np.array_equal(ob["units"], layout_units(unit_candidates(b), "C")[1])
        assert np.array_equal(oa["cities"], layout_cities(city_candidates(a), "A")[1])
        assert np.array_equal(ob["cities"], layout_cities(city_candidates(b), "B")[1])
        differ_u += int(oa["units"].tobytes() != ob["units"].tobytes())
        differ_c += int(oa["cities"].tobytes() != ob["cities"].tobytes())
        act = int(pol(oa))
        ra, rb = a.step(act), b.step(act)
        assert ra[1:4] == rb[1:4]  # reward / terminated / truncated
        oa, ob = ra[0], rb[0]
        n += 1
    assert n > 1000 and differ_u > 0 and differ_c > 0
    assert dumps(a.export_snapshot()) == dumps(b.export_snapshot())


def test_snapshots_round_trip_between_default_and_legacy() -> None:
    legacy = Civ6EraEnv({"stage": "medieval", "difficulty": "prince", **LEGACY_OBS_LAYOUTS})
    obs, _ = legacy.reset(seed=7)
    pol = VICRandomPolicy(7)
    for _ in range(400):
        obs, *_ = legacy.step(int(pol.select_action(obs)))
    snap = legacy.export_snapshot()
    frozen = dumps(snap)
    assert not any(k in snap["config"] for k in KEYS)
    default = Civ6EraEnv({"stage": "medieval", "difficulty": "prince"})
    default.load_snapshot(copy.deepcopy(snap))
    assert default.state_hash() == legacy.state_hash()
    back_snap = default.export_snapshot()
    assert dumps(back_snap) == frozen  # the default env exports the same snapshot bytes
    back = Civ6EraEnv({"stage": "medieval", "difficulty": "prince", **LEGACY_OBS_LAYOUTS})
    ob, _ = back.load_snapshot(back_snap)
    assert back.state_hash() == legacy.state_hash()
    assert _obs_bytes(ob) == _obs_bytes(legacy.get_observation())  # legacy obs byte-identical after the trip


# ---------------------------------------------------------------- ③ legacy continuity entry points
def test_audit_only_cities_env_defaults_to_legacy_units() -> None:
    env = CitiesLayoutEnv({"stage": "medieval"}, cities_layout="B")
    assert (env.obs_units_layout, env.obs_cities_layout) == ("legacy", "legacy")
    named = CitiesLayoutEnv({"stage": "medieval", "obs_units_layout": "nearest_14_10"}, cities_layout="B")
    assert named.obs_units_layout == "nearest_14_10"


def test_benchmark_pins_legacy_unless_a_layout_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict[str, Any]] = []
    real = benchmark.Civ6EraEnv

    def spy(config: dict[str, Any] | None = None) -> Civ6EraEnv:
        env = real(config)
        seen.append({k: env.config[k] for k in KEYS})
        return env

    monkeypatch.setattr(benchmark, "Civ6EraEnv", spy)
    benchmark.run_benchmark(1, 0, {"stage": "ancient", "difficulty": "prince"})
    benchmark.run_benchmark(1, 0, {"stage": "ancient", "difficulty": "prince", **V04_BUNDLE})
    assert seen == [dict(LEGACY_OBS_LAYOUTS), dict(V04_BUNDLE)]


def test_legacy_agent_config_from_rl_is_pinned() -> None:
    from rl.obs_layout import (
        with_layouts,  # A31: "legacy" is written explicitly, read only here
    )

    env = Civ6EraEnv(with_layouts({"stage": "medieval"}, "legacy", "legacy"))
    assert (env.obs_units_layout, env.obs_cities_layout) == ("legacy", "legacy")
