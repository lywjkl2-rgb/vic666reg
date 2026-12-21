"""S27: opt-in ``config["obs_units_layout"] = "legacy" | "nearest_14_10"`` (S26 §4, layout C).

Pins that the default / explicit ``"legacy"`` layout leaves observations, ``env.config``, snapshots and
``state_hash()`` byte-identical; that ``"nearest_14_10"`` writes exactly the S26 layout ``C`` rows
(``sim.obs_audit.layout_units(..., "C")``) and nothing else differs (other obs keys, rewards, masks, state); that
on a 24+ own-unit capture it lists the enemy units next to the target; that legacy snapshot pools load into a
``"nearest_14_10"`` env (and back) with the same ``state_hash()``; that unknown values raise ``ValueError``; and
that the deity 90/90 fingerprints are byte-identical.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from bridge.classic_policy import VICClassicConquestPolicy
from sim.env import OBS_UNITS_LAYOUTS, Civ6EraEnv
from sim.hexgrid import DIRS, hex_dist
from sim.obs_audit import layout_units, unit_candidates
from sim.snapshot_pool import dumps, play_to_capture_countdown
from tests.sim.deity_fp import DeityFingerprints
from tests.sim.test_s16_medieval_walls_v035 import DEITY_FINGERPRINTS

SEED_CLEAN = 1_400_003  # prince medieval: capital taken on T47 with 9 own units
SEED_FULL = 1_400_006  # prince medieval: capital taken on T48 with 31 own units (2 enemies next to it)


def _env(layout: str = "legacy", difficulty: str = "prince") -> Civ6EraEnv:
    # S33: the reference env names "legacy" explicitly (the CONTRACT v0.4 default is now the bundle); cities stay
    # legacy so this file keeps testing the units layout alone.
    cfg: dict[str, Any] = {"stage": "medieval", "difficulty": difficulty, "obs_units_layout": layout,
                           "obs_cities_layout": "legacy"}
    return Civ6EraEnv(cfg)


def _obs_bytes(obs: Any, skip: tuple[str, ...] = ()) -> bytes:
    return b"".join(np.ascontiguousarray(obs[k]).tobytes() for k in sorted(obs) if k not in skip)


def _lockstep(seed: int, layout: str) -> list[tuple[Any, Any, Any, Any]]:
    """Play ``seed`` with the conquest baseline on a legacy env and replay the same actions on ``layout``."""
    a, b = _env(), _env(layout)
    oa, _ = a.reset(seed=seed)
    ob, _ = b.reset(seed=seed)
    pol = VICClassicConquestPolicy().select_action
    out = []
    while not a.done:
        out.append((a, b, oa, ob))
        assert a.state_hash() == b.state_hash()
        assert np.array_equal(ob["units"], b.get_observation()["units"])
        cands = unit_candidates(a)
        act = int(pol(oa))
        ra = a.step(act)
        rb = b.step(act)
        assert ra[1:4] == rb[1:4]  # reward / terminated / truncated
        oa, ob = ra[0], rb[0]
        out[-1] = (cands, act, out[-1][2], out[-1][3])
    assert b.done and a.state_hash() == b.state_hash()
    return out


# ---------------------------------------------------------------- ① legacy byte-identical
def test_explicit_legacy_is_byte_identical_and_kept_in_config() -> None:
    # S33 🔄 (was test_legacy_is_the_default_and_byte_identical): "legacy" is no longer the default; an explicit
    # "legacy" (any case) is kept in env.config (S32 §3.3 plan B) and still gives byte-identical legacy envs.
    envs = [_env(), _env("LEGACY"), _env("Legacy")]
    for e in envs:
        assert e.obs_units_layout == "legacy" and e.config["obs_units_layout"] == "legacy"
    assert Civ6EraEnv({"stage": "medieval"}).obs_units_layout == "nearest_14_10"
    assert envs[0].config == envs[1].config == envs[2].config
    obs = [e.reset(seed=SEED_CLEAN)[0] for e in envs]
    pol = VICClassicConquestPolicy().select_action
    n = 0
    while not envs[0].done and n < 600:
        assert len({_obs_bytes(o) for o in obs}) == 1
        assert len({e.state_hash() for e in envs}) == 1
        act = int(pol(obs[0]))
        obs = [e.step(act)[0] for e in envs]
        n += 1
    assert len({dumps(e.export_snapshot()) for e in envs}) == 1
    # legacy == the contract order rebuilt by the S26 comparator (layout A)
    e = envs[0]
    assert np.array_equal(layout_units(unit_candidates(e), "A")[1], e.get_observation()["units"])


# ---------------------------------------------------------------- ② nearest_14_10 == S26 layout C
def test_nearest_14_10_writes_layout_c_and_nothing_else_changes() -> None:
    steps = _lockstep(SEED_FULL, "nearest_14_10")
    assert len(steps) > 500
    for cands, _act, oa, ob in steps:
        _uids, arr, msk = layout_units(cands, "C")
        assert np.array_equal(ob["units"], arr) and np.array_equal(ob["units_mask"], msk)
        assert ob["units"].shape == (24, 16) and ob["units"].dtype == np.float32
        assert _obs_bytes(oa, ("units", "units_mask")) == _obs_bytes(ob, ("units", "units_mask"))
    # capture step (last step): the two enemy units next to the target are listed only by nearest_14_10
    cands, act, oa, ob = steps[-1]
    assert len(cands["own"]) == 31
    u = next(x for x in cands["own"] if x[0] == cands["active"])
    tr, tc = u[1] + DIRS[act - 1][0], u[2] + DIRS[act - 1][1]
    near = [x for x in cands["foreign"] if hex_dist(x[1] - tr, x[2] - tc) <= 1]
    assert len(near) == 2

    def listed(obs: Any, x: Any) -> bool:
        return any(obs["units_mask"][i] and obs["units"][i, 1] < 0 and np.array_equal(obs["units"][i], x[4])
                   for i in range(24))

    assert not any(listed(oa, x) for x in near)
    assert all(listed(ob, x) for x in near)
    assert (oa["units"][:, 1] > 0).sum() == 24 and (ob["units"][:, 1] < 0).sum() == len(cands["foreign"])


def test_nearest_is_deterministic_and_keeps_units0_active() -> None:
    def run() -> list[bytes]:
        env = _env("nearest_14_10")
        obs, _ = env.reset(seed=SEED_CLEAN)
        pol = VICClassicConquestPolicy().select_action
        out = []
        for _ in range(400):
            out.append(_obs_bytes(obs))
            if env.phase == 5:  # PH_UNIT
                assert obs["units"][0, 0] == 1.0 and obs["units"][0, 9] == 0.0 and obs["units"][0, 10] == 0.0
            obs, *_ = env.step(int(pol(obs)))
        return out

    assert run() == run()


# ---------------------------------------------------------------- ③ snapshot pools are reusable
def test_legacy_snapshots_load_into_nearest_with_the_same_state_hash() -> None:
    legacy = _env()
    out = play_to_capture_countdown(legacy, VICClassicConquestPolicy().select_action, SEED_FULL, max_turn=79)
    snap = out[1]
    assert snap is not None and snap["contract_version"] == "0.3.5"
    frozen = dumps(snap)
    a, b = _env(), _env("nearest_14_10")
    oa, _ = a.load_snapshot(snap)
    ob, _ = b.load_snapshot(json.loads(frozen))
    assert dumps(snap) == frozen  # input untouched
    assert a.state_hash() == b.state_hash()
    assert _obs_bytes(oa, ("units", "units_mask")) == _obs_bytes(ob, ("units", "units_mask"))
    assert np.array_equal(ob["units"], layout_units(unit_candidates(a), "C")[1])
    eb = b.export_snapshot()
    assert "obs_units_layout" not in eb["config"]
    assert dumps(eb) == dumps(a.export_snapshot())  # a nearest env exports the same snapshot bytes
    c = _env()
    c.load_snapshot(eb)  # and back into a legacy env
    assert c.state_hash() == a.state_hash()
    assert b.config["obs_units_layout"] == "nearest_14_10" and b.obs_units_layout == "nearest_14_10"


# ---------------------------------------------------------------- ④ invalid values
@pytest.mark.parametrize("bad", ["nearest", "16_8", "", None, 3, "legacy "])
def test_unknown_layout_raises(bad: Any) -> None:
    with pytest.raises(ValueError, match="obs_units_layout"):
        Civ6EraEnv({"stage": "medieval", "obs_units_layout": bad})
    assert OBS_UNITS_LAYOUTS == ("legacy", "nearest_14_10")


def test_layout_works_on_every_stage() -> None:
    for stage in ("ancient", "classical", "medieval"):
        env = Civ6EraEnv({"stage": stage, "obs_units_layout": "Nearest_14_10"})
        obs, _ = env.reset(seed=3)
        assert env.obs_units_layout == "nearest_14_10" and obs["units"].shape == (24, 16)
        ref = Civ6EraEnv({"stage": stage})
        ref.reset(seed=3)
        assert ref.state_hash() == env.state_hash()


# ---------------------------------------------------------------- ⑤ deity 90/90 fingerprints (default legacy)
@pytest.mark.parametrize("stage", ["ancient", "classical", "medieval"])
@pytest.mark.slow
def test_deity_fingerprints_unchanged(stage: str, deity_fp: DeityFingerprints) -> None:
    n, want = DEITY_FINGERPRINTS[stage]
    digest, out = deity_fp.legacy(stage)
    assert len(out) == 2 * n
    assert digest == want
