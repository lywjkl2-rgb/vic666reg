"""S17 (S16 §6.1): snapshot ``contract_version`` metadata guard.

``export_snapshot()`` carries a top-level ``"contract_version"`` tag ("0.3.5"); it is metadata only, so the
state, ``state_hash()``, observations and the deity 90/90 fingerprints are byte-identical to S16. Tag-less
(legacy, pre-S17) snapshots and pools keep loading unchanged; strict callers opt in with
``Civ6EraEnv.load_snapshot(..., require_version=True)`` / ``SnapshotPool.load(..., contract_version=...)``.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from bridge.classic_policy import VICClassicPolicy
from sim.env import CONTRACT_VERSION, Civ6EraEnv
from sim.snapshot_pool import (
    SnapshotPool,
    dumps,
    play_to_era_relay,
    snapshot_contract_version,
)
from tests.sim.deity_fp import DeityFingerprints
from tests.sim.test_s16_medieval_walls_v035 import DEITY_FINGERPRINTS


def _snap(stage: str = "classical", seed: int = 3, steps: int = 40, difficulty: str = "deity") -> dict[str, Any]:
    env = Civ6EraEnv({"stage": stage, "difficulty": difficulty})
    obs, _ = env.reset(seed=seed)
    pol = VICClassicPolicy()
    for _ in range(steps):
        obs, _r, t, tr, _ = env.step(pol.select_action(obs))
        if t or tr:
            break
    return env.export_snapshot()


def _legacy(snap: dict[str, Any]) -> dict[str, Any]:
    old = copy.deepcopy(snap)
    old.pop("contract_version")
    return old


def _rollout(snap: dict[str, Any], n: int = 60, **load_kw: Any) -> tuple[list[bytes], str]:
    env = Civ6EraEnv({"stage": "classical"})
    obs, _ = env.load_snapshot(snap, **load_kw)
    pol = VICClassicPolicy()
    out: list[bytes] = []
    for _ in range(n):
        out.append(b"".join(np.ascontiguousarray(obs[k]).tobytes() for k in sorted(obs)))
        obs, _r, t, tr, _ = env.step(pol.select_action(obs))
        if t or tr:
            break
    return out, env.state_hash()


# ---------------------------------------------------------------- export tag
def test_export_snapshot_carries_contract_version() -> None:
    assert CONTRACT_VERSION == "0.3.5"
    snap = _snap()
    assert snap["contract_version"] == "0.3.5"
    assert snapshot_contract_version(snap) == "0.3.5"
    assert snapshot_contract_version(_legacy(snap)) is None
    assert json.loads(dumps(snap))["contract_version"] == "0.3.5"  # survives the JSONL round trip


def test_tag_is_not_part_of_the_state_hash() -> None:
    env = Civ6EraEnv({"stage": "classical"})
    env.reset(seed=5)
    h = env.state_hash()
    snap = env.export_snapshot()
    assert set(snap) - set(env._export_state()) == {"contract_version"}
    assert h == env.state_hash()  # exporting does not perturb anything
    for s in (snap, _legacy(snap)):
        e2 = Civ6EraEnv({"stage": "classical"})
        e2.load_snapshot(s)
        assert e2.state_hash() == h


def test_relay_snapshot_keeps_mode_difficulty_and_tag() -> None:
    env = Civ6EraEnv({"stage": "classical", "difficulty": "prince"})
    snap = play_to_era_relay(env, VICClassicPolicy().select_action, 1, 1)
    assert snap is not None
    assert snap["contract_version"] == "0.3.5"
    pool = SnapshotPool([snap])
    assert (pool.difficulty, pool.relay_mode, pool.contract_version) == ("PRINCE", "era", "0.3.5")


# ---------------------------------------------------------------- legacy compatibility
def test_legacy_snapshot_loads_identically() -> None:
    snap = _snap()
    new_obs, new_h = _rollout(snap)
    old_obs, old_h = _rollout(_legacy(snap))
    assert new_obs == old_obs and new_h == old_h
    txt_obs, txt_h = _rollout(json.loads(dumps(_legacy(snap))))
    assert (txt_obs, txt_h) == (old_obs, old_h)
    e1, e2 = Civ6EraEnv({"stage": "classical"}), Civ6EraEnv({"stage": "classical"})
    e1.load_snapshot(snap)
    e2.load_snapshot(dumps(_legacy(snap)))  # JSON text, tag-less
    assert e1.state_hash() == e2.state_hash()


def test_legacy_pool_loads_unchanged(tmp_path: Path) -> None:
    snaps = [_legacy(_snap(seed=s, steps=20 + s)) for s in range(3)]
    path = tmp_path / "legacy.jsonl"
    SnapshotPool(snaps).save(path)
    pool = SnapshotPool.load(path)  # default: no version check
    assert len(pool) == 3 and pool.snaps == snaps
    assert pool.contract_versions == frozenset({None}) and pool.contract_version is None
    assert SnapshotPool.load(path, difficulty="deity").difficulty == "DEITY"
    env = Civ6EraEnv({"stage": "classical"})
    env.load_snapshot(pool.sample(np.random.default_rng(0)))  # default require_version=False


def test_rl_relay_load_pools_accepts_legacy_and_tagged(tmp_path: Path) -> None:
    """The A16 rl.relay loader (read-only import) is unaffected by the tag, both ways."""
    from rl.relay import load_pools

    env = Civ6EraEnv({"stage": "classical", "difficulty": "deity"})
    snap = play_to_era_relay(env, VICClassicPolicy().select_action, 1_000_002, 1)
    assert snap is not None
    a, b = tmp_path / "tagged.jsonl", tmp_path / "legacy.jsonl"
    SnapshotPool([snap]).save(a)
    SnapshotPool([_legacy(snap)]).save(b)
    pools = load_pools(f"{a},{b}", "classical", "deity")
    assert [len(p) for p in pools] == [1, 1]


# ---------------------------------------------------------------- strict opt-in
def test_require_version_rejects_mismatch() -> None:
    snap = _snap()
    env = Civ6EraEnv({"stage": "classical"})
    env.load_snapshot(snap, require_version=True)
    env.load_snapshot(dumps(snap), require_version=True)
    for bad in (_legacy(snap), {**snap, "contract_version": "0.3.4"}):
        with pytest.raises(ValueError, match="contract_version"):
            env.load_snapshot(bad, require_version=True)
        env.load_snapshot(bad)  # still fine without the opt-in


def test_pool_contract_versions_and_mixing(tmp_path: Path) -> None:
    tagged = [_snap(seed=s, steps=10) for s in range(2)]
    old = _legacy(_snap(seed=7, steps=10))
    pool = SnapshotPool(tagged)
    assert pool.contract_versions == frozenset({"0.3.5"}) and pool.contract_version == "0.3.5"
    mixed = SnapshotPool([*tagged, old])  # mixing is detected, not refused
    assert mixed.contract_versions == frozenset({"0.3.5", None}) and mixed.contract_version is None
    assert SnapshotPool().contract_versions == frozenset() and SnapshotPool().contract_version is None

    p_tag, p_mix, p_old = tmp_path / "t.jsonl", tmp_path / "m.jsonl", tmp_path / "o.jsonl"
    pool.save(p_tag)
    mixed.save(p_mix)
    SnapshotPool([old]).save(p_old)
    assert len(SnapshotPool.load(p_tag, contract_version="0.3.5")) == 2
    for p in (p_mix, p_old):
        with pytest.raises(ValueError, match="contract_version"):
            SnapshotPool.load(p, contract_version="0.3.5")
    with pytest.raises(ValueError, match="contract_version"):
        SnapshotPool.load(p_tag, contract_version="0.3.4")
    assert len(SnapshotPool.load(p_mix)) == 3  # no check by default


# ---------------------------------------------------------------- deity 90/90 fingerprints
@pytest.mark.parametrize("stage", ["ancient", "classical", "medieval"])
@pytest.mark.slow
def test_deity_fingerprints_unchanged_by_tag(stage: str, deity_fp: DeityFingerprints) -> None:
    n, want = DEITY_FINGERPRINTS[stage]
    digest, out = deity_fp.legacy(stage)
    assert len(out) == 2 * n
    assert digest == want
