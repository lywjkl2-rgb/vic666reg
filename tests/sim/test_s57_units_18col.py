"""S57 (S56 §4, plan A): ``obs_units_columns=18`` -- 16 ``is_city_state`` and 17 ``diplo`` of the visible units.

A display option like ``obs_cities_columns``: off by default, never in a snapshot or ``state_hash()``, and columns
0..15 are the 16-column rows byte for byte.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from bridge.classic_policy import VICClassicConquestPolicy
from sim import l2_runner
from sim.env import (
    _NOT_STATE_CONFIG,
    DEFAULT_OBS_UNITS_COLUMNS,
    LEGACY_OBS_LAYOUTS,
    OBS_SPEC,
    OBS_UNITS_COLUMNS,
    Civ6EraEnv,
    obs_spec,
)
from sim.random_agent import VICRandomPolicy
from sim.snapshot_pool import SnapshotPool
from sim.world import PLAYER, World
from tests.sim.deity_fp import DeityFingerprints
from tests.sim.test_s16_medieval_walls_v035 import DEITY_FINGERPRINTS
from tests.sim.test_s33_v04_default_bundle import DEFAULT_FINGERPRINTS
from tests.sim.test_s47_v06b_b1 import (
    EDGE,
    ROME,
    V06A,
    V06A_DIGESTS,
    _digest,
    _raze_all,
    _same,
    _view,
)
from tests.sim.test_s48_v06b_b2 import B1_DIGESTS, PEACE, _war
from tests.sim.test_s50_v06b_b4_amenities import B2_DIGESTS, B3, B3_DIGESTS
from tests.sim.test_s51_v06b_b5_war_weariness import B4, B4_DIGESTS, WEARY
from tests.sim.test_s52_weariness_cap_and_countdown import B5_DIGESTS

UNITS18: dict[str, Any] = {"obs_units_columns": 18}
CITIES20: dict[str, Any] = {"obs_cities_columns": 20}
B5: dict[str, Any] = {**B4, **WEARY}


# ---------------------------------------------------------------- ① off = main, on = the same game
@pytest.mark.slow
@pytest.mark.parametrize("stage", ["ancient", "classical", "medieval"])
def test_deity_fingerprints_unchanged(stage: str, deity_fp: DeityFingerprints) -> None:
    assert deity_fp.legacy(stage)[0] == DEITY_FINGERPRINTS[stage][1]
    assert deity_fp.bundle(stage) == DEFAULT_FINGERPRINTS[stage]


@pytest.mark.slow
@pytest.mark.parametrize("difficulty", ["prince", "deity"])
@pytest.mark.parametrize(
    ("opts", "want"),
    [
        (V06A, V06A_DIGESTS),
        ({**V06A, **EDGE, **ROME}, B1_DIGESTS),
        ({**V06A, **EDGE, **ROME, **PEACE}, B2_DIGESTS),
        (B3, B3_DIGESTS),
        (B4, B4_DIGESTS),
        (B5, B5_DIGESTS),
    ],
    ids=["v06a", "b1", "b2", "b3", "b4", "b5"],
)
def test_v06_digests_hold_with_18_columns(
    opts: dict[str, Any], want: dict[str, str], difficulty: str
) -> None:
    """The default is pinned by the S47 ~ S52 files; the same hashes must come out with the option on."""
    assert _digest({**opts, "difficulty": difficulty, **UNITS18}) == want[difficulty]


@pytest.mark.parametrize("base", [{"stage": "ancient"}, {"stage": "medieval"}, B5])
def test_the_default_leaves_no_trace(base: dict[str, Any]) -> None:
    plain, named = Civ6EraEnv(base), Civ6EraEnv({**base, "obs_units_columns": 16})
    a, _ = plain.reset(seed=1)
    b, _ = named.reset(seed=1)
    assert DEFAULT_OBS_UNITS_COLUMNS == 16 and OBS_UNITS_COLUMNS == (16, 18)
    assert "obs_units_columns" in _NOT_STATE_CONFIG
    assert plain.config == named.config and "obs_units_columns" not in plain.config
    assert plain.observation_space == OBS_SPEC and a["units"].shape == (24, 16)
    assert _same(a, b)
    snap = json.dumps(plain.export_snapshot())
    assert snap == json.dumps(named.export_snapshot())
    assert "obs_units_columns" not in snap


def _expected(env: Civ6EraEnv, row: np.ndarray, centre: tuple[int, int]) -> list[float]:
    """Columns 16 and 17 derived from the unit that stands on the row's tile."""
    w = env.world
    r, c = (round(float(x) * 16) + o for x, o in zip(row[9:11], centre, strict=True))
    assert w.visible[r, c]
    foreign = row[1] < 0
    owners = {
        u["owner"]
        for u in w.units.values()
        if (u["r"], u["c"]) == (r, c) and (u["owner"] != PLAYER) == foreign
    }
    (pid,) = owners  # layers of one tile never mix foreign owners
    pl = w.players[pid]
    if pl["kind"] == "cs":
        return [1.0, 0.0]
    if pl["kind"] != "major":
        return [0.0, 0.0]
    if pl["at_war"]:
        return [0.0, 1.0]
    return [0.0, -max(0, pl.get("truce_until", 0) - w.turn) / 10.0]


@pytest.mark.parametrize(
    ("cfg", "policy", "seed"),
    [
        ({"stage": "ancient"}, VICRandomPolicy, 1),
        ({"stage": "medieval", **LEGACY_OBS_LAYOUTS}, VICClassicConquestPolicy, 6),
        ({**B5, "difficulty": "prince"}, VICClassicConquestPolicy, 11),
    ],
    ids=["ancient", "legacy", "b5"],
)
def test_columns_are_display_only(cfg: dict[str, Any], policy: Any, seed: int) -> None:
    """Whole games in lockstep: same state every turn, same first 16 columns every step."""
    narrow, wide = Civ6EraEnv(cfg), Civ6EraEnv({**cfg, **UNITS18})
    a, _ = narrow.reset(seed=seed)
    b, _ = wide.reset(seed=seed)
    pol = policy(0) if policy is VICRandomPolicy else policy()
    turn, seen = -1, set()
    while not narrow.done:
        ua, ub = a["units"], b["units"]
        assert ua.shape == (24, 16) and ub.shape == (24, 18)
        assert ua.tobytes() == ub[:, :16].tobytes()
        assert all(a[k].tobytes() == b[k].tobytes() for k in a if k != "units")
        assert not ub[~b["units_mask"]].any()
        if narrow.world.turn != turn:
            turn = narrow.world.turn
            assert narrow.state_hash() == wide.state_hash()
        for row in ub[b["units_mask"]]:
            cols = _expected(wide, row, wide._center())
            assert row[16:].tolist() == pytest.approx(cols)
            seen.add((float(row[1]), *map(float, np.sign(row[16:]))))
        action = pol.select_action(a)
        a, *_ = narrow.step(action)
        b, *_ = wide.step(action)
    assert wide.done and narrow.state_hash() == wide.state_hash()
    # own, barbarian, major at peace, major at war; the city-state row (random play may not meet one)
    want = {(1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (-0.5, 0.0, 0.0), (-0.5, 0.0, 1.0)}
    if policy is VICClassicConquestPolicy:
        want.add((-0.5, 1.0, 0.0))
    assert seen == want


# ---------------------------------------------------------------- ② values
def _tile(w: World) -> tuple[int, int]:
    """The first visible land tile without a unit or a city."""
    for r, c in np.argwhere(w.visible & w.grid.onmap).tolist():
        if w.city_at[r, c] < 0 and w._free_tile_for(1, w.WARRIOR, r, c) == (r, c):
            return r, c
    raise AssertionError("no free visible tile")


def _put(w: World, owner: int) -> dict[str, Any]:
    r, c = _tile(w)
    uid = w.spawn_unit(owner, w.WARRIOR, r, c, near=False)
    return w.units[uid]


def _row(env: Civ6EraEnv, u: dict[str, Any]) -> np.ndarray:
    obs = _view(env)
    cr, cc = env._center()
    at = ((u["r"] - cr) / 16.0, (u["c"] - cc) / 16.0)
    (row,) = [x for x in obs["units"][obs["units_mask"]] if np.allclose(x[9:11], at)]
    return row


def test_values_by_owner() -> None:
    env = _war(pids=(), **UNITS18)
    w = env.world
    major, other, cs = _put(w, 1), _put(w, 2), _put(w, w.n_major)
    barb, own = _put(w, w.BARB), _put(w, PLAYER)

    def cols(u: dict[str, Any]) -> list[float]:
        return _row(env, u)[16:].tolist()

    assert cols(major) == cols(other) == [0.0, 0.0]  # at peace
    w._start_war(1)
    assert cols(major) == [0.0, 1.0] and cols(other) == [0.0, 0.0]
    assert cols(cs) == [1.0, 0.0]
    assert cols(barb) == cols(own) == [0.0, 0.0]
    assert _row(env, cs)[1] == _row(env, major)[1] == -0.5  # the old code is kept
    assert _row(env, barb)[1] == -1.0 and _row(env, own)[1] == 1.0
    w.players[cs["owner"]]["at_war"] = True  # never shown, as in city column 19
    assert cols(cs) == [1.0, 0.0]


def test_truce_counts_down_like_city_column_19() -> None:
    env = _war(**UNITS18, **CITIES20)
    w = env.world
    u = _put(w, 1)
    cid = w.players[1]["capital"]
    w.known_cities = {cid: w.known_cities[cid]}

    def both() -> tuple[float, float]:
        obs = _view(env)
        city = obs["cities"][obs["cities_mask"] & (obs["cities"][:, 1] == 0.0)]
        assert obs["units"].shape == (24, 18) and obs["cities"].shape == (8, 20)
        return float(_row(env, u)[17]), float(city[0, 19])

    assert both() == (1.0, 1.0)
    w.turn = 40
    w.players[1].update(at_war=False, war_since=-1, truce_until=50)
    for turn, left in ((40, 10), (43, 7), (49, 1), (50, 0)):
        w.turn = turn
        unit, city = both()
        assert unit == city == pytest.approx(-left / 10.0)


# ---------------------------------------------------------------- ③ fog of war
def test_units_and_events_in_the_fog_do_not_show() -> None:
    env = _war(pids=(1,), conquest_edge_fixes=True, **UNITS18)
    w = env.world
    before = _view(env)
    hidden = [w.owner_units(pid)[0] for pid in (1, 2, w.n_major)]
    for uid in hidden:
        u = w.units[uid]
        assert not w.visible[u["r"], u["c"]]
        u["hp"] = 1
    n = len(w.units)
    r, c = (
        w.cities[w.players[2]["capital"]]["r"],
        w.cities[w.players[2]["capital"]]["c"],
    )
    assert w.spawn_unit(1, w.WARRIOR, r, c, near=True, radius=4) >= 0
    assert len(w.units) == n + 1
    assert _same(before, _view(env))
    _raze_all(w, 1)  # eliminated out of sight: not public
    assert not w.players[1]["alive"] and w.players[1]["defeat_known"] is False
    after = _view(env)
    assert _same(before, after)
    assert not after["units"][~after["units_mask"]].any()


def test_a_unit_that_leaves_sight_leaves_no_row() -> None:
    env = _war(**UNITS18)
    w = env.world
    without = _view(env)
    u = _put(w, 1)
    assert _row(env, u)[17] == 1.0
    w.remove_unit(u["id"])
    far = w.cities[w.players[1]["capital"]]
    uid = w.spawn_unit(1, w.WARRIOR, far["r"], far["c"], near=True, radius=4)
    assert not w.visible[w.units[uid]["r"], w.units[uid]["c"]]
    assert _same(without, _view(env))


# ---------------------------------------------------------------- ④ option handling
@pytest.mark.parametrize("bad", [17, 20, 0, True, "18", None, 18.0])
def test_other_values_are_refused(bad: Any) -> None:
    with pytest.raises(ValueError, match="obs_units_columns"):
        Civ6EraEnv(UNITS18 | {"obs_units_columns": bad})


@pytest.mark.parametrize("cities", [16, 20])
@pytest.mark.parametrize("units", [16, 18])
def test_observation_space_and_snapshots(units: int, cities: int) -> None:
    """Both options combine freely, and a loaded snapshot keeps the options of the env."""
    opts = {"obs_units_columns": units, "obs_cities_columns": cities}
    env = Civ6EraEnv({"stage": "medieval", **opts})
    obs, _ = env.reset(seed=0)
    assert env.observation_space == obs_spec(cities, units)
    assert {k: (v.shape, v.dtype) for k, v in obs.items()} == {
        k: (s, np.dtype(t)) for k, (s, t) in env.observation_space.items()
    }
    assert OBS_SPEC["units"][0] == (24, 16) and obs_spec(cities)["units"][0] == (24, 16)
    pol = VICClassicConquestPolicy()
    for _ in range(300):
        obs, *_ = env.step(pol.select_action(obs))
    snap = env.export_snapshot()
    assert "obs_units_columns" not in json.dumps(snap)
    for n in OBS_UNITS_COLUMNS:
        other = Civ6EraEnv({"stage": "medieval", **opts, "obs_units_columns": n})
        SnapshotPool([snap]).check_env(other)
        got, _ = other.load_snapshot(snap, require_version=True)
        assert other.obs_units_columns == n and got["units"].shape == (24, n)
        assert other.state_hash() == env.state_hash()
        assert np.array_equal(got["units"][:, :16], obs["units"][:, :16])
        if n == units:
            assert _same(got, obs)


# ---------------------------------------------------------------- ⑤ sim.l2_runner
def _cli(tmp_path: Path, *extra: str) -> bytes:
    out = tmp_path / "out.json"
    argv = ["--stage", "medieval", "--difficulty", "prince", "--policy", "conquest"]
    argv += ["--seed", "0", "--max-turns", "20", *extra, "--out", str(out)]
    assert l2_runner.main(argv) == 0
    return out.read_bytes()


def test_l2_runner_flag(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    plain = _cli(tmp_path)
    assert _cli(tmp_path, "--obs-units-columns", "16") == plain
    assert b"obs_units_columns" not in plain
    wide = json.loads(_cli(tmp_path, "--obs-units-columns", "18"))
    l2_runner.check_public(wide)
    assert wide.pop("obs_units_columns") == 18
    assert wide == json.loads(plain)  # display only: the same game
    for bad in ("17", "20"):
        with pytest.raises(SystemExit) as e:
            _cli(tmp_path, "--obs-units-columns", bad)
        assert e.value.code == 2 and "error:" in capsys.readouterr().err
