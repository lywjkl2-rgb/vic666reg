"""S25: audit of the public observation at the ``k=1`` capture decision step (prince, medieval).

Pins that on the conquest baseline's capture step the target AI capital is a row of ``obs["cities"]`` whose public
offset ``obs["cities"][i, 4:6] * 16`` equals ``DIRS[action - A_MOVE]`` from the active unit (the observation
centre) and whose remembered HP equals the true total HP; that ``obs["units"][0]`` is exactly the active unit on
every unit step of the window; that the ``MAX_UNITS = 24`` cut follows the contract order (active -> own by id ->
visible foreign by distance), so with 24+ own units no foreign unit is listed; that the audit is read only and
deterministic and its first window step is the ``k=1`` snapshot's observation; and that the deity 90/90
fingerprints are byte-identical.
"""

from __future__ import annotations

import json
from functools import cache
from typing import Any

import numpy as np
import pytest

from bridge.classic_policy import VICClassicConquestPolicy
from sim.env import A_MOVE, LEGACY_OBS_LAYOUTS, PH_UNIT, Civ6EraEnv
from sim.hexgrid import DIRS
from sim.obs_audit import audit_capture_obs, main, summarize_audit, trace_capture_window
from sim.snapshot_pool import play_to_capture_countdown
from sim.world import MK_ATTACK_CITY
from tests.sim.deity_fp import DeityFingerprints
from tests.sim.test_s16_medieval_walls_v035 import DEITY_FINGERPRINTS

SEED_CLEAN = 1_400_003  # prince: capital taken on T47, 9 own units -> every visible foreign unit listed
SEED_FULL = 1_400_006  # prince: capital taken on T48 with 31 own units -> the 24 rows hold own units only


@cache
def _trace(seed: int) -> dict[str, Any]:
    tr = trace_capture_window(seed)
    assert tr is not None
    return tr


def _target_row(obs: Any, centre: tuple[int, int], r: int, c: int) -> int:
    hits = [i for i in range(8) if obs["cities_mask"][i] and obs["cities"][i, 1] == 0.0
            and (round(float(obs["cities"][i, 4]) * 16), round(float(obs["cities"][i, 5]) * 16))
            == (r - centre[0], c - centre[1])]
    assert len(hits) == 1
    return hits[0]


# ---------------------------------------------------------------- ① target row / direction / HP
@pytest.mark.parametrize("seed", [SEED_CLEAN, SEED_FULL])
def test_capture_step_shows_the_target_in_the_capture_direction(seed: int) -> None:
    tr = _trace(seed)
    cap = tr["steps"][-1]
    owner, r, c, hp = cap["cities"][tr["city_id"]]
    u = cap["unit"]
    assert cap["phase"] == PH_UNIT and u is not None and cap["centre"] == (u["r"], u["c"])
    a = cap["action"]
    assert A_MOVE <= a < A_MOVE + 6 and cap["obs"]["action_mask"][a]
    assert DIRS[a - A_MOVE] == (r - u["r"], c - u["c"])
    i = _target_row(cap["obs"], cap["centre"], r, c)
    row = cap["obs"]["cities"][i]
    assert (round(float(row[4]) * 16), round(float(row[5]) * 16)) == DIRS[a - A_MOVE]
    assert row[3] == 1.0 and row[1] == 0.0 and 1 <= owner < 8
    assert float(row[7]) * 200 == pytest.approx(hp, abs=1e-3)  # public memory == true total HP
    assert not row[10:].any()  # private yields / production never exposed
    a_ = audit_capture_obs(tr)
    assert a_["target_in_cities"] and a_["offset_eq_dir"] and a_["hp_ok"] and a_["obs_capital"]


# ---------------------------------------------------------------- ② units[0] is the active unit
def test_units0_is_the_active_unit_on_every_unit_step() -> None:
    tr = _trace(SEED_CLEAN)
    n = 0
    for s in tr["steps"]:
        if s["phase"] != PH_UNIT:
            continue
        n += 1
        assert s["obs"]["units_mask"][0]
        assert np.array_equal(s["obs"]["units"][0], s["unit"]["row0"])  # all 16 features
        assert s["obs"]["units"][0, 0] == 1.0 and not s["obs"]["units"][1:, 0].any()
    assert n >= 10
    a = audit_capture_obs(tr)
    assert a["units0_ok"] and a["window_units0_ok"] == a["window_unit_steps"] == n
    assert a["capture_kind"] == MK_ATTACK_CITY


# ---------------------------------------------------------------- ③ MAX_UNITS cut follows the contract order
def test_foreign_units_are_listed_after_own_units_up_to_24() -> None:
    clean = audit_capture_obs(_trace(SEED_CLEAN))
    assert clean["own_units"] < 24 and clean["foreign_cut"] == 0 and clean["enemy_near_target_missing"] == 0
    tr = _trace(SEED_FULL)
    cap = tr["steps"][-1]
    full = audit_capture_obs(tr)
    assert full["own_units"] == 31 and full["capture_own_units_ge_cap"]
    units = cap["obs"]["units"]
    assert cap["obs"]["units_mask"].all() and (units[:, 1] == 1.0).all()  # 24 own rows, no foreign row
    assert full["foreign_visible"] == full["foreign_cut"] == 3
    assert full["enemy_near_target_visible"] == full["enemy_near_target_missing"] == 2
    assert full["target_in_cities"] and full["hp_ok"]  # the city row still carries the target


# ---------------------------------------------------------------- ④ read only / deterministic / = k1 snapshot
def test_audit_is_deterministic_and_matches_the_k1_snapshot() -> None:
    a = audit_capture_obs(trace_capture_window(SEED_CLEAN))  # type: ignore[arg-type]
    b = audit_capture_obs(_trace(SEED_CLEAN))
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    info: dict[str, Any] = {}
    env = Civ6EraEnv({"stage": "medieval", "difficulty": "prince", **LEGACY_OBS_LAYOUTS})
    out = play_to_capture_countdown(env, VICClassicConquestPolicy().select_action, SEED_CLEAN, max_turn=79,
                                    info=info)
    tr = _trace(SEED_CLEAN)
    assert (info["capture_turn"], info["city_id"]) == (tr["capture_turn"], tr["city_id"])
    snap = out[1]
    assert snap is not None and snap["turn"] == tr["capture_turn"] - 1 == tr["steps"][0]["turn"]
    obs, _ = env.load_snapshot(snap)
    first = tr["steps"][0]["obs"]
    assert set(obs) == set(first)
    for k in obs:
        assert np.array_equal(obs[k], first[k]), k
    s = summarize_audit([a])
    assert s["n"] == 1 and s["target_in_cities_rate"] == 1.0 and s["window_steps_total"] == a["window_steps"]


def test_audit_cli(tmp_path: Any, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "audit.json"
    assert main(["--n", "1", "--seed-start", str(SEED_CLEAN), "--max-seeds", "1", "--json", str(out)]) == 0
    text = json.loads(capsys.readouterr().out)
    assert text["n"] == 1 and text["offset_eq_dir_rate"] == 1.0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["diagnostic_only"] is True and data["rows"][0]["seed"] == SEED_CLEAN


# ---------------------------------------------------------------- ⑤ deity 90/90 fingerprints
@pytest.mark.parametrize("stage", ["ancient", "classical", "medieval"])
@pytest.mark.slow
def test_deity_fingerprints_unchanged(stage: str, deity_fp: DeityFingerprints) -> None:
    n, want = DEITY_FINGERPRINTS[stage]
    digest, out = deity_fp.legacy(stage)
    assert len(out) == 2 * n
    assert digest == want
