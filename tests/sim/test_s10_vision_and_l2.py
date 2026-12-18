"""L1: S10 -- vision refresh skip, AI move fast path, AI city-yield memo, and the L2 trajectory runner.

Whole-episode bit-identity is checked outside pytest (fingerprints, see S10.md). Here:
- an episode with the refresh skip enabled == the same episode with it disabled (obs bytes + state_hash per step)
- a skipped refresh leaves exactly what a full refresh would produce
- out-of-band array edits: ``touch_vision()`` / replaced arrays / ``reindex()`` force the full refresh
- ``_can_step`` == (``move_kind`` == MK_MOVE); memoised AI ``city_yields`` == a fresh computation
- ``sim/l2_runner.py``: the env's own turn summaries, consecutive turns, public keys only, CLI and calibration
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from bridge.idle_importer import FORBIDDEN_PRIVATE_KEYS
from sim.env import Civ6EraEnv
from sim.hexgrid import DIRS
from sim.l2_runner import (
    L2_SCHEMA,
    check_public,
    load_real_summaries,
    main,
    run_l2_trajectory,
)
from sim.random_agent import VICRandomPolicy
from sim.replay_inspector import FORBIDDEN_KEYS, builtin_policy, forbidden_keys_in
from sim.world import MK_MOVE, PLAYER, World


def _vision_state(w: World) -> tuple[Any, ...]:
    return (w.visible.tobytes(), w.explored.tobytes(), w.mem_owner.tobytes(), w.mem_village.tobytes(),
            w.mem_camp.tobytes(), json.dumps(w.known_cities, sort_keys=True),
            [p["met"] for p in w.players])


# ------------------------------------------------------------------ refresh skip
@pytest.mark.parametrize("stage,seed", [("ancient", 3), ("classical", 4), ("medieval", 5)])
def test_skip_on_and_off_give_the_same_episode(stage: str, seed: int) -> None:
    def run(skip: bool) -> list[str]:
        env = Civ6EraEnv({"stage": stage})
        obs, _ = env.reset(seed=seed)
        env._w().vision_skip = skip
        pol = VICRandomPolicy(seed)
        out = []
        done = False
        k = 0
        while not done and k < 500:
            obs, r, term, trunc, _ = env.step(pol.select_action(obs))
            done = term or trunc
            h = hashlib.sha256(b"".join(np.ascontiguousarray(obs[key]).tobytes() for key in sorted(obs)))
            out.append(f"{h.hexdigest()}|{r}|{env.state_hash()}")
            k += 1
        return out

    assert run(True) == run(False)


def test_skipped_refresh_equals_a_full_refresh() -> None:
    env = Civ6EraEnv({"stage": "classical"})
    obs, _ = env.reset(seed=8)
    w = env._w()
    pol = VICRandomPolicy(8)
    skipped = 0
    for _ in range(600):
        last = w._vis_last
        w.refresh_vision(allow_skip=True)
        if w._vis_last is last and last is not None:
            skipped += 1
            after_skip = _vision_state(w)
            w.refresh_vision()  # full
            assert _vision_state(w) == after_skip
        obs, _, term, trunc, _ = env.step(pol.select_action(obs))
        if term or trunc:
            break
    assert skipped > 20


def test_out_of_band_edits_force_a_full_refresh() -> None:
    env = Civ6EraEnv({"stage": "ancient"})
    env.reset(seed=2)
    w = env._w()
    w.refresh_vision()
    unit = next(iter(w.units_of(PLAYER).values()))
    r, c = unit["r"], unit["c"]
    nr, nc = next((r + dr, c + dc) for dr, dc in DIRS if w.visible[r + dr, c + dc] and w.camp[r + dr, c + dc] < 0
                  and w.city_at[r + dr, c + dc] < 0)
    # 1) a direct in-place edit announced with touch_vision() is picked up by the next (skip-eligible) refresh
    w.camp[nr, nc] = 999
    w.touch_vision()
    w.refresh_vision(allow_skip=True)
    assert w.mem_camp[nr, nc] == 1
    w.camp[nr, nc] = -1
    w.touch_vision()
    w.refresh_vision(allow_skip=True)
    assert w.mem_camp[nr, nc] == 0
    # 2) a replaced input array (e.g. snapshot decoding) is detected by object identity
    village = w.village.copy()
    village[nr, nc] = 1
    w.village = village
    w.refresh_vision(allow_skip=True)
    assert w.mem_village[nr, nc] == 1
    # 3) reindex() drops the remembered refresh state
    w.reindex()
    assert w._vis_last is None
    # 4) the env's skip switch
    w.vision_skip = False
    last = w._vis_last
    w.refresh_vision(allow_skip=True)
    assert w._vis_last is not last


def test_internal_writes_bump_the_vision_version() -> None:
    env = Civ6EraEnv({"stage": "classical"})
    env.reset(seed=1)
    w = env._w()
    v = w._vin
    u = next(iter(w.units_of(PLAYER).values()))
    w._place(u, u["r"], u["c"])  # vacate + occupy
    assert w._vin > v
    for name in ("_pop_village", "_acquire_tile", "_spawn_camp", "_clear_camp", "found_city", "_capture_city",
                 "_destroy_city", "_ai_world_events"):
        assert "_vin += 1" in inspect.getsource(getattr(World, name)), name


# ------------------------------------------------------------------ AI fast paths
@pytest.mark.parametrize("stage,seed", [("classical", 9), ("medieval", 10)])
def test_can_step_and_ai_yield_memo_match(stage: str, seed: int) -> None:
    env = Civ6EraEnv({"stage": stage})
    obs, _ = env.reset(seed=seed)
    w = env._w()
    pol = VICRandomPolicy(seed)
    done = False
    k = 0
    while not done and k < 900:
        if k % 9 == 0:
            for u in list(w.units.values()):
                for dr, dc in DIRS:
                    assert w._can_step(u, u["r"] + dr, u["c"] + dc) == (w.move_kind(u, u["r"] + dr, u["c"] + dc) == MK_MOVE)
            for ct in w.cities.values():
                if ct["owner"] != PLAYER:
                    y = w.city_yields(ct)
                    assert y == w._city_yields_calc(ct)
                    y["food"] = -1e9  # callers get a copy: the memo cannot be poisoned
                    assert w.city_yields(ct) == w._city_yields_calc(ct)
        obs, _, term, trunc, _ = env.step(pol.select_action(obs))
        done = term or trunc
        k += 1


def test_onmap_is_static_and_mirrored() -> None:
    env = Civ6EraEnv({"stage": "medieval"})
    env.reset(seed=0)
    g = env._w().grid
    assert not g.onmap.flags.writeable
    assert g.onmap_rows == g.onmap.tolist()
    with pytest.raises(ValueError):
        g.onmap[0, 0] = True


# ------------------------------------------------------------------ L2 runner
def _stepped_summaries(stage: str, policy: str, seed: int) -> list[dict]:
    env = Civ6EraEnv({"stage": stage})
    obs, info = env.reset(seed=seed)
    pol = builtin_policy(policy, seed)
    out = list(info["l2_turn_summaries"])
    done = False
    while not done:
        obs, _, term, trunc, info = env.step(pol(obs))
        out.extend(info["l2_turn_summaries"])
        done = term or trunc
    return out


def test_runner_exports_the_env_turn_summaries() -> None:
    env = Civ6EraEnv({"stage": "classical"})
    p = run_l2_trajectory(env, builtin_policy("classic", 0), 0, policy_name="classic")
    assert p["schema"] == L2_SCHEMA and p["stage"] == "classical" and p["policy"] == "classic" and p["complete"]
    s = p["l2_turn_summaries"]
    assert s == _stepped_summaries("classical", "classic", 0)
    assert [x["turn"] for x in s] == list(range(1, len(s) + 1))
    assert s[-1]["turn"] == p["outcome"]["ended_turn"] == 55
    assert p["fields"] == list(s[0])
    assert forbidden_keys_in(p) == [] and json.loads(json.dumps(p)) == p
    again = run_l2_trajectory(env, builtin_policy("classic", 0), 0, policy_name="classic")
    assert again == p


def test_runner_turn_limit_and_public_keys() -> None:
    env = Civ6EraEnv({"stage": "ancient"})
    p = run_l2_trajectory(env, builtin_policy("random", 4), 4, policy_name="random", max_turns=12)
    assert [x["turn"] for x in p["l2_turn_summaries"]] == list(range(1, 13))
    assert p["turn_limit"] == 12 and not p["complete"]

    def keys(obj: Any) -> set[str]:
        if isinstance(obj, dict):
            return set(obj) | set().union(*(keys(v) for v in obj.values()))
        if isinstance(obj, list):
            return set().union(*(keys(v) for v in obj)) if obj else set()
        return set()

    assert not keys(p) & (set(FORBIDDEN_KEYS) | set(FORBIDDEN_PRIVATE_KEYS))
    leaky = copy.deepcopy(p)
    leaky["l2_turn_summaries"][0]["rng_state"] = 1
    with pytest.raises(ValueError):
        check_public(leaky)
    leaky = copy.deepcopy(p)
    leaky["outcome"]["players"] = []
    with pytest.raises(ValueError):
        check_public(leaky)


def test_cli_out_and_calibration(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "runs" / "sim_l2.json"
    assert main(["--stage", "ancient", "--policy", "classic", "--seed", "0", "--out", str(out)]) == 0
    p = json.loads(out.read_text(encoding="utf-8"))
    assert p["schema"] == L2_SCHEMA and len(p["l2_turn_summaries"]) == 30
    # the exported list goes straight into the bridge calibrator; a matching "real" log passes
    real = tmp_path / "real.json"
    real.write_text(json.dumps({"l2_turn_summaries": p["l2_turn_summaries"][:20]}), encoding="utf-8")
    assert load_real_summaries(real) == p["l2_turn_summaries"][:20]
    capsys.readouterr()
    assert main(["--stage", "ancient", "--policy", "classic", "--seed", "0", "--real", str(real)]) == 0
    md = capsys.readouterr().out
    assert "L2 Sim-to-Real Calibration Report" in md and "✅ 통과" in md and "❌ 실패" not in md.split("## 2")[0]
    # a sanitized vic666idle stream log is accepted as well
    log = tmp_path / "idle.log"
    log.write_text('VIC666|{"turn": 1, "cities": 0}\nVIC666|{"turn": 2, "cities": 1}\n', encoding="utf-8")
    assert [r["turn"] for r in load_real_summaries(log)] == [1, 2]
