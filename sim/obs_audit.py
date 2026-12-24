"""S25 (diagnostic only): audit of the observation at the ``k=1`` capture decision step.

Replays the conquest baseline on a seed (the same deterministic trajectory ``play_to_capture_countdown`` uses),
keeps every decision step of the turns ``T_cap - k .. T_cap`` and, once a major AI's original capital falls,
checks what the *public* observation of each step shows about the target city and the units around it:

1. the target capital is a row of ``obs["cities"]`` (``MAX_CITIES = 8`` truncation),
2. its row offset ``obs["cities"][i, 4:6] * 16`` equals ``(target.r - centre.r, target.c - centre.c)`` and, at
   the capture step, ``DIRS[action - A_MOVE]``; its remembered HP ``obs["cities"][i, 7] * 200`` equals the true
   total HP (public memory refreshed by vision),
3. ``obs["units"][0]`` is the active unit (offset ``(0, 0)``, HP, MP) on every unit step and no visible enemy
   unit near the target is cut by ``MAX_UNITS = 24``,
4. how many decision steps of the window actually act on the target (credit-assignment noise).

This module reads hidden simulator state to *grade* the observation; nothing here is fed to an agent, and it never
changes the env (it only calls ``reset`` / ``step`` and reads). Results are developer diagnostics.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from sim.env import (
    A_CITY_STRIKE,
    A_MOVE,
    A_PASS,
    A_RANGED,
    LEGACY_OBS_LAYOUTS,
    PH_CITY,
    PH_UNIT,
    Civ6EraEnv,
)
from sim.hexgrid import DIRS, RANGED_OFFSETS, hex_dist
from sim.world import MK_ATTACK_CITY, MK_ATTACK_UNIT, MK_CAPTURE_CITY, PLAYER

PHASE_NAMES = ("tech", "civic", "policy", "pantheon", "city", "unit", "turn")
SCHEMA = "s25.k1_obs_audit.v1"
FRONT_DIST = 3  # a unit within this hex distance of the target counts as front line


def _foreign_visible(w: Any) -> list[tuple[int, int, int, int]]:
    own = w.units_of(PLAYER)
    out = []
    for uid in w.visible_unit_ids(w.visible_flat()):
        if uid in own:
            continue
        u = w.units[uid]
        out.append((int(uid), int(u["owner"]), int(u["r"]), int(u["c"])))
    return out


def _step_facts(env: Civ6EraEnv, a: int) -> dict[str, Any]:
    """Hidden-state facts of the decision about to be taken with action ``a`` (read only)."""
    w = env.world
    ph = int(env.phase)
    cr, cc = env._center()
    f: dict[str, Any] = {"turn": int(w.turn), "phase": ph, "action": int(a), "centre": (int(cr), int(cc)),
                         "unit": None, "kind": None, "hit_tile": None}
    if ph == PH_UNIT and env.active_unit in w.units:
        u = w.units[env.active_unit]
        ut = u["type"]
        row = [1.0, 1.0] + [0.0] * 7 + [0.0, 0.0, u["hp"] / 100.0, u["mp"] / 4.0,
                                         max(w.it_combat[ut], w.it_ranged[ut]) / 50.0, u["charges"] / 5.0,
                                         1.0 if w.can_promote(u) else 0.0]
        row[2 + w.it_class[ut]] = 1.0
        f["unit"] = {"id": int(u["id"]), "r": int(u["r"]), "c": int(u["c"]), "hp": int(u["hp"]),
                     "mp": float(u["mp"]), "type": int(ut), "class": int(w.it_class[ut]),
                     "row0": np.array(row, dtype=np.float32)}
        if A_MOVE <= a < A_MOVE + 6:
            dr, dc = DIRS[a - A_MOVE]
            nr, nc = u["r"] + dr, u["c"] + dc
            f["kind"] = int(w.move_kind(u, nr, nc))
            f["hit_tile"] = (int(nr), int(nc))
        elif A_RANGED <= a < A_RANGED + 18:
            dr, dc = RANGED_OFFSETS[a - A_RANGED]
            f["kind"] = "ranged"
            f["hit_tile"] = (int(u["r"] + dr), int(u["c"] + dc))
    elif ph == PH_CITY and a == A_CITY_STRIKE:
        f["kind"] = "city_strike"
    f["cities"] = {int(cid): (int(ct["owner"]), int(ct["r"]), int(ct["c"]), int(w.city_total_hp(ct)))
                   for cid, ct in w.cities.items()}
    f["own_cities"] = len(w.owner_alive_cities(PLAYER))
    f["known_foreign"] = sum(1 for cid in w.known_cities if cid in w.cities and w.cities[cid]["owner"] != PLAYER)
    f["known_ids"] = sorted(int(cid) for cid in w.known_cities if cid in w.cities and w.cities[cid]["owner"] != PLAYER)
    f["own_units"] = len(w.units_of(PLAYER))
    f["foreign_visible"] = _foreign_visible(w)
    f["unit_cands"] = unit_candidates(env)
    return f


# ---------------------------------------------------------------- S26: units slot-layout counterfactual
# Candidate rows are built from exactly the inputs ``Civ6EraEnv._obs_units`` reads (the player's own units and the
# foreign units on currently visible tiles) with the same per-row features; only the *order / quota* differs.
UNIT_LAYOUTS: dict[str, int | None] = {"A": None, "B": 8, "C": 10}  # foreign slots reserved (None = contract v0.3.5)
LAYOUT_NOTES = {"A": "active -> own by id -> visible foreign by distance (CONTRACT v0.1 C14, current)",
                "B": "active + nearest own (<= 15) + nearest visible foreign (<= 8), spare slots refilled",
                "C": "active + nearest own (<= 13) + nearest visible foreign (<= 10), spare slots refilled"}


def unit_candidates(env: Civ6EraEnv) -> dict[str, Any]:
    """Public unit rows of the current decision, before any ordering or cut (read only).

    ``own`` / ``foreign`` are lists of ``(uid, r, c, d2, row)`` with ``d2 = |dr| + |dc| + |dr + dc|`` from the
    observation centre (the metric ``_obs_units`` sorts foreign units by) and ``row`` the 16 float32 features
    ``_obs_units`` would write for that unit.
    """
    w = env.world
    cr, cc = env._center()
    own_d = w.units_of(PLAYER)
    active = env.active_unit if env.phase == PH_UNIT else -1
    it_class, it_combat, it_ranged, it_mil = w.it_class, w.it_combat, w.it_ranged, w.it_military
    th = w.combat["promotion_xp"]
    nth = len(th)

    def d2(u: Mapping[str, Any]) -> int:
        return abs(u["r"] - cr) + abs(u["c"] - cc) + abs(u["r"] - cr + u["c"] - cc)

    own = []
    for uid in sorted(own_d):
        u = own_d[uid]
        ut, lvl = u["type"], u["lvl"]
        row = [1.0 if uid == active else 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
               (u["r"] - cr) / 16.0, (u["c"] - cc) / 16.0, u["hp"] / 100.0, u["mp"] / 4.0,
               max(it_combat[ut], it_ranged[ut]) / 50.0, u["charges"] / 5.0,
               1.0 if (it_mil[ut] and lvl < nth and u["xp"] >= th[lvl]) else 0.0]
        row[2 + it_class[ut]] = 1.0
        own.append((int(uid), int(u["r"]), int(u["c"]), d2(u), np.array(row, dtype=np.float32)))
    foreign = []
    for uid in w.visible_unit_ids(w.visible_flat()):
        if uid in own_d:
            continue
        u = w.units[uid]
        ut = u["type"]
        row = [0.0, -1.0 if u["owner"] == w.BARB else -0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
               (u["r"] - cr) / 16.0, (u["c"] - cc) / 16.0, u["hp"] / 100.0, 0.0,
               max(it_combat[ut], it_ranged[ut]) / 50.0, 0.0, 0.0]
        row[2 + it_class[ut]] = 1.0
        foreign.append((int(uid), int(u["r"]), int(u["c"]), d2(u), np.array(row, dtype=np.float32)))
    return {"active": int(active), "centre": (int(cr), int(cc)), "own": own, "foreign": foreign}


def layout_units(cands: Mapping[str, Any], layout: str, cap: int = 24) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Order and cut the candidate rows under ``layout`` -> ``(uids, units (cap, 16), units_mask (cap,))``.

    ``A`` reproduces ``Civ6EraEnv._obs_units`` (contract v0.3.5). ``B`` / ``C`` keep the active unit first, then
    own units by distance from the centre (ties by id), reserve ``UNIT_LAYOUTS[layout]`` slots for the nearest
    visible foreign units (ties by id) and give unused reserved slots to the other side.
    """
    if layout not in UNIT_LAYOUTS:
        raise ValueError(f"unknown layout {layout!r}")
    active = cands["active"]
    own = list(cands["own"])
    foreign = sorted(cands["foreign"], key=lambda x: (x[3], x[0]))
    act = [x for x in own if x[0] == active]
    rest = [x for x in own if x[0] != active]
    reserve = UNIT_LAYOUTS[layout]
    if reserve is None:
        own_order = act + rest  # ascending id
        n_own = min(len(own_order), cap)
    else:
        own_order = act + sorted(rest, key=lambda x: (x[3], x[0]))
        n_own = min(len(own_order), max(cap - reserve, cap - len(foreign)))
    n_for = min(len(foreign), cap - n_own)
    chosen = own_order[:n_own] + foreign[:n_for]
    arr = np.zeros((cap, 16), dtype=np.float32)
    msk = np.zeros(cap, dtype=np.bool_)
    for i, x in enumerate(chosen):
        arr[i] = x[4]
        msk[i] = True
    return [x[0] for x in chosen], arr, msk


def trace_capture_window(seed: int, *, difficulty: str = "prince", stage: str = "medieval", k: int = 1,
                         max_turn: int | None = 79,
                         policy_factory: Callable[[], Callable[[Mapping[str, np.ndarray]], int]] | None = None,
                         ) -> dict[str, Any] | None:
    """Play ``seed`` with the conquest baseline and return the decision steps of turns ``T_cap - k .. T_cap``
    (``obs`` + hidden facts + action) up to and including the capture step, or ``None`` if no AI capital falls."""
    if policy_factory is None:
        from bridge.classic_policy import VICClassicConquestPolicy

        def policy_factory() -> Callable[[Mapping[str, np.ndarray]], int]:
            return VICClassicConquestPolicy().select_action
    pol = policy_factory()
    env = Civ6EraEnv({"stage": stage, "difficulty": difficulty, **LEGACY_OBS_LAYOUTS})
    obs, _ = env.reset(seed=seed)
    w = env.world
    buf: list[dict[str, Any]] = []
    while not env.done:
        if max_turn is not None and w.turn > max_turn:
            return None
        a = int(pol(obs))
        facts = _step_facts(env, a)
        facts["obs"] = {key: np.array(v, copy=True) for key, v in obs.items()}
        before = int(w.p["captured_ai_capitals"])
        held = {cid for cid, ct in w.cities.items() if ct["owner"] == PLAYER and ct.get("orig_capital")}
        hp_before = {cid: v[3] for cid, v in facts["cities"].items()}
        buf.append(facts)
        lo = int(w.turn) - k
        while buf and buf[0]["turn"] < lo:
            buf.pop(0)
        obs, *_ = env.step(a)
        facts["city_hp_delta"] = {cid: int(w.city_total_hp(w.cities[cid])) - hp
                                  for cid, hp in hp_before.items() if cid in w.cities}
        if int(w.p["captured_ai_capitals"]) > before:
            new = sorted(cid for cid, ct in w.cities.items()
                         if ct["owner"] == PLAYER and ct.get("orig_capital") and cid not in held)
            t_cap = facts["turn"]
            steps = [s for s in buf if s["turn"] >= t_cap - k]
            return {"seed": int(seed), "difficulty": difficulty, "k": int(k), "capture_turn": int(t_cap),
                    "city_id": int(new[0]) if new else None, "steps": steps}
    return None


def _q(x: Any) -> int:
    """Public offset feature (``rel / 16``) back to an integer hex offset."""
    return round(float(x) * 16)


def _city_row(obs: Mapping[str, np.ndarray], centre: tuple[int, int], r: int, c: int) -> int | None:
    """Index of the foreign city row at (r, c) in ``obs["cities"]`` (matched by public offset), else None."""
    cities, msk = obs["cities"], obs["cities_mask"]
    want = (r - centre[0], c - centre[1])
    for i in range(cities.shape[0]):
        if msk[i] and cities[i, 1] == 0.0 and (_q(cities[i, 4]), _q(cities[i, 5])) == want:
            return i
    return None


def _foreign_unit_rows(obs: Mapping[str, np.ndarray], centre: tuple[int, int]) -> Counter[tuple[int, int]]:
    units, msk = obs["units"], obs["units_mask"]
    out: Counter[tuple[int, int]] = Counter()
    for i in range(units.shape[0]):
        if msk[i] and units[i, 1] < 0:
            out[(centre[0] + _q(units[i, 9]), centre[1] + _q(units[i, 10]))] += 1
    return out


def _step_category(s: Mapping[str, Any], tgt: tuple[int, int], cid: int) -> str:
    ph = s["phase"]
    if ph == PH_UNIT and s["unit"] is not None:
        hit = s["hit_tile"]
        if hit == tgt and s["kind"] in (MK_ATTACK_CITY, MK_CAPTURE_CITY, "ranged"):
            return "target_attack"
        d = hex_dist(s["unit"]["r"] - tgt[0], s["unit"]["c"] - tgt[1])
        if d <= FRONT_DIST:
            return "front_pass" if s["action"] == A_PASS else "front_other"
        return "rear_unit"
    if ph == PH_CITY:
        if s["kind"] == "city_strike" and s["city_hp_delta"].get(cid, 0) < 0:
            return "target_attack"
        return "city"
    return PHASE_NAMES[ph]


def audit_capture_obs(tr: Mapping[str, Any]) -> dict[str, Any]:
    """Grade the observations of one :func:`trace_capture_window` result."""
    cid = tr["city_id"]
    steps = tr["steps"]
    cap = steps[-1]
    t_cap = tr["capture_turn"]
    tgt_r, tgt_c = cap["cities"][cid][1], cap["cities"][cid][2]
    tgt = (tgt_r, tgt_c)
    a = cap["action"]
    u = cap["unit"]
    out: dict[str, Any] = {"seed": tr["seed"], "capture_turn": t_cap, "city_id": cid,
                           "capture_action": a, "capture_kind": cap["kind"]}
    # ① / ② capture step: target row, offset, direction, remembered HP
    row = _city_row(cap["obs"], cap["centre"], tgt_r, tgt_c)
    out["target_in_cities"] = row is not None
    out["cities_rows"] = int(cap["obs"]["cities_mask"].sum())
    out["cities_candidates"] = cap["own_cities"] + cap["known_foreign"]
    out["dir_ok"] = bool(u is not None and A_MOVE <= a < A_MOVE + 6
                         and DIRS[a - A_MOVE] == (tgt_r - u["r"], tgt_c - u["c"]))
    if row is not None:
        off = cap["obs"]["cities"][row]
        out["offset_ok"] = (_q(off[4]), _q(off[5])) == (tgt_r - cap["centre"][0], tgt_c - cap["centre"][1])
        out["offset_eq_dir"] = bool(out["dir_ok"] and out["offset_ok"] and cap["centre"] == (u["r"], u["c"]))
        out["obs_hp"] = round(float(cap["obs"]["cities"][row, 7]) * 200.0, 3)
        out["obs_capital"] = bool(cap["obs"]["cities"][row, 3] == 1.0)
    else:
        out.update(offset_ok=False, offset_eq_dir=False, obs_hp=None, obs_capital=False)
    out["true_hp"] = cap["cities"][cid][3]
    out["hp_ok"] = out["obs_hp"] is not None and abs(out["obs_hp"] - out["true_hp"]) < 1e-3
    # ③ units[0] == active unit, foreign units near the target
    u0 = cap["obs"]["units"][0]
    out["units0_ok"] = bool(u is not None and cap["obs"]["units_mask"][0] and np.array_equal(u0, u["row0"]))
    out["capture_unit_class"] = None if u is None else u["class"]
    out["own_units"] = cap["own_units"]
    out["units_rows"] = int(cap["obs"]["units_mask"].sum())
    rows = _foreign_unit_rows(cap["obs"], cap["centre"])
    near = [(r, c) for _uid, _o, r, c in cap["foreign_visible"] if hex_dist(r - tgt_r, c - tgt_c) <= 1]
    seen = Counter(near)
    out["enemy_near_target_visible"] = len(near)
    out["enemy_near_target_missing"] = sum(max(0, n - rows.get(t, 0)) for t, n in seen.items())
    out["foreign_visible"] = len(cap["foreign_visible"])
    out["foreign_rows"] = int(sum(rows.values()))
    out["foreign_cut"] = max(0, out["foreign_visible"] - out["foreign_rows"])
    # every step of the window: target row present / offset / units[0]
    win_ok = unit_steps = unit0 = 0
    hp_mis = 0
    cut_steps = 0
    miss_cat: Counter[str] = Counter()
    miss_trunc = miss_unknown = 0
    att_vis = att_miss = 0
    for s in steps:
        cat = _step_category(s, tgt, cid)
        r_ = _city_row(s["obs"], s["centre"], tgt_r, tgt_c)
        if r_ is not None:
            win_ok += 1
            if abs(float(s["obs"]["cities"][r_, 7]) * 200.0 - s["cities"][cid][3]) >= 1e-3:
                hp_mis += 1
        else:
            miss_cat[cat] += 1
            if cid not in s["known_ids"]:
                miss_unknown += 1
            elif s["own_cities"] + s["known_foreign"] > int(s["obs"]["cities_mask"].shape[0]):
                miss_trunc += 1
        if cat == "target_attack":
            rows_s = _foreign_unit_rows(s["obs"], s["centre"])
            near_s = Counter((r, c) for _uid, _o, r, c in s["foreign_visible"] if hex_dist(r - tgt_r, c - tgt_c) <= 1)
            att_vis += sum(near_s.values())
            att_miss += sum(max(0, n - rows_s.get(t, 0)) for t, n in near_s.items())
        if s["phase"] == PH_UNIT and s["unit"] is not None:
            unit_steps += 1
            v = s["obs"]["units"][0]
            if s["obs"]["units_mask"][0] and np.array_equal(v, s["unit"]["row0"]):
                unit0 += 1
        if len(s["foreign_visible"]) > int(sum(_foreign_unit_rows(s["obs"], s["centre"]).values())):
            cut_steps += 1
    out["window_target_missing_by_cat"] = dict(sorted(miss_cat.items()))
    out["window_target_missing_truncated"] = miss_trunc
    out["window_target_missing_unknown"] = miss_unknown
    out["attack_steps_enemy_near_visible"] = att_vis
    out["attack_steps_enemy_near_missing"] = att_miss
    out["capture_own_units_ge_cap"] = cap["own_units"] >= int(cap["obs"]["units_mask"].shape[0])
    out["window_steps"] = len(steps)
    out["window_target_in_cities"] = win_ok
    out["window_hp_mismatch"] = hp_mis
    out["window_unit_steps"] = unit_steps
    out["window_units0_ok"] = unit0
    out["window_foreign_cut_steps"] = cut_steps
    out["max_cities_candidates"] = max(s["own_cities"] + s["known_foreign"] for s in steps)
    out["max_own_units"] = max(s["own_units"] for s in steps)
    # ④ credit assignment
    cats = Counter(_step_category(s, tgt, cid) for s in steps)
    out["categories"] = dict(sorted(cats.items()))
    out["steps_capture_turn"] = sum(1 for s in steps if s["turn"] == t_cap)
    out["steps_prev_turn"] = sum(1 for s in steps if s["turn"] < t_cap)
    out["attackers"] = len({s["unit"]["id"] for s in steps if _step_category(s, tgt, cid) == "target_attack"
                            and s["unit"] is not None})
    out["legal_at_capture"] = int(cap["obs"]["action_mask"].sum())
    out["capture_legal"] = bool(cap["obs"]["action_mask"][a])
    return out


def summarize_audit(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if not n:
        return {"n": 0}

    def rate(key: str) -> float:
        return round(sum(1 for r in rows if r[key]) / n, 4)

    cats: Counter[str] = Counter()
    miss: Counter[str] = Counter()
    for r in rows:
        cats.update(r["categories"])
        miss.update(r["window_target_missing_by_cat"])
    tot = sum(r["window_steps"] for r in rows)
    ustep = sum(r["window_unit_steps"] for r in rows)
    return {
        "n": n,
        "target_in_cities_rate": rate("target_in_cities"),
        "offset_ok_rate": rate("offset_ok"),
        "dir_ok_rate": rate("dir_ok"),
        "offset_eq_dir_rate": rate("offset_eq_dir"),
        "hp_ok_rate": rate("hp_ok"),
        "obs_capital_rate": rate("obs_capital"),
        "units0_ok_rate": rate("units0_ok"),
        "capture_legal_rate": rate("capture_legal"),
        "enemy_near_target_visible": sum(r["enemy_near_target_visible"] for r in rows),
        "enemy_near_target_missing": sum(r["enemy_near_target_missing"] for r in rows),
        "capture_foreign_cut": sum(r["foreign_cut"] for r in rows),
        "max_cities_candidates": max(r["max_cities_candidates"] for r in rows),
        "max_own_units": max(r["max_own_units"] for r in rows),
        "window_steps_total": tot,
        "window_steps_mean": round(tot / n, 2),
        "window_target_in_cities_rate": round(sum(r["window_target_in_cities"] for r in rows) / tot, 4),
        "window_hp_mismatch": sum(r["window_hp_mismatch"] for r in rows),
        "window_target_missing": sum(miss.values()),
        "window_target_missing_by_cat": dict(sorted(miss.items())),
        "window_target_missing_truncated": sum(r["window_target_missing_truncated"] for r in rows),
        "window_target_missing_unknown": sum(r["window_target_missing_unknown"] for r in rows),
        "attack_steps_enemy_near_visible": sum(r["attack_steps_enemy_near_visible"] for r in rows),
        "attack_steps_enemy_near_missing": sum(r["attack_steps_enemy_near_missing"] for r in rows),
        "capture_own_units_ge_cap_rate": rate("capture_own_units_ge_cap"),
        "games_with_enemy_near_missing": sum(1 for r in rows if r["enemy_near_target_missing"] > 0),
        "window_units0_rate": round(sum(r["window_units0_ok"] for r in rows) / max(1, ustep), 4),
        "window_unit_steps": ustep,
        "window_foreign_cut_steps": sum(r["window_foreign_cut_steps"] for r in rows),
        "categories": dict(sorted(cats.items())),
        "category_share": {c: round(v / tot, 4) for c, v in sorted(cats.items())},
        "target_attack_share": round(cats.get("target_attack", 0) / tot, 4),
        "steps_capture_turn_mean": round(sum(r["steps_capture_turn"] for r in rows) / n, 2),
        "steps_prev_turn_mean": round(sum(r["steps_prev_turn"] for r in rows) / n, 2),
        "attackers_mean": round(sum(r["attackers"] for r in rows) / n, 2),
        "legal_at_capture_mean": round(sum(r["legal_at_capture"] for r in rows) / n, 2),
        "capture_kinds": dict(sorted(Counter(str(r["capture_kind"]) for r in rows).items())),
    }


def run_audit(*, difficulty: str = "prince", n: int = 64, seed_start: int = 1_400_000, max_seeds: int = 400,
              k: int = 1, max_turn: int | None = 79) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    tried = 0
    for seed in range(seed_start, seed_start + max_seeds):
        if len(rows) >= n:
            break
        tried += 1
        tr = trace_capture_window(seed, difficulty=difficulty, k=k, max_turn=max_turn)
        if tr is not None and tr["city_id"] is not None:
            rows.append(audit_capture_obs(tr))
    return {"schema": SCHEMA, "diagnostic_only": True, "difficulty": difficulty, "k": k, "seed_start": seed_start,
            "seeds_tried": tried, "rows": rows, "summary": summarize_audit(rows)}


def trace_turn_from_snapshot(snap: Mapping[str, Any], *, difficulty: str, stage: str = "medieval",
                             policy_factory: Callable[[], Callable[[Mapping[str, np.ndarray]], int]] | None = None,
                             ) -> list[dict[str, Any]]:
    """S26: the decision steps (same records as :func:`trace_capture_window`) of the first turn played from
    ``snap`` by the conquest baseline (until the turn number changes or the episode ends)."""
    if policy_factory is None:
        from bridge.classic_policy import VICClassicConquestPolicy

        def policy_factory() -> Callable[[Mapping[str, np.ndarray]], int]:
            return VICClassicConquestPolicy().select_action
    pol = policy_factory()
    env = Civ6EraEnv({"stage": stage, "difficulty": difficulty, **LEGACY_OBS_LAYOUTS})
    obs, _ = env.load_snapshot(dict(snap))
    w = env.world
    t0 = int(w.turn)
    steps = []
    while not env.done and int(w.turn) == t0:
        a = int(pol(obs))
        facts = _step_facts(env, a)
        facts["obs"] = {key: np.array(v, copy=True) for key, v in obs.items()}
        steps.append(facts)
        obs, *_ = env.step(a)
    return steps


ENEMY_NEAR = 2  # visible enemy units within this hex distance of the target
OWN_FRONT = 3  # own units within this hex distance of the target


def compare_layouts(steps: Sequence[Mapping[str, Any]], tgt: tuple[int, int], *,
                    layouts: Sequence[str] = ("A", "B", "C")) -> dict[str, Any]:
    """Per layout, how many of the visible enemy units near the target (``<= ENEMY_NEAR``) and of the own front-line
    units (``<= OWN_FRONT``) get a row, over the step classes ``capture`` (last step), ``front`` (unit steps with
    the active unit within ``OWN_FRONT`` of the target) and ``all``. Layout ``A`` is checked against the real
    ``obs["units"]`` bytes on every step (``a_matches_env``)."""
    tr, tc = tgt
    out: dict[str, Any] = {"steps": len(steps), "a_matches_env": 0}
    acc = {lay: {cls: {"enemy_vis": 0, "enemy_in": 0, "own_front": 0, "own_front_in": 0, "foreign_rows": 0,
                       "steps": 0, "steps_enemy_all_in": 0, "steps_with_enemy": 0}
                 for cls in ("capture", "front", "all")} for lay in layouts}
    for i, s in enumerate(steps):
        cands = s["unit_cands"]
        enemy = {x[0] for x in cands["foreign"] if hex_dist(x[1] - tr, x[2] - tc) <= ENEMY_NEAR}
        front = {x[0] for x in cands["own"] if hex_dist(x[1] - tr, x[2] - tc) <= OWN_FRONT}
        classes = ["all"]
        u = s["unit"]
        if s["phase"] == PH_UNIT and u is not None and hex_dist(u["r"] - tr, u["c"] - tc) <= OWN_FRONT:
            classes.append("front")
        if i == len(steps) - 1:
            classes.append("capture")
        for lay in layouts:
            uids, arr, msk = layout_units(cands, lay)
            if lay == "A" and np.array_equal(arr, s["obs"]["units"]) and np.array_equal(msk, s["obs"]["units_mask"]):
                out["a_matches_env"] += 1
            got = set(uids)
            n_for = sum(1 for x in uids if x not in {o[0] for o in cands["own"]})
            for cls in classes:
                a = acc[lay][cls]
                a["steps"] += 1
                a["enemy_vis"] += len(enemy)
                a["enemy_in"] += len(enemy & got)
                a["own_front"] += len(front)
                a["own_front_in"] += len(front & got)
                a["foreign_rows"] += n_for
                if enemy:
                    a["steps_with_enemy"] += 1
                    a["steps_enemy_all_in"] += int(enemy <= got)
    out["layouts"] = acc
    return out


def _merge_compare(parts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    tot: dict[str, Any] = {"steps": 0, "a_matches_env": 0, "layouts": {}}
    for p in parts:
        tot["steps"] += p["steps"]
        tot["a_matches_env"] += p["a_matches_env"]
        for lay, by in p["layouts"].items():
            for cls, a in by.items():
                d = tot["layouts"].setdefault(lay, {}).setdefault(cls, dict.fromkeys(a, 0))
                for k, v in a.items():
                    d[k] += v
    for by in tot["layouts"].values():
        for a in by.values():
            a["enemy_in_rate"] = round(a["enemy_in"] / a["enemy_vis"], 4) if a["enemy_vis"] else None
            a["own_front_in_rate"] = round(a["own_front_in"] / a["own_front"], 4) if a["own_front"] else None
            a["steps_enemy_all_in_rate"] = (round(a["steps_enemy_all_in"] / a["steps_with_enemy"], 4)
                                            if a["steps_with_enemy"] else None)
    return tot


def run_slot_compare(*, pool: str = "k1", difficulty: str = "prince", n: int = 64, seed_start: int = 4_100_000,
                     max_seeds: int = 600) -> dict[str, Any]:
    """S26: layouts A/B/C over ``pool`` = ``"k1"`` (capture window, :func:`trace_capture_window`) or
    ``"assembly"`` (first turn from the first public assembly, 4 units within 2, :func:`trace_turn_from_snapshot`)."""
    from bridge.classic_policy import VICClassicConquestPolicy
    from sim.siege_anatomy import cliff_state
    from sim.snapshot_pool import play_to_siege_contact

    parts: list[dict[str, Any]] = []
    seeds: list[int] = []
    tried = 0
    env = Civ6EraEnv({"stage": "medieval", "difficulty": difficulty, **LEGACY_OBS_LAYOUTS})
    for seed in range(seed_start, seed_start + max_seeds):
        if len(parts) >= n:
            break
        tried += 1
        if pool == "k1":
            tr = trace_capture_window(seed, difficulty=difficulty)
            if tr is None or tr["city_id"] is None:
                continue
            steps = tr["steps"]
            tgt = steps[-1]["cities"][tr["city_id"]][1:3]
        elif pool == "assembly":
            snap = play_to_siege_contact(env, VICClassicConquestPolicy().select_action, seed, max_turn=79,
                                         min_units=4, max_dist=2)
            if snap is None or snap["decision"]["done"]:
                continue
            env.load_snapshot(dict(snap))
            st = cliff_state(env.world, None, min_units=4, max_dist=2)
            if st is None:
                continue
            ct = env.world.cities[st["city_id"]]
            tgt = (int(ct["r"]), int(ct["c"]))
            steps = trace_turn_from_snapshot(snap, difficulty=difficulty)
            if not steps:
                continue
        else:
            raise ValueError(f"unknown pool {pool!r}")
        seeds.append(seed)
        part = compare_layouts(steps, (int(tgt[0]), int(tgt[1])))
        part["seed"] = seed
        part["own_units_max"] = max(len(s["unit_cands"]["own"]) for s in steps)
        parts.append(part)
    return {"schema": "s26.units_layout_compare.v1", "diagnostic_only": True, "pool": pool,
            "difficulty": difficulty, "seed_start": seed_start, "seeds_tried": tried, "seeds": seeds,
            "notes": LAYOUT_NOTES, "per_seed": parts, "total": _merge_compare(parts)}


def format_slot_table(res: Mapping[str, Any]) -> str:
    lines = ["| 단계 | 지표 | A (현행) | B (16+8) | C (14+10) |", "|---|---|---|---|---|"]
    lay = res["total"]["layouts"]
    classes = ("capture", "front", "all") if res.get("pool", "k1") == "k1" else ("front", "all")
    for cls in classes:
        for key, name in (("enemy_in_rate", f"인접(≤{ENEMY_NEAR}) 가시 적 포함률"),
                          ("steps_enemy_all_in_rate", "인접 적 전원 포함 스텝 비율"),
                          ("own_front_in_rate", f"전선(≤{OWN_FRONT}) 아군 포함률")):
            vals = [lay[x][cls][key] for x in ("A", "B", "C")]
            cells = ["—" if v is None else f"{100 * v:.1f}%" for v in vals]
            lines.append(f"| {cls} | {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------- S28: decision density / cities cut / v0.4 checklist
FRONT_TARGET = 3  # S28 front line: active unit within 3 of the target capital ...
FRONT_ENEMY = 2  # ... or a visible hostile unit within 2 of the active unit
REAR_DIST = 6  # rear: target and every visible hostile unit farther than 6
RELAY_MAX_TURNS = {"k1": 4, "assembly": 22}  # rl/run_gate.py gate_g stage limits (read only)


def _unit_zone(w: Any, u: Mapping[str, Any], tgt: tuple[int, int]) -> tuple[str, int, int]:
    d_t = hex_dist(u["r"] - tgt[0], u["c"] - tgt[1])
    own = w.units_of(PLAYER)
    d_e = 99
    for uid in w.visible_unit_ids(w.visible_flat()):
        if uid in own:
            continue
        v = w.units[uid]
        if w.it_military[v["type"]] and w.hostile(PLAYER, v["owner"]):
            d_e = min(d_e, hex_dist(v["r"] - u["r"], v["c"] - u["c"]))
    if d_t <= FRONT_TARGET or d_e <= FRONT_ENEMY:
        return "front", d_t, d_e
    if d_t > REAR_DIST and d_e > REAR_DIST:
        return "rear", d_t, d_e
    return "mid", d_t, d_e


def _action_kind(env: Civ6EraEnv, a: int) -> str:
    if a == A_PASS:
        return "pass"
    if A_MOVE <= a < A_MOVE + 6:
        u = env.world.units[env.active_unit]
        dr, dc = DIRS[a - A_MOVE]
        k = env.world.move_kind(u, u["r"] + dr, u["c"] + dc)
        return "attack" if k in (MK_ATTACK_CITY, MK_CAPTURE_CITY, MK_ATTACK_UNIT) else "move"
    if A_RANGED <= a < A_RANGED + 18:
        return "ranged"
    if a == 28:
        return "fortify"
    return "other"


def trace_density(snap: Mapping[str, Any], tgt: tuple[int, int], *, difficulty: str, layout: str = "nearest_14_10",
                  max_turns: int = 4, policy: str = "conquest", policy_seed: int = 0) -> dict[str, Any]:
    """S28 (read only): play ``snap`` like a relay episode (until the episode ends, a major AI capital falls or
    ``max_turns`` turns have started) on an env with ``obs_units_layout=layout`` and classify every decision.

    Unit decisions are ``front`` (active unit within ``FRONT_TARGET`` of the target capital or a visible hostile
    military unit within ``FRONT_ENEMY``), ``rear`` (both farther than ``REAR_DIST``) or ``mid``; civilians are
    counted apart. Per decision it also records whether the target capital is a row of ``obs["cities"]`` and how
    many own front-line units (within ``FRONT_TARGET`` of the target) the observed ``units`` rows hold."""
    from bridge.classic_policy import VICClassicConquestPolicy
    from sim.random_agent import VICRandomPolicy

    pol = VICClassicConquestPolicy().select_action if policy == "conquest" else VICRandomPolicy(policy_seed).select_action
    env = Civ6EraEnv({"stage": "medieval", "difficulty": difficulty, "obs_units_layout": layout,
                      "obs_cities_layout": "legacy"})
    obs, _ = env.load_snapshot(dict(snap))
    w = env.world
    t0 = int(w.turn)
    before = int(w.p["captured_ai_capitals"])
    zones: Counter[str] = Counter()
    acts: Counter[str] = Counter()
    tgt_in = Counter()
    own_front = Counter()
    n = 0
    while not env.done and int(w.turn) < t0 + max_turns and int(w.p["captured_ai_capitals"]) == before:
        a = int(pol(obs))
        ph = int(env.phase)
        cr, cc = env._center()
        if ph == PH_UNIT and env.active_unit in w.units:
            u = w.units[env.active_unit]
            zone, _dt, _de = _unit_zone(w, u, tgt)
            if not w.it_military[u["type"]]:
                zone = "civilian"
            key = "unit_" + zone
            acts[f"{zone}:{_action_kind(env, a)}"] += 1
            front = Counter((x["r"], x["c"]) for x in w.units_of(PLAYER).values()
                            if hex_dist(x["r"] - tgt[0], x["c"] - tgt[1]) <= FRONT_TARGET)
            rows: Counter[tuple[int, int]] = Counter()
            for i in range(obs["units"].shape[0]):
                if obs["units_mask"][i] and obs["units"][i, 1] > 0:
                    rows[(cr + _q(obs["units"][i, 9]), cc + _q(obs["units"][i, 10]))] += 1
            own_front[key + ":total"] += sum(front.values())
            own_front[key + ":seen"] += sum(min(v, rows.get(t, 0)) for t, v in front.items())
        else:
            key = PHASE_NAMES[ph]
        zones[key] += 1
        tgt_in[key + (":in" if _city_row(obs, (cr, cc), tgt[0], tgt[1]) is not None else ":out")] += 1
        n += 1
        obs, *_ = env.step(a)
    return {"steps": n, "turns_elapsed": int(w.turn) - t0, "captured": int(w.p["captured_ai_capitals"]) > before,
            "zones": dict(zones), "actions": dict(acts), "target_in_cities": dict(tgt_in),
            "own_front_rows": dict(own_front)}


def cities_cut_scan(seed: int, *, difficulty: str, t_from: int = 50, t_to: int = 79) -> dict[str, Any]:
    """S28 (read only): play ``seed`` with the conquest baseline (legacy layout; ``obs["cities"]`` does not depend
    on it) and, on every decision of turns ``t_from..t_to``, check which *known* major-AI original capitals not held
    by the player are a row of ``obs["cities"]`` (``MAX_CITIES = 8``)."""
    from bridge.classic_policy import VICClassicConquestPolicy

    env = Civ6EraEnv({"stage": "medieval", "difficulty": difficulty, **LEGACY_OBS_LAYOUTS})
    pol = VICClassicConquestPolicy().select_action
    obs, _ = env.reset(seed=seed)
    w = env.world
    out = Counter()
    worst = 0
    while not env.done and int(w.turn) <= t_to:
        a = int(pol(obs))
        if int(w.turn) >= t_from:
            cr, cc = env._center()
            caps = [(cid, kc) for cid, kc in w.known_cities.items()
                    if kc["capital"] and cid in w.cities and w.cities[cid]["owner"] != PLAYER
                    and 1 <= int(w.cities[cid]["owner"]) < w.n_major]
            n_cand = len(w.owner_alive_cities(PLAYER)) + sum(
                1 for cid in w.known_cities if cid in w.cities and w.cities[cid]["owner"] != PLAYER)
            worst = max(worst, n_cand)
            out["steps"] += 1
            out["steps_over8"] += int(n_cand > 8)
            if caps:
                near = min(caps, key=lambda x: hex_dist(x[1]["r"] - cr, x[1]["c"] - cc))
                out["steps_with_capital"] += 1
                out["nearest_in"] += int(_city_row(obs, (cr, cc), near[1]["r"], near[1]["c"]) is not None)
                for _cid, kc in caps:
                    out["capitals"] += 1
                    out["capitals_in"] += int(_city_row(obs, (cr, cc), kc["r"], kc["c"]) is not None)
        obs, *_ = env.step(a)
    return {"seed": seed, "difficulty": difficulty, "max_candidates": worst, **dict(out)}


def stage_fingerprint(stage: str, n: int, *, obs_units_layout: str = "legacy", cities_layout: str = "A",
                      obs_cities_layout: str = "legacy") -> str:
    """S28 (read only): the deity 90/90 digest of ``tests/sim/test_s16_medieval_walls_v035._stage_digest`` (random +
    classic policies, every obs / action / info / periodic state hash) on an env with ``obs_units_layout``.
    With ``"legacy"`` it reproduces the pinned fingerprints; other layouts give the expected v0.4 values.
    S29: ``cities_layout`` ``"B"`` / ``"C"`` builds ``obs["cities"]`` with :func:`layout_cities` on the audit-only
    :class:`CitiesLayoutEnv` (expected values of a reservation bundle; ``sim/env.py`` is not changed).
    S30: ``obs_cities_layout`` (with ``cities_layout="A"``) passes ``config["obs_cities_layout"]`` to the real
    :class:`Civ6EraEnv` instead, to pin the implemented layout against the S29 expected values.
    S33: both layouts are always passed explicitly (default ``"legacy"`` for both, so the pinned pre-v0.4 audits
    reproduce after the CONTRACT v0.4 default flip); ``"B"`` / ``"C"`` need ``obs_cities_layout="legacy"``."""
    import hashlib

    from bridge.classic_policy import VICClassicPolicy
    from sim.random_agent import VICRandomPolicy

    if cities_layout != "A" and obs_cities_layout != "legacy":
        raise ValueError("obs_cities_layout needs cities_layout='A'")
    cfg: dict[str, Any] = {"stage": stage, "obs_units_layout": obs_units_layout,
                           "obs_cities_layout": obs_cities_layout}
    env = Civ6EraEnv(cfg) if cities_layout == "A" else CitiesLayoutEnv(cfg, cities_layout=cities_layout)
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


def baseline_scores(*, stage: str = "medieval", difficulty: str = "prince", seeds: Sequence[int] = range(30),
                    obs_units_layout: str = "legacy", obs_cities_layout: str = "legacy",
                    city_rows: Counter[str] | None = None) -> dict[str, Any]:
    """S28 (read only): VIC-Classic / VIC-Classic-Conquest full games on ``obs_units_layout`` -> per policy the
    win count, captured AI capitals, mean end turn and a few episode metrics.

    S31: ``obs_cities_layout`` is passed to the real env too (default ``"legacy"``: the S28 result, byte for
    byte; S33: always passed explicitly, so it stays so after the v0.4 default flip), every row also has
    ``survived`` and every policy ``survived``. If ``city_rows`` is a Counter it
    receives :func:`own_city_rows_step` of every decision (keys ``"<policy>|..."``)."""
    from bridge.classic_policy import VICClassicConquestPolicy, VICClassicPolicy

    cfg = {"stage": stage, "difficulty": difficulty, "obs_units_layout": obs_units_layout,
           "obs_cities_layout": obs_cities_layout}
    env = Civ6EraEnv(cfg)
    res: dict[str, Any] = {}
    for name, cls in (("classic", VICClassicPolicy), ("conquest", VICClassicConquestPolicy)):
        rows = []
        for s in seeds:
            pol = cls()
            obs, info = env.reset(seed=int(s))
            steps = 0
            done = False
            while not done:
                if city_rows is not None:
                    own_city_rows_step(env, obs, city_rows, prefix=name + "|")
                obs, _r, t, tr, info = env.step(pol.select_action(obs))
                steps += 1
                done = t or tr
            m = info["episode_metrics"]
            rows.append({"seed": int(s), "won": bool(m["won"]), "captured": int(m["captured_ai_capitals"]),
                         "ended_turn": int(m["ended_turn"]), "steps": steps, "cities": int(m["cities_count"]),
                         "killed": int(m["enemies_killed"]), "lost": int(m["units_lost"]),
                         "survived": bool(m["survived"])})
        res[name] = {"n": len(rows), "won": sum(r["won"] for r in rows),
                     "captured": sum(r["captured"] for r in rows),
                     "survived": sum(r["survived"] for r in rows),
                     "ended_turn_mean": round(sum(r["ended_turn"] for r in rows) / len(rows), 2),
                     "steps_mean": round(sum(r["steps"] for r in rows) / len(rows), 1),
                     "killed_mean": round(sum(r["killed"] for r in rows) / len(rows), 2),
                     "lost_mean": round(sum(r["lost"] for r in rows) / len(rows), 2), "rows": rows}
    return res


OWN_BUCKETS = ("1-4", "5", "6", "7", "8+")


def _own_bucket(n: int) -> str:
    return "1-4" if n <= 4 else ("8+" if n >= 8 else str(n))


def own_city_rows_step(env: Civ6EraEnv, obs: Mapping[str, np.ndarray], out: Counter[str], *,
                       prefix: str = "") -> None:
    """S31 (read only): own-city rows of one decision, by the player's live city count bucket ``b``.

    ``<b>|steps``, ``<b>|with_capital`` (a remembered major-AI capital is a candidate), ``<b>|own_dropped`` (own
    cities missing from ``obs["cities"]``), ``<b>|own_dropped_steps``, ``<b>|reserve_dropped`` (own cities the
    ``cap_reserve_1`` layout drops beyond what legacy drops at the same state), ``<b>|reserve_dropped_steps``,
    ``<b>|active_row0`` / ``<b>|city_phase``. Public rows only (:func:`city_candidates`)."""
    cands = city_candidates(env)
    rows = cands["rows"]
    own = [i for i, x in enumerate(rows) if x["own"]]
    b = prefix + _own_bucket(len(own))
    listed = int((obs["cities"][obs["cities_mask"]][:, 1] == 1.0).sum())
    a_own = len(set(own) & set(layout_cities(cands, "A")[0]))
    b_own = len(set(own) & set(layout_cities(cands, "B")[0]))
    out[b + "|steps"] += 1
    out[b + "|with_capital"] += int(any(x["major_capital"] for x in rows))
    out[b + "|own_total"] += len(own)
    out[b + "|own_dropped"] += len(own) - listed
    out[b + "|own_dropped_steps"] += int(listed < len(own))
    out[b + "|reserve_dropped"] += a_own - b_own
    out[b + "|reserve_dropped_steps"] += int(b_own < a_own)
    if env.phase == PH_CITY:
        out[b + "|city_phase"] += 1
        out[b + "|active_row0"] += int(obs["cities"][0, 0] == 1.0)


# ---------------------------------------------------------------- S29: obs["cities"] capital-row reservation (counterfactual)
CITY_RESERVE = {"A": 0, "B": 1, "C": 2}  # A = current legacy rows, B = cap_reserve_1, C = cap_reserve_2
CITY_LAYOUT_NOTES = {
    "A": "active city -> own cities by distance -> known foreign cities by distance, cut at 8 (current)",
    "B": "cap_reserve_1: >= 1 row for a known major-AI capital (at war first, then nearest), rest as A",
    "C": "cap_reserve_2: >= 2 rows for known major-AI capitals (at war first, then nearest), rest as A",
}


def city_candidates(env: Civ6EraEnv, centre: tuple[int, int] | None = None) -> dict[str, Any]:
    """S29 (read only): every row ``env._obs_cities`` could emit at the current decision, with the same public
    inputs (the player's live cities + ``world.known_cities`` memory of foreign cities), the same features (16,
    or 20 with S49 ``obs_cities_columns=20``) and the same order (``rows`` is the legacy sort, so ``rows[:8]`` *is* the
    current observation).

    Per row it adds the public facts a reservation may use: ``own``, ``active``, ``major_capital`` (remembered
    ``capital`` flag of a city whose remembered owner is a major AI), ``at_war`` (the player's own diplomatic state
    with that major AI), ``hostile`` (the player's diplomatic state with the remembered owner of any foreign row), ``d`` (the legacy sort distance) and the city id. Nothing hidden is read: no unmet AI, no
    unexplored city, no private yields of a foreign city. ``centre`` defaults to ``env._center()``."""
    w = env.world
    cr, cc = env._center() if centre is None else centre
    rows: list[tuple[int, int, list[float], dict[str, Any]]] = []
    py = w.player_yields()["per"]
    for cid in w.owner_alive_cities(PLAYER):
        ct = w.cities[cid]
        y = py.get(cid)
        if y is None:
            y = w.city_yields(ct)
        slot = ct["prod"]
        prog = 0.0
        if slot >= 0:
            prog = min(1.0, ct["prog"][slot] / max(1e-6, w.item_cost_for(PLAYER, slot, ct)))
        active = bool(env.phase == PH_CITY and cid == env.active_city)
        f = [
            1.0 if active else 0.0,
            1.0, 0.0, 1.0 if ct["capital"] else 0.0,
            (ct["r"] - cr) / 16.0, (ct["c"] - cc) / 16.0,
            ct["pop"] / 15.0, w.city_total_hp(ct) / 200.0, w.city_strength(ct) / 50.0,
            1.0 if ct["walls"] else 0.0,
            y["food"] / 20.0, y["prod"] / 20.0, y["sci"] / 20.0, y["cul"] / 20.0,
            prog, 1.0 if "MONUMENT" in ct["bld"] else 0.0,
            *env.city_extra_features(own=ct),
        ]
        d = abs(ct["r"] - cr) + abs(ct["c"] - cc) + abs(ct["r"] - cr + ct["c"] - cc)
        rows.append((0 if active else 1, d, f, {"cid": int(cid), "own": True, "active": active,
                                                "major_capital": False, "at_war": False, "hostile": False,
                                                "r": int(ct["r"]), "c": int(ct["c"])}))
    foreign: list[tuple[int, int, list[float], dict[str, Any]]] = []
    for cid in sorted(w.known_cities):
        kc = w.known_cities[cid]
        if not w.fog_city_memory and (cid not in w.cities or w.cities[cid]["owner"] == PLAYER):
            continue  # as in env._obs_cities: with fog_city_memory the memory alone decides
        f = [
            0.0, 0.0, 1.0 if kc["owner"] >= w.n_major else 0.0, 1.0 if kc["capital"] else 0.0,
            (kc["r"] - cr) / 16.0, (kc["c"] - cc) / 16.0,
            kc["pop"] / 15.0, kc["hp"] / 200.0, kc["def"] / 50.0, 1.0 if kc["walls"] else 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            *env.city_extra_features(owner=kc["owner"]),
        ]
        d = abs(kc["r"] - cr) + abs(kc["c"] - cc) + abs(kc["r"] - cr + kc["c"] - cc)
        pid = int(kc["owner"])
        major_cap = bool(kc["capital"]) and 1 <= pid < w.n_major
        foreign.append((2, d, f, {"cid": int(cid), "own": False, "active": False, "major_capital": major_cap,
                                  "at_war": bool(major_cap and w.players[pid]["at_war"]),
                                  "hostile": bool(w.hostile(PLAYER, pid)),
                                  "r": int(kc["r"]), "c": int(kc["c"])}))
    allr = sorted(rows + foreign, key=lambda x: (x[0], x[1]))
    return {"centre": (int(cr), int(cc)), "columns": env.obs_cities_columns,
            "rows": [{**meta, "d": int(d), "f": f} for _k, d, f, meta in allr]}


def layout_cities(cands: Mapping[str, Any], layout: str, cap: int = 8) -> tuple[list[int], np.ndarray, np.ndarray]:
    """S29 (read only): ``(chosen candidate indices, cities, cities_mask)`` of layout ``A`` / ``B`` / ``C``.

    ``B`` / ``C`` first reserve ``CITY_RESERVE[layout]`` rows for known major-AI capitals (capitals of an AI the
    player is at war with first, then by the legacy distance), then fill the remaining rows -- and any reserved
    row with no capital to hold -- with the legacy order. The chosen rows keep the legacy order among themselves,
    so the active city stays row 0 and nothing but *which* rows survive the cut of 8 changes."""
    if layout not in CITY_RESERVE:
        raise ValueError(f"unknown cities layout {layout!r}")
    rows = cands["rows"]
    caps = sorted((i for i, x in enumerate(rows) if x["major_capital"]),
                  key=lambda i: (0 if rows[i]["at_war"] else 1, rows[i]["d"], i))
    reserved = caps[: CITY_RESERVE[layout]]
    rest = [i for i in range(len(rows)) if i not in reserved][: max(0, cap - len(reserved))]
    chosen = sorted(reserved + rest)[:cap]
    arr = np.zeros((cap, cands.get("columns", 16)), dtype=np.float32)
    msk = np.zeros(cap, dtype=np.bool_)
    for k, i in enumerate(chosen):
        arr[k] = rows[i]["f"]
        msk[k] = True
    return chosen, arr, msk


class CitiesLayoutEnv(Civ6EraEnv):
    """S29 audit-only env whose ``obs["cities"]`` is :func:`layout_cities` of ``cities_layout`` (``"A"`` is
    byte-identical to a legacy :class:`Civ6EraEnv`; S33: ``obs_units_layout`` defaults to ``"legacy"`` here so the
    S29 expected values survive the v0.4 default flip). Used only to compute expected fingerprints; never a training default."""

    def __init__(self, config: Mapping[str, Any] | None = None, *, cities_layout: str = "A") -> None:
        if cities_layout not in CITY_RESERVE:
            raise ValueError(f"unknown cities layout {cities_layout!r}")
        self.cities_layout = cities_layout
        super().__init__({**LEGACY_OBS_LAYOUTS, **dict(config or {})})  # S33: legacy units unless named

    def _obs_cities(self, cr: int, cc: int) -> tuple[np.ndarray, np.ndarray]:
        _chosen, arr, msk = layout_cities(city_candidates(self, centre=(cr, cc)), self.cities_layout)
        return arr, msk


def _true_ai_capitals(w: Any) -> list[int]:
    """The S28 audit target: known cities flagged capital whose live owner is a major AI (not the player)."""
    return [int(cid) for cid, kc in w.known_cities.items()
            if kc["capital"] and cid in w.cities and w.cities[cid]["owner"] != PLAYER
            and 1 <= int(w.cities[cid]["owner"]) < w.n_major]


def cities_reserve_step(env: Civ6EraEnv, obs: Mapping[str, np.ndarray], *, target: int | None = None,
                        out: Counter[str], prefix: str = "") -> None:
    """S29: grade one decision for layouts A / B / C into ``out`` (keys ``prefix + name``).

    ``a_match`` counts steps where layout A equals ``obs["cities"]`` / ``obs["cities_mask"]`` byte for byte."""
    w = env.world
    cands = city_candidates(env)
    rows = cands["rows"]
    cr, cc = cands["centre"]
    caps = _true_ai_capitals(w)
    near = min(caps, key=lambda c: (hex_dist(w.known_cities[c]["r"] - cr, w.known_cities[c]["c"] - cc), c)) \
        if caps else None
    own_idx = [i for i, x in enumerate(rows) if x["own"]]
    out[prefix + "steps"] += 1
    out[prefix + "over8"] += int(len(rows) > 8)
    out[prefix + "own_total"] += len(own_idx)
    if near is not None:
        out[prefix + "with_capital"] += 1
    if target is not None:
        out[prefix + "with_target"] += 1
    out[prefix + "capitals"] += len(caps)
    a_chosen = set(layout_cities(cands, "A")[0])
    for lay in CITY_RESERVE:
        chosen, arr, msk = layout_cities(cands, lay)
        if lay == "A":
            out[prefix + "a_match"] += int(arr.tobytes() == np.ascontiguousarray(obs["cities"]).tobytes()
                                           and msk.tobytes() == np.ascontiguousarray(obs["cities_mask"]).tobytes())
        ids = {rows[i]["cid"] for i in chosen}
        own_in = sum(1 for i in own_idx if i in chosen)
        out[prefix + f"{lay}:own_in"] += own_in
        out[prefix + f"{lay}:own_dropped_steps"] += int(own_in < len(own_idx))
        out[prefix + f"{lay}:active_in"] += int(any(rows[i]["active"] for i in chosen)
                                                == any(x["active"] for x in rows))
        if near is not None:
            out[prefix + f"{lay}:nearest_in"] += int(near in ids)
        out[prefix + f"{lay}:capitals_in"] += sum(1 for c in caps if c in ids)
        if target is not None:
            out[prefix + f"{lay}:target_in"] += int(target in ids)
        lost = [rows[i] for i in a_chosen - set(chosen)]  # rows of the current observation this layout drops
        out[prefix + f"{lay}:displaced_rows"] += len(lost)
        out[prefix + f"{lay}:displaced_steps"] += int(bool(lost))
        out[prefix + f"{lay}:displaced_near6_steps"] += int(any(x["d"] <= 2 * REAR_DIST for x in lost))
        out[prefix + f"{lay}:displaced_hostile_near6_steps"] += int(any(x["d"] <= 2 * REAR_DIST and x["hostile"]
                                                                        for x in lost))
        out[prefix + f"{lay}:displaced_city_state_rows"] += sum(1 for x in lost if x["f"][2] > 0)


def cities_reserve_scan(seed: int, *, difficulty: str, t_from: int = 50, t_to: int = 79) -> dict[str, Any]:
    """S29 (read only): the S28 ``cities_cut_scan`` sample (conquest baseline, legacy env, every decision of turns
    ``t_from..t_to``) graded for layouts A / B / C. The game is played on the real observation (layout A)."""
    from bridge.classic_policy import VICClassicConquestPolicy

    env = Civ6EraEnv({"stage": "medieval", "difficulty": difficulty, **LEGACY_OBS_LAYOUTS})
    pol = VICClassicConquestPolicy().select_action
    obs, _ = env.reset(seed=seed)
    out: Counter[str] = Counter()
    while not env.done and int(env.world.turn) <= t_to:
        if int(env.world.turn) >= t_from:
            cities_reserve_step(env, obs, out=out)
        obs, *_ = env.step(int(pol(obs)))
    return {"seed": seed, "difficulty": difficulty, **dict(out)}


def cities_reserve_trace(snap: Mapping[str, Any], target: int, *, difficulty: str, max_turns: int = 4,
                         policy: str = "random", policy_seed: int = 0) -> dict[str, Any]:
    """S29 (read only): the S28 ``trace_density`` relay replay of ``snap`` (stops at episode end, a major AI capital
    capture or ``max_turns`` turns) graded for layouts A / B / C, split by decision zone (``unit_front`` /
    ``unit_mid`` / ``unit_rear`` / ``unit_civilian`` / other phases). ``target`` is the snapshot's contact capital."""
    from bridge.classic_policy import VICClassicConquestPolicy
    from sim.random_agent import VICRandomPolicy

    pol = VICClassicConquestPolicy().select_action if policy == "conquest" else VICRandomPolicy(policy_seed).select_action
    env = Civ6EraEnv({"stage": "medieval", "difficulty": difficulty, **LEGACY_OBS_LAYOUTS})
    obs, _ = env.load_snapshot(dict(snap))
    w = env.world
    t0 = int(w.turn)
    before = int(w.p["captured_ai_capitals"])
    tgt_rc = (int(w.known_cities[target]["r"]), int(w.known_cities[target]["c"]))
    out: Counter[str] = Counter()
    while not env.done and int(w.turn) < t0 + max_turns and int(w.p["captured_ai_capitals"]) == before:
        a = int(pol(obs))
        ph = int(env.phase)
        if ph == PH_UNIT and env.active_unit in w.units:
            u = w.units[env.active_unit]
            zone = _unit_zone(w, u, tgt_rc)[0] if w.it_military[u["type"]] else "civilian"
            key = "unit_" + zone
        else:
            key = PHASE_NAMES[ph]
        one: Counter[str] = Counter()
        cities_reserve_step(env, obs, target=target if target in w.cities else None, out=one)
        for pre in (key + "|", "all|"):
            out.update({pre + k: v for k, v in one.items()})
        obs, *_ = env.step(a)
    return {"turns_elapsed": int(w.turn) - t0, **dict(out)}


POOL_MAX_SEEDS = {"contact": 70, "assembly": 800}  # S28 §1.1 sample (deity contact: 28 starts in 70 seeds)


def collect_contact_pool(pool: str, *, difficulty: str, n: int = 30, seed_start: int | None = None,
                         max_seeds: int | None = None) -> list[tuple[dict[str, Any], int]]:
    """S29: the S28 §1.1 ``contact`` (2 units within 3) / ``assembly`` (4 units within 2) pools, the first ``n``
    conquest-baseline starts among ``max_seeds`` seeds (default ``POOL_MAX_SEEDS[pool]``, which reproduces the S28
    pools: 30 starts each, deity ``contact`` 28) from the S28 seed base of ``difficulty``
    -> ``[(snapshot, target city id), ...]``."""
    from sim.siege_anatomy import collect_cliff_snapshots
    from sim.snapshot_pool import siege_contact

    base = {"prince": 1_400_000, "king": 1_500_000, "emperor": 1_600_000, "deity": 1_700_000}
    mu, md = {"contact": (2, 3), "assembly": (4, 2)}[pool]
    start = base[difficulty] if seed_start is None else seed_start
    budget = POOL_MAX_SEEDS[pool] if max_seeds is None else max_seeds
    snaps = collect_cliff_snapshots(difficulty=difficulty, n=n, seed_start=start, max_seeds=budget, points=(None,),
                                    min_units=mu, max_dist=md)["contact"]
    env = Civ6EraEnv({"stage": "medieval", "difficulty": difficulty, **LEGACY_OBS_LAYOUTS})
    res = []
    for s in snaps:
        env.load_snapshot(dict(s))
        hit = siege_contact(env.world, mu, md)
        assert hit is not None
        res.append((s, int(hit["city_id"])))
    return res


def _pct(a: int, b: int) -> float | None:
    return None if b == 0 else round(a / b, 4)


def summarize_reserve(c: Mapping[str, int], prefix: str = "") -> dict[str, Any]:
    """S29: rates per layout from a merged ``cities_reserve_step`` counter."""
    def g(k: str) -> int:
        return int(c.get(prefix + k, 0))

    res: dict[str, Any] = {"steps": g("steps"), "a_match": g("a_match"), "over8": _pct(g("over8"), g("steps")),
                           "with_capital": g("with_capital"), "with_target": g("with_target")}
    for lay in CITY_RESERVE:
        res[lay] = {"nearest_in": _pct(g(f"{lay}:nearest_in"), g("with_capital")),
                    "nearest_out": g("with_capital") - g(f"{lay}:nearest_in"),
                    "capitals_in": _pct(g(f"{lay}:capitals_in"), g("capitals")),
                    "target_in": _pct(g(f"{lay}:target_in"), g("with_target")),
                    "own_in": _pct(g(f"{lay}:own_in"), g("own_total")),
                    "own_dropped_steps": _pct(g(f"{lay}:own_dropped_steps"), g("steps")),
                    "own_dropped_n": g(f"{lay}:own_dropped_steps"),
                    "active_kept": _pct(g(f"{lay}:active_in"), g("steps")),
                    "displaced_steps": _pct(g(f"{lay}:displaced_steps"), g("steps")),
                    "displaced_rows": g(f"{lay}:displaced_rows"),
                    "displaced_city_state_share": _pct(g(f"{lay}:displaced_city_state_rows"),
                                                       g(f"{lay}:displaced_rows")),
                    "displaced_near6_steps": _pct(g(f"{lay}:displaced_near6_steps"), g("steps")),
                    "displaced_hostile_near6_steps": _pct(g(f"{lay}:displaced_hostile_near6_steps"), g("steps"))}
    return res


def run_cities_reserve_compare(*, difficulties: Sequence[str] = ("prince", "king", "emperor", "deity"),
                               n_scan: int = 30, n_pool: int = 30, policies: Sequence[str] = ("random", "conquest"),
                               ) -> dict[str, Any]:
    """S29: the full counterfactual on the S28 samples: the late-game scan (``n_scan`` seeds per difficulty) and the
    ``assembly`` / ``contact`` relay replays (random policy seeded with the snapshot seed, plus the conquest
    baseline), every decision graded for layouts A / B / C."""
    base = {"prince": 1_400_000, "king": 1_500_000, "emperor": 1_600_000, "deity": 1_700_000}
    res: dict[str, Any] = {"late": {}, "relay": {}}
    for dif in difficulties:
        tot: Counter[str] = Counter()
        for s in range(base[dif], base[dif] + n_scan):
            r = cities_reserve_scan(s, difficulty=dif)
            tot.update({k: v for k, v in r.items() if isinstance(v, int) and k != "seed"})
        res["late"][dif] = summarize_reserve(tot)
        for pool in ("assembly", "contact"):
            items = collect_contact_pool(pool, difficulty=dif, n=n_pool)
            for pol in policies:
                tr: Counter[str] = Counter()
                for snap, tgt in items:
                    r = cities_reserve_trace(snap, tgt, difficulty=dif, policy=pol, policy_seed=int(snap["seed"]))
                    tr.update({k: v for k, v in r.items() if k != "turns_elapsed"})
                res["relay"][f"{dif}:{pool}:{pol}"] = {
                    "n": len(items),
                    **{z: summarize_reserve(tr, z + "|") for z in ("all", "unit_front", "unit_mid", "unit_rear")}}
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="S25 k=1 capture-step observation audit (diagnostic only).")
    ap.add_argument("--difficulty", default="prince")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--seed-start", type=int, default=1_400_000)
    ap.add_argument("--max-seeds", type=int, default=400)
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--json", default=None)
    ap.add_argument("--slot-compare", choices=["k1", "assembly"], default=None,
                    help="S26: compare units slot layouts A/B/C on this pool instead of the S25 audit")
    args = ap.parse_args(argv)
    if args.slot_compare:
        res = run_slot_compare(pool=args.slot_compare, difficulty=args.difficulty, n=args.n,
                               seed_start=args.seed_start, max_seeds=args.max_seeds)
        sys.stdout.write(f"seeds: {len(res['seeds'])} / {res['seeds_tried']} tried, "
                         f"A == env obs on {res['total']['a_matches_env']}/{res['total']['steps']} steps\n"
                         + format_slot_table(res) + "\n")
        if args.json:
            with open(args.json, "w", encoding="utf-8") as fh:
                json.dump(res, fh, ensure_ascii=False, indent=1, sort_keys=True)
        return 0
    res = run_audit(difficulty=args.difficulty, n=args.n, seed_start=args.seed_start, max_seeds=args.max_seeds,
                    k=args.k)
    sys.stdout.write(json.dumps({"seeds_tried": res["seeds_tried"], **res["summary"]}, ensure_ascii=False,
                                indent=1, sort_keys=True) + "\n")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1, sort_keys=True)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


def synthetic_own_city_probe(snap: Mapping[str, Any], n_own: int, *, difficulty: str = "deity",
                             units_layout: str = "nearest_14_10") -> dict[str, Any] | None:
    """S31 (DIAGNOSTIC ONLY, synthetic): load ``snap`` into throwaway envs, hand the player foreign cities that are
    not a major AI's capital (nearest to the player's capital first, ``World._capture_city``) until it owns
    ``n_own`` cities, then compare the real ``legacy`` and ``cap_reserve_1`` ``obs["cities"]`` of that state.

    Returns own-city / capital row counts of both layouts (``None`` when not enough cities can be handed over).
    The changed state is never written back: ``snap`` is copied and the envs are discarded."""
    import copy

    from sim.hexgrid import dist

    base = Civ6EraEnv({"stage": "medieval", "difficulty": difficulty, **LEGACY_OBS_LAYOUTS})
    base.load_snapshot(copy.deepcopy(dict(snap)))
    w = base.world
    have = list(w.owner_alive_cities(PLAYER))
    cap = w.cities[w.players[PLAYER]["capital"]] if w.players[PLAYER]["capital"] in w.cities else w.cities[have[0]]
    pool = sorted((c for c in w.cities.values() if int(c["owner"]) != PLAYER and int(c["owner"]) != w.BARB
                   and not (c["capital"] and 1 <= int(c["owner"]) < w.n_major)),
                  key=lambda c: (dist(c["r"], c["c"], cap["r"], cap["c"]), c["id"]))
    need = n_own - len(have)
    if need < 0 or need > len(pool):
        return None
    for city in pool[:need]:
        w._capture_city(PLAYER, city)
    state = base.export_snapshot()
    out: dict[str, Any] = {"n_own": n_own, "turn": int(w.turn)}
    for lay in ("legacy", "cap_reserve_1"):
        env = Civ6EraEnv({"stage": "medieval", "difficulty": difficulty, "obs_units_layout": units_layout,
                          "obs_cities_layout": lay})
        obs, _ = env.load_snapshot(copy.deepcopy(state))
        cands = city_candidates(env)
        _, arr, msk = layout_cities(cands, "B" if lay == "cap_reserve_1" else "A")
        rows = obs["cities"][obs["cities_mask"]]
        out[lay] = {
            "matches_layout": bool(arr.tobytes() == obs["cities"].tobytes() and msk.tobytes() == obs["cities_mask"].tobytes()),
            "own_listed": int((rows[:, 1] == 1.0).sum()),
            "own_total": int(sum(x["own"] for x in cands["rows"])),
            "major_capitals_known": int(sum(x["major_capital"] for x in cands["rows"])),
            "capitals_listed": int(sum(1 for r in rows if r[1] == 0.0 and r[2] == 0.0 and r[3] == 1.0)),
            "rows": len(cands["rows"]),
        }
    return out


# ---------------------------------------------------------------- S32: CONTRACT v0.4 default-promotion audit
# Read-only inventory of what a future ``sim/env.py`` default flip ``legacy -> nearest_14_10 + cap_reserve_1`` touches.
# Nothing here changes a default: the probes build envs with explicit configs and compare them.
V04_BUNDLE = {"obs_units_layout": "nearest_14_10", "obs_cities_layout": "cap_reserve_1"}
V04_SCAN_ROOTS = ("sim", "rl", "bridge", "eval", "tests")
V04_PATTERNS: tuple[tuple[str, str], ...] = (
    # (category, regex) -- one line at a time; categories are reported per file / owner
    ("layout_key_pop", r"\.pop\(\s*\"obs_(units|cities)_layout\""),
    ("legacy_fallback", r"\.get\([^()]*,\s*\"legacy\"\s*\)"),
    ("legacy_default_arg", r"obs_(units|cities)_layout\s*(:\s*str\s*)?=\s*\"legacy\""),
    ("layout_key_absent_check", r"\"obs_(units|cities)_layout\"\s+not\s+in"),
    ("fingerprint_pin", r"DEITY_FINGERPRINTS\s*=|BUNDLE_FINGERPRINTS\s*=|NEAREST_FINGERPRINTS\s*="),
    ("fingerprint_use", r"DEITY_FINGERPRINTS\[|_stage_digest\(|stage_fingerprint\("),
    ("env_default_ctor", r"Civ6EraEnv\((?![^)]*layout)"),
)


def _v04_owner(path: str) -> str:
    if path.startswith(("sim/", "data/", "tests/sim/")):
        return "S"
    if path.startswith(("rl/", "tests/rl/")):
        return "A"
    return "H"


def v04_migration_inventory(root: str = ".", roots: Sequence[str] = V04_SCAN_ROOTS) -> dict[str, Any]:
    """S32 (static, read only): every ``*.py`` line under ``roots`` that encodes the ``"legacy"`` layout default --
    key ``pop`` on legacy, ``.get(..., "legacy")`` fallbacks, ``="legacy"`` default arguments, "key not in config"
    checks, pinned deity fingerprints and their uses, and ``Civ6EraEnv(`` constructors that pass no layout on that
    line (heuristic: a config built elsewhere may still name one).

    Returns ``{"hits": [{"path", "line", "category", "owner", "text"}], "by_file": {path: {category: n}},
    "by_owner": {"S" | "A" | "H": {category: n}}}``; ``owner`` follows AGENTS.md §2 (S = sim/data/tests/sim,
    A = rl/tests/rl, H = the rest)."""
    import re
    from pathlib import Path

    base = Path(root)
    pats = [(cat, re.compile(rx)) for cat, rx in V04_PATTERNS]
    hits: list[dict[str, Any]] = []
    for top in roots:
        for p in sorted((base / top).rglob("*.py")):
            rel = p.relative_to(base).as_posix()
            if rel == "sim/obs_audit.py":  # this inventory's own patterns
                continue
            for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
                for cat, rx in pats:
                    if rx.search(line):
                        hits.append({"path": rel, "line": i, "category": cat, "owner": _v04_owner(rel),
                                     "text": line.strip()[:160]})
    by_file: dict[str, Counter[str]] = {}
    by_owner: dict[str, Counter[str]] = {}
    for h in hits:
        by_file.setdefault(h["path"], Counter())[h["category"]] += 1
        by_owner.setdefault(h["owner"], Counter())[h["category"]] += 1
    return {"hits": hits, "by_file": {k: dict(v) for k, v in by_file.items()},
            "by_owner": {k: dict(v) for k, v in sorted(by_owner.items())}}


def v04_config_probe(*, seed: int = 0, steps: int = 200, stage: str = "medieval",
                     difficulty: str = "prince") -> dict[str, Any]:
    """S32 (read only): how the three ways of asking for a layout behave today -- no key (``default``), explicit
    ``"legacy"`` and the v0.4 bundle -- on one state reached by ``steps`` VIC-Random actions from ``seed``.

    Reports each env's layout attributes and ``env.config`` layout keys, whether ``export_snapshot()["config"]`` and
    ``state_hash()`` agree across the three (layouts are never game state), whether the default and explicit legacy
    observations are byte-identical, how the bundle observation differs, and what ``rl.obs_layout.with_layouts``
    emits for a legacy agent (no key -> such an agent would follow whatever the env default is).
    S33: after the CONTRACT v0.4 default promotion ``default`` is the bundle, so ``default_equals_bundle_obs`` is
    also reported (``default_equals_legacy_obs`` / ``bundle_obs_keys_differ`` keep comparing against default)."""
    import copy

    from rl.obs_layout import with_layouts
    from sim.random_agent import VICRandomPolicy

    base = {"stage": stage, "difficulty": difficulty}
    src = Civ6EraEnv(dict(base))
    obs, _ = src.reset(seed=seed)
    pol = VICRandomPolicy(seed)
    for _ in range(steps):
        if src.done:
            break
        obs, *_ = src.step(int(pol.select_action(obs)))
    snap = src.export_snapshot()
    cfgs = {"default": dict(base), "legacy": {**base, "obs_units_layout": "legacy", "obs_cities_layout": "legacy"},
            "bundle": {**base, **V04_BUNDLE}}
    out: dict[str, Any] = {"seed": seed, "turn": int(snap["turn"])}
    obs_by: dict[str, dict[str, np.ndarray]] = {}
    hashes, snap_cfgs = {}, {}
    for name, cfg in cfgs.items():
        env = Civ6EraEnv(cfg)
        o, _ = env.load_snapshot(copy.deepcopy(snap))
        obs_by[name] = o
        hashes[name] = env.state_hash()
        snap_cfgs[name] = env.export_snapshot()["config"]
        out[name] = {"units_layout": env.obs_units_layout, "cities_layout": env.obs_cities_layout,
                     "config_layout_keys": sorted(k for k in env.config if k.startswith("obs_"))}
    out["state_hash_equal"] = len(set(hashes.values())) == 1
    out["snapshot_config_equal"] = all(c == snap_cfgs["default"] for c in snap_cfgs.values())
    out["snapshot_config_layout_keys"] = sorted(k for k in snap_cfgs["default"] if k.startswith("obs_"))
    out["default_equals_legacy_obs"] = all(np.array_equal(obs_by["default"][k], obs_by["legacy"][k])
                                           for k in obs_by["default"])
    out["default_equals_bundle_obs"] = all(np.array_equal(obs_by["default"][k], obs_by["bundle"][k])
                                           for k in obs_by["default"])
    out["legacy_obs_keys_differ"] = sorted(k for k in obs_by["default"]
                                           if not np.array_equal(obs_by["legacy"][k], obs_by["bundle"][k]))
    out["bundle_obs_keys_differ"] = sorted(k for k in obs_by["default"]
                                           if not np.array_equal(obs_by["default"][k], obs_by["bundle"][k]))
    wl = with_layouts(dict(base), "legacy", "legacy")
    wb = with_layouts(dict(base), *V04_BUNDLE.values())
    out["with_layouts_legacy_keys"] = sorted(k for k in wl if k.startswith("obs_"))
    out["with_layouts_bundle_keys"] = sorted(k for k in wb if k.startswith("obs_"))
    # A legacy agent keeps legacy observations after a default flip only if its config names "legacy" explicitly.
    out["legacy_agent_pinned"] = bool(out["with_layouts_legacy_keys"])
    return out


def contact_start_regen_diff(seeds: Sequence[int], *, min_units: int = 2, max_dist: int = 3,
                             difficulty: str = "prince", max_turn: int = 79) -> dict[str, Any]:
    """S32 (read only): regenerate ``rl.relay --target siege_contact --policies conquest`` starts for ``seeds`` on a
    legacy env and on a bundle env (the conquest baseline reads ``obs["units"]`` / ``obs["cities"]``, so the
    trajectory may differ) and compare them: same start (``state_hash``), only one side found a start, or both
    found different starts. Existing pool files are untouched (layouts are not in a snapshot), but a pool
    *rebuilt* after a default flip would hold the bundle column."""
    from bridge.classic_policy import VICClassicConquestPolicy
    from sim.snapshot_pool import play_to_siege_contact

    envs = {"legacy": Civ6EraEnv({"stage": "medieval", "difficulty": difficulty, "reward_mode": "sparse",
                                  "max_turns": 80, "obs_units_layout": "legacy", "obs_cities_layout": "legacy"}),
            "bundle": Civ6EraEnv({"stage": "medieval", "difficulty": difficulty, "reward_mode": "sparse",
                                  "max_turns": 80, **V04_BUNDLE})}
    c: Counter[str] = Counter({k: 0 for k in ("seeds", "identical", "different", "legacy_only", "bundle_only",
                                              "neither")})
    turn_shift: list[int] = []
    for seed in seeds:
        got: dict[str, tuple[str, int] | None] = {}
        for name, env in envs.items():
            snap = play_to_siege_contact(env, VICClassicConquestPolicy().select_action, int(seed),
                                         min_units=min_units, max_dist=max_dist, max_turn=max_turn)
            ok = snap is not None and not snap["decision"]["done"] and snap["turn"] < int(env.max_turns)
            got[name] = (env.state_hash(), int(snap["turn"])) if ok and snap is not None else None
        a, b = got["legacy"], got["bundle"]
        c["seeds"] += 1
        if a is None and b is None:
            c["neither"] += 1
        elif a is None or b is None:
            c["legacy_only" if b is None else "bundle_only"] += 1
        elif a[0] == b[0]:
            c["identical"] += 1
        else:
            c["different"] += 1
            turn_shift.append(b[1] - a[1])
    both = c["identical"] + c["different"]
    return {**dict(c), "identical_rate": round(c["identical"] / both, 4) if both else None,
            "turn_shift_mean": float(np.mean(turn_shift)) if turn_shift else None,
            "turn_shift_abs_median": float(np.median(np.abs(turn_shift))) if turn_shift else None}
