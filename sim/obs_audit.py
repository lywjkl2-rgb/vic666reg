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
    PH_CITY,
    PH_UNIT,
    Civ6EraEnv,
)
from sim.hexgrid import DIRS, RANGED_OFFSETS, hex_dist
from sim.world import MK_ATTACK_CITY, MK_CAPTURE_CITY, PLAYER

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
    return f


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
    env = Civ6EraEnv({"stage": stage, "difficulty": difficulty})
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="S25 k=1 capture-step observation audit (diagnostic only).")
    ap.add_argument("--difficulty", default="prince")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--seed-start", type=int, default=1_400_000)
    ap.add_argument("--max-seeds", type=int, default=400)
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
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
