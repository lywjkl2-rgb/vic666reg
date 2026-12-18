"""Pangaea map generator (sim/mapgen.py).

Produces a single main continent on the 84x54 STANDARD preset with coast,
mountains, hills, latitude-based terrain, woods/rainforest/marsh, rivers,
resources and tribal villages, plus 8 major and 12 city-state start tiles.
Everything is NumPy + one seeded ``np.random.Generator`` (deterministic).

This is a statistical stand-in for the in-game Pangaea script (not a copy):
fractions come from ``data/game_constants.json`` ``map_presets``.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

from sim.hexgrid import DIRS, Grid
from sim.rules import Rules

T_OCEAN, T_COAST, T_GRASS, T_PLAINS, T_DESERT, T_TUNDRA, T_SNOW, T_MOUNTAIN = range(8)
F_NONE, F_WOODS, F_RAINFOREST, F_MARSH = range(4)


def _smooth(a: np.ndarray, passes: int) -> np.ndarray:
    for _ in range(passes):
        acc = a.copy()
        for dr, dc in DIRS:
            acc += np.roll(np.roll(a, dr, axis=0), dc, axis=1)
        a = acc / 7.0
    return a


def _zscore(a: np.ndarray, mask: np.ndarray) -> np.ndarray:
    v = a[mask]
    return (a - v.mean()) / (v.std() + 1e-6)


def _largest_component(land: np.ndarray, grid: Grid) -> np.ndarray:
    seen = np.zeros_like(land)
    best: list[tuple[int, int]] = []
    rows, cols = np.nonzero(land)
    for r0, c0 in zip(rows.tolist(), cols.tolist()):
        if seen[r0, c0]:
            continue
        comp = [(r0, c0)]
        seen[r0, c0] = True
        dq = deque(comp)
        while dq:
            r, c = dq.popleft()
            for dr, dc in DIRS:
                nr, nc = r + dr, c + dc
                if land[nr, nc] and not seen[nr, nc]:
                    seen[nr, nc] = True
                    comp.append((nr, nc))
                    dq.append((nr, nc))
        if len(comp) > len(best):
            best = comp
    out = np.zeros_like(land)
    if best:
        idx = np.asarray(best)
        out[idx[:, 0], idx[:, 1]] = True
    return out


def _pick_spread(
    cand_r: np.ndarray,
    cand_c: np.ndarray,
    n: int,
    min_dist: int,
    rng: np.random.Generator,
    taken: list[tuple[int, int]],
    taken_min_dist: int,
) -> list[tuple[int, int]]:
    order = rng.permutation(len(cand_r))
    cr, cc = cand_r[order], cand_c[order]
    picked: list[tuple[int, int]] = []
    d = min_dist
    while len(picked) < n and d >= 2:
        for r, c in zip(cr.tolist(), cc.tolist()):
            if len(picked) >= n:
                break
            ok = True
            for pr, pc in picked:
                if (abs(pr - r) + abs(pc - c) + abs(pr - r + pc - c)) // 2 < d:
                    ok = False
                    break
            if ok:
                for pr, pc in taken:
                    if (abs(pr - r) + abs(pc - c) + abs(pr - r + pc - c)) // 2 < min(d, taken_min_dist):
                        ok = False
                        break
            if ok:
                picked.append((r, c))
        d -= 1
    return picked


def generate_map(grid: Grid, rules: Rules, rng: np.random.Generator) -> dict[str, Any]:
    pre = rules.map_preset
    on = grid.onmap
    shape = grid.shape

    # ---------------- continent ----------------
    elev = _zscore(_smooth(rng.random(shape), 6), on)
    cx = grid.width / 2.0
    cy = (grid.height - 1) * (np.sqrt(3.0) / 2.0) / 2.0
    dx = (grid.geo_x - cx) / (grid.width * 0.5)
    dy = (grid.geo_y - cy) / max(cy, 1.0)
    fall = dx * dx + dy * dy
    elev = elev - 2.6 * fall
    thr = np.quantile(elev[on], 1.0 - float(pre["land_fraction"]))
    land = on & (elev >= thr)
    land = _largest_component(land, grid)

    terrain = np.full(shape, -1, dtype=np.int8)
    terrain[on] = T_OCEAN
    near_land = np.zeros(shape, dtype=bool)
    for dr, dc in DIRS:
        near_land |= np.roll(np.roll(land, dr, axis=0), dc, axis=1)
    terrain[on & ~land & near_land] = T_COAST

    # ---------------- climate / base terrain ----------------
    lat = np.abs(grid.geo_y - cy) / max(cy, 1.0)
    moist = _zscore(_smooth(rng.random(shape), 4), on)
    jitter = (rng.random(shape) - 0.5) * 0.12
    latj = lat + jitter
    base = np.where(moist > 0.0, T_GRASS, T_PLAINS).astype(np.int8)
    base = np.where((latj > 0.18) & (latj < 0.5) & (moist < -0.9), T_DESERT, base)
    base = np.where(latj > 0.74, T_TUNDRA, base)
    base = np.where(latj > 0.9, T_SNOW, base)
    terrain[land] = base[land]

    # ---------------- mountains / hills ----------------
    rough = _zscore(_smooth(rng.random(shape), 3), on)
    land_idx = land.copy()
    m_thr = np.quantile(rough[land_idx], 1.0 - float(pre["mountain_fraction"]))
    mountain = land & (rough >= m_thr)
    terrain[mountain] = T_MOUNTAIN
    flatland = land & ~mountain
    hill_noise = rng.random(shape) + 0.35 * np.clip(rough, -2, 2)
    h_thr = np.quantile(hill_noise[flatland], 1.0 - float(pre["hills_fraction"]))
    hills = (flatland & (hill_noise >= h_thr)).astype(np.uint8)

    # ---------------- features ----------------
    feature = np.zeros(shape, dtype=np.int8)
    fr = rng.random(shape)
    vegetable = flatland & np.isin(terrain, (T_GRASS, T_PLAINS, T_TUNDRA))
    rain_zone = flatland & np.isin(terrain, (T_GRASS, T_PLAINS)) & (lat < 0.35)
    feature[rain_zone & (fr < float(pre["rainforest_fraction"]) * 2.5)] = F_RAINFOREST
    woods_mask = vegetable & (feature == F_NONE) & (fr > 1.0 - float(pre["woods_fraction"]) * 1.4)
    feature[woods_mask] = F_WOODS
    marsh_mask = flatland & (terrain == T_GRASS) & (hills == 0) & (feature == F_NONE)
    marsh_mask &= rng.random(shape) < float(pre["marsh_fraction"]) * 2.0
    feature[marsh_mask] = F_MARSH

    # ---------------- rivers ----------------
    river = np.zeros(shape, dtype=np.uint8)
    src_cand = np.argwhere(flatland & ((hills == 1) | (rough > 0.8)))
    if len(src_cand):
        picks = rng.choice(len(src_cand), size=min(int(pre["river_sources"]), len(src_cand)), replace=False)
        for k in picks.tolist():
            r, c = int(src_cand[k, 0]), int(src_cand[k, 1])
            for _ in range(18):
                river[r, c] = 1
                best = None
                best_e = elev[r, c] + 0.15
                for dr, dc in DIRS:
                    nr, nc = r + dr, c + dc
                    if not on[nr, nc]:
                        continue
                    if not land[nr, nc]:
                        best = None
                        break
                    if terrain[nr, nc] == T_MOUNTAIN or river[nr, nc]:
                        continue
                    e = elev[nr, nc] + 0.05 * rng.random()
                    if e < best_e:
                        best_e, best = e, (nr, nc)
                if best is None:
                    break
                r, c = best

    # ---------------- resources ----------------
    resource = np.full(shape, -1, dtype=np.int8)
    p_bonus = float(pre["bonus_resource_fraction"])
    p_lux = float(pre["luxury_resource_fraction"])
    p_strat = float(pre["strategic_resource_fraction"])
    by_class: dict[str, list[dict[str, Any]]] = {"bonus": [], "luxury": [], "strategic": []}
    for res in rules.resources:
        by_class[res["class"]].append(res)
    roll = rng.random(shape)
    pick = rng.random(shape)
    lr, lc = np.nonzero(flatland)
    for r, c in zip(lr.tolist(), lc.tolist()):
        x = roll[r, c]
        if x < p_bonus:
            cls = "bonus"
        elif x < p_bonus + p_lux:
            cls = "luxury"
        elif x < p_bonus + p_lux + p_strat:
            cls = "strategic"
        else:
            continue
        t, h, f = int(terrain[r, c]), int(hills[r, c]), int(feature[r, c])
        fits = [
            res for res in by_class[cls]
            if t in res["terrain"]
            and f in res["feature"]
            and not (res.get("flat_only") and h)
            and not (res.get("hills_only") and not h)
        ]
        if fits:
            resource[r, c] = fits[int(pick[r, c] * len(fits)) % len(fits)]["id"]

    # ---------------- start positions ----------------
    good = flatland & np.isin(terrain, (T_GRASS, T_PLAINS)) & (feature != F_MARSH)
    # avoid starting on resources (mirrors in-game start bias toward clean tiles)
    good &= resource < 0
    gr, gc = np.nonzero(good)
    majors = _pick_spread(gr, gc, int(pre["major_civs"]), int(pre["major_min_distance"]), rng, [], 0)
    cs = _pick_spread(gr, gc, int(pre["city_states"]), int(pre["city_state_min_distance"]), rng, majors,
                      int(pre["city_state_min_distance"]))
    starts = majors + cs
    for r, c in starts:
        feature[r, c] = F_NONE if feature[r, c] == F_MARSH else feature[r, c]

    # ---------------- tribal villages ----------------
    village = np.zeros(shape, dtype=np.uint8)
    n_vill = int(flatland.sum()) // int(pre["tribal_village_per_land_tiles"])
    vr, vc = np.nonzero(flatland & (resource < 0))
    vill = _pick_spread(vr, vc, n_vill, 4, rng, starts, 3)
    for r, c in vill:
        village[r, c] = 1

    return {
        "terrain": terrain,
        "hills": hills,
        "feature": feature,
        "river": river,
        "resource": resource,
        "village": village,
        "starts_major": majors,
        "starts_cs": cs,
    }
