"""Axial hex-grid helpers shared by the simulator (sim/hexgrid.py).

Coordinate system
-----------------
All map arrays are stored in *axial* coordinates as ``array[row, col]`` where
``row = r + PAD`` and ``col = q_shifted + PAD``. Because the rectangular
84x54 (odd-r offset) map becomes a parallelogram-skewed region in axial
space, an ``onmap`` mask marks real tiles. ``PAD`` cells of off-map border
let the 17x17 observation patch (CONTRACT §4) be a plain array slice.

Direction order (CONTRACT §3, actions 1..6 / 7..12) as ``(d_row, d_col)``::

    0:E (0,+1)  1:NE (-1,+1)  2:NW (-1,0)  3:W (0,-1)  4:SW (+1,-1)  5:SE (+1,0)

This matches ``bridge/classic_policy.HEX_DIR_OFFSETS`` and the local_map
patch layout (center ``[8, 8]``).
"""

from __future__ import annotations

import numpy as np

DIRS: tuple[tuple[int, int], ...] = (
    (0, 1),    # 0: E
    (-1, 1),   # 1: NE
    (-1, 0),   # 2: NW
    (0, -1),   # 3: W
    (1, -1),   # 4: SW
    (1, 0),    # 5: SE
)

# Ranged targets (actions 7..24): ring-1 in DIRS order, then ring-2 in the fixed
# order "straight 2*dir[d], then diagonal dir[d]+dir[d+1]" for d = 0..5.
RING2: tuple[tuple[int, int], ...] = tuple(
    off
    for d in range(6)
    for off in (
        (2 * DIRS[d][0], 2 * DIRS[d][1]),
        (DIRS[d][0] + DIRS[(d + 1) % 6][0], DIRS[d][1] + DIRS[(d + 1) % 6][1]),
    )
)
RANGED_OFFSETS: tuple[tuple[int, int], ...] = DIRS + RING2  # 18 entries

PATCH = 17
HALF = PATCH // 2  # 8
PAD = HALF


def hex_dist(dr: int, dc: int) -> int:
    """Axial hex distance for a (d_row, d_col) displacement."""
    return (abs(dr) + abs(dc) + abs(dr + dc)) // 2


def disk_offsets(radius: int) -> np.ndarray:
    """All (d_row, d_col) offsets with hex distance <= radius, deterministic order."""
    out = [
        (dr, dc)
        for dr in range(-radius, radius + 1)
        for dc in range(-radius, radius + 1)
        if hex_dist(dr, dc) <= radius
    ]
    return np.asarray(out, dtype=np.int32)


DISKS: dict[int, np.ndarray] = {k: disk_offsets(k) for k in range(0, 9)}


class Grid:
    """Static geometry for an offset-rectangular map stored in padded axial arrays."""

    def __init__(self, width: int, height: int) -> None:
        self.width = int(width)
        self.height = int(height)
        self.q_shift = (self.height - 1) // 2
        self.axial_width = self.width + self.q_shift + 1
        self._disk_cache: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = {}
        self._disk_flat_cache: dict[tuple[int, int, int], np.ndarray] = {}
        self.rows = self.height + 2 * PAD
        self.cols = self.axial_width + 2 * PAD
        onmap = np.zeros((self.rows, self.cols), dtype=bool)
        for r in range(self.height):
            for col in range(self.width):
                q = col - (r - (r & 1)) // 2
                onmap[r + PAD, q + self.q_shift + PAD] = True
        onmap.flags.writeable = False  # S10: static map mask (shared by every World of this size)
        self.onmap = onmap
        self.onmap_rows: list[list[bool]] = onmap.tolist()  # S10: plain-list mirror for scalar reads
        rr, cc = np.nonzero(onmap)
        self.tile_rows = rr.astype(np.int32)
        self.tile_cols = cc.astype(np.int32)
        # geometric (x, y) position of each array cell for map generation
        r_idx = np.arange(self.rows)[:, None] - PAD
        c_idx = np.arange(self.cols)[None, :] - PAD - self.q_shift
        self.geo_x = (c_idx + r_idx / 2.0).astype(np.float32) * np.ones((self.rows, 1), np.float32)
        self.geo_y = (r_idx * (np.sqrt(3.0) / 2.0)).astype(np.float32) * np.ones((1, self.cols), np.float32)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.rows, self.cols)

    def in_bounds(self, r: int, c: int) -> bool:
        return 0 <= r < self.rows and 0 <= c < self.cols and bool(self.onmap[r, c])

    def neighbors(self, r: int, c: int) -> list[tuple[int, int]]:
        return [(r + dr, c + dc) for dr, dc in DIRS if self.in_bounds(r + dr, c + dc)]

    def disk(self, r: int, c: int, radius: int) -> tuple[np.ndarray, np.ndarray]:
        """Row/col index arrays of on-map tiles within ``radius`` (clipped to array).

        S08: memoised per (r, c, radius); the returned arrays are shared and read-only.
        """
        key = (r, c, radius)
        hit = self._disk_cache.get(key)
        if hit is None:
            hit = self._disk(r, c, radius)
            self._disk_cache[key] = hit
        return hit

    def disk_flat(self, r: int, c: int, radius: int) -> np.ndarray:
        """S09: flat (row * cols + col) indices of ``disk(r, c, radius)``; memoised, shared and read-only."""
        key = (r, c, radius)
        hit = self._disk_flat_cache.get(key)
        if hit is None:
            rows, cols = self.disk(r, c, radius)
            hit = rows * self.cols + cols
            hit.flags.writeable = False
            self._disk_flat_cache[key] = hit
        return hit

    def _disk(self, r: int, c: int, radius: int) -> tuple[np.ndarray, np.ndarray]:
        off = DISKS[radius]
        rows = off[:, 0] + r
        cols = off[:, 1] + c
        ok = (rows >= 0) & (rows < self.rows) & (cols >= 0) & (cols < self.cols)
        rows, cols = rows[ok], cols[ok]
        keep = self.onmap[rows, cols]
        rows, cols = rows[keep], cols[keep]
        rows.flags.writeable = False
        cols.flags.writeable = False
        return rows, cols


def dist(r1: int, c1: int, r2: int, c2: int) -> int:
    return hex_dist(r2 - r1, c2 - c1)
