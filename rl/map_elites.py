"""Archive immutable checkpoint references. Fitness is maximized."""

import json
import math
from pathlib import Path


class Archive:
    def __init__(self, axes=(0, 1), bins=8):
        if (
            len(axes) not in (2, 3)
            or len(set(axes)) != len(axes)
            or not set(axes) <= set(range(4))
            or bins < 1
        ):
            raise ValueError("invalid grid")
        self.axes = tuple(axes)
        self.bins = bins
        self.cells = {}

    def insert(self, descriptor, fitness, checkpoint):
        if (
            len(descriptor) != 4
            or not all(0 <= x <= 1 for x in descriptor)
            or not math.isfinite(fitness)
        ):
            raise ValueError("invalid elite")
        cell = tuple(
            min(self.bins - 1, int(descriptor[i] * self.bins)) for i in self.axes
        )
        if cell in self.cells and self.cells[cell]["fitness"] >= fitness:
            return False
        self.cells[cell] = {
            "descriptor": list(map(float, descriptor)),
            "fitness": float(fitness),
            "checkpoint": str(checkpoint),
        }
        return True

    def best(self):
        """Select using archive validation scores only, before held-out evaluation."""
        if not self.cells:
            raise ValueError("Archive has no elites")
        return max(self.cells.values(), key=lambda elite: elite["fitness"])

    def stats(self):
        return {
            "coverage": len(self.cells) / self.bins ** len(self.axes),
            "qd_score": sum(e["fitness"] for e in self.cells.values()),
        }

    def save(self, path):
        Path(path).write_text(
            json.dumps(
                dict(
                    axes=self.axes,
                    bins=self.bins,
                    elites=list(self.cells.values()),
                    **self.stats(),
                )
            )
        )

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        archive = cls(data["axes"], data["bins"])
        for elite in data["elites"]:
            archive.insert(**elite)
        return archive

    def evolve(self, rng, mutate, refine, evaluate, rounds=1):
        """Callbacks create a child checkpoint, run PPO, then return (BD, fitness)."""
        for _ in range(rounds):
            # Prefer cells with empty axial neighbours, retaining support for all elites.
            weights = []
            for cell in self.cells:
                empty = 0
                for axis in range(len(cell)):
                    for offset in (-1, 1):
                        neighbour = list(cell)
                        neighbour[axis] += offset
                        if (
                            0 <= neighbour[axis] < self.bins
                            and tuple(neighbour) not in self.cells
                        ):
                            empty += 1
                weights.append(1 + empty)
            parent = rng.choices(list(self.cells.values()), weights=weights, k=1)[0]
            child = refine(mutate(parent["checkpoint"]))
            bd, score = evaluate(child)
            self.insert(bd, score, child)
