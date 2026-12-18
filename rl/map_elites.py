"""Archive immutable checkpoint references. Fitness is maximized."""

import json
import math
from pathlib import Path


def rank(elite):
    """Primary fitness is the only contribution to QD."""
    return (
        elite["fitness"],
        elite.get("tie_score", elite.get("tie_break", 0.0)),
        elite["order"],
    )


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
        self.sequence = 0

    def cell_for(self, descriptor):
        if len(descriptor) != 4 or not all(0 <= x <= 1 for x in descriptor):
            raise ValueError("invalid behavior descriptor")
        return tuple(
            min(self.bins - 1, int(descriptor[i] * self.bins)) for i in self.axes
        )

    def insert(
        self,
        descriptor,
        fitness,
        checkpoint,
        tie_break=0.0,
        order=None,
        *,
        tie_score=None,
    ):
        if tie_score is not None:
            tie_break = tie_score
        if not math.isfinite(fitness) or not math.isfinite(tie_break):
            raise ValueError("invalid elite")
        cell = self.cell_for(descriptor)
        if order is None:
            order = self.sequence + 1
        self.sequence = max(order, self.sequence)
        candidate = {
            "tie_score": float(tie_break),
            "tie_break": float(tie_break),
            "order": order,
            "descriptor": list(map(float, descriptor)),
            "fitness": float(fitness),
            "checkpoint": str(checkpoint),
        }
        if cell in self.cells and rank(self.cells[cell]) >= rank(candidate):
            return False
        self.cells[cell] = candidate
        return True

    def best(self):
        """Select using archive validation scores only, before held-out evaluation."""
        if not self.cells:
            raise ValueError("Archive has no elites")
        return max(self.cells.values(), key=rank)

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
        if not self.cells or rounds < 1:
            raise ValueError("Evolution requires an elite and at least one round")
        events = []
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
            bd, score, *tie = evaluate(child)
            cell = self.cell_for(bd)
            new_cell = cell not in self.cells
            accepted = self.insert(bd, score, child, *tie)

            events.append(
                {
                    "parent": parent["checkpoint"],
                    "parent_cell": self.cell_for(parent["descriptor"]),
                    "cell": cell,
                    "new_cell": new_cell,
                    "accepted": accepted,
                    "tie_score": float(tie[0]) if tie else 0.0,
                    "bd": list(map(float, bd)),
                }
            )
        return events
