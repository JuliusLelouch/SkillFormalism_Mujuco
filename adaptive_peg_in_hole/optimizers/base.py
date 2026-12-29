"""Bounded ask/tell interface; objectives are minimized.

Constraints are finite vectors whose entries are feasible when <= 0.  Whether
an optimizer uses constraints is documented by that optimizer.  Candidates
passed to tell must be unchanged arrays previously returned by ask.
"""
from abc import ABC, abstractmethod
from numbers import Integral

import numpy as np


class Optimizer(ABC):
    def __init__(self, dimension, budget, seed=None):
        for name, value in (("dimension", dimension), ("budget", budget)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.dimension = int(dimension)
        self.budget = int(budget)
        self.rng = np.random.default_rng(seed)
        self._pending = []
        self._observations = []
        self._asked = 0

    @property
    def num_asked(self):
        return self._asked

    @property
    def num_told(self):
        return len(self._observations)

    @property
    def num_pending(self):
        return len(self._pending)

    @property
    def remaining_budget(self):
        return self.budget - self._asked

    def ask(self):
        """Return a new 1D candidate; raise StopIteration at the budget.

        Population methods require all members to be told before the next
        generation can be issued; otherwise they raise RuntimeError.
        """
        if self._asked >= self.budget:
            raise StopIteration("optimizer evaluation budget exhausted")
        x, token = self._ask()
        x = np.asarray(x, dtype=float)
        if (x.shape != (self.dimension,) or not np.all(np.isfinite(x))
                or np.any(x < 0.0) or np.any(x > 1.0)):
            raise RuntimeError("optimizer produced an invalid or out-of-bounds candidate")
        self._pending.append((x.copy(), token))
        self._asked += 1
        return x.copy()

    def tell(self, x, cost, constraints=None):
        """Report a finite scalar cost and optional finite constraint vector."""
        x = np.asarray(x, dtype=float)
        if x.shape != (self.dimension,) or not np.all(np.isfinite(x)):
            raise ValueError("x must be a finite one-dimensional candidate")
        try:
            cost_array = np.asarray(cost, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("cost must be a finite scalar") from exc
        if cost_array.ndim != 0 or not np.isfinite(cost_array):
            raise ValueError("cost must be a finite scalar")
        cost = float(cost_array)
        if constraints is not None:
            constraints = np.asarray(constraints, dtype=float)
            if constraints.ndim != 1 or not np.all(np.isfinite(constraints)):
                raise ValueError("constraints must be a finite one-dimensional array")
            constraints = constraints.copy()
        index = next((i for i, (candidate, _) in enumerate(self._pending)
                      if np.array_equal(candidate, x)), None)
        if index is None:
            raise ValueError("x is not an outstanding candidate returned by ask()")
        _, token = self._pending[index]
        self._tell(token, x.copy(), cost, constraints)
        self._pending.pop(index)
        self._observations.append((x.copy(), cost, constraints))

    @abstractmethod
    def _ask(self):
        """Return (candidate, private token)."""

    @abstractmethod
    def _tell(self, token, x, cost, constraints):
        """Update the underlying optimizer for one completed evaluation."""