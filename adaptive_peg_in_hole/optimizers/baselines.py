"""Seeded LHS, CMA-ES, synchronous PSO, and Gaussian-process EI.

All baselines minimize cost and accept but ignore constraint observations.
Population optimizers issue one member per ask and update only after every
member of a generation has been told, in any completion order.
"""
from numbers import Integral

import numpy as np

from .base import Optimizer


def _positive_int(name, value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _lhs(rng, n, dimension):
    result = np.empty((n, dimension))
    for j in range(dimension):
        result[:, j] = (rng.permutation(n) + rng.random(n)) / n
    return result


class LHSOptimizer(Optimizer):
    """One seeded Latin hypercube spanning the entire evaluation budget."""
    def __init__(self, dimension, budget=75, seed=None):
        super().__init__(dimension, budget, seed)
        self._samples = _lhs(self.rng, self.budget, self.dimension)

    def _ask(self):
        return self._samples[self.num_asked], None

    def _tell(self, token, x, cost, constraints):
        pass


class _PopulationOptimizer(Optimizer):
    def __init__(self, dimension, budget, seed, population_size):
        super().__init__(dimension, budget, seed)
        self.population_size = _positive_int("population_size", population_size)
        self._population = None
        self._costs = None
        self._issued = self._completed = 0

    def _ask(self):
        if self._population is None:
            self._population = np.asarray(self._new_population(), dtype=float)
            count = min(self.population_size, self.remaining_budget)
            if self._population.shape != (self.population_size, self.dimension):
                raise RuntimeError("invalid population shape")
            self._costs = np.full(count, np.nan)
            self._issued = self._completed = 0
        if self._issued == len(self._costs):
            raise RuntimeError("tell all outstanding population members before asking for the next generation")
        index = self._issued
        self._issued += 1
        return self._population[index], index

    def _tell(self, token, x, cost, constraints):
        self._costs[token] = cost
        self._completed += 1
        if self._completed == len(self._costs):
            self._finish_population(self._population, self._costs)
            self._population = self._costs = None

    def _new_population(self):
        raise NotImplementedError

    def _finish_population(self, population, costs):
        raise NotImplementedError


class CMAESOptimizer(_PopulationOptimizer):
    """Bounded pycma; by default 15 generations of 5 at sigma0=0.1.

    A final incomplete generation is evaluated but not passed to pycma,
    because the CMA update requires a complete population.
    """
    def __init__(self, dimension, budget=75, seed=None, population_size=5, sigma0=0.1):
        super().__init__(dimension, budget, seed, population_size)
        if not np.isfinite(sigma0) or sigma0 <= 0:
            raise ValueError("sigma0 must be positive and finite")
        try:
            import cma
        except ImportError as exc:
            raise ImportError("CMA-ES requires pycma; install it with: pip install cma") from exc
        cma_seed = int(self.rng.integers(1, 2**31 - 1))
        self._es = cma.CMAEvolutionStrategy(
            np.full(self.dimension, 0.5), sigma0,
            {"bounds": [0.0, 1.0], "popsize": self.population_size,
             "seed": cma_seed, "verbose": -9,
             "randn": lambda *shape: self.rng.standard_normal(shape)})

    def _new_population(self):
        return self._es.ask()

    def _finish_population(self, population, costs):
        if len(costs) == self.population_size:
            self._es.tell(list(population), list(costs))


class PSOOptimizer(_PopulationOptimizer):
    """Synchronous global-best PSO; boundary repair clips position and velocity."""
    def __init__(self, dimension, budget=75, seed=None, population_size=25,
                 c1=2.0, c2=2.0, inertia=0.729):
        super().__init__(dimension, budget, seed, population_size)
        if not all(np.isfinite(v) and v >= 0 for v in (c1, c2, inertia)):
            raise ValueError("c1, c2 and inertia must be nonnegative and finite")
        self.c1, self.c2, self.inertia = float(c1), float(c2), float(inertia)
        self._positions = self.rng.random((self.population_size, self.dimension))
        self._velocities = self.rng.uniform(-0.1, 0.1, self._positions.shape)
        self._personal_positions = self._positions.copy()
        self._personal_costs = np.full(self.population_size, np.inf)

    def _new_population(self):
        return self._positions.copy()

    def _finish_population(self, population, costs):
        n = len(costs)
        improved = costs < self._personal_costs[:n]
        self._personal_costs[:n][improved] = costs[improved]
        self._personal_positions[:n][improved] = population[:n][improved]
        best = self._personal_positions[np.argmin(self._personal_costs)]
        r1 = self.rng.random(self._positions.shape)
        r2 = self.rng.random(self._positions.shape)
        self._velocities = (self.inertia * self._velocities
                            + self.c1 * r1 * (self._personal_positions - self._positions)
                            + self.c2 * r2 * (best - self._positions))
        proposed = self._positions + self._velocities
        self._velocities[(proposed < 0) | (proposed > 1)] = 0
        self._positions = np.clip(proposed, 0, 1)


class GPBOOptimizer(Optimizer):
    """Matern GP expected improvement with LHS initialization.

    Outstanding evaluations are fantasized at the current posterior mean;
    actual observations may arrive out of order. Requires scipy and sklearn.
    """
    def __init__(self, dimension, budget=75, seed=None, initial_samples=5,
                 candidate_pool=1024, noise=1e-6):
        super().__init__(dimension, budget, seed)
        self.initial_samples = min(_positive_int("initial_samples", initial_samples), self.budget)
        self.candidate_pool = _positive_int("candidate_pool", candidate_pool)
        if not np.isfinite(noise) or noise <= 0:
            raise ValueError("noise must be positive and finite")
        self.noise = float(noise)
        try:
            from scipy.special import ndtr
            from sklearn.gaussian_process import GaussianProcessRegressor
            from sklearn.gaussian_process.kernels import ConstantKernel, Matern
        except ImportError as exc:
            raise ImportError("GP-BO requires scipy and scikit-learn; install with: pip install scipy scikit-learn") from exc
        self._ndtr = ndtr
        self._gp_class = GaussianProcessRegressor
        self._kernel = ConstantKernel(1.0, constant_value_bounds="fixed") * Matern(
            length_scale=np.ones(self.dimension), length_scale_bounds="fixed", nu=2.5)
        self._initial = _lhs(self.rng, self.initial_samples, self.dimension)

    def _ask(self):
        if self.num_asked < self.initial_samples:
            return self._initial[self.num_asked], None
        if not self._observations:
            raise RuntimeError("tell at least one initial observation before requesting GP-BO candidates")
        xs = [entry[0] for entry in self._observations]
        ys = [entry[1] for entry in self._observations]
        model = self._gp_class(kernel=self._kernel, alpha=self.noise,
                               normalize_y=True, optimizer=None)
        model.fit(np.array(xs), np.array(ys))
        if self._pending:
            pending_x = np.array([entry[0] for entry in self._pending])
            fantasy = model.predict(pending_x)
            model.fit(np.vstack((xs, pending_x)), np.concatenate((ys, fantasy)))
        candidates = self.rng.random((self.candidate_pool, self.dimension))
        mean, std = model.predict(candidates, return_std=True)
        improvement = min(ys) - mean
        z = np.divide(improvement, std, out=np.zeros_like(std), where=std > 0)
        ei = improvement * self._ndtr(z) + std * np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
        ei[std <= 0] = 0
        return candidates[int(np.argmax(ei))], None

    def _tell(self, token, x, cost, constraints):
        pass