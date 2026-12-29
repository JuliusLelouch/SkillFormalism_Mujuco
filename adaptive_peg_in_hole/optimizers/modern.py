"""Optional modern optimizers.

Nevergrad minimizes cost and ignores constraints. TuRBO and SCBO deliberately
raise NotImplementedError: a generic Bayesian optimizer is not TuRBO/SCBO.

A future BoTorch implementation requires compatible PyTorch, BoTorch, and
GPyTorch installations (for example, ``python -m pip install torch botorch``;
consult PyTorch's installation instructions for a suitable platform build).
Installing these dependencies alone does not implement or enable the placeholders.
See https://botorch.org/docs/tutorials/turbo_1/ and
https://botorch.org/docs/tutorials/scalable_constrained_bo/ for the algorithms.
"""
import numpy as np

from .base import Optimizer


class NevergradOptimizer(Optimizer):
    """Nevergrad ask/tell adapter with bounded array parametrization.

    algorithm is a Nevergrad registry name, e.g. NGOpt or TwoPointsDE.
    num_workers controls Nevergrad's concurrency configuration; callers must
    respect that setting when issuing outstanding asks.
    """
    def __init__(self, dimension, budget=75, seed=None, algorithm="NGOpt", num_workers=1):
        super().__init__(dimension, budget, seed)
        from .baselines import _positive_int
        self.num_workers = _positive_int("num_workers", num_workers)
        try:
            import nevergrad as ng
        except ImportError as exc:
            raise ImportError("Nevergrad is optional; install it with: pip install nevergrad") from exc
        try:
            optimizer_class = ng.optimizers.registry[algorithm]
        except KeyError as exc:
            raise ValueError(f"unknown Nevergrad algorithm: {algorithm!r}") from exc
        parametrization = ng.p.Array(init=np.full(self.dimension, 0.5)).set_bounds(0.0, 1.0)
        parametrization.random_state.seed(int(self.rng.integers(1, 2**31 - 1)))
        self._optimizer = optimizer_class(parametrization=parametrization,
                                          budget=self.budget, num_workers=self.num_workers)

    def _ask(self):
        if self.num_pending >= self.num_workers:
            raise RuntimeError("tell an outstanding candidate before exceeding num_workers")
        candidate = self._optimizer.ask()
        return candidate.value, candidate

    def _tell(self, token, x, cost, constraints):
        self._optimizer.tell(token, cost)


class TuRBOOptimizer(Optimizer):
    """Unavailable placeholder; not a TuRBO implementation.

    A real implementation must fit noisy GPs, adapt and restart a trust region,
    and sample candidates within it; installing BoTorch does not enable this.
    """
    def __init__(self, dimension, budget=75, seed=None, **kwargs):
        raise NotImplementedError(
            "TuRBO is not implemented; installing torch and botorch will not "
            "enable it. GPBOOptimizer is an unconstrained baseline, not TuRBO."
        )

    def _ask(self):
        raise NotImplementedError

    def _tell(self, token, x, cost, constraints):
        raise NotImplementedError


class SCBOOptimizer(Optimizer):
    """Unavailable placeholder; not an SCBO implementation.

    A real implementation additionally needs constraint GPs and constrained
    posterior selection; installing BoTorch does not enable this.
    """
    def __init__(self, dimension, budget=75, seed=None, **kwargs):
        raise NotImplementedError(
            "SCBO is not implemented; installing torch and botorch will not "
            "enable it. No provided optimizer models constraints."
        )

    def _ask(self):
        raise NotImplementedError

    def _tell(self, token, x, cost, constraints):
        raise NotImplementedError