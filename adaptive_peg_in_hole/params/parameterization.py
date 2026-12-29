"""Map unit-cube candidates into independent, complete experiment configs.

Construct ``ParameterMapper(config)`` (or a mode-specific subclass), inspect
``names``, ``dimension`` and ``bounds``, and call ``map(u)``. ``bounds`` are
physical bounds, in the same order as names; input bounds are always [0, 1].
Six-axis controller vectors are ordered [x, y, z, rx, ry, rz]. Configured
zero-width bounds are fixed, not optimizer dimensions. All other config keys
are preserved. Input and returned configs do not share mutable state.

The config contains ``parameterization.groups`` (axis indices), ``gains``
(gain -> group -> {bounds, optional scale/log_floor}) and ``parameters``
(name -> {path, bounds, optional scale/log_floor}). Paths contain dictionary
keys and begin at the top-level config. Mapping and group order follow YAML's
insertion order. Global ``gain_scale`` is linear by default; per-entry scale
overrides it. Log scaling with a zero lower bound uses the continuous shifted
log transform log1p(x / log_floor), not an implicit positive lower bound.
"""

from __future__ import annotations

from copy import deepcopy
from math import expm1, isfinite, log1p
from numbers import Real


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def _domain(spec, name, default_scale):
    if not isinstance(spec, dict):
        raise ValueError(f"{name} must be a mapping")
    bounds = spec.get("bounds")
    if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
        raise ValueError(f"{name}.bounds must be [lower, upper]")
    lo, hi = (_number(x, f"{name}.bounds") for x in bounds)
    if lo > hi:
        raise ValueError(f"{name}: lower bound exceeds upper bound")
    scale = spec.get("scale", default_scale)
    if scale not in ("linear", "log"):
        raise ValueError(f"{name}.scale must be linear or log")
    floor = None
    if scale == "log" and lo < 0:
        raise ValueError(f"{name}: log bounds must be nonnegative")
    if scale == "log" and lo != hi:
        if hi <= 0:
            raise ValueError(f"{name}: log bounds must be nonnegative with positive upper bound")
        floor = _number(spec.get("log_floor", hi * 1e-6), f"{name}.log_floor")
        if floor <= 0:
            raise ValueError(f"{name}.log_floor must be positive")
    return lo, hi, scale, floor


def _scaled(value, domain):
    lo, hi, scale, floor = domain
    if value == 0 or lo == hi:
        return lo
    if value == 1:
        return hi
    if scale == "linear":
        return lo + value * (hi - lo)
    lower = log1p(lo / floor)
    return floor * expm1(lower + value * (log1p(hi / floor) - lower))


class ParameterMapper:
    """Compile a paper or extended parameterization from an experiment dict."""

    def __init__(self, config):
        if not isinstance(config, dict):
            raise ValueError("config must be a dictionary")
        self._config = deepcopy(config)
        cfg = self._config.get("parameterization")
        if not isinstance(cfg, dict) or cfg.get("mode") not in ("paper", "extended"):
            raise ValueError("parameterization.mode must be paper or extended")
        self.mode = cfg["mode"]
        controller = self._config.get("controller")
        if not isinstance(controller, dict):
            raise ValueError("controller must be a mapping")
        groups = cfg.get("groups")
        if not isinstance(groups, dict) or not groups:
            raise ValueError("parameterization.groups must be a nonempty mapping")
        used = set()
        for group, indices in groups.items():
            if not isinstance(group, str) or not isinstance(indices, (list, tuple)) or not indices:
                raise ValueError("each group must have a name and a nonempty axis list")
            if any(isinstance(i, bool) or not isinstance(i, int) or i not in range(6) for i in indices):
                raise ValueError(f"{group}: axis indices must be integers from 0 to 5")
            if len(set(indices)) != len(indices) or used.intersection(indices):
                raise ValueError("axis groups must not overlap")
            used.update(indices)
        gains = cfg.get("gains")
        if not isinstance(gains, dict) or set(gains) != {"alpha", "beta", "gamma_alpha", "gamma_beta"}:
            raise ValueError("gains must define alpha, beta, gamma_alpha and gamma_beta")
        self._entries = []
        for gain, by_group in gains.items():
            values = controller.get(gain)
            if not isinstance(values, (list, tuple)) or len(values) != 6:
                raise ValueError(f"controller.{gain} must be a six-vector")
            controller[gain] = [_number(v, f"controller.{gain}") for v in values]
            if not isinstance(by_group, dict) or set(by_group) != set(groups):
                raise ValueError(f"gains.{gain} must define every axis group")
            for group, indices in groups.items():
                domain = _domain(by_group[group], f"{gain}.{group}", cfg.get("gain_scale", "linear"))
                self._entries.append((f"{gain}_{group}", ("controller", gain), tuple(indices), domain))
        parameters = cfg.get("parameters")
        if not isinstance(parameters, dict):
            raise ValueError("parameterization.parameters must be a mapping")
        targets = set()
        for name, spec in parameters.items():
            if not isinstance(name, str) or not isinstance(spec, dict):
                raise ValueError("parameter names and definitions must be mappings")
            path = spec.get("path")
            if not isinstance(path, (list, tuple)) or not path or any(not isinstance(p, str) for p in path):
                raise ValueError(f"{name}.path must be a nonempty list of dictionary keys")
            path = tuple(path)
            if path in targets or path[0] == "parameterization" or path in (("controller", g) for g in gains):
                raise ValueError(f"{name}: duplicate or reserved parameter path")
            targets.add(path)
            parent = self._config
            for key in path[:-1]:
                if key not in parent or not isinstance(parent[key], dict):
                    raise ValueError(f"{name}: path parent does not exist")
                parent = parent[key]
            if path[-1] not in parent:
                raise ValueError(f"{name}: path target does not exist")
            _number(parent[path[-1]], name)
            domain = _domain(spec, name, "linear")
            self._entries.append((name, path, None, domain))
        variable = [entry for entry in self._entries if entry[3][0] != entry[3][1]]
        self.names = tuple(entry[0] for entry in variable)
        if len(set(self.names)) != len(self.names):
            raise ValueError("parameter names must be unique")
        self.bounds = tuple((entry[3][0], entry[3][1]) for entry in variable)
        self.dimension = len(variable)

    def map(self, u):
        """Return a deep-copied full config; reject nonfinite/out-of-cube input."""
        try:
            u = list(u)
        except TypeError as exc:
            raise ValueError("u must be a one-dimensional iterable") from exc
        if len(u) != self.dimension:
            raise ValueError(f"u must have dimension {self.dimension}, got {len(u)}")
        values = [_number(value, f"u[{i}]") for i, value in enumerate(u)]
        if any(value < 0 or value > 1 for value in values):
            raise ValueError("u values must lie in [0, 1]")
        result = deepcopy(self._config)
        coordinates = iter(values)
        for _, path, indices, domain in self._entries:
            value = _scaled(next(coordinates) if domain[0] != domain[1] else 0, domain)
            parent = result
            for key in path[:-1]:
                parent = parent[key]
            if indices is None:
                parent[path[-1]] = value
            else:
                for index in indices:
                    parent[path[-1]][index] = value
        return result


class PaperParameterMapper(ParameterMapper):
    """Paper grouping: translation and rotation share one value each."""

    def __init__(self, config):
        super().__init__(config)
        if self.mode != "paper":
            raise ValueError("PaperParameterMapper requires paper mode")


class ExtendedParameterMapper(ParameterMapper):
    """Extended grouping: lateral, insertion and tilt; yaw remains fixed."""

    def __init__(self, config):
        super().__init__(config)
        if self.mode != "extended":
            raise ValueError("ExtendedParameterMapper requires extended mode")