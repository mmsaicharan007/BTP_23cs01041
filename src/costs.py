"""Edge congestion / latency cost models for routing games."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class CostFunction(Protocol):
    """Protocol for non-decreasing edge latency functions c_e(x)."""

    def __call__(self, load: int) -> float:
        """Return per-agent edge cost when `load` agents use the edge."""
        ...

    def min_cost(self) -> float:
        """Return minimum possible traversal cost c_e(1) for admissible heuristics."""
        ...


@dataclass(frozen=True)
class AffineCost:
    """Linear/affine latency function: c(x) = a * x + b."""

    a: float
    b: float = 0.0

    def __call__(self, load: int) -> float:
        if load <= 0:
            return self.b
        return self.a * load + self.b

    def min_cost(self) -> float:
        return self.a + self.b


@dataclass(frozen=True)
class ConstantCost:
    """Load-independent latency function: c(x) = c."""

    c: float

    def __call__(self, load: int) -> float:
        return self.c

    def min_cost(self) -> float:
        return self.c


@dataclass(frozen=True)
class BPRCost:
    """Bureau of Public Roads latency: c(x) = t0 * (1 + alpha * (x / capacity)^beta)."""

    t0: float = 1.0
    capacity: float = 1.0
    alpha: float = 0.15
    beta: float = 4.0

    def __call__(self, load: int) -> float:
        if load <= 0:
            return self.t0
        return self.t0 * (1.0 + self.alpha * ((load / self.capacity) ** self.beta))

    def min_cost(self) -> float:
        return self(1)


@dataclass(frozen=True)
class SteepBottleneckCost:
    """Base cost plus steep penalty for sharing an edge/cell beyond threshold."""

    base: float = 1.0
    penalty: float = 2.0
    threshold: int = 1

    def __call__(self, load: int) -> float:
        if load <= self.threshold:
            return self.base
        excess = load - self.threshold
        return self.base + self.penalty * (excess ** 2)

    def min_cost(self) -> float:
        return self.base


@dataclass(frozen=True)
class MarginalCostWrapper:
    """Pigouvian / marginal-cost pricing wrapper: c*(x) = c(x) + (x - 1) * (c(x) - c(x - 1)).

    In an atomic congestion game, marginal social cost of adding the x-th agent
    (increasing load from x-1 to x) is:
        x * c(x) - (x - 1) * c(x - 1) = c(x) + (x - 1) * (c(x) - c(x - 1)).
    Minimizing this under best-response aligns selfish incentives with Social Optimum.
    """

    base_fn: CostFunction

    def __call__(self, load: int) -> float:
        if load <= 1:
            return self.base_fn(load)
        c_curr = self.base_fn(load)
        c_prev = self.base_fn(load - 1)
        return c_curr + (load - 1) * (c_curr - c_prev)

    def min_cost(self) -> float:
        return self.base_fn.min_cost()
