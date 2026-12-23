"""Continuous-box decision certificates for finite-state restart diffusion."""

from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.sparse.csgraph import connected_components


@lru_cache(maxsize=8192)
def point_weights(t, hops):
    weights = np.empty(hops + 1)
    power = 1.0
    for index in range(hops):
        weights[index] = (1.0 - t) * power
        power *= t
    weights[-1] = power
    return weights


@lru_cache(maxsize=8192)
def bernstein_weights(a, b, degree, hops, tail_coefficient=False):
    """Positive walk weights for each coefficient of the rebased finite model."""
    ratio = (b - a) / (1.0 - a)
    moments = np.zeros((degree + 1, hops + 1))
    tails = np.empty(degree + 1)
    probability = 1.0 - a
    for order in range(degree + 1):
        mass = probability
        for length in range(order, hops):
            moments[order, length] = mass
            mass *= a * (length + 1) / (length + 1 - order)
        tails[order] = max(0., 1.0 - moments[order, :hops].sum())
        moments[order, hops] = tails[order]
        probability *= 1.0 - a

    mixing = np.zeros((degree + 1, degree + 1))
    for j in range(degree + 1):
        survive = [1.0]
        for h in range(1, j + 1):
            survive.append(survive[-1] * ratio * (j - h + 1) / (degree - h + 1))
        mixing[j, :j + 1] = -np.diff([*survive, 0.])
    if tail_coefficient:
        mixing, moments, tails = mixing[:, :-1], moments[:-1], tails[:-1]
    return mixing @ moments, mixing @ tails, ratio ** degree


def select_degree(a, b):
    ratio = (b - a) / (1 - a)
    for degree in (6, 12, 24):
        if ratio ** degree <= .005:
            return degree
    return 48


def component_extrema(scores, components, count):
    low = np.full((count, scores.shape[1]), np.inf)
    high = -low.copy()
    np.minimum.at(low, components, scores)
    np.maximum.at(high, components, scores)
    return low, high


@dataclass
class WalkHistory:
    walks: np.ndarray
    low: dict
    high: dict
    hops: int
    guard: float

    @classmethod
    def from_graph(cls, adjacency, initial, audit_nodes, hops=256, degrees=(2, 4, 6)):
        """Use row-normalized adjacency and cache only audited node histories."""
        count, components = connected_components(adjacency, directed=True, connection="weak")
        effective_degree = np.asarray(adjacency.sum(axis=1)).ravel()
        if np.min(effective_degree) <= 0. or np.min(initial) < 0. or np.max(initial) > 1.:
            raise ValueError("The graph needs positive row sums and initial scores in [0, 1]")
        if np.max(degrees) >= hops:
            raise ValueError("The Bernstein degree must be below the walk cutoff")
        scores = initial.astype(np.float64)
        walks = np.empty((len(audit_nodes), initial.shape[1], hops + 1), dtype=np.float64)
        low, high = {}, {}
        for k in range(hops + 1):
            if k in (0, hops, *degrees):
                small, large = component_extrema(scores, components, count)
                low[k], high[k] = small[components[audit_nodes]], large[components[audit_nodes]]
            walks[:, :, k] = scores[audit_nodes]
            if k < hops:
                scores = (adjacency @ scores) / effective_degree[:, None]
        degree_count = np.diff(adjacency.indptr).max()
        guard = max(2e-10, 16 * (hops + 1) * (degree_count + 16) * np.finfo(float).eps)
        return cls(walks, low, high, hops, guard)

    def point_interval(self, ids, t):
        coef = point_weights(float(t), self.hops)
        scores = self.walks[ids] @ coef
        terminal = self.walks[ids, :, -1]
        lo = scores + coef[-1] * (self.low[self.hops][ids] - terminal) - self.guard
        hi = scores + coef[-1] * (self.high[self.hops][ids] - terminal) + self.guard
        return scores, lo, hi

    def bernstein_box(self, ids, labels, a, b, degree, tail_coefficient=False):
        weights, missing, rest = bernstein_weights(a, b, degree, self.hops, tail_coefficient)
        base = self.walks[ids] @ weights.T
        terminal = self.walks[ids, :, -1]
        lo = base + (self.low[self.hops][ids] - terminal)[:, :, None] * missing
        hi = base + (self.high[self.hops][ids] - terminal)[:, :, None] * missing
        if tail_coefficient:
            lo[:, :, -1] += rest * self.low[degree][ids]
            hi[:, :, -1] += rest * self.high[degree][ids]
            lo -= self.guard
            hi += self.guard
        else:
            spread = self.high[degree][ids] - self.low[degree][ids]
            lo -= (rest * spread + self.guard)[:, :, None]
            hi += (rest * spread + self.guard)[:, :, None]
        margins = lo[np.arange(len(ids)), labels, None, :] - hi
        margins[np.arange(len(ids)), labels, :] = np.inf
        return margins.min(axis=(1, 2))

    def lipschitz_box(self, ids, labels, a, b, point):
        _, lo, hi = point
        # Integrate |F'(t)| <= spread / (1-t) to each endpoint.
        m = (a + b) / 2
        log_radius = max(np.log1p((m - a) / (1 - m)), np.log1p((b - m) / (1 - b)))
        radius = (self.high[0][ids] - self.low[0][ids]) * log_radius
        margins = (lo - radius)[np.arange(len(ids)), labels, None] - (hi + radius)
        margins[np.arange(len(ids)), labels] = np.inf
        return margins.min(axis=1)

    def signed_walk_box(self, ids, labels, a, b):
        if len(ids) > 192:
            return np.concatenate([self.signed_walk_box(ids[start:start + 192], labels[start:start + 192], a, b)
                                   for start in range(0, len(ids), 192)])
        walks = self.walks[ids]
        path = walks[np.arange(len(ids)), labels, None, :] - walks
        increments = np.diff(path, axis=-1)
        a_power, b_power = a ** np.arange(1, self.hops + 1), b ** np.arange(1, self.hops + 1)
        minima = path[:, :, 0] + np.where(increments >= 0., increments * a_power, increments * b_power).sum(axis=2)
        low = self.low[self.hops][ids]
        high = self.high[self.hops][ids]
        tail_lower = low[np.arange(len(ids)), labels, None] - high - path[:, :, -1]
        minima += b_power[-1] * np.minimum(0., tail_lower) - 4 * self.guard / (1 - b)
        minima[np.arange(len(ids)), labels] = np.inf
        return minima.min(axis=1)


def strict_competitor(lo, hi, labels):
    return np.max(lo, axis=1) > hi[np.arange(len(labels)), labels]


def grid_witness(history, reference, interval, points=65):
    """Return the first certified disagreement, with NaN when none is sampled."""
    a, b = interval
    t_values = np.linspace(a, b, points)
    coef = np.stack([point_weights(float(t), history.hops) for t in t_values], axis=-1)
    earliest = np.full(len(reference), np.nan)
    for offset in range(0, len(reference), 256):
        ids = np.arange(offset, min(len(reference), offset + 256))
        terminal = history.walks[ids, :, -1]
        values = history.walks[ids] @ coef
        lo = values + (history.low[history.hops][ids] - terminal)[:, :, None] * coef[-1] - history.guard
        hi = values + (history.high[history.hops][ids] - terminal)[:, :, None] * coef[-1] + history.guard
        changed = np.max(lo, axis=1) > hi[np.arange(len(ids)), reference[ids], :]
        found = changed.any(axis=-1)
        earliest[ids[found]] = t_values[np.argmax(changed, axis=-1)[found]]
    return earliest


def certify(history, reference, interval, method, max_depth, degree=6, check_dominance=False):
    """Refine only boxes still unproved for each node and retain point witnesses."""
    count = len(reference)
    all_ids = np.arange(count)
    witness = np.full(count, np.nan)
    for t in interval:
        _, lo, hi = history.point_interval(all_ids, t)
        changed = strict_competitor(lo, hi, reference)
        witness[changed] = t

    pending = [(float(interval[0]), float(interval[1]), all_ids)]
    visits = 0
    records = []
    for depth in range(max_depth + 1):
        next_boxes = []
        for a, b, candidates in pending:
            ids = candidates[np.isnan(witness[candidates])]
            if not len(ids):
                continue
            visits += len(ids)
            midpoint = (a + b) / 2
            if method == "lipschitz":
                point = history.point_interval(ids, midpoint)
                margin = history.lipschitz_box(ids, reference[ids], a, b, point)
            elif method == "signed_walk" or (method == "hybrid" and depth == 0):
                margin = history.signed_walk_box(ids, reference[ids], a, b)
            elif method in ("bernstein", "adaptive", "hybrid", "fixed_tail", "adaptive_tail"):
                order = degree if method in ("bernstein", "fixed_tail") else select_degree(a, b)
                revised_tail = method in ("fixed_tail", "adaptive_tail")
                margin = history.bernstein_box(ids, reference[ids], a, b, order, tail_coefficient=revised_tail)
                if check_dominance and revised_tail:
                    original_margin = history.bernstein_box(ids, reference[ids], a, b, order)
                    if np.any(margin + history.guard < original_margin):
                        raise RuntimeError("Tail-coefficient bound violated box-level dominance")
            else:
                raise ValueError(f"Unknown interval certificate {method}")
            unclear = margin <= 0
            remaining = ids[unclear]
            if len(remaining):
                if method == "lipschitz":
                    _, lo, hi = point
                    lo, hi = lo[unclear], hi[unclear]
                else:
                    _, lo, hi = history.point_interval(remaining, midpoint)
                changed = strict_competitor(lo, hi, reference[remaining])
                witness[remaining[changed]] = midpoint
                remaining = remaining[~changed]
                if len(remaining):
                    next_boxes.extend([(a, midpoint, remaining), (midpoint, b, remaining)])

        unresolved = np.zeros(count, dtype=bool)
        for _, _, remaining in next_boxes:
            unresolved[remaining] = True
        unstable = np.isfinite(witness)
        status = np.where(unstable, -1, np.where(unresolved, 0, 1))
        records.append((status, witness.copy(), visits))
        pending = next_boxes
    return records
