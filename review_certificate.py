"""Outward-rounded restart-diffusion certificates for unweighted CSR graphs."""

from functools import lru_cache

import numpy as np
from scipy.sparse.csgraph import connected_components

from certificate import component_extrema


U = np.finfo(np.float64).eps / 2


def down(x):
    return np.nextafter(x, -np.inf)


def up(x):
    return np.nextafter(x, np.inf)


def positive_down(x):
    return np.maximum(0., down(x))


def dot_lower(left, right):
    # Inputs are nonnegative. Their products and sums are bounded by 1 in
    # our uses. This also covers gradual underflow in each elementary operation.
    k = left.shape[-1]
    return positive_down(left @ right - 8 * (k + 1) * U)


@lru_cache(maxsize=32)
def moments(a, degree, hops):
    h = np.arange(degree)
    lower = np.zeros((degree, hops + 1))
    upper = np.zeros_like(lower)
    if a == 0.:
        lower[h, h] = 1.
        return lower
    p_lo, p_hi = positive_down(1 - a), up(1 - a)
    first_lo = first_hi = 1.
    for h in range(degree):
        first_lo = positive_down(first_lo * p_lo)
        first_hi = up(first_hi * p_hi)
        length = np.arange(h + 1, hops)
        low_factor = positive_down(positive_down(a * length) / (length - h))
        high_factor = up(up(a * length) / (length - h))
        error = 8 * (hops + 1) * U
        lower[h, h:hops] = positive_down(np.cumprod(np.r_[first_lo, low_factor]) - error)
        upper[h, h:hops] = up(np.cumprod(np.r_[first_hi, high_factor]) + error)
    upper_sum = up(upper[:, :hops].sum(axis=1) + 8 * (hops + 1) * U)
    lower[:, hops] = positive_down(1 - upper_sum)
    return lower


def mixing(a, b, degree):
    r_lo = positive_down(positive_down(b - a) / up(1 - a))
    r_hi = up(up(b - a) / positive_down(1 - a))
    if a == 0.:
        r_lo = r_hi = b
    j = np.arange(degree + 1)
    low = np.zeros((degree + 1, degree + 2))
    high = np.zeros_like(low)
    low[:, 0] = high[:, 0] = 1.
    for h in range(1, degree + 1):
        num, den = j[h:] - h + 1, degree - h + 1
        low[h:, h] = positive_down(positive_down(low[h:, h - 1] * r_lo) * positive_down(num / den))
        high[h:, h] = up(up(high[h:, h - 1] * r_hi) * up(num / den))
    return positive_down(low[:, :-1] - high[:, 1:])


@lru_cache(maxsize=32)
def polynomial(a, b, degree, hops, direct=False):
    if direct:
        # The degree-H original-walk polynomial on [0,b], restricted to [a,b].
        base = mixing(0., b, degree)
        x_lo = positive_down(a / b)
        y_lo = positive_down(1 - up(a / b))
        restricted = base.copy()
        for i in range(1, degree + 1):
            base = positive_down(positive_down(y_lo * base[:-1]) + positive_down(x_lo * base[1:]))
            restricted[degree - i] = base[-1]
        weights = np.zeros((degree + 1, hops + 2))
        weights[:, :degree] = restricted[:, :degree]
        weights[:, -1] = restricted[:, -1]
        return weights
    blend = mixing(a, b, degree)
    weights = np.empty((degree + 1, hops + 2))
    weights[:, :-1] = dot_lower(blend[:, :-1], moments(a, degree, hops))
    weights[:, -1] = blend[:, -1]
    return weights


@lru_cache(maxsize=64)
def point(t, hops):
    return moments(t, 1, hops)


def binomial_rows(p, degree):
    """Entrywise lower bounds for Binomial(n,p), for n up to degree."""
    fail = positive_down(1 - p)
    rows = [np.ones(1)]
    for n in range(1, degree + 1):
        row = np.zeros(n + 1)
        row[:-1] = positive_down(rows[-1] * fail)
        row[1:] = positive_down(row[1:] + positive_down(rows[-1] * p))
        rows.append(row)
    return rows


@lru_cache(maxsize=4)
def full_direct_base(hops):
    return mixing(0., 1., hops)


@lru_cache(maxsize=32)
def full_direct(a, b, hops):
    """Degree-K original-walk polynomial, restricted by a positive transform."""
    left, right = binomial_rows(a, hops), binomial_rows(b, hops)
    restriction = np.stack([np.convolve(left[hops - j], right[j]) for j in range(hops + 1)])
    restriction = positive_down(restriction - 8 * (hops + 1) * U)
    weights = np.zeros((hops + 1, hops + 2))
    weights[:, :-1] = dot_lower(restriction, full_direct_base(hops))
    return weights


class RoundedHistory:
    """Inputs are binary64 scores and a simple unweighted graph with no empty rows."""

    def __init__(self, adjacency, scores, nodes, hops, orders, *, grouped=True):
        if (not adjacency.has_canonical_format or np.any(adjacency.data != 1.)
                or not np.all((scores >= 0) & (scores <= 1))):
            raise ValueError("Expected a simple unweighted CSR graph and finite scores in [0,1]")
        if not 1 <= min(orders) <= max(orders) <= 64 or not max(orders) < hops <= 1024:
            raise ValueError("The rounded kernels require 1 <= H <= 64 and H < K <= 1024")
        self.hops = hops
        degree = np.diff(adjacency.indptr)
        if degree.min() <= 0 or (degree.max() + 2) * U >= .01:
            raise ValueError("Row degrees violate the walk arithmetic assumptions")
        # One sequential nonnegative sparse row sum and a division per walk.
        # Clipping is nonexpansive against an exact average in [0,1].
        self.walk_error = 8 * hops * (int(degree.max()) + 2) * U
        self.walks = np.empty((len(nodes), scores.shape[1], hops), dtype=np.float64)
        count, component = connected_components(adjacency, directed=True, connection="weak")
        self.component = component[nodes]
        self.low, self.high, self.pair_floor = {}, {}, {}
        if grouped:
            permutation = np.argsort(component, kind="stable")
            starts = np.r_[0, np.cumsum(np.bincount(component, minlength=count))[:-1]]
            degrees = degree.astype(np.float64)
        for k in range(hops + 1):
            if k < hops:
                self.walks[:, :, k] = scores[nodes]
            if k in orders or k >= hops - 1:
                if grouped:
                    ordered = scores[permutation]
                    self.low[k] = np.minimum.reduceat(ordered, starts, axis=0)
                    self.high[k] = np.maximum.reduceat(ordered, starts, axis=0)
                    difference = np.empty_like(ordered)
                    pair_floor = np.empty((count, scores.shape[1], scores.shape[1]))
                    for c in range(scores.shape[1]):
                        np.subtract(ordered[:, c, None], ordered, out=difference)
                        pair_floor[:, c] = np.minimum.reduceat(difference, starts, axis=0)
                    self.pair_floor[k] = pair_floor
                else:
                    self.low[k], self.high[k] = component_extrema(scores, component, count)
                    self.pair_floor[k] = np.stack([
                        component_extrema(scores[:, c, None] - scores, component, count)[0]
                        for c in range(scores.shape[1])
                    ], axis=1)
            if k < hops:
                if grouped:
                    scores = adjacency @ scores
                    np.divide(scores, degrees[:, None], out=scores)
                    np.clip(scores, 0., 1., out=scores)
                else:
                    scores = np.clip((adjacency @ scores) / degree[:, None], 0., 1.)
        self.pad = 2 * self.walk_error + 32 * (hops + 4) * U

    def bounds(self, ids, labels, weights, degree=None, separate=False, point_test=False):
        k = self.hops
        rows = np.arange(len(ids))
        base = self.walks[ids] @ weights[:, :k].T
        diff = base[rows, labels, None, :] - base
        lower = diff + (weights[:, :k].sum(axis=1) - 1)
        upper = diff - (weights[:, :k].sum(axis=1) - 1) if point_test else None
        for index, hop in ((k, k), (k + 1, degree)):
            if hop is None:
                continue
            component = self.component[ids]
            if separate:
                floor = self.low[hop][component, labels, None] - self.high[hop][component]
            else:
                floor = self.pair_floor[hop][component, labels]
            lower += (1 + floor[:, :, None]) * weights[:, index]
            if point_test:
                ceiling = -self.pair_floor[hop][component, :, labels]
                upper -= (1 - ceiling[:, :, None]) * weights[:, index]
        lower = down(lower - self.pad)
        lower[rows, labels] = np.inf
        if point_test:
            upper = up(upper + self.pad)
            upper[rows, labels] = np.inf
            return lower.min(axis=(1, 2)), upper.min(axis=(1, 2))
        return lower.min(axis=(1, 2))

    def labels(self, t):
        coeff = point(t, self.hops)[0, :-1]
        return (self.walks @ coeff).argmax(axis=1)

    def test_point(self, ids, labels, t):
        return self.bounds(ids, labels, point(t, self.hops), point_test=True)

    def box(self, ids, labels, a, b, degree, method):
        if method == "signed":
            return self.signed(ids, labels, a, b)
        if method == "interval":
            return self.interval_horner(ids, labels, a, b)
        if method == "direct-full":
            return self.bounds(ids, labels, full_direct(a, b, self.hops))
        weights = polynomial(a, b, degree, self.hops, direct=method == "direct")
        return self.bounds(ids, labels, weights, degree, separate=method == "separate")

    def interval_horner(self, ids, labels, a, b):
        """Interval evaluation of the component-capped original walk polynomial."""
        rows = np.arange(len(ids))
        walks = self.walks[ids]
        margins = walks[rows, labels, None, :] - walks
        tail = self.pair_floor[self.hops - 1][self.component[ids], labels]
        lower = tail - margins[:, :, -2]
        for k in range(self.hops - 2, 0, -1):
            lower = margins[:, :, k] - margins[:, :, k - 1] + np.minimum(a * lower, b * lower)
        lower = margins[:, :, 0] + np.minimum(a * lower, b * lower)
        guard = 8 * self.walk_error / (1 - b) + 256 * (self.hops + 1) ** 2 * U
        lower = down(lower - guard)
        lower[rows, labels] = np.inf
        return lower.min(axis=1)

    def signed(self, ids, labels, a, b):
        if len(ids) > 128:
            return np.concatenate([
                self.signed(ids[i:i + 128], labels[i:i + 128], a, b)
                for i in range(0, len(ids), 128)
            ])
        rows = np.arange(len(ids))
        walks = self.walks[ids]
        path = walks[rows, labels, None, :] - walks
        increments = np.diff(path, axis=-1)
        a_power = np.cumprod(np.full(self.hops - 1, a))
        b_power = np.cumprod(np.full(self.hops - 1, b))
        lower = path[:, :, 0] + np.minimum(increments * a_power, increments * b_power).sum(axis=2)
        tail = self.pair_floor[self.hops - 1][self.component[ids], labels] - path[:, :, -1]
        lower += b_power[-1] * np.minimum(0., tail)
        guard = 8 * self.walk_error / (1 - b) + 64 * (self.hops + 1) ** 2 * U
        lower = down(lower - guard)
        lower[rows, labels] = np.inf
        return lower.min(axis=1)
