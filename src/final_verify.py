"""Independent exact identities and adversarial cases for the proof review."""

from fractions import Fraction as F
from itertools import product
from math import comb, prod
from random import Random

from check_certificate import classify, evaluate, interpolate
from followup_polynomial import bernstein_weights
from review_certificate import full_direct, moments
from verification import path_for_numerator, poly_mult


def matrix_walk(P, vector):
    return [sum(x * y for x, y in zip(row, vector)) for row in P]


def solve_policy(P, source, strengths):
    matrix = [[F(i == j) - t * x for j, x in enumerate(row)] + [(1 - t) * source[i]]
              for i, (row, t) in enumerate(zip(P, strengths))]
    for i, row in enumerate(matrix):
        pivot = row[i]
        matrix[i] = row = [x / pivot for x in row]
        for j, other in enumerate(matrix):
            if j != i:
                matrix[j] = [x - other[i] * y for x, y in zip(other, row)]
    return [row[-1] for row in matrix]


def solve_restart(P, source, t):
    return solve_policy(P, source, [t] * len(P))


def paths():
    count = 0
    for n in range(1, 9):
        roots = [F(j, n + 1) for j in range(1, n)]
        p = [F(1)]
        for t in roots:
            p = poly_mult(p, [-t, F(1)])
        adjacency, scores = path_for_numerator(p)
        P = [[F(int(x), int(sum(row))) for x in row] for row in adjacency]
        d = [row[0] - row[1] for row in scores]
        recovered = interpolate(P, d, 0)
        assert recovered == [x * recovered[-1] for x in p]
        assert all(solve_restart(P, d, t)[0] == 0 for t in roots)
        witness = max((F(j, 2 * (n + 1)) for j in range(1, 2 * n, 2)),
                      key=lambda t: abs(solve_restart(P, d, t)[0]))
        sign = -1 if solve_restart(P, d, witness)[0] > 0 else 1
        epsilon = abs(solve_restart(P, d, witness)[0]) / 4
        altered = [epsilon + sign * value / 2 for value in d]
        assert max(map(abs, altered)) <= 1
        assert all(solve_restart(P, altered, t)[0] == epsilon for t in roots)
        assert solve_restart(P, altered, witness)[0] < 0
        count += 1
    for multiplicities in product(range(3), repeat=4):
        points = [F(1, 5), F(2, 5), F(3, 5), F(4, 5)]
        a, b = points[0], points[-1]
        for sign in (-1, 1):
            p = [F(sign)]
            for t, multiplicity in zip(points, multiplicities):
                for _ in range(multiplicity):
                    p = poly_mult(p, [-t, F(1)])
            probes = points + [(x + y) / 2 for x, y in zip(points, points[1:])]
            minimum = min(evaluate(p, t) for t in probes)
            verdict = "negative" if minimum < 0 else "tie" if minimum == 0 else "invariant"
            assert classify(p, a, b) == verdict
            count += 1
    assert classify([], F(0), F(1, 2)) == "tie"
    return count


def direct_monomial(j, h, degree, a, b):
    return sum(F(comb(h, i) * comb(j, i), comb(degree, i)) * a ** (h - i)
               * (b - a) ** i for i in range(min(j, h) + 1))


def coefficient_checks():
    comparisons = 0
    for H in range(2, 31):
        for j in range(H + 1):
            for h in range(H + 1):
                without = F(comb(j, h), comb(H, h))
                replacement = F(j, H) ** h
                collision = 1 - F(prod(range(H - h + 1, H + 1)), H ** h)
                assert 0 <= replacement - without <= collision <= F(comb(h, 2), H)
                comparisons += 1
    boxes = [(0., .75), (.25, .9375), (.875, 1 - 2. ** -53),
             (float.fromhex("0x0.0000000000001p-1022"), .25)]
    for a, b in boxes:
        for degree in (2, 8, 24):
            weights = full_direct(a, b, degree)
            for j in range(degree + 1):
                mono = [direct_monomial(j, h, degree, F(a), F(b)) for h in range(degree + 1)]
                coefficients = [x - y for x, y in zip(mono, mono[1:])] + [mono[-1]]
                assert sum(coefficients) == 1
                for x, y in zip(weights[j, :-1], coefficients):
                    assert 0 <= F(float(x)) <= y
                    comparisons += 1
        rounded = moments(a, 8, 16)
        for h, row in enumerate(rounded):
            exact = [F(0)] * h + [comb(k, h) * (1 - F(a)) ** (h + 1) * F(a) ** (k - h)
                                  for k in range(h, 16)]
            exact.append(1 - sum(exact))
            assert all(0 <= F(float(x)) <= y for x, y in zip(row, exact))
            comparisons += len(row)
    return comparisons


def graph_checks():
    rng = Random(51203)
    count = 0
    for _ in range(96):
        n, H, K = rng.randrange(2, 7), rng.randrange(2, 6), rng.randrange(8, 15)
        a = F(rng.randrange(0, 5), 8)
        b = a + F(rng.randrange(1, 8 - int(8 * a)), 8)
        r = (b - a) / (1 - a)
        P = []
        for _ in range(n):
            row = [rng.randrange(1, 6) for _ in range(n)]
            P.append([F(x, sum(row)) for x in row])
        d = [F(rng.randrange(-8, 9), 8) for _ in P]
        basis = [[F(i == j) for i in range(n)] for j in range(n)]
        Q = list(map(list, zip(*(solve_restart(P, matrix_walk(P, e), a) for e in basis))))
        assert all(sum(row) == 1 and min(row) >= 0 for row in Q)
        W = [solve_restart(P, d, a)]
        V = [d]
        for h in range(H):
            W.append(matrix_walk(Q, W[-1]))
        for k in range(K):
            V.append(matrix_walk(P, V[-1]))
        lo = [min(v) for v in V]
        hi = [max(v) for v in V]
        mixed_low, mixed_high, tails = [], [], []
        for h in range(H + 1):
            probabilities = [comb(k, h) * (1 - a) ** (h + 1) * a ** (k - h)
                             for k in range(h, K)]
            partial = sum(weight * V[k][0] for k, weight in enumerate(probabilities, h))
            tail = 1 - sum(probabilities)
            tails.append(tail)
            mixed_low.append(partial + tail * lo[K])
            mixed_high.append(partial + tail * hi[K])
            assert mixed_low[-1] <= W[h][0] <= mixed_high[-1]
        lower = []
        strict = a > 0 and (lo[K] > lo[H] or any(v[0] > lo[H] for v in V[H:K]))
        for j in range(H + 1):
            s = [r ** h * F(comb(j, h), comb(H, h)) for h in range(H + 1)] + [F(0)]
            coefficients = [x - y for x, y in zip(s, s[1:])]
            low = sum(w * x for w, x in zip(coefficients[:-1], mixed_low)) + coefficients[-1] * lo[H]
            high = sum(w * x for w, x in zip(coefficients[:-1], mixed_high)) + coefficients[-1] * hi[H]
            lower.append(low)
            assert sum(w * x for w, x in zip(coefficients[:-1], tails)) <= b ** K
            assert high - low <= b ** K * (hi[K] - lo[K]) + coefficients[-1] * (hi[H] - lo[H])
            assert low >= sum(w * x for w, x in zip(coefficients, mixed_low)) - r ** H * (hi[H] - lo[H])
            original = [direct_monomial(j, h, H, a, b) for h in range(H + 1)]
            direct = sum(V[h][0] * (original[h] - original[h + 1]) for h in range(H)) + original[-1] * lo[H]
            assert low >= direct and (not strict or low > direct)
        error = (hi[0] - lo[0]) * (r ** 2 / (H * (1 - r) ** 3) + r ** H + b ** K)
        for j in range(H + 1):
            x = F(j, H)
            t = a + (b - a) * x
            truth = solve_restart(P, d, t)[0]
            assert truth == solve_restart(Q, W[0], r * x)[0]
            enclosure = sum(v * comb(H, i) * x ** i * (1 - x) ** (H - i) for i, v in enumerate(lower))
            assert enclosure <= truth
            assert lower[j] >= truth - error
            count += 1
    return count


def comparison_checks():
    rng = Random(13309)
    counts = {"signed": 0, "lifting": 0, "polynomial": 0}
    a, b = F(1, 4), F(15, 16)
    grid = [a + (b - a) * F(j, 8) for j in range(9)]
    for _ in range(32):
        P = []
        for _ in range(4):
            row = [rng.randrange(1, 6) for _ in range(4)]
            P.append([F(x, sum(row)) for x in row])
        d = [F(rng.randrange(-8, 9), 8) for _ in P]
        V = [d]
        for _ in range(7):
            V.append(matrix_walk(P, V[-1]))
        capped = [v[0] for v in V[:-1]] + [min(V[-1])]
        increments = [y - x for x, y in zip(capped, capped[1:])]
        pos = next(((h, c) for h, c in enumerate(increments, 1) if c > 0), None)
        neg = next(((h, c) for h, c in enumerate(increments, 1) if c < 0), None)
        if pos and neg:
            middle = (a + b) / 2
            i, p = pos
            j, s = neg
            gap = min(p * (middle ** i - a ** i), -s * (b ** j - middle ** j))
            lower = capped[0] + sum(min(c * a ** h, c * b ** h) for h, c in enumerate(increments, 1))
            assert all(solve_restart(P, d, t)[0] >= lower + gap for t in grid)
            counts["signed"] += 1
        for candidate in product((a, b), repeat=len(d)):
            lifted = solve_policy(P, d, candidate)
            slopes = [x - y for x, y in zip(matrix_walk(P, lifted), d)]
            if all(t == (a if slope >= 0 else b) or slope == 0 for t, slope in zip(candidate, slopes)):
                break
        else:
            raise AssertionError("No minimizing policy found")
        pos = next((j for j, s in enumerate(slopes) if s > 0), None)
        neg = next((j for j, s in enumerate(slopes) if s < 0), None)
        if pos is not None and neg is not None:
            gap = (b - a) * a * min(P[0][pos] * slopes[pos], -P[0][neg] * slopes[neg])
            assert all(solve_restart(P, d, t)[0] - lifted[0] >= gap for t in grid)
            counts["lifting"] += 1
        gamma = [F(rng.randrange(-8, 9), 16) for _ in V]
        W = bernstein_weights([float(c) for c in gamma], a, b)
        degree = len(gamma) - 1
        for j in range(degree + 1):
            exact = [c * direct_monomial(j, k, degree, a, b) for k, c in enumerate(gamma)]
            assert list(W[j]) == [float(c) for c in exact]
        counts["polynomial"] += 1
    return counts


if __name__ == "__main__":
    print(f"Path and tie cases: {paths()}")
    print(f"Collision and coefficient comparisons: {coefficient_checks()}")
    print(f"Independent rational graph evaluations: {graph_checks()}")
    print(f"Independent comparison and extension checks: {comparison_checks()}")
