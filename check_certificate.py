"""Check small restart-diffusion claims with exact rational arithmetic."""

import argparse
from fractions import Fraction
import json
from pathlib import Path


def evaluate(poly, t):
    result = Fraction(0)
    for term in reversed(poly):
        result = result * t + term
    return result


def divide(dividend, divisor):
    rest = dividend.copy()
    quotient = [Fraction(0)] * max(0, len(rest) - len(divisor) + 1)
    while rest and len(rest) >= len(divisor):
        offset = len(rest) - len(divisor)
        scale = rest[-1] / divisor[-1]
        quotient[offset] = scale
        for i, term in enumerate(divisor):
            rest[offset + i] -= scale * term
        while rest and not rest[-1]:
            rest.pop()
    return quotient, rest


def derivative(poly):
    return [i * x for i, x in enumerate(poly) if i]


def gcd(first, second):
    while second:
        first, second = second, divide(first, second)[1]
    return [x / first[-1] for x in first]


def sturm_count(poly, a, b):
    if len(poly) <= 1:
        return 0
    chain = [poly, derivative(poly)]
    while chain[-1]:
        remainder = divide(chain[-2], chain[-1])[1]
        if remainder:
            scale = abs(remainder[-1])
            remainder = [-x / scale for x in remainder]
        chain.append(remainder)

    def variations(t):
        signs = [y > 0 for term in chain if (y := evaluate(term, t))]
        return sum(x != y for x, y in zip(signs, signs[1:]))

    return variations(a) - variations(b)


def classify(poly, a, b):
    if not poly:
        return "tie"
    if a == b:
        value = evaluate(poly, a)
        return "invariant" if value > 0 else "negative" if value < 0 else "tie"
    ends = [evaluate(poly, t) for t in (a, b)]
    for index, t in enumerate((a, b)):
        while not evaluate(poly, t):
            poly, _ = divide(poly, [-t, Fraction(1)])
            # The factor t-current has negative sign on the interior
            # when divided out at the right endpoint only.
            if index:
                poly = [-x for x in poly]
    if evaluate(poly, a) < 0:
        return "negative"
    repeated = gcd(poly, derivative(poly))
    squarefree, _ = divide(poly, repeated)
    any_tie = 0 in ends or sturm_count(squarefree, a, b) > 0
    odd = True
    while len(squarefree) > 1:
        common = gcd(squarefree, repeated)
        factor, _ = divide(squarefree, common)
        if odd and sturm_count(factor, a, b) > 0:
            return "negative"
        repeated, _ = divide(repeated, common)
        squarefree = common
        odd = not odd
    return "tie" if any_tie else "invariant"


def numerator_value(transition, score, node, t):
    n = len(score)
    matrix = [[(i == j) - t * p for j, p in enumerate(row)] + [score[i]]
              for i, row in enumerate(transition)]
    determinant = Fraction(1)
    for i in range(n):
        pivot = next(j for j in range(i, n) if matrix[j][i])
        if pivot != i:
            matrix[i], matrix[pivot] = matrix[pivot], matrix[i]
            determinant = -determinant
        determinant *= matrix[i][i]
        for j in range(i + 1, n):
            scale = matrix[j][i] / matrix[i][i]
            for k in range(i + 1, n + 1):
                matrix[j][k] -= scale * matrix[i][k]
    solution = [Fraction(0)] * n
    for i in reversed(range(node, n)):
        residual = matrix[i][-1] - sum(matrix[i][j] * solution[j] for j in range(i + 1, n))
        solution[i] = residual / matrix[i][i]
    return determinant * solution[node]


def interpolate(transition, score, node):
    n = len(score)
    polynomial, basis = [Fraction(0)] * n, [Fraction(1)]
    for i in range(n):
        t = Fraction(i, n)
        coefficient = (numerator_value(transition, score, node, t)
                       - evaluate(polynomial, t)) / evaluate(basis, t)
        for j, x in enumerate(basis):
            polynomial[j] += coefficient * x
        updated = [-t * x for x in basis] + [Fraction(0)]
        for j, x in enumerate(basis):
            updated[j + 1] += x
        basis = updated
    while polynomial and not polynomial[-1]:
        polynomial.pop()
    return polynomial


def verify(data):
    scores = [list(map(Fraction, row)) for row in data["scores"]]
    n = len(scores)
    neighbors = data["neighbors"]
    if n < 1 or len(neighbors) != n or any(len(row) != len(scores[0]) for row in scores):
        raise ValueError("Inconsistent graph and score dimensions")
    if len(scores[0]) < 2 or any(not 0 <= p <= 1 for row in scores for p in row):
        raise ValueError("Use at least two scores per node in [0,1]")
    transition = []
    for row in neighbors:
        indices = set(row)
        if not indices or len(indices) != len(row) or not all(0 <= j < n for j in indices):
            raise ValueError("Use distinct valid neighbors and nonempty rows")
        transition.append([Fraction(int(j in indices), len(indices)) for j in range(n)])
    for claim in data["claims"]:
        node, c = claim["node"], claim["class"]
        a, b = map(Fraction, claim["interval"])
        if not (0 <= node < n and 0 <= c < len(scores[0]) and 0 <= a <= b < 1):
            raise ValueError("Invalid query")
        outcomes = []
        for d in range(len(scores[0])):
            if d == c:
                continue
            margin = [row[c] - row[d] for row in scores]
            polynomial = interpolate(transition, margin, node)
            outcomes.append(classify(polynomial, a, b))
        outcome = "negative" if "negative" in outcomes else "tie" if "tie" in outcomes else "invariant"
        if outcome != claim["result"]:
            raise ValueError(f"Claim {claim} disagrees with {outcome}")
        print(node, c, str(a), str(b), outcome)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("certificate", type=Path, help="JSON graph, exact scores, and interval or point claims")
    verify(json.loads(parser.parse_args().certificate.read_text(encoding="utf-8")))
