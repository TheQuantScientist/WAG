"""Independent parametric PRISM baseline on small graph margin queries."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path
import os
import re
import subprocess
from time import perf_counter

from review_experiments import BAND, ORDERS, T0, evaluate, write_csv
from review_certificate import RoundedHistory
from verification import csr_matrix, exact_diffusion, np, path_for_numerator


def model(adjacency, score):
    n = len(score)
    rows = ["dtmc", "const double t;", "module restart", f"  s : [0..{n + 1}] init 0;"]
    for i, p in enumerate(score):
        neighbors = np.flatnonzero(adjacency[i])
        transitions = [f"t/{len(neighbors)} : (s'={j})" for j in neighbors]
        for destination, probability in ((n, p), (n + 1, 1 - p)):
            if probability:
                transitions.append(f"(1-t)*{probability.numerator}/{probability.denominator} : (s'={destination})")
        rows.append(f"  [] s={i} -> " + " + ".join(transitions) + ";")
    rows += [f"  [] s={n} -> (s'={n});", f"  [] s={n + 1} -> (s'={n + 1});",
             "endmodule", f'label "goal" = s={n};']
    return "\n".join(rows) + "\n"


def polynomial(text):
    compact = re.sub(r"[\s*()]", "", text).replace("+-", "-").replace("--", "+")
    terms = re.findall(r"[+-]?[^+-]+", compact)
    coefficients = [Fraction(0)]
    for term in terms:
        term_pattern = r"([+-]?)(\d+(?:/\d+)?)?(t(?:\^(\d+))?)?"
        match = re.fullmatch(term_pattern, term)
        if match is None or (match[2] is None and match[3] is None):
            raise RuntimeError(f"Unexpected PRISM polynomial term: {term}")
        coefficient = Fraction(match[2] or "1") * (-1 if match[1] == "-" else 1)
        degree = int(match[4] or 1) if match[3] else 0
        coefficients.extend([Fraction(0)] * max(0, degree + 1 - len(coefficients)))
        coefficients[degree] += coefficient
    return trim(coefficients)


def trim(coefficients):
    while coefficients and coefficients[-1] == 0:
        coefficients.pop()
    return coefficients


def plug(coefficients, x):
    result = Fraction(0)
    for c in reversed(coefficients):
        result = result * x + c
    return result


def remainder(a, b):
    a = a.copy()
    while len(a) >= len(b):
        shift = len(a) - len(b)
        scale = a[-1] / b[-1]
        for i, c in enumerate(b):
            a[shift + i] -= scale * c
        trim(a)
    return a


def roots(coefficients, a, b):
    if not coefficients or plug(coefficients, a) == 0 or plug(coefficients, b) == 0:
        return None
    chain = [coefficients, [i * c for i, c in enumerate(coefficients) if i]]
    while chain[-1]:
        res = remainder(chain[-2], chain[-1])
        scale = abs(res[-1]) if res else 1
        chain.append([-c / scale for c in res])

    def changes(x):
        signs = [p > 0 for poly in chain if (p := plug(poly, x))]
        return sum(first != second for first, second in zip(signs, signs[1:]))

    return changes(a) - changes(b)


def case(seed):
    rng = np.random.default_rng(seed)
    if seed < 16:
        left = Fraction(int(rng.integers(18, 51)), 64)
        right = left + Fraction(int(rng.integers(2, 7)), 64)
        graph, score = path_for_numerator([left * right, -(left + right), Fraction(1)])
        scores = [Fraction(round(x[0] * 2 ** 24), 2 ** 24) for x in score]
    else:
        n = (6, 12, 24, 48)[seed % 4]
        graph = np.eye(n, dtype=int)
        for i in range(n):
            for j in rng.choice(n, 3, replace=False):
                graph[i, j] = graph[j, i] = 1
        scores = [Fraction(int(x), 1024) for x in rng.integers(64, 961, n)]
    return graph, scores


def trial(job):
    seed, java, lib = job
    graph, scores = case(seed)
    binary = np.asarray([[float(x), float(1 - x)] for x in scores])
    history = RoundedHistory(csr_matrix(graph.astype(float)), binary, np.array([0]), 256, ORDERS)
    label = history.labels(T0)
    _, stable, witness = evaluate(history, label, "rebased", *BAND, np.inf, max_depth=12)[-1]
    if label[0] == 1:
        scores = [1 - x for x in scores]
    source = Path(f"data/reviewer-tools/case-{seed}.prism").resolve()
    source.write_text(model(graph, scores), encoding="ascii")
    args = [java, "-Xmx512m", "-Xss4m", f"-Djava.library.path={lib}", "-cp", f"{lib / 'prism.jar'};{lib / '*'}",
            "prism.PrismCL", str(source), "-pf", 'P=? [ F "goal" ]', "-param", "t=0.25:0.9375"]
    environment = dict(os.environ, PATH=f"{lib};{os.environ['PATH']}")
    start = perf_counter()
    common = dict(seed=seed, nodes=len(scores), rounded_invariant=stable, rounded_witness=witness)
    try:
        proc = subprocess.run(args, text=True, capture_output=True, env=environment, timeout=20)
    except subprocess.TimeoutExpired:
        return dict(**common, prism_seconds=perf_counter() - start, exact_roots="", status="timeout")
    seconds = perf_counter() - start
    found = re.search(r"Result(?: \([^)]*\))?:[^\n]*\{([^{}|]+)\|([^{}]+)\}", proc.stdout)
    if proc.returncode or not found:
        raise RuntimeError(proc.stdout[-3000:] + proc.stderr[-3000:])
    p, q = map(polynomial, found.groups())
    signed = [2 * (p[i] if i < len(p) else 0) - (q[i] if i < len(q) else 0)
              for i in range(max(len(p), len(q)))]
    points = tuple(map(Fraction, (BAND[0], T0, BAND[1])))
    initial = [[s, 1 - s] for s in scores]
    for t in points:
        actual = float(plug(p, t) / plug(q, t))
        expected = exact_diffusion(graph, initial, t)[0, 0]
        if abs(actual - expected) > 1e-13:
            raise RuntimeError("PRISM result and rational solve disagree")
    count = roots(trim(signed), points[0], points[-1])
    if (stable and count != 0) or (witness and count == 0):
        raise RuntimeError("Rounded verdict contradicts exact root count")
    return dict(**common, prism_seconds=seconds, exact_roots=count, status="complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--java", type=Path, required=True)
    parser.add_argument("--prism-lib", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cases", type=int, default=48)
    args = parser.parse_args()
    cases = [(s, str(args.java.resolve()), args.prism_lib.resolve()) for s in range(args.cases)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(trial, cases))
    write_csv(Path("results/reviewer/prism.csv"), rows)
