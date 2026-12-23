"""Exact small-graph checks, re-entrant prediction tests, and CPU scaling."""

import os

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from fractions import Fraction
from functools import partial
from pathlib import Path
from time import process_time

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

from certificate import WalkHistory, certify, grid_witness

ROOT = Path(__file__).resolve().parents[1]


def poly_add(a, b):
    result = [Fraction(0)] * max(len(a), len(b))
    for terms in (a, b):
        for k, value in enumerate(terms):
            result[k] += value
    return result


def poly_mult(a, b):
    result = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            result[i + j] += x * y
    return result


def path_for_numerator(numerator):
    n = len(numerator)
    adjacency = np.eye(n, dtype=int) + np.eye(n, k=1, dtype=int) + np.eye(n, k=-1, dtype=int)
    degree = adjacency.sum(axis=1)
    p = [[Fraction(int(adjacency[i, j]), int(degree[i])) for j in range(n)] for i in range(n)]
    before, determinant = [Fraction(1)], [Fraction(1), -p[0][0]]
    for i in range(1, n):
        diagonal = poly_mult([Fraction(1), -p[i][i]], determinant)
        cross = poly_mult([Fraction(0), Fraction(0), -p[i - 1][i] * p[i][i - 1]], before)
        before, determinant = determinant, poly_add(diagonal, cross)

    moments = []
    for k in range(n):
        moments.append(numerator[k] - sum(determinant[j] * moments[k - j] for j in range(1, k + 1)))
    row = [Fraction(int(i == 0)) for i in range(n)]
    signal = []
    for k in range(n):
        signal.append((moments[k] - sum(row[j] * signal[j] for j in range(k))) / row[k])
        row = [sum(row[i] * p[i][j] for i in range(n)) for j in range(n)]
    bound = max(Fraction(1), max(abs(z) for z in signal))
    scaled = [z / (2 * bound) for z in signal]
    sources = [[(1 + z) / 2, (1 - z) / 2] for z in scaled]
    return adjacency, sources


def exact_diffusion(adjacency, initial, t):
    n = len(adjacency)
    degree = adjacency.sum(axis=1)
    rows = [[Fraction(int(i == j)) - t * Fraction(int(adjacency[i, j]), int(degree[i])) for j in range(n)]
            + [(1 - t) * s for s in initial[i]] for i in range(n)]
    for i in range(n):
        row = rows[i]
        rows[i] = row = [v / row[i] for v in row]
        for j, other in enumerate(rows):
            if j != i and other[i]:
                rows[j] = [v - other[i] * w for v, w in zip(other, row)]
    return np.asarray([[float(v) for v in row[n:]] for row in rows])


def exact_job(seed, degrees=(2, 4, 6), tail_coefficient=False):
    rng = np.random.default_rng(np.random.SeedSequence([66934, seed]))
    nodes, classes = int(rng.integers(3, 10)), int(rng.integers(2, 6))
    matrix = rng.integers(0, 5, size=(nodes, nodes)) * (rng.uniform(size=(nodes, nodes)) < .35)
    if seed % 2 == 0:
        matrix = np.maximum(matrix, matrix.T)
    np.fill_diagonal(matrix, 1)
    initial = [[Fraction(int(value), 16) for value in rng.multinomial(16, np.ones(classes) / classes)]
               for _ in range(nodes)]
    history = WalkHistory.from_graph(csr_matrix(matrix), np.asarray(initial, dtype=float), np.arange(nodes),
                                     hops=120, degrees=degrees)
    a = Fraction(int(rng.integers(0, 25)), 32)
    b = a + Fraction(int(rng.integers(1, 32 - int(a * 32))), 32)
    x = (a + b) / 2
    samples = [a + (b - a) * Fraction(i, 12) for i in range(13)]
    values = np.stack([exact_diffusion(matrix, initial, t) for t in samples])
    ids = np.arange(nodes)
    nominal = np.argmax(values[6], axis=-1)
    selected = values[:, ids, nominal]
    truth_margin = selected[:, :, None] - values
    truth_margin[:, ids, nominal] = np.inf
    sample_margin = truth_margin.min(axis=(0, 2))
    midpoint = history.point_interval(ids, float(x))
    lower_bounds = [history.lipschitz_box(ids, nominal, float(a), float(b), midpoint),
                    history.signed_walk_box(ids, nominal, float(a), float(b))]
    for degree in degrees:
        original = history.bernstein_box(ids, nominal, float(a), float(b), degree)
        if tail_coefficient:
            revised = history.bernstein_box(ids, nominal, float(a), float(b), degree, tail_coefficient=True)
            if np.any(revised + history.guard < original):
                raise RuntimeError(f"Tail-coefficient bound violated dominance at seed {seed}")
            lower_bounds.append(revised)
        else:
            lower_bounds.append(original)
    largest_error = -np.inf
    for bound in lower_bounds:
        excess = np.max(bound - sample_margin)
        largest_error = max(largest_error, excess)
        if excess > 1e-11:
            raise RuntimeError(f"Lower bound above exact sample minimum at seed {seed}: {excess}")
    for t, exact in zip(samples, values):
        _, lo, hi = history.point_interval(ids, float(t))
        if np.any(exact < lo) or np.any(exact > hi):
            raise RuntimeError(f"Point envelope failed at seed {seed}")
    return dict(seed=seed, nodes=nodes, classes=classes, points=len(samples),
                margin_inequalities=nodes * len(lower_bounds) * len(samples), largest_excess=largest_error)


def hidden_job(job):
    points, rep = job
    rng = np.random.default_rng(np.random.SeedSequence([46422, points, rep]))
    width = Fraction(3, 4 * (points - 1))
    index = int(rng.integers(points - 1))
    left = Fraction(1, 8) + index * width
    r1 = left + Fraction(int(rng.integers(2, 7)), 16) * width
    r2 = left + Fraction(int(rng.integers(10, 15)), 16) * width
    numerator = poly_mult([-r1, Fraction(1)], [-r2, Fraction(1)])
    if rep % 2:
        numerator = poly_mult(numerator, [Fraction(1), Fraction(1), Fraction(1)])
    graph, scores = path_for_numerator(numerator)
    h = WalkHistory.from_graph(csr_matrix(graph), np.asarray(scores, dtype=float), np.array([0]), hops=160)
    interval = (1 / 8, 7 / 8)
    fixed_ref = np.array([0])
    grid = np.isfinite(grid_witness(h, fixed_ref, interval, points=points)[0])
    if grid:
        raise RuntimeError("A hidden interval was visible on the fixed grid")
    if exact_diffusion(graph, scores, (r1 + r2) / 2)[0, 1] <= .5:
        raise RuntimeError("Exact rational model did not realize the planted re-entry")
    records = certify(h, fixed_ref, interval, "bernstein", 15, degree=6)
    level = next((i for i, z in enumerate(records) if z[0][0] == -1), -1)
    if any(status[0] == 1 for status, _, _ in records):
        raise RuntimeError("A re-entrant path received an invariance certificate")
    if level >= 0 and not float(r1) < records[level][1][0] < float(r2):
        raise RuntimeError("Witness outside exact counterexample interval")
    return dict(grid=points, repetition=rep, graph_nodes=len(graph), width=float(r2 - r1),
                deepest_checked=len(records) - 1, witness_depth=level,
                node_boxes=records[level if level >= 0 else -1][2])


def scale_job(job):
    size, seed = job
    rng = np.random.default_rng(np.random.SeedSequence([6831, size, seed]))
    blocks, along, across = 5, 3, 2
    span = size // blocks
    node = np.arange(size)
    group = node // span
    primary = group[:, None] * span + rng.integers(0, span, size=(size, along))
    secondary = rng.integers(0, size, size=(size, across))
    right = np.column_stack([primary, secondary, node]).ravel()
    left = np.repeat(node, along + across + 1)
    a = coo_matrix((np.ones(len(left)), (left, right)), shape=(size, size)).tocsr()
    a = a.maximum(a.T)
    a.data.fill(1.)
    signal = rng.gamma(.6, 1, (size, blocks))
    signal[node, group] += rng.gamma(1.6, 1.8, size)
    signal /= signal.sum(axis=1, keepdims=True)
    ids = rng.choice(size, size=min(1024, size), replace=False)
    clock = process_time()
    h = WalkHistory.from_graph(a, signal, ids, hops=256)
    history_cpu = process_time() - clock
    ref = h.point_interval(np.arange(len(ids)), .875)[0].argmax(axis=1)
    clock = process_time()
    outcomes = certify(h, ref, (.25, .9375), "bernstein", 4)
    rebased_cpu = process_time() - clock
    clock = process_time()
    signed = certify(h, ref, (.25, .9375), "signed_walk", 4)
    signed_cpu = process_time() - clock
    if np.any(outcomes[-1][0] * signed[-1][0] == -1):
        raise RuntimeError("Scaling methods returned incompatible certificates")
    return dict(nodes=size, repetition=seed, edges=(a.nnz - size) // 2, dimensions=blocks,
                audit_nodes=len(ids), history_cpu=history_cpu, bernstein_cpu=rebased_cpu, signed_walk_cpu=signed_cpu,
                bernstein_stable=int(np.sum(outcomes[-1][0] == 1)), signed_stable=int(np.sum(signed[-1][0] == 1)),
                bernstein_witnessed=int(np.sum(outcomes[-1][0] == -1)), signed_witnessed=int(np.sum(signed[-1][0] == -1)))


def write_rows(path, records):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--high-degree", action="store_true", help="Repeat the rational audit at degrees 12, 24, and 48")
    parser.add_argument("--tail-coefficient", action="store_true", help="Check the revised tail treatment at all degrees")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.tail_coefficient:
            test = partial(exact_job, degrees=(2, 4, 6, 12, 24, 48), tail_coefficient=True)
            result = list(pool.map(test, range(480), chunksize=6))
            write_rows(args.output / "tail_exact_checks.csv", result)
            print(f"Tail-coefficient audit: {len(result)} graphs, "
                  f"{sum(r['margin_inequalities'] for r in result)} inequalities", flush=True)
            return
        if args.high_degree:
            result = list(pool.map(partial(exact_job, degrees=(12, 24, 48)), range(480), chunksize=6))
            write_rows(args.output / "high_degree_checks.csv", result)
            print(f"High-degree audit: {len(result)} graphs, "
                  f"{sum(r['margin_inequalities'] for r in result)} inequalities", flush=True)
            return
        result = list(pool.map(exact_job, range(480), chunksize=6))
        write_rows(args.output / "rational_checks.csv", result)
        print(f"Exact audit: {len(result)} graphs, {sum(r['margin_inequalities'] for r in result)} inequalities", flush=True)
        draws = [(points, rep) for points in (9, 17, 33, 65, 129, 257) for rep in range(72)]
        result = list(pool.map(hidden_job, draws, chunksize=6))
        write_rows(args.output / "hidden_flips.csv", result)
        print(f"Hidden flips: {sum(r['witness_depth'] >= 0 for r in result)} of {len(result)} found", flush=True)
        draws = [(size, rep) for size in (2000, 10000, 40000, 100000, 200000) for rep in range(8)]
        result = list(pool.map(scale_job, draws))
        write_rows(args.output / "scaling.csv", result)
        print(f"Scaling: {len(result)} trials through {max(r['nodes'] for r in result)} nodes", flush=True)


if __name__ == "__main__":
    main()
