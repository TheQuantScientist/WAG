"""Fresh split experiments for the reviewer revision."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import product
from pathlib import Path
from time import perf_counter

from experiments import DATASETS, LEARNERS, graph_and_attributes, initial_scores, split_indices
import numpy as np

from review_certificate import RoundedHistory, full_direct, full_direct_base, moments, point, polynomial


METHODS = ("rebased", "separate", "direct", "signed")
BAND = (.25, .9375)
T0 = .875
ORDERS = (2, 4, 6, 12, 24, 48)
BUDGETS = (.025, .075, .225)


def order(a, b):
    r = (b - a) / (1 - a)
    return next((h for h in ORDERS[2:] if r ** h <= .005), ORDERS[-1])


def clear_coefficients():
    moments.cache_clear()
    point.cache_clear()
    polynomial.cache_clear()
    full_direct.cache_clear()
    full_direct_base.cache_clear()


def evaluate(history, labels, method, a, b, budget, max_depth=5):
    """Finish jobs already started, saving only snapshots taken by each budget."""
    ids = np.arange(len(labels))
    start = perf_counter()
    witness = np.zeros(len(labels), dtype=bool)
    for t in (a, b):
        witness |= history.test_point(ids, labels, t)[1] < 0
    pending = [(a, b, ids)]
    snapshots = [(0., 0, 0), (perf_counter() - start, 0, int(witness.sum()))]
    for depth in range(max_depth + 1):
        children = []
        for l, r, batch in pending:
            active = batch[~witness[batch]]
            if not len(active):
                continue
            degree = min(history.hops - 1, order(0., r) if method == "direct" else order(l, r))
            for chunk in np.array_split(active, (len(active) + 63) // 64):
                unclear = chunk[history.box(chunk, labels[chunk], l, r, degree, method) <= 0]
                if len(unclear):
                    middle = (l + r) / 2
                    changed = history.test_point(unclear, labels[unclear], middle)[1] < 0
                    witness[unclear[changed]] = True
                    remaining = unclear[~changed]
                    if len(remaining):
                        children.extend(((l, middle, remaining), (middle, r, remaining)))
                if perf_counter() - start > budget:
                    return snapshots
        if children:
            # Merge batches of nodes requiring the same child interval.
            grouped = {}
            unresolved = np.zeros(len(labels), dtype=bool)
            for l, r, active in children:
                grouped.setdefault((l, r), []).append(active)
                unresolved[active] = True
            pending = [(l, r, np.concatenate(active)) for (l, r), active in grouped.items()]
        else:
            unresolved = np.zeros(len(labels), dtype=bool)
            pending = []
        stable = (~unresolved & ~witness).sum()
        snapshots.append((perf_counter() - start, int(stable), int(witness.sum())))
        if not pending:
            break
    return snapshots


def endpoints(history, labels, boundary, cells=128):
    """Track the contiguous proved prefix and the first strictly negative probe."""
    left = np.full(len(labels), T0)
    right = np.full(len(labels), boundary)
    found = np.zeros(len(labels), dtype=bool)
    advancing = np.ones(len(labels), dtype=bool)
    grid = np.linspace(T0, boundary, cells + 1)
    for a, b in zip(grid[:-1], grid[1:]):
        active = np.flatnonzero(advancing)
        lo, hi = sorted((a, b))
        for start in range(0, len(active), 64):
            ids = active[start:start + 64]
            proved = history.box(ids, labels[ids], lo, hi, 4, "rebased") > 0
            left[ids[proved]] = b
            advancing[ids[~proved]] = False
        active = np.flatnonzero(~found & ~advancing)
        for start in range(0, len(active), 64):
            ids = active[start:start + 64]
            changed = history.test_point(ids, labels[ids], b)[1] < 0
            right[ids[changed]] = b
            found[ids[changed]] = True
    return left, right, found


def run(job):
    dataset, learner, seed, do_endpoints, do_timing = job
    graph, features, y = graph_and_attributes(dataset)
    train, nodes = split_indices(y, seed, 1024)
    scores, classes = initial_scores(features, y, train, learner, seed)
    del features
    history = RoundedHistory(graph, scores, nodes, 256, ORDERS)
    labels = history.labels(T0)
    ids = np.arange(len(labels))
    if np.any(history.test_point(ids, labels, T0)[0] <= 0):
        raise RuntimeError("An audit reference label could not be certified")
    a, b = BAND
    clear_coefficients()
    root_ids = ids[(history.test_point(ids, labels, a)[1] >= 0)
                   & (history.test_point(ids, labels, b)[1] >= 0)]
    rebased = history.box(root_ids, labels[root_ids], a, b, order(a, b), "rebased")
    separate = history.box(root_ids, labels[root_ids], a, b, order(a, b), "separate")
    if np.any(rebased < separate - 1e-12):
        raise RuntimeError("Direct margin failed its dominance check")
    details = dict(dataset=dataset, learner=learner, seed=seed, audited=len(labels),
                   root_rebased=int((rebased > 0).sum()), root_separate=int((separate > 0).sum()))
    timed = []
    for repeat in range(2 if do_timing else 0):
        for offset in range(len(METHODS)):
            method = METHODS[(offset + seed + 2 * repeat) % len(METHODS)]
            clear_coefficients()
            snapshots = evaluate(history, labels, method, a, b, BUDGETS[-1])
            for budget in BUDGETS:
                _, stable, witness = [row for row in snapshots if row[0] <= budget][-1]
                timed.append(dict(**details, repeat=repeat, method=method, budget=budget,
                                  stable=stable, witness=witness, unresolved=len(labels) - stable - witness))
    ends = []
    if do_endpoints:
        for boundary in (.25, .96875):
            clear_coefficients()
            inner, outer, found = endpoints(history, labels, boundary)
            ends.extend(dict(dataset=dataset, learner=learner, seed=seed, node=int(node),
                             class_id=int(classes[label]), correct=int(classes[label] == y[node]),
                             boundary=boundary, inner=inside, outer=outside, witness=int(witness))
                        for node, label, inside, outside, witness in zip(nodes, labels, inner, outer, found))
    return timed, ends


def write_csv(path, rows):
    if rows:
        with path.open("w", encoding="utf8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--first-seed", type=int, default=60)
    parser.add_argument("--endpoints", action="store_true")
    parser.add_argument("--only-endpoints", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    seeds = range(args.first_seed, args.first_seed + args.seeds)
    jobs = list(product(DATASETS, LEARNERS, seeds, (args.endpoints or args.only_endpoints,), (not args.only_endpoints,)))
    timing, ends = [], []
    with ProcessPoolExecutor(args.workers) as pool:
        for index, (trial, endpoint) in enumerate(pool.map(run, jobs), start=1):
            timing.extend(trial)
            ends.extend(endpoint)
            if index % 4 == 0:
                print(f"Completed {index}/{len(jobs)} splits", flush=True)
    if not args.only_endpoints:
        write_csv(args.output / "timing.csv", timing)
    write_csv(args.output / "endpoints.csv", ends)


if __name__ == "__main__":
    main()
