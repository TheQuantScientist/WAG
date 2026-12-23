"""Benchmarks a statewise parameter-lifting relaxation on a whole interval."""

import os

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from time import process_time

import numpy as np
from scipy.sparse.csgraph import connected_components

from certificate import WalkHistory, certify
from experiments import BANDS, DATASETS, HOPS, LEARNERS, REFERENCE, ROOT, graph_and_attributes, initial_scores, split_indices


def lifted_margin(a, initial, test, reference, interval, steps=192):
    lo, hi = interval
    classes = initial.shape[1]
    component_count, component = connected_components(a, directed=False)
    degree = np.asarray(a.sum(axis=1)).ravel()
    pairs = [(c, j) for c in np.unique(reference) for j in range(classes) if j != c]
    margin = np.full(len(test), np.inf)
    guard = 16 * np.finfo(float).eps * (np.diff(a.indptr).max() + 20) / (1 - hi)
    for offset in range(0, len(pairs), 12):
        batch = pairs[offset:offset + 12]
        pair_array = np.asarray(batch)
        signal = initial[:, pair_array[:, 0]] - initial[:, pair_array[:, 1]]
        minimum = np.full((component_count, len(batch)), np.inf)
        np.minimum.at(minimum, component, signal)
        value = minimum[component]
        for i in range(steps):
            future = (a @ value) / degree[:, None]
            updated = np.minimum((1 - lo) * signal + lo * future, (1 - hi) * signal + hi * future)
            converged = i % 16 == 15 and np.max(updated - value) < 5e-9
            value = updated
            if converged:
                break
        for col, (c, _) in enumerate(batch):
            check = reference == c
            margin[check] = np.minimum(margin[check], value[test[check], col] - guard)
    return margin


def lift_job(job):
    graph, seed, learner = job
    a, x, y = graph_and_attributes(graph)
    training, test = split_indices(y, seed, 1024)
    sources, _ = initial_scores(x, y, training, learner, seed)
    history = WalkHistory.from_graph(a, sources, test, hops=HOPS, degrees=(6, 12, 24, 48))
    reference = history.point_interval(np.arange(len(test)), REFERENCE)[0].argmax(axis=1)
    rows = []
    for band, interval in BANDS.items():
        clock = process_time()
        lift = lifted_margin(a, sources, test, reference, interval) > 0
        lift_time = process_time() - clock
        clock = process_time()
        bernstein = certify(history, reference, interval, "adaptive", 0)[0][0]
        bernstein_time = process_time() - clock
        clock = process_time()
        signed = certify(history, reference, interval, "signed_walk", 0)[0][0]
        signed_time = process_time() - clock
        if np.any(lift & ((bernstein == -1) | (signed == -1))):
            raise RuntimeError("Lifting disagreed with a positive-margin point witness")
        rows.append(dict(dataset=graph, seed=seed, learner=learner, band=band, audited=len(test),
                         lifting_stable=int(lift.sum()), adaptive_stable=int(np.sum(bernstein == 1)),
                         signed_stable=int(np.sum(signed == 1)), lifting_cpu=lift_time,
                         adaptive_cpu=bernstein_time, signed_cpu=signed_time))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    jobs = [(name, seed, model) for seed in range(12, 16) for name in DATASETS for model in LEARNERS]
    destination = ROOT / "results" / "lifting.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as stream, \
            ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, block in enumerate(pool.map(lift_job, jobs)):
            if i == 0:
                writer = csv.DictWriter(stream, fieldnames=list(block[0]))
                writer.writeheader()
            writer.writerows(block)
            stream.flush()
    print(f"Completed {len(jobs)} root-level lifting comparisons", flush=True)


if __name__ == "__main__":
    main()
