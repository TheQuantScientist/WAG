"""Measure the warm audit phase serially with alternating comparison order."""

import os

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import csv
from time import perf_counter

import numpy as np

from certificate import WalkHistory, certify
from experiments import BANDS, DATASETS, HOPS, LEARNERS, REFERENCE, ROOT, graph_and_attributes, initial_scores, split_indices


def experiments():
    seed = 17
    for dataset in DATASETS:
        a, x, y = graph_and_attributes(dataset)
        train, ids = split_indices(y, seed, 1024)
        for model in LEARNERS:
            scores, _ = initial_scores(x, y, train, model, seed)
            started = perf_counter()
            history = WalkHistory.from_graph(a, scores, ids, hops=HOPS, degrees=(6, 12, 24, 48))
            walk_time = perf_counter() - started
            reference = history.point_interval(np.arange(len(ids)), REFERENCE)[0].argmax(axis=1)
            for name, interval in BANDS.items():
                methods = ("adaptive", "signed_walk")
                for method in methods:
                    certify(history, reference, interval, method, 4)
                for round_index in range(5):
                    order = methods if round_index % 2 == 0 else methods[::-1]
                    for method in order:
                        started = perf_counter()
                        status = certify(history, reference, interval, method, 4)[-1][0]
                        yield dict(dataset=dataset, learner=model, band=name, seed=seed, repeat=round_index,
                                   method=method, seconds=perf_counter() - started, walk_seconds=walk_time,
                                   unresolved=int(np.sum(status == 0)))


if __name__ == "__main__":
    path = ROOT / "results" / "timing.csv"
    with path.open("w", encoding="utf-8", newline="") as file:
        for i, row in enumerate(experiments()):
            if i == 0:
                writer = csv.DictWriter(file, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
    print(f"Recorded {i + 1} timed audit runs", flush=True)
