"""Verify that each reference used in the archived verdicts is a strict winner."""

import csv
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

from certificate import WalkHistory
from experiments import HOPS, REFERENCE, graph_and_attributes, initial_scores, split_indices


def verify(job):
    family, dataset, method, seed, expected_accuracy = job
    adjacency, features, y = graph_and_attributes(dataset)
    train, test = split_indices(y, seed, 1024)
    scores, classes = initial_scores(features, y, train, method, seed)
    if family == "symmetric":
        scores = scores / np.sqrt(np.asarray(adjacency.sum(axis=1)).ravel()[:, None])
    history = WalkHistory.from_graph(adjacency, scores, test, hops=HOPS)
    ids = np.arange(len(test))
    point, lo, hi = history.point_interval(ids, REFERENCE)
    reference = point.argmax(axis=1)
    hi[ids, reference] = -np.inf
    margin = lo[ids, reference] - hi.max(axis=1)
    correct = int((classes[reference] == y[test]).sum())
    if correct != expected_accuracy:
        raise ValueError(f"Reference accuracy does not reproduce for {job}: {correct}")
    return family, dataset, method, seed, len(test), int((margin <= 0).sum()), float(margin.min())


if __name__ == "__main__":
    jobs = []
    for name, relative, variant in (
        ("initial", "results/public.csv", "bernstein"),
        ("fresh", "results/follow_up/public.csv", "adaptive"),
        ("symmetric", "results/symmetric/public.csv", "adaptive"),
    ):
        with (ROOT / relative).open(newline="", encoding="utf-8") as source:
            for row in csv.DictReader(source):
                seed = int(row["seed"])
                if (row["method"] != variant or row["band"] != "wide" or row["depth"] != "4"
                        or (name == "initial" and row["degree"] != "6")
                        or (name == "fresh" and seed < 12)):
                    continue
                jobs.append((name, row["dataset"], row["learner"], seed, int(row["nominal_correct"])))
    with ProcessPoolExecutor(max_workers=20) as pool:
        with (ROOT / "results" / "reference_audit.csv").open("w", newline="", encoding="utf-8") as dest:
            writer = csv.writer(dest)
            writer.writerow(("family", "dataset", "learner", "seed", "audited", "unverified_ref", "min_margin"))
            for i, row in enumerate(pool.map(verify, jobs), 1):
                writer.writerow(row)
                if i % 32 == 0 or i == len(jobs):
                    print(f"Verified {i}/{len(jobs)} reference batches", flush=True)
