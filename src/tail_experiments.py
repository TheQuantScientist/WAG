"""Paired walk-cache ablations and witnessed bounds on stability radii."""

import os

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv

import numpy as np

from certificate import WalkHistory, certify
from experiments import (BANDS, DATASETS, LEARNERS, REFERENCE, ROOT, direct_audit,
                         graph_and_attributes, initial_scores, split_indices)


CUTOFFS = (64, 128, 256)
RADII = np.array([.005, .01, .02, .04, .06, .08, .1, .12])
STRESS_BANDS = {"wide": BANDS["wide"], "high": BANDS["high"], "near": (.875, .984375)}


def radius_profile(history, reference):
    # A witnessed competitor can also bound the radius inside a narrower
    # window than the one in which the search discovered it.
    certified = np.zeros(len(reference))
    closest_left = np.full(len(reference), -np.inf)
    closest_right = np.full(len(reference), np.inf)
    raw = []
    for radius in RADII:
        interval = (REFERENCE - radius, REFERENCE + radius)
        verdict, witness, visits = certify(
            history, reference, interval, "adaptive_tail", 4, check_dominance=True,
        )[-1]
        certified[verdict == 1] = radius
        left = witness < REFERENCE
        right = witness >= REFERENCE
        closest_left[left] = np.maximum(closest_left[left], witness[left])
        closest_right[right] = np.minimum(closest_right[right], witness[right])
        raw.append((np.count_nonzero(verdict == 1), np.count_nonzero(verdict == -1), visits))
    result = []
    for radius, (raw_invariant, raw_witness, visits) in zip(RADII, raw):
        lower = certified >= radius
        witnessed = (closest_left >= REFERENCE - radius) | (closest_right <= REFERENCE + radius)
        if np.any(lower & witnessed):
            raise RuntimeError("A witness falls inside a certified window")
        result.append(dict(radius=radius, audited=len(reference),
                           lower_invariant=int(np.count_nonzero(lower)),
                           upper_invariant=int(np.count_nonzero(~witnessed)),
                           raw_invariant=int(raw_invariant), raw_witness=int(raw_witness), box_visits=visits))
    return result


def prepare_job(job, hops, extra_degrees=()):
    dataset, learner, seed = job
    graph, features, truth = graph_and_attributes(dataset)
    train, test = split_indices(truth, seed, 1024)
    scores, _ = initial_scores(features, truth, train, learner, seed)
    history = WalkHistory.from_graph(graph, scores, test, hops=hops, degrees=(6, 12, 24, 48, *extra_degrees))
    ids = np.arange(len(test))
    point, lo, hi = history.point_interval(ids, REFERENCE)
    reference = point.argmax(axis=1)
    hi[ids, reference] = -np.inf
    if np.any(lo[ids, reference] <= hi.max(axis=1)):
        raise RuntimeError(f"Reference winner was not separated for {job}")
    return graph, scores, test, history, reference


def truncate(history, hops):
    return WalkHistory(history.walks[:, :, :hops + 1], history.low, history.high, hops, history.guard)


def run_job(job):
    dataset, learner, seed = job
    _, _, test, history, reference = prepare_job(job, CUTOFFS[-1], CUTOFFS[:-1])
    records = []
    for hops in CUTOFFS:
        cache = truncate(history, hops)
        for band, interval in STRESS_BANDS.items():
            methods = ["signed_walk", "adaptive", "adaptive_tail"]
            if hops == CUTOFFS[-1]:
                methods += ["bernstein", "fixed_tail"]
            traces = {method: certify(cache, reference, interval, method, 4, check_dominance=True)
                      for method in methods}
            for old, revised in (("adaptive", "adaptive_tail"), ("bernstein", "fixed_tail")):
                if old not in traces:
                    continue
                for (before, _, _), (after, _, _) in zip(traces[old], traces[revised]):
                    if np.any((before != 0) & (before != after)):
                        raise RuntimeError(f"A resolved verdict was lost under the tighter bound for {job}")
            for method, trace in traces.items():
                for depth in (0, 1, 2, 4):
                    verdict, _, visits = trace[depth]
                    records.append(dict(dataset=dataset, learner=learner, seed=seed, hops=hops,
                                        band=band, method=method, depth=depth, audited=len(test),
                                        stable=int(np.sum(verdict == 1)), witnessed=int(np.sum(verdict == -1)),
                                        unresolved=int(np.sum(verdict == 0)), box_visits=visits))
    radii = [dict(dataset=dataset, learner=learner, seed=seed, **row) for row in radius_profile(history, reference)]
    return records, radii


def radius_job(job):
    dataset, learner, seed = job
    _, _, _, history, reference = prepare_job(job, CUTOFFS[-1])
    return [dict(dataset=dataset, learner=learner, seed=seed, **row)
            for row in radius_profile(history, reference)]


def long_cache_job(job):
    dataset, learner, seed = job
    cutoffs = (256, 512, 1024)
    _, _, test, history, reference = prepare_job(job, cutoffs[-1], cutoffs[:-1])
    rows = []
    for hops in cutoffs:
        cache = truncate(history, hops)
        for radius in (.10, .12):
            interval = (REFERENCE - radius, REFERENCE + radius)
            verdict, _, visits = certify(cache, reference, interval, "adaptive_tail", 4)[-1]
            rows.append(dict(dataset=dataset, learner=learner, seed=seed, hops=hops, radius=radius,
                             audited=len(test), stable=int(np.sum(verdict == 1)),
                             witnessed=int(np.sum(verdict == -1)), unresolved=int(np.sum(verdict == 0)),
                             box_visits=visits))
    return rows


def audit_job(job):
    dataset, learner, seed = job
    graph, scores, test, history, reference = prepare_job(job, CUTOFFS[-1])
    interval = STRESS_BANDS["near"]
    verdict, witness, _ = certify(history, reference, interval, "adaptive_tail", 4)[-1]
    count, witnesses, error = direct_audit(
        graph, scores, test, reference, verdict == 1, witness, interval, seed,
    )
    return [dict(dataset=dataset, learner=learner, seed=seed, stable_node_point_checks=count,
                 witnesses_checked=witnesses, residual_error_bound=error)]


def batch_to_csv(path, rows, total):
    with path.open("w", encoding="utf-8", newline="") as file:
        for index, batch in enumerate(rows, start=1):
            if index == 1:
                writer = csv.DictWriter(file, fieldnames=list(batch[0]))
                writer.writeheader()
            writer.writerows(batch)
            if index % 16 == 0 or index == total:
                file.flush()
                print(f"Completed {index}/{total} graph/classifier splits", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--mode", choices=("full", "radius", "long-cache", "audit"), default="full")
    args = parser.parse_args()
    jobs = [(dataset, learner, seed) for seed in range(30, 38)
            for dataset in DATASETS for learner in LEARNERS]
    independent_modes = {
        "radius": (radius_job, "radius_profile.csv", jobs),
        "long-cache": (long_cache_job, "radius_cache.csv", [job for job in jobs if job[-1] <= 33]),
        "audit": (audit_job, "tail_independent.csv", [job for job in jobs if job[-1] == 30]),
    }
    if args.mode in independent_modes:
        task, path, selected = independent_modes[args.mode]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            batch_to_csv(ROOT / "results" / path, pool.map(task, selected), len(selected))
        return
    with (ROOT / "results" / "tail_benchmark.csv").open("w", encoding="utf-8", newline="") as bounds_file, \
            (ROOT / "results" / "radius_profile.csv").open("w", encoding="utf-8", newline="") as radius_file, \
            ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, (bounds, radii) in enumerate(pool.map(run_job, jobs), start=1):
            if index == 1:
                bounds_writer = csv.DictWriter(bounds_file, fieldnames=list(bounds[0]))
                radius_writer = csv.DictWriter(radius_file, fieldnames=list(radii[0]))
                bounds_writer.writeheader()
                radius_writer.writeheader()
            bounds_writer.writerows(bounds)
            radius_writer.writerows(radii)
            if index % 16 == 0 or index == len(jobs):
                bounds_file.flush()
                radius_file.flush()
                print(f"Completed {index}/{len(jobs)} graph/classifier splits", flush=True)


if __name__ == "__main__":
    main()
