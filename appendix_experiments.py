"""Fresh-split accuracy and score-quantization audits for the technical appendix."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from itertools import product
from pathlib import Path
from time import perf_counter

from experiments import (
    DATASETS, HOPS, LEARNERS, graph_and_attributes, independent_scores, initial_scores, split_indices,
)
import numpy as np

from followup import score_grid
from rebuttal_audit import choose_band, restart_audit, validation_nodes, write_rows
from review_certificate import RoundedHistory, U
from review_experiments import ORDERS, clear_coefficients, order


SEEDS = tuple(range(132, 140))
GRID = np.arange(16, 63) / 64
CELLS = 32
BITS = (8, 6, 4)
DECODED_BITS = (8, 6)
MIN_RECALL_COHORT = 64
ROUND_TOLERANCE = Fraction(1, 10**6)


def certify_batches(history, labels, ids, a, b):
    """Return padded lower bounds for given labels and a closed interval."""
    lower = np.empty(len(ids))
    for start in range(0, len(ids), 128):
        stop = start + 128
        batch = ids[start:stop]
        if a == b:
            lower[start:stop] = history.test_point(batch, labels[start:stop], a)[0]
        else:
            lower[start:stop] = history.box(batch, labels[start:stop], a, b, order(a, b), "rebased")
    return lower


def probe_labels(history, strengths, ids):
    """Generate candidate winners; scoring here does not authorize a certificate."""
    return np.concatenate([
        score_grid(history, ids[start:start + 128], strengths).argmax(axis=1)
        for start in range(0, len(ids), 128)
    ])


def bounds(known, labels, truth):
    return int((known & (labels == truth)).sum()), len(truth) - int((known & (labels != truth)).sum())


def cell_accuracy(history, truth, inherited, ref_labels, ref_known, a, b, test_size):
    edges = np.linspace(a, b, CELLS + 1) if a < b else np.array([a, a])
    midpoints = (edges[:-1] + edges[1:]) / 2
    active = np.flatnonzero(~inherited)
    guessed = probe_labels(history, midpoints, active) if len(active) else np.empty((0, len(midpoints)), int)
    rows = []
    groups = {int(c): np.flatnonzero(truth[:test_size] == c) for c in np.unique(truth[:test_size])}
    groups = {c: ids for c, ids in groups.items() if len(ids) >= MIN_RECALL_COHORT}
    recall = {}
    for c, ids in groups.items():
        ref_low, ref_high = bounds(ref_known[ids], ref_labels[ids], truth[ids])
        fixed_low, _ = bounds(inherited[ids], ref_labels[ids], truth[ids])
        recall[c] = dict(class_index=c, support=len(ids), reference_low=ref_low, reference_high=ref_high,
                         fixed_low=fixed_low, cell_low=len(ids), point_upper=len(ids), worst_probe=a)
    for index, mid in enumerate(midpoints):
        left, right = edges[index:index + 2]
        labels = ref_labels.copy()
        labels[active] = guessed[:, index]
        known = inherited.copy()
        lower = certify_batches(history, labels[active], active, left, right)
        known[active] = lower > 0
        # Reuse the cell proof at its midpoint, checking only the remaining labels there.
        at_point = known.copy()
        missing = np.flatnonzero(~known)
        at_point[missing] = certify_batches(history, labels[missing], missing, mid, mid) > 0
        test_low, test_high = bounds(known[:test_size], labels[:test_size], truth[:test_size])
        val_low, val_high = bounds(known[test_size:], labels[test_size:], truth[test_size:])
        mid_test_low, mid_test_high = bounds(at_point[:test_size], labels[:test_size], truth[:test_size])
        mid_val_low, mid_val_high = bounds(at_point[test_size:], labels[test_size:], truth[test_size:])
        rows.append(dict(cell=index, left=left, right=right, midpoint=mid,
                         test_low=test_low, test_high=test_high, val_low=val_low, val_high=val_high,
                         midpoint_test_low=mid_test_low, midpoint_test_high=mid_test_high,
                         midpoint_val_low=mid_val_low, midpoint_val_high=mid_val_high))
        for c, ids in groups.items():
            low, _ = bounds(known[ids], labels[ids], truth[ids])
            _, upper = bounds(at_point[ids], labels[ids], truth[ids])
            group = recall[c]
            group["cell_low"] = min(group["cell_low"], low)
            if upper < group["point_upper"]:
                group["point_upper"] = upper
                group["worst_probe"] = mid
    for group in recall.values():
        if not group["fixed_low"] <= group["cell_low"] <= group["point_upper"]:
            raise RuntimeError("Inconsistent per-class recall bounds")
    return rows, list(recall.values())


def decoded_scores(scores, bits):
    quantum = 2**bits - 1
    codes = np.rint(quantum * scores).astype(np.uint8)
    decoded = codes.astype(np.float64) / quantum
    if np.max(np.abs(decoded - scores)) > 1 / (2 * quantum) + 4 * U:
        raise RuntimeError("Unexpected score-encoding error")
    return decoded


def independent_checks(graph, scores, nodes, test_size, truth, ref_labels, stable, certified8, cells):
    """Falsification checks with a sparse solver and decoded uint8 scores."""
    targets = {cells[0]["left"], cells[-1]["right"], min(cells, key=lambda row: row["test_low"])["midpoint"]}
    decoded = decoded_scores(scores, 8)
    degree = np.diff(graph.indptr)[:, None]
    rounding_pad = 64 * (int(degree.max()) + 8) * U
    rows = []
    for t in sorted(targets):
        covering = [row for row in cells if row["left"] <= t <= row["right"]]
        cell_low = max(row["test_low"] for row in covering)
        cell_high = min(row["test_high"] for row in covering)
        for encoding, original, certified in (("binary64", scores, stable), ("uint8", decoded, certified8)):
            solved, _ = independent_scores(graph, original, t)
            if not np.all(np.abs(solved) <= 2):
                raise RuntimeError("Sparse solution exceeds the residual-guard assumptions")
            residual = (1 - t) * original - solved + t * ((graph @ solved) / degree)
            residual_scale = np.nextafter(np.nextafter(np.max(np.abs(residual)) + rounding_pad, np.inf) / (1 - t), np.inf)
            sampled = solved[nodes]
            labels = sampled.argmax(axis=1)
            largest = np.partition(sampled, -2, axis=1)[:, -2:]
            separated = largest[:, 1] - largest[:, 0] > np.nextafter(2 * residual_scale + 8 * U, np.inf)
            incompatible = certified & separated & (labels != ref_labels)
            candidate_low, candidate_high = bounds(separated[:test_size], labels[:test_size], truth[:test_size])
            if incompatible.any() or (encoding == "binary64" and max(cell_low, candidate_low) > min(cell_high, candidate_high)):
                raise RuntimeError(f"Independent numerical check contradicts a certificate at {t}")
            rows.append(dict(t=t, encoding=encoding, guard=residual_scale, tested=len(nodes),
                             certified=int(certified.sum()), certified_checked=int((certified & separated).sum()),
                             ambiguous=int((~separated).sum()), contradictions=int(incompatible.sum()),
                             test_low=candidate_low, test_high=candidate_high,
                             cell_test_low=cell_low, cell_test_high=cell_high))
    return rows


def walk_rounds(t):
    """Smallest K satisfying the exact dyadic test t**K <= 10**-6."""
    strength = Fraction(float(t))
    count = int(np.ceil(np.log(float(ROUND_TOLERANCE)) / np.log(t)))
    while strength**count > ROUND_TOLERANCE:
        count += 1
    while strength**(count - 1) <= ROUND_TOLERANCE:
        count -= 1
    return count


def finite_labels(graph, scores, nodes, t, rounds):
    values = scores
    degree = np.diff(graph.indptr)[:, None]
    for _ in range(rounds):
        walked = (graph @ values) / degree
        values = np.clip((1 - t) * scores + t * walked, 0, 1)
    return values[nodes].argmax(axis=1)


def rollout(history, graph, scores, nodes, truth, ref_labels, a, ref, test_size, check):
    """Select a lower propagation setting using validation evidence alone."""
    ref_rounds = walk_rounds(ref)
    degree = int(np.diff(graph.indptr).max())
    threshold = np.nextafter(2 * (float(ROUND_TOLERANCE) + 32 * (degree + 8) * ref_rounds * U), np.inf)
    ids = np.arange(len(truth))
    validation_size = len(ids) - test_size
    reference = certify_batches(history, ref_labels, ids, ref, ref) > threshold
    ref_low, ref_high = bounds(reference[test_size:], ref_labels[test_size:], truth[test_size:])
    test_ref_low, test_ref_high = bounds(reference[:test_size], ref_labels[:test_size], truth[:test_size])
    selected = dict(t=ref, rounds=ref_rounds, certified_test=int(reference[:test_size].sum()),
                    certified_validation=int(reference[test_size:].sum()), test_path_low=test_ref_low,
                    val_path_low=ref_low)
    accepted = selected.copy()
    accepted_stable = reference
    accepted_probes = selected.copy()
    accepted_probes_stable = reference
    prefix_stable = reference.copy()
    probe_stable = reference[test_size:].copy()
    probe_floor = ref_low
    grid = np.linspace(ref, a, 9) if a < ref else np.array([ref])
    guesses = probe_labels(history, (grid[1:] + grid[:-1]) / 2, ids) if a < ref else None
    validation_ids = ids[test_size:]
    probe_guesses = probe_labels(history, grid, validation_ids)
    for index, (right, left) in enumerate(zip(grid[:-1], grid[1:], strict=True)):
        stable_segment = certify_batches(history, ref_labels, ids, left, right) > threshold
        prefix_stable &= stable_segment
        cell_labels = np.where(stable_segment, ref_labels, guesses[:, index])
        cell_known = stable_segment.copy()
        missing = np.flatnonzero(~cell_known)
        cell_known[missing] = certify_batches(history, cell_labels[missing], missing, left, right) > threshold
        test_low, _ = bounds(cell_known[:test_size], cell_labels[:test_size], truth[:test_size])
        val_low, _ = bounds(cell_known[test_size:], cell_labels[test_size:], truth[test_size:])
        selected = dict(t=left, rounds=walk_rounds(left), certified_test=int(prefix_stable[:test_size].sum()),
                        certified_validation=int(prefix_stable[test_size:].sum()),
                        test_path_low=min(selected["test_path_low"], test_low),
                        val_path_low=min(selected["val_path_low"], val_low))
        if meets_gate(selected["certified_validation"], selected["val_path_low"], ref_high, validation_size):
            accepted = selected.copy()
            accepted_stable = prefix_stable.copy()
        chosen = probe_guesses[:, index + 1]
        justified = certify_batches(history, chosen, validation_ids, left, left) > threshold
        probe_stable &= justified & (chosen == ref_labels[test_size:])
        current_low, _ = bounds(justified, chosen, truth[test_size:])
        probe_floor = min(probe_floor, current_low)
        if meets_gate(int(probe_stable.sum()), probe_floor, ref_high, validation_size):
            accepted_probes = selected.copy()
            accepted_probes_stable = prefix_stable.copy()
    rows = []
    finite = {ref: finite_labels(graph, scores, nodes, ref, ref_rounds)} if check else {}
    for policy, row, certified in (("guarded", accepted, accepted_stable),
                                   ("nine_point_guard", accepted_probes, accepted_probes_stable),
                                   ("validation_left", selected, prefix_stable)):
        checked = endpoint_correct = endpoint_changes = None
        if check:
            t = row["t"]
            if t not in finite:
                finite[t] = finite_labels(graph, scores, nodes, t, row["rounds"])
            labels = finite[t]
            endpoint_correct = int((labels[:test_size] == truth[:test_size]).sum())
            endpoint_changes = int((labels[:test_size] != finite[ref][:test_size]).sum())
            checked = int(certified[:test_size].sum())
            if np.any(certified & ((labels != ref_labels) | (finite[ref] != ref_labels))) or endpoint_correct < row["test_path_low"]:
                raise RuntimeError("Clipped finite diffusion contradicts its certified bounds")
        rows.append(dict(policy=policy, ref_rounds=ref_rounds, test_size=test_size, validation_size=validation_size,
                         test_reference_high=test_ref_high, val_reference_high=ref_high, threshold=threshold,
                         checked_test=checked, endpoint_test_correct=endpoint_correct,
                         endpoint_test_changes=endpoint_changes, **row))
    return rows


def meets_gate(retained, floor, reference_upper, size):
    return 100 * retained >= 95 * size and 100 * (reference_upper - floor) <= size


def run_split(job):
    dataset, learner, seed = job
    start = perf_counter()
    clear_coefficients()
    graph, features, y = graph_and_attributes(dataset)
    train, test = split_indices(y, seed, 1024)
    validation = validation_nodes(y, train, test, seed)
    test_size = len(test)
    nodes = np.r_[test, validation]
    scores, classes = initial_scores(features, y, train, learner, seed)
    truth = np.searchsorted(classes, y[nodes])
    history = RoundedHistory(graph, scores, nodes, HOPS, ORDERS)
    validation_ids = np.arange(test_size, len(nodes))
    val_labels = probe_labels(history, GRID, validation_ids)
    probe_counts = []
    for index, strength in enumerate(GRID):
        labels = val_labels[:, index]
        known = certify_batches(history, labels, validation_ids, strength, strength) > 0
        low, high = bounds(known, labels, truth[test_size:])
        probe_counts.append((low, high))
    val_lower, val_upper = np.array(probe_counts).T
    # In the presence of uncertain comparisons, the band-selection rule uses guaranteed counts.
    left, center, right = choose_band(GRID, val_lower, len(validation))
    a, ref, b = GRID[[left, center, right]]
    ids = np.arange(len(nodes))
    ref_labels = history.labels(ref)
    ref_known = certify_batches(history, ref_labels, ids, ref, ref) > 0
    ref_test_low, ref_test_high = bounds(ref_known[:test_size], ref_labels[:test_size], truth[:test_size])
    flags, _, _ = restart_audit(history, ref_labels, (a, b))
    stable = flags == 1
    if a == b:
        stable |= ref_known
    base_test_low, _ = bounds(stable[:test_size], ref_labels[:test_size], truth[:test_size])
    base_val_low, _ = bounds(stable[test_size:], ref_labels[test_size:], truth[test_size:])
    cells, class_recall = cell_accuracy(history, truth, stable, ref_labels, ref_known, a, b, test_size)
    for row in class_recall:
        row["class_label"] = int(classes[row["class_index"]])
    result = dict(a=a, b=b, reference=ref, test_size=test_size, validation_size=len(validation),
                  validation_probe_ambiguous=int((val_upper - val_lower).sum()),
                  cells=len(cells), stable_test=int(stable[:test_size].sum()),
                  reference_test_low=ref_test_low, reference_test_high=ref_test_high,
                  reference_validation_low=int(val_lower[center]), reference_validation_high=int(val_upper[center]),
                  base_test_low=base_test_low, base_val_low=base_val_low,
                  cell_test_low=min(row["test_low"] for row in cells),
                  cell_test_upper=min(row["midpoint_test_high"] for row in cells),
                  cell_val_low=min(row["val_low"] for row in cells),
                  cell_val_upper=min(row["midpoint_val_high"] for row in cells))
    for prefix in ("test", "val"):
        if not result[f"base_{prefix}_low"] <= result[f"cell_{prefix}_low"] <= result[f"cell_{prefix}_upper"]:
            raise RuntimeError(f"Inconsistent continuous bounds: {prefix}, {job}")
    quant = []
    artifact = []
    certified8 = None
    inherited = np.ones(len(nodes), dtype=bool)
    for bits in BITS:
        # The buffer covers rounding the decoded code and encoding a binary64 input.
        threshold = np.nextafter(1 / (2**bits - 1) + 8 * U, np.inf)
        outcome, _, _ = restart_audit(history, ref_labels, (a, b), threshold=threshold)
        robust = (outcome == 1) & inherited
        inherited = robust
        quant.append(dict(bits=bits, threshold=threshold, robust_test=int(robust[:test_size].sum()),
                          robust_test_correct=int((robust[:test_size] & (ref_labels[:test_size] == truth[:test_size])).sum()),
                          jointly_nominal_robust_test=int((robust[:test_size] & stable[:test_size]).sum())))
        if bits in DECODED_BITS:
            decoded_history = RoundedHistory(graph, decoded_scores(scores, bits), nodes, HOPS, ORDERS)
            decoded, _, _ = restart_audit(decoded_history, ref_labels, (a, b))
            del decoded_history
            if np.any(robust & (decoded == -1)):
                raise RuntimeError("Decoded scores contradict the uniform score guarantee")
            direct = stable & (decoded == 1)
            combined = stable & (robust | direct)
            witnessed = stable & (decoded == -1)
            artifact.append(dict(bits=bits, nominal_test=int(stable[:test_size].sum()),
                                 uniform_test=int((stable & robust)[:test_size].sum()),
                                 decoded_test=int(direct[:test_size].sum()),
                                 union_test=int(combined[:test_size].sum()),
                                 witnessed_test=int(witnessed[:test_size].sum())))
            if bits == 8:
                certified8 = combined
    checks = independent_checks(graph, scores, nodes, test_size, truth, ref_labels, stable, certified8, cells) if seed == SEEDS[0] else []
    changes = rollout(history, graph, scores, nodes, truth, ref_labels, a, ref, test_size, seed == SEEDS[0])
    keys = dict(dataset=dataset, learner=learner, seed=seed)
    result["seconds"] = perf_counter() - start
    return (dict(**keys, **result), [dict(**keys, **row) for row in cells],
            [dict(**keys, **row) for row in quant], [dict(**keys, **row) for row in checks],
            [dict(**keys, **row) for row in changes], [dict(**keys, **row) for row in class_recall],
            [dict(**keys, **row) for row in artifact])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path("results/appendix"))
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    names = ("splits", "cells", "quantization", "sparse_checks", "rollout", "class_recall", "decoded_artifact")
    jobs = list(product(DATASETS, LEARNERS, SEEDS))
    all_rows = [[] for _ in names]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for count, (summary, *details) in enumerate(executor.map(run_split, jobs), 1):
            for rows, entries in zip(all_rows, ([summary], *details), strict=True):
                rows.extend(entries)
            print(f"{count}/{len(jobs)} {summary['dataset']} {summary['learner']} {summary['seed']} "
                  f"{summary['seconds']:.1f}s", flush=True)
    for name, rows in zip(names, all_rows, strict=True):
        write_rows(args.output / f"{name}.csv", rows)


if __name__ == "__main__":
    main()
