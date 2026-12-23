"""Validate audit bands and replay stability policies with strict verdicts."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import argparse
import csv

from experiments import (
    BANDS, DATASETS, LEARNERS, graph_and_attributes, independent_scores, initial_scores, split_indices,
)
import numpy as np

from certificate import WalkHistory, certify
from followup import certify_cover, score_grid
from review_certificate import RoundedHistory, U, point
from review_experiments import ORDERS, T0, clear_coefficients, order


OUTPUT = Path("results/rebuttal")
DEPLOY = (.75, .9375)
EPS = 1e-6


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        if rows:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def verdicts(labels, band, box, probe, depth, threshold=0.0):
    """Prove the minimum exceeds threshold, witness it below, or abstain."""
    result = np.zeros(len(labels), dtype=np.int8)
    witness = np.full(len(labels), np.nan)
    upper = np.full(len(labels), np.inf)

    def sample(ids, t):
        for start in range(0, len(ids), 128):
            batch = ids[start:start + 128]
            values = probe(batch, t)
            better = values < upper[batch]
            upper[batch[better]] = values[better]
            witness[batch[better]] = t

    ids = np.arange(len(labels))
    for t in band:
        sample(ids, t)
    pending = [(band[0], band[1], ids)]
    for level in range(depth + 1):
        children = []
        unresolved = np.zeros(len(ids), dtype=bool)
        for a, b, batch in pending:
            active = batch[upper[batch] >= threshold]
            if not len(active):
                continue
            active = np.concatenate([
                chunk[box(chunk, a, b) <= threshold]
                for chunk in np.array_split(active, (len(active) + 127) // 128)
            ])
            mid = (a + b) / 2
            sample(active, mid)
            active = active[upper[active] >= threshold]
            unresolved[active] = True
            if len(active) and level < depth:
                children.extend(((a, mid, active), (mid, b, active)))
        if not children:
            break
        pending = children
    result[~unresolved] = 1
    result[upper < threshold] = -1
    return result, witness, upper


def restart_audit(history, labels, band, depth=8, threshold=0.0):
    return verdicts(
        labels, band,
        lambda ids, a, b: history.box(ids, labels[ids], a, b, order(a, b), "rebased"),
        lambda ids, t: history.test_point(ids, labels[ids], t)[1], depth, threshold,
    )


def validation_nodes(y, train, test, seed):
    rng = np.random.default_rng(np.random.SeedSequence([9347, seed]))
    return rng.permutation(np.setdiff1d(np.arange(len(y)), np.r_[train, test]))[:512]


def choose_band(grid, correct, n):
    """Connected tested component within one accuracy point of the validation best."""
    correct = np.asarray(correct)
    best = np.flatnonzero(correct == correct.max())
    center = best[np.argmin(np.abs(grid[best] - T0))]
    eligible = (correct.max() - correct) * 100 <= n
    left = right = center
    while left > 0 and eligible[left - 1]:
        left -= 1
    while right + 1 < len(grid) and eligible[right + 1]:
        right += 1
    return int(left), int(center), int(right)


def selection_rows(keys, methods, flags, truth):
    return [
        dict(**keys, method=method, accepted=len(ids), correct=int(truth[ids].sum()),
             certified=int((flags[ids] == 1).sum()), witnessed=int((flags[ids] == -1).sum()),
             unresolved=int((flags[ids] == 0).sum()), audited=len(truth))
        for method, ids in methods.items()
    ]


def interpolate_grid(bounds, scores, labels, grid):
    """Certify each cell by the second derivative interpolation remainder."""
    spread = np.array([
        np.ptp(scores[:, c, None] - scores, axis=0).max() + 8 * U
        for c in range(scores.shape[1])
    ])[labels]
    h = np.diff(grid)
    remainder = spread[:, None] * h**2 / (4 * (1 - grid[1:])**2)
    lower = np.minimum(bounds[:, :-1], bounds[:, 1:])
    return (lower > np.nextafter(remainder + 32 * U, np.inf)).all(axis=1)


def replay_and_bands(job):
    dataset, learner, seed = job
    keys = dict(dataset=dataset, learner=learner, seed=seed)
    graph, features, y = graph_and_attributes(dataset)
    train, test = split_indices(y, seed, 1024)
    val = validation_nodes(y, train, test, seed)
    scores, classes = initial_scores(features, y, train, learner, seed)
    clear_coefficients()
    history = RoundedHistory(graph, scores, np.r_[test, val], 256, ORDERS)
    labels = history.labels(T0)
    ids = np.arange(len(test))
    anchor_floor, _ = history.test_point(ids, labels[ids], T0)
    if np.any(anchor_floor <= 0):
        raise RuntimeError(f"Uncertain reference {keys}")
    grid33 = np.linspace(*DEPLOY, 33)
    bounds = np.column_stack([
        np.concatenate([history.test_point(batch, labels[batch], t)[0]
                        for batch in np.array_split(ids, 8)])
        for t in grid33
    ])
    floors = {9: bounds[:, ::4].min(axis=1), 33: bounds.min(axis=1)}
    eligible = ids[floors[9] > 0]
    accepted = eligible[certify_cover(history, labels, *DEPLOY, eligible, depth=3)]
    ranked = np.argsort(-anchor_floor, kind="stable")
    selected = {"certificate": accepted, "reference_margin": ranked[:len(accepted)]}
    for n, floor in floors.items():
        for threshold in (0.0, 5e-5, 1e-4):
            selected[f"grid{n}_floor{threshold:g}"] = ranked[floor[ranked] > threshold][:len(accepted)]
    for stride in (4, 1):
        passed = interpolate_grid(bounds[:, ::stride], scores, labels[ids], grid33[::stride])
        selected[f"interpolation{len(grid33[::stride])}"] = ids[passed]
    flags, locations, upper = restart_audit(history, labels[ids], DEPLOY, depth=10)
    if np.any(flags[accepted] == -1):
        raise RuntimeError(f"Contradiction for accepted certificates {keys}")
    flags[accepted] = 1
    for method in ("interpolation9", "interpolation33"):
        if np.any(flags[selected[method]] == -1):
            raise RuntimeError(f"Contradiction for interpolation certificates {keys}")
        flags[selected[method]] = 1
    truth = classes[labels[ids]] == y[test]
    replay = selection_rows(keys, selected, flags, truth)
    cases = []
    for i in ids[flags[:len(ids)] == -1]:
        passed = [method for method, batch in selected.items()
                  if method.startswith("grid") and i in batch]
        if passed:
            cases.append(dict(**keys, node=int(test[i]), witness=locations[i], upper=upper[i],
                              grid9_lower=floors[9][i], grid33_lower=floors[33][i],
                              methods=";".join(passed)))
    bands, profile = measure_bands(keys, graph, scores, history, classes, y, test, val)
    return replay, cases, bands, profile


def measure_bands(keys, graph, scores, history, classes, y, test, val):
    ids = np.arange(len(test))
    grid = np.arange(16, 63) / 64
    grid_scores = np.concatenate([
        score_grid(history, chunk, grid)
        for chunk in np.array_split(np.arange(len(test) + len(val)), 12)
    ])
    grid_labels = grid_scores.argmax(axis=1)
    top = np.partition(grid_scores, -2, axis=1)[:, -2:, :]
    uncertain = np.zeros_like(grid_labels, dtype=bool)
    for j, t in enumerate(grid):
        tail = np.nextafter(t**history.hops + history.pad + 32 * history.hops * U, np.inf)
        ambiguous = np.flatnonzero(top[:, 1, j] - top[:, 0, j] <= tail)
        if len(ambiguous):
            lower, _ = history.test_point(ambiguous, grid_labels[ambiguous, j], t)
            remaining = ambiguous[lower <= 0]
            if len(remaining):
                accurate, error = independent_scores(graph, scores, t)
                accurate = accurate[np.r_[test, val][remaining]]
                grid_labels[remaining, j] = accurate.argmax(axis=1)
                top_two = np.partition(accurate, -2, axis=1)[:, -2:]
                uncertain[remaining, j] = top_two[:, 1] - top_two[:, 0] <= 2 * error
    test_correct = (classes[grid_labels[:len(ids)]] == y[test, None]).sum(axis=0)
    val_correct = (classes[grid_labels[len(ids):]] == y[val, None]).sum(axis=0)
    left, center, right = choose_band(grid, val_correct, len(val))
    empirical_band = (grid[left], grid[right])
    bands = []
    for name, band in {**BANDS, "validation": empirical_band}.items():
        ref = float(grid[center]) if name == "validation" else T0
        ref_labels = history.labels(ref)[ids]
        outcome, _, _ = restart_audit(history, ref_labels, band)
        stable = outcome[ids] == 1
        retained_correct = stable & (classes[ref_labels[ids]] == y[test])
        included = (grid >= band[0]) & (grid <= band[1])
        bands.append(dict(**keys, band=name, a=band[0], b=band[1], reference=ref,
                          audited=len(ids), certified=int(stable.sum()),
                          witnessed=int((outcome[ids] == -1).sum()),
                          unresolved=int((outcome[ids] == 0).sum()),
                          certified_correct=int(retained_correct.sum()),
                          val_count=len(val), val_min=int(val_correct[included].min()),
                          val_max=int(val_correct[included].max()),
                          test_min=int(test_correct[included].min()),
                          test_max=int(test_correct[included].max())))
    profile = [
        dict(**keys, t=t, val_count=len(val), val_correct=int(vc),
             val_uncertain=int(uncertain[len(ids):, j].sum()), test_count=len(ids),
             test_correct=int(tc), test_uncertain=int(uncertain[:len(ids), j].sum()))
        for j, (t, vc, tc) in enumerate(zip(grid, val_correct, test_correct, strict=True))
    ]
    return bands, profile


def arxiv_bands(seed):
    from review_arxiv import load_arxiv_split

    graph, scores, test, classes, y, year = load_arxiv_split(seed)
    rng = np.random.default_rng(np.random.SeedSequence([9347, seed]))
    val = rng.choice(np.flatnonzero(year == 2018), 512, replace=False)
    keys = dict(dataset="ogbn-arxiv", learner="logistic", seed=seed)
    history = RoundedHistory(graph, scores, np.r_[test, val], 256, ORDERS)
    return measure_bands(keys, graph, scores, history, classes, y, test, val)


def near_tie(job):
    dataset, learner, seed, expected = job
    graph, features, y = graph_and_attributes(dataset)
    train, nodes = split_indices(y, seed, 1024)
    scores, _ = initial_scores(features, y, train, learner, seed)
    legacy = WalkHistory.from_graph(graph, scores, nodes, hops=256, degrees=ORDERS)
    reference = legacy.point_interval(np.arange(len(nodes)), T0)[0].argmax(axis=1)
    outcome, _, _ = certify(legacy, reference, BANDS["wide"], "adaptive", 4)[-1]
    unresolved = np.flatnonzero(outcome == 0)
    if len(unresolved) != expected:
        raise RuntimeError(f"Historical unresolved count differs for {job}: {len(unresolved)}")
    clear_coefficients()
    history = RoundedHistory(graph, scores, nodes[unresolved], 256, ORDERS)
    ref = reference[unresolved]
    below_plus, _, _ = restart_audit(history, ref, BANDS["wide"], 13, EPS)
    below_minus, _, _ = restart_audit(history, ref, BANDS["wide"], 13, -EPS)
    strict, t, upper = restart_audit(history, ref, BANDS["wide"], 13)
    return [
        dict(dataset=dataset, learner=learner, seed=seed, node=int(node), label=int(c),
             margin_vs_plus_eps=int(p), margin_vs_minus_eps=int(m), verdict=int(v),
             probe=t_i, minimum_upper=u)
        for node, c, p, m, v, t_i, u in zip(
            nodes[unresolved], ref, below_plus, below_minus, strict, t, upper, strict=True
        )
    ]


def check_near_tie_witnesses(rows):
    checks = []
    for row in rows:
        if int(row["verdict"]) != -1:
            continue
        dataset, learner, seed = row["dataset"], row["learner"], int(row["seed"])
        node, label, t = int(row["node"]), int(row["label"]), float(row["probe"])
        graph, x, y = graph_and_attributes(dataset)
        train, _ = split_indices(y, seed, 1024)
        scores, _ = initial_scores(x, y, train, learner, seed)
        decision, error = independent_scores(graph, scores, t)
        upper = decision[node, label] - np.delete(decision[node], label).max() + 2 * error
        if upper >= -EPS:
            raise RuntimeError(f"Independent sparse solve does not verify {row}")
        history = RoundedHistory(graph, scores, [node], 256, ORDERS)
        grid_columns = {}
        for count in (33, 65, 257):
            bounds = [history.test_point(np.array([0]), np.array([label]), point_t)
                      for point_t in np.linspace(*BANDS["wide"], count)]
            grid_columns[f"grid{count}_minimum_lower"] = min(lo[0] for lo, _ in bounds)
            grid_columns[f"grid{count}_minimum_upper"] = min(hi[0] for _, hi in bounds)
        checks.append(dict(dataset=dataset, learner=learner, seed=seed, node=node,
                           t=t, independent_upper=upper, **grid_columns))
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("replay", "near-tie", "arxiv"))
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    if args.task == "arxiv":
        bands, profile = [], []
        with ProcessPoolExecutor(min(args.workers, 4)) as pool:
            for seed, result in zip(range(60, 64), pool.map(arxiv_bands, range(60, 64)), strict=True):
                bands.extend(result[0])
                profile.extend(result[1])
                write_rows(OUTPUT / "arxiv_bands.csv", bands)
                write_rows(OUTPUT / "arxiv_accuracy_profile.csv", profile)
                print(f"ogbn-arxiv: completed seed {seed}", flush=True)
        return
    if args.task == "near-tie":
        with Path("results/follow_up/public.csv").open(newline="", encoding="utf-8") as handle:
            archived = [r for r in csv.DictReader(handle) if r["band"] == "wide"
                        and r["method"] == "adaptive" and r["depth"] == "4"
                        and 12 <= int(r["seed"]) < 24]
        jobs = [(r["dataset"], r["learner"], int(r["seed"]), int(r["unresolved"]))
                for r in archived if int(r["unresolved"])]
        if sum(job[-1] for job in jobs) != 102:
            raise RuntimeError("Archive does not match manuscript unresolved count")
        with ProcessPoolExecutor(args.workers) as pool:
            rows = []
            for i, batch in enumerate(pool.map(near_tie, jobs), 1):
                rows.extend(batch)
                if i % 16 == 0 or i == len(jobs):
                    print(f"near-tie: {i}/{len(jobs)} splits", flush=True)
        write_rows(OUTPUT / "near_ties.csv", rows)
        write_rows(OUTPUT / "near_tie_witness_checks.csv", check_near_tie_witnesses(rows))
        return
    jobs = list(product(DATASETS, LEARNERS, range(76, 84)))
    results = [[], [], [], []]
    with ProcessPoolExecutor(args.workers) as pool:
        for i, batch in enumerate(pool.map(replay_and_bands, jobs), 1):
            for target, source in zip(results, batch, strict=True):
                target.extend(source)
            if i % 8 == 0 or i == len(jobs):
                print(f"replay and bands: {i}/{len(jobs)} splits", flush=True)
    for name, rows in zip(("replay", "replay_witnesses", "bands", "accuracy_profile"), results, strict=True):
        write_rows(OUTPUT / f"{name}.csv", rows)
    from final_statistics import paired_reduction

    write_rows(OUTPUT / "coverage_uncertainty.csv", [
        paired_reduction([r for r in results[0] if r["method"] in ("certificate", comparator)],
                         "certificate", comparator, lambda row: row["certified"], "audited")
        for comparator in ("interpolation9", "interpolation33")
    ])


if __name__ == "__main__":
    main()
