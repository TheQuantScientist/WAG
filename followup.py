"""End-to-end timings, deployment replay, and a search for hidden reversals."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from time import perf_counter

from experiments import DATASETS, LEARNERS, graph_and_attributes, initial_scores, split_indices
import numpy as np
from scipy.sparse import coo_matrix

from review_certificate import RoundedHistory, point
from review_experiments import BAND, BUDGETS, ORDERS, T0, clear_coefficients, evaluate, order, write_csv


def peak_mebibytes():
    if __import__("os").name != "nt":
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    import ctypes as c

    class MemoryCounters(c.Structure):
        _fields_ = [("cb", c.c_ulong), ("faults", c.c_ulong)] + [
            (field, c.c_size_t) for field in ("peak", "current", "quota_peak_paged",
                                               "quota_paged", "quota_peak_nonpaged",
                                               "quota_nonpaged", "pagefile", "peak_pagefile")
        ]

    kernel = c.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = c.c_void_p
    query = c.WinDLL("psapi").GetProcessMemoryInfo
    query.argtypes = (c.c_void_p, c.POINTER(MemoryCounters), c.c_ulong)
    counters = MemoryCounters()
    counters.cb = c.sizeof(counters)
    if not query(kernel.GetCurrentProcess(), c.byref(counters), counters.cb):
        raise c.WinError()
    return counters.peak / 2 ** 20


def model(dataset, learner, seed, count):
    graph, features, targets = graph_and_attributes(dataset)
    train, nodes = split_indices(targets, seed, count)
    scores, classes = initial_scores(features, targets, train, learner, seed)
    return graph, scores, nodes, classes, targets[nodes]


def cost(job):
    dataset, learner, seed = job
    graph, scores, nodes, _, _ = model(dataset, learner, seed, 1024)
    rows = []
    for grouped in (bool(seed % 2), not bool(seed % 2)):
        clear_coefficients()
        start = perf_counter()
        history = RoundedHistory(graph, scores, nodes, 256, ORDERS, grouped=grouped)
        cache = perf_counter() - start
        labels = history.labels(T0)
        if np.any(history.test_point(np.arange(len(labels)), labels, T0)[0] <= 0):
            raise RuntimeError("Unresolved reference")
        _, stable, witness = evaluate(history, labels, "rebased", *BAND, np.inf, max_depth=4)[-1]
        rows.append(dict(dataset=dataset, learner=learner, seed=seed, grouped=int(grouped),
                         cache=cache, seconds=perf_counter() - start, stable=stable,
                         witness=witness, audited=len(nodes)))
        del history
    if (rows[0]["stable"], rows[0]["witness"]) != (rows[1]["stable"], rows[1]["witness"]):
        raise RuntimeError("Grouping altered verdict totals")
    return rows


def baselines(job, *, full_degree=False):
    dataset, learner, seed = job
    graph, scores, nodes, _, _ = model(dataset, learner, seed, 1024)
    history = RoundedHistory(graph, scores, nodes, 256, ORDERS)
    labels = history.labels(T0)
    if np.any(history.test_point(np.arange(len(labels)), labels, T0)[0] <= 0):
        raise RuntimeError("Unresolved reference")
    methods = ("signed", "direct", "interval", "rebased")
    if full_degree:
        methods += ("direct-full",)
    rows = []
    for repeat in range(2):
        for offset in range(len(methods)):
            method = methods[(seed + 2 * repeat + offset) % len(methods)]
            clear_coefficients()
            limit = np.inf if full_degree else BUDGETS[-1]
            snapshots = evaluate(history, labels, method, *BAND, limit)
            for budget in BUDGETS:
                seconds, stable, witnessed = [snap for snap in snapshots if snap[0] <= budget][-1]
                row = dict(dataset=dataset, learner=learner, seed=seed, repeat=repeat,
                           method=method, budget=budget, audited=len(labels),
                           stable=stable, witnessed=witnessed)
                if full_degree:
                    row["seconds"] = seconds
                rows.append(row)
            if full_degree:
                for name, snapshot in (("root", snapshots[2]), ("completed", snapshots[-1])):
                    seconds, stable, witnessed = snapshot
                    rows.append(dict(dataset=dataset, learner=learner, seed=seed, repeat=repeat,
                                     method=method, budget=name, audited=len(labels),
                                     stable=stable, witnessed=witnessed, seconds=seconds))
    return rows


def final_baselines(job):
    return baselines(job, full_degree=True)


def certify_cover(history, labels, a, b, ids, depth=0):
    passed = np.empty(len(ids), dtype=bool)
    for k in range(0, len(ids), 128):
        batch = ids[k:k + 128]
        passed[k:k + len(batch)] = history.box(batch, labels[batch], a, b, order(a, b), "rebased") > 0
    if depth and not passed.all():
        bad = ids[~passed]
        middle = (a + b) / 2
        passing_left = certify_cover(history, labels, a, middle, bad, depth - 1)
        passing_right = certify_cover(history, labels, middle, b, bad[passing_left], depth - 1)
        passing_left[passing_left] = passing_right
        passed[~passed] = passing_left
    return passed


def score_grid(history, ids, strengths):
    coefficients = np.concatenate([point(float(t), history.hops)[:, :-1] for t in strengths])
    return history.walks[ids] @ coefficients.T


def find_hidden(history, labels, a, b, resolution=65):
    coarse = np.linspace(a, b, resolution)
    # Sixteen interior subdivisions per coarse cell. Exact point tests
    # below verify each accepted case against the full coarse grid.
    fine = np.linspace(a, b, 16 * (resolution - 1) + 1)
    found = []
    for offset in range(0, len(labels), 128):
        ids = np.arange(offset, min(len(labels), offset + 128))
        nominal = labels[ids]
        fits = (score_grid(history, ids, coarse).argmax(axis=1) == nominal[:, None]).all(axis=1)
        ids = ids[fits]
        if not len(ids):
            continue
        scores = score_grid(history, ids, fine)
        rows = np.arange(len(ids))
        margins = scores[rows, labels[ids]] - scores.max(axis=1)
        for j in np.flatnonzero(margins.min(axis=1) < -1e-9):
            single = ids[j:j + 1]
            t = float(fine[margins[j].argmin()])
            upper = history.test_point(single, labels[single], t)[1][0]
            if upper >= 0:
                continue
            minimum = min(history.test_point(single, labels[single], float(s))[0][0] for s in coarse)
            if minimum > 0:
                index = np.searchsorted(coarse, t) - 1
                found.append((int(single[0]), t, float(upper), float(minimum),
                              float(coarse[index]), float(coarse[index + 1])))
    return found


def hidden_wide(job):
    dataset, learner, seed = job
    graph, scores, nodes, _, _ = model(dataset, learner, seed, 1024)
    history = RoundedHistory(graph, scores, nodes, 512, ORDERS)
    labels = history.labels(T0)
    found = []
    for resolution in (65, 257):
        for i, t, hi, lo, left, right in find_hidden(history, labels, 0., .984375, resolution):
            found.append(dict(dataset=dataset, learner=learner, seed=seed, node=int(nodes[i]),
                              resolution=resolution, witness=t, upper=hi, grid_lower=lo,
                              left=left, right=right))
    return dict(dataset=dataset, learner=learner, seed=seed, audited=len(nodes),
                missed65=sum(r["resolution"] == 65 for r in found),
                missed257=sum(r["resolution"] == 257 for r in found)), found


def replay(job, *, audit_sparse_only=False):
    dataset, learner, seed = job
    graph, scores, nodes, classes, y = model(dataset, learner, seed, 1024)
    history = RoundedHistory(graph, scores, nodes, 256, ORDERS)
    labels = history.labels(T0)
    ids = np.arange(len(labels))
    classes_at_ref = classes[labels]
    reference_floor, _ = history.test_point(ids, labels, T0)
    if not np.all(reference_floor > 0):
        raise RuntimeError("Unresolved reference")
    hidden = []
    for resolution in (() if audit_sparse_only else (65, 257)):
        for i, t, hi, lo, left, right in find_hidden(history, labels, *BAND, resolution):
            hidden.append(dict(dataset=dataset, learner=learner, seed=seed, node=int(nodes[i]),
                               resolution=resolution, witness=t, upper=hi, grid_lower=lo, left=left, right=right))
    domain = (.75, .9375)
    testing = np.linspace(*domain, 129)
    dense = np.concatenate([score_grid(history, chunk, testing).argmax(axis=1)
                            for chunk in np.array_split(ids, 8)])
    changed = (dense != labels[:, None]).any(axis=1)
    sampled = (dense[:, ::16] == labels[:, None]).all(axis=1)
    eligible = ids[sampled]
    proved = np.zeros(len(ids), dtype=bool)
    proved[eligible] = certify_cover(history, labels, *domain, eligible, depth=3)
    if changed[proved].any():
        raise RuntimeError("Replay contradiction")
    n = int(proved.sum())
    ranked = np.argsort(-reference_floor, kind="stable")
    matching = {"certified": ids[proved], "margin": ranked[:n],
                "nine_point": ranked[sampled[ranked]][:n]}
    for i in matching["nine_point"][changed[matching["nine_point"]]]:
        one = ids[i:i + 1]
        coarse = testing[::16]
        lower = min(history.test_point(one, labels[one], float(t))[0][0] for t in coarse)
        witnesses = [(t, history.test_point(one, labels[one], float(t))[1][0])
                     for t in testing[dense[i] != labels[i]]]
        t, upper = min(witnesses, key=lambda item: item[1])
        if lower <= 0 or upper >= 0:
            raise RuntimeError("Deployment replay lacks strict point bounds")
        j = int(np.searchsorted(coarse, t))
        hidden.append(dict(dataset=dataset, learner=learner, seed=seed, node=int(nodes[i]),
                           resolution=9, witness=t, upper=upper, grid_lower=lower,
                           left=coarse[j - 1], right=coarse[j]))
    rows = []
    for method, accepted in matching.items():
        rows.append(dict(dataset=dataset, learner=learner, seed=seed, method=method,
                         audited=len(ids), accepted=len(accepted),
                         changed=int(changed[accepted].sum()),
                         correct=int((classes_at_ref[accepted] == y[accepted]).sum())))
    return rows, hidden


def million(seed):
    n = 1_000_000
    classes = 5
    rng = np.random.default_rng(seed)
    group = n // classes
    row = np.arange(n, dtype=np.int32)
    block, offset = row // group, row % group
    destination = [row, block * group + (offset + 1) % group]
    destination += [block * group + rng.integers(group, size=n, dtype=np.int32) for _ in range(2)]
    destination += [rng.integers(n, size=n, dtype=np.int32)]
    start = perf_counter()
    graph = coo_matrix((np.ones(len(destination) * n), (np.tile(row, len(destination)),
                                                        np.concatenate(destination))), shape=(n, n)).tocsr()
    graph = graph.maximum(graph.T)
    graph.data.fill(1.)
    graph.sort_indices()
    prep = perf_counter() - start
    scores = rng.gamma(1., 1., (n, classes))
    scores[row, block] += 2.
    scores /= scores.sum(axis=1)[:, None]
    nodes = rng.choice(n, 1024, replace=False)
    start = perf_counter()
    history = RoundedHistory(graph, scores, nodes, 128, ORDERS)
    cache = perf_counter() - start
    labels = history.labels(T0)
    assert np.all(history.test_point(np.arange(len(labels)), labels, T0)[0] > 0)
    _, stable, witness = evaluate(history, labels, "rebased", *BAND, np.inf, max_depth=4)[-1]
    return dict(seed=seed, nodes=n, nonzeros=graph.nnz, audited=len(nodes), stable=stable,
                witness=witness, preprocessing=prep, cache=cache,
                seconds=perf_counter() - start + prep, peak_mib=peak_mebibytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("cost", "baselines", "final_baselines", "replay", "replay_witness", "hidden", "million"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--start", type=int, default=76)
    args = parser.parse_args()
    out = Path("results/followup")
    out.mkdir(parents=True, exist_ok=True)
    if args.mode == "replay_witness":
        cases = []
        for job in (("citeseer", "logistic", 79), ("roman_empire", "mlp", 76)):
            _, witnesses = replay(job, audit_sparse_only=True)
            cases.extend(witnesses)
        write_csv(out / "replay_witnesses.csv", cases)
        return
    function = {"cost": cost, "baselines": baselines, "final_baselines": final_baselines, "replay": replay,
                "hidden": hidden_wide, "million": million}[args.mode]
    seeds = range(args.start, args.start + args.seeds)
    jobs = list(seeds) if args.mode == "million" else list(product(DATASETS, LEARNERS, seeds))
    results, hidden = [], []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, result in enumerate(pool.map(function, jobs), start=1):
            if args.mode == "replay":
                rows, cases = result
                results.extend(rows)
                hidden.extend(cases)
                write_csv(out / "replay_grid_misses.csv", hidden)
            elif args.mode == "hidden":
                row, cases = result
                results.append(row)
                hidden.extend(cases)
                write_csv(out / "hidden_wide_cases.csv", hidden)
            elif args.mode in ("cost", "baselines", "final_baselines"):
                results.extend(result)
            else:
                results.append(result)
            name = "hidden_summary" if args.mode == "hidden" else args.mode
            write_csv(out / f"{name}.csv", results)
            if i == len(jobs) or i % 8 == 0:
                print(f"{args.mode}: {i}/{len(jobs)} splits, {len(hidden)} hidden cases", flush=True)


if __name__ == "__main__":
    main()
