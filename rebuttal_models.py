"""Certify finite APPNP and compare frozen with independently refit encoders."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction
from functools import lru_cache
from itertools import product
import json
from math import comb
from pathlib import Path

from experiments import BANDS, graph_and_attributes, split_indices
import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import softmax

from final_statistics import load, paired_reduction
from rebuttal_audit import DEPLOY, OUTPUT, choose_band, validation_nodes, verdicts, write_rows
from review_certificate import RoundedHistory, U
from review_experiments import T0
from review_models import train_encoder, training_operator


MODEL_GRAPHS = ("cora", "citeseer", "pubmed", "amazon_electronics_photo", "roman_empire")
LEGACY_GRAPHS = MODEL_GRAPHS[:-1]
STEPS = 10
GRID = np.array([.25, .375, .5, .625, .75, .8125, .875, .9375, .96875])


def appnp_weights(t, steps=STEPS):
    weights = (1 - t) * t ** np.arange(steps + 1)
    weights[-1] = t ** steps
    return weights


@lru_cache(maxsize=4096)
def finite_coefficients(a, b):
    """Restrict the degree-10 APPNP weights with exact rational arithmetic."""
    a, width = Fraction(float(a)), Fraction(float(b)) - Fraction(float(a))
    powers = [
        [sum(a ** (k - s) * width ** s * Fraction(comb(k, s) * comb(j, s), comb(STEPS, s))
             for s in range(min(j, k) + 1)) for k in range(STEPS + 1)]
        for j in range(STEPS + 1)
    ]
    rows = [[x - y for x, y in zip(row, row[1:])] + [row[-1]] for row in powers]
    if not all(sum(row) == 1 and min(row) >= 0 for row in rows):
        raise ArithmeticError("APPNP coefficient weights are not a convex mixture")
    return np.asarray(rows, dtype=np.float64)


def audit_finite(graph, logits, nodes, band, reference):
    # Power-of-two scaling preserves raw margins to subnormal error.
    # The common offset rounds each scaled input by at most one unit roundoff.
    _, exponent = np.frexp(np.max(np.abs(logits)))
    scores = .5 + np.ldexp(logits, -int(exponent) - 1)
    history = RoundedHistory(graph, scores, nodes, STEPS + 1, (1,))
    weights = finite_coefficients(reference, reference)[0]
    labels = (history.walks @ weights).argmax(axis=1)
    pad = 2 * history.walk_error + 128 * (STEPS + 1) * U

    def margin(ids, coefficient):
        propagated = history.walks[ids] @ coefficient.T
        rows = np.arange(len(ids))
        differences = propagated[rows, labels[ids], None, :] - propagated
        differences[rows, labels[ids]] = np.inf
        return differences.min(axis=(1, 2))

    ref_margin = margin(np.arange(len(nodes)), weights[None, :])
    status, _, _ = verdicts(
        labels, band,
        lambda ids, a, b: np.nextafter(margin(ids, finite_coefficients(a, b)) - pad, -np.inf),
        lambda ids, t: np.nextafter(margin(ids, finite_coefficients(t, t)[:1]) + pad, np.inf),
        depth=10,
    )
    if np.any((ref_margin <= pad) & (status == 1)):
        raise RuntimeError("A certified reference is inconsistent with the interval")
    return labels, status


def walk_logits(p, raw, nodes):
    walk = raw
    walks = [walk[nodes]]
    for _ in range(STEPS):
        walk = p @ walk
        walks.append(walk[nodes])
    return walks


def predictions(walks, gamma):
    return sum(w * z for w, z in zip(gamma, walks, strict=True)).argmax(axis=1)


def train_wide(x, y, train, p, strength, seed, learn_weights=False, initialization="restart"):
    """Jointly optimize a 128-unit encoder and, for GPR, all signed hop weights."""
    num_classes = len(np.unique(y))
    rng = np.random.default_rng(seed)
    hidden = 128
    params = [
        rng.normal(0, np.sqrt(2 / x.shape[1]), (x.shape[1], hidden)),
        np.zeros(hidden),
        rng.normal(0, 1 / np.sqrt(hidden), (hidden, num_classes)),
        np.zeros(num_classes),
    ]
    if initialization == "signed_random":
        weight_rng = np.random.default_rng(np.random.SeedSequence([5393, seed]))
        gamma = weight_rng.uniform(-1, 1, STEPS + 1)
        gamma /= np.abs(gamma).sum()
    elif initialization == "identity":
        gamma = np.eye(1, STEPS + 1)[0]
    else:
        gamma = appnp_weights(strength)
    if learn_weights:
        params.append(gamma)
    m = [np.zeros_like(w) for w in params]
    v = [np.zeros_like(w) for w in params]
    pt = p.T.tocsr()
    truth = np.eye(num_classes)[y[train]]
    for epoch in range(1, 101):
        w, bias, head, output_bias = params[:4]
        z = x @ w + bias
        act = np.maximum(z, 0.)
        raw = act @ head + output_bias
        walks = walk_logits(p, raw, train)
        values = sum(c * walk for c, walk in zip(gamma, walks, strict=True))
        residual = (softmax(values, axis=1) - truth) / len(train)
        inject = np.zeros_like(raw)
        inject[train] = residual
        pullback = gamma[-1] * inject
        for coefficient in gamma[-2::-1]:
            pullback = pt @ pullback + coefficient * inject
        dh = (pullback @ head.T) * (z > 0.)
        grad = [x.T @ dh + .001 * w, dh.sum(axis=0),
                act.T @ pullback + .001 * head, pullback.sum(axis=0)]
        if learn_weights:
            grad.append(np.array([np.sum(walk * residual) for walk in walks]))
        for i, g in enumerate(grad):
            m[i] = .9 * m[i] + .1 * g
            v[i] = .999 * v[i] + .001 * g ** 2
            params[i] -= .01 * m[i] / (1 - .9 ** epoch) / (np.sqrt(v[i] / (1 - .999 ** epoch)) + 1e-8)
    w, bias, head, output_bias = params[:4]
    return np.maximum(x @ w + bias, 0.) @ head + output_bias, gamma.copy()


def normalize(graph):
    return graph.multiply(1. / np.diff(graph.indptr)[:, None]).tocsr()


def finite_rows(keys, graph, raw, test, truth, settings):
    p = normalize(graph)
    walks = walk_logits(p, raw, test)
    rows = []
    for name, band, ref in settings:
        labels, flags = audit_finite(graph, raw, test, band, ref)
        raw_labels = predictions(walks, appnp_weights(ref))
        # Independent deployed recurrence, with the raw logits as restart scores.
        propagated = raw
        for _ in range(STEPS):
            propagated = (1 - ref) * raw + ref * (p @ propagated)
        agreed = labels == propagated[test].argmax(axis=1)
        if not np.array_equal(labels, raw_labels) or not agreed.all():
            raise RuntimeError(f"Finite recurrence disagrees with cached polynomial {keys}")
        rows.append(dict(**keys, band=name, a=band[0], b=band[1], reference=ref,
                         audited=len(test), correct=int((labels == truth).sum()),
                         recurrence_agree=int(agreed.sum()), certified=int((flags == 1).sum()),
                         witnessed=int((flags == -1).sum()), unresolved=int((flags == 0).sum())))
    return rows


def legacy(job):
    dataset, seed = job
    graph, x, y = graph_and_attributes(dataset)
    train, test = split_indices(y, seed, 1024)
    y = np.searchsorted(np.unique(y), y)
    logits = train_encoder(x, np.eye(len(np.unique(y)))[y[train]],
                           training_operator(graph, train, STEPS), seed)
    settings = [(name, interval, T0) for name, interval in {**BANDS, "deployment": DEPLOY}.items()]
    return finite_rows(dict(dataset=dataset, seed=seed, model="APPNP32"), graph,
                       logits, test, y[test], settings)


def modern(job):
    dataset, seed = job
    graph, x, y = graph_and_attributes(dataset)
    train, test = split_indices(y, seed, 1024)
    val = validation_nodes(y, train, test, seed)
    y = np.searchsorted(np.unique(y), y)
    p = normalize(graph)
    anchor, _ = train_wide(x, y, train, p, T0, seed)
    held_out = np.r_[val, test]
    cached = walk_logits(p, anchor, held_out)
    keys = dict(dataset=dataset, seed=seed)
    rows = []
    for strength in GRID:
        weights = appnp_weights(strength)
        if strength == T0:
            refit = cached
        else:
            logits, _ = train_wide(x, y, train, p, strength, seed)
            refit = walk_logits(p, logits, held_out)
        for method, walk in (("frozen", cached), ("refit", refit)):
            predicted = predictions(walk, weights)
            rows.append(dict(**keys, model=method, t=strength, val_count=len(val),
                             val_correct=int((predicted[:len(val)] == y[val]).sum()),
                             test_count=len(test),
                             test_correct=int((predicted[len(val):] == y[test]).sum()),
                             coefficients=""))
    frozen_val = [row["val_correct"] for row in rows if row["model"] == "frozen"]
    left, center, right = choose_band(GRID, frozen_val, len(val))
    settings = [(name, interval, T0) for name, interval in {**BANDS, "deployment": DEPLOY}.items()]
    settings.append(("validation", (GRID[left], GRID[right]), GRID[center]))
    finite = finite_rows(dict(**keys, model="APPNP128"), graph, anchor, test, y[test], settings)
    gpr, gamma = train_wide(x, y, train, p, T0, seed, learn_weights=True)
    predicted = predictions(walk_logits(p, gpr, held_out), gamma)
    rows.append(dict(**keys, model="trained_GPR", t="", val_count=len(val),
                     val_correct=int((predicted[:len(val)] == y[val]).sum()),
                     test_count=len(test),
                     test_correct=int((predicted[len(val):] == y[test]).sum()),
                     coefficients=" ".join(float(c).hex() for c in gamma)))
    return finite, rows


def verify_finite():
    """Check finite certificates against a separate rational recurrence."""
    rng = np.random.default_rng(331)
    rows = []
    for sample in range(64):
        n = 3 + sample % 6
        adjacency = rng.random((n, n)) < .35
        np.fill_diagonal(adjacency, True)
        graph = csr_matrix(adjacency.astype(float))
        neighbors = [np.flatnonzero(row) for row in adjacency]
        raw = rng.integers(-32, 33, (n, 3)) / 32
        a, b = sorted(rng.choice(np.arange(1, 64) / 64, 2, replace=False))
        labels, status = audit_finite(graph, raw, np.arange(n), (a, b), (a + b) / 2)
        initial = [[Fraction(value) for value in row] for row in raw]
        verified = 0
        for i in range(17):
            t = Fraction(a) + (Fraction(b) - Fraction(a)) * Fraction(i, 16)
            scores = initial
            for _ in range(STEPS):
                scores = [
                    [(1 - t) * initial[j][c] +
                     t * sum(scores[l][c] for l in neighbors[j]) / len(neighbors[j])
                     for c in range(3)]
                    for j in range(n)
                ]
            for j in np.flatnonzero(status == 1):
                if any(scores[j][labels[j]] <= scores[j][c] for c in range(3) if c != labels[j]):
                    raise ArithmeticError(f"Rational finite recurrence contradicts certificate {sample}")
                verified += 1
        rows.append(dict(graph=sample, n=n, a=a, b=b, verified=verified))
    write_rows(OUTPUT / "appnp_exact_checks.csv", rows)
    print(f"Verified {sum(row['verified'] for row in rows)} finite node-point inequalities", flush=True)


def save_training_selection(training):
    """Choose a setting for each APPNP policy using validation accuracy alone."""
    by_fit = defaultdict(list)
    for row in training:
        by_fit[row["dataset"], row["seed"], row["model"]].append(row)
    selected = []
    for (_, _, model), rows in sorted(by_fit.items()):
        if model == "trained_GPR":
            selected.append(rows[0])
        else:
            selected.append(max(rows, key=lambda r: (int(r["val_correct"]),
                                                       -abs(float(r["t"]) - T0), -float(r["t"]))))
    write_rows(OUTPUT / "training_selection.csv", selected)
    pairs = [dict(**row, method=row["model"], learner="APPNP128")
             for row in selected if row["model"] != "trained_GPR"]
    write_rows(OUTPUT / "training_selection_uncertainty.csv", [
        paired_reduction(pairs, "refit", "frozen", lambda r: int(r["test_correct"]), "test_count")
    ])


def train_gpr_initializations(job):
    dataset, seed = job
    graph, x, y = graph_and_attributes(dataset)
    train, test = split_indices(y, seed, 1024)
    val = validation_nodes(y, train, test, seed)
    y = np.searchsorted(np.unique(y), y)
    p = normalize(graph)
    rows = []
    for init in ("identity", "signed_random"):
        raw, gamma = train_wide(x, y, train, p, T0, seed, learn_weights=True, initialization=init)
        combined = np.r_[val, test]
        predicted = predictions(walk_logits(p, raw, combined), gamma)
        rows.append(dict(dataset=dataset, seed=seed, initialization=init, val_count=len(val),
                         val_correct=int((predicted[:len(val)] == y[val]).sum()),
                         test_count=len(test),
                         test_correct=int((predicted[len(val):] == y[test]).sum()),
                         coefficients=" ".join(float(c).hex() for c in gamma)))
    return rows


def save_gpr_selection(rows):
    reference = OUTPUT / "training_selection.csv"
    if not reference.exists():
        return
    groups = defaultdict(list)
    for row in rows:
        groups[row["dataset"], int(row["seed"])].append(row)
    for row in load(reference):
        if row["model"] == "trained_GPR":
            key = row["dataset"], int(row["seed"])
            groups[key].append(dict(
                dataset=row["dataset"], seed=row["seed"], initialization="restart",
                val_count=row["val_count"], val_correct=row["val_correct"],
                test_count=row["test_count"], test_correct=row["test_correct"],
                coefficients=row["coefficients"],
            ))
    priority = {"restart": 2, "identity": 1, "signed_random": 0}
    write_rows(OUTPUT / "gpr_selection.csv", [
        max(group, key=lambda r: (int(r["val_correct"]), priority[r["initialization"]]))
        for _, group in sorted(groups.items())
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("legacy", "modern", "verify", "gpr"))
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    if args.task == "verify":
        verify_finite()
        return
    original = args.task == "legacy"
    jobs = list(product(LEGACY_GRAPHS if original else MODEL_GRAPHS,
                        range(60, 64) if original else range(104, 108)))
    completed = {}
    if args.checkpoint is not None:
        args.checkpoint.mkdir(parents=True, exist_ok=True)
        for job in jobs:
            path = args.checkpoint / f"{args.task}-{job[0]}-{job[1]}.json"
            if path.exists():
                completed[job] = json.loads(path.read_text(encoding="utf-8"))
    finite, training = [], []
    with ProcessPoolExecutor(args.workers) as pool:
        function = {"legacy": legacy, "modern": modern, "gpr": train_gpr_initializations}[args.task]
        tasks = {pool.submit(function, job): job
                 for job in jobs if job not in completed}
        for future in as_completed(tasks):
            job = tasks[future]
            result = future.result()
            if args.checkpoint is not None:
                path = args.checkpoint / f"{args.task}-{job[0]}-{job[1]}.json"
                staging = path.with_suffix(".tmp")
                staging.write_text(json.dumps(result), encoding="utf-8")
                staging.replace(path)
            completed[job] = result
            print(f"{args.task}: {len(completed)}/{len(jobs)} splits, completed {job}", flush=True)
    if args.task == "gpr":
        rows = [row for job in sorted(completed) for row in completed[job]]
        write_rows(OUTPUT / "gpr_initializations.csv", rows)
        save_gpr_selection(rows)
        return
    for result in completed.values():
        if original:
            finite.extend(result)
        else:
            finite.extend(result[0])
            training.extend(result[1])
    write_rows(OUTPUT / f"appnp_{args.task}.csv",
               sorted(finite, key=lambda row: (row["dataset"], row["seed"], row["band"])))
    if training:
        write_rows(OUTPUT / "training.csv", sorted(
            training, key=lambda row: (row["dataset"], row["seed"], row["model"], str(row["t"]))))
        save_training_selection(training)


if __name__ == "__main__":
    main()
