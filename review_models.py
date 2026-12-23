"""Audit graph-trained two-layer encoders on four public graph benchmarks."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from experiments import graph_and_attributes, split_indices
import numpy as np
from scipy.special import softmax

from review_certificate import RoundedHistory
from review_experiments import BAND, ORDERS, T0, clear_coefficients, evaluate, write_csv


def training_operator(graph, train, steps):
    degree = np.diff(graph.indptr)
    inject = np.zeros((len(degree), len(train)))
    inject[train, np.arange(len(train))] = 1.
    walk = inject
    for _ in range(steps):
        walk = (1 - T0) * inject + T0 * (graph.T @ (walk / degree[:, None]))
    return np.ascontiguousarray(walk.T)


def train_encoder(features, targets, operator, seed):
    rng = np.random.default_rng(seed)
    hidden = 32
    weights = [rng.normal(0., np.sqrt(2 / features.shape[1]), (features.shape[1], hidden)),
               np.zeros(hidden), rng.normal(0., 1 / np.sqrt(hidden), (hidden, targets.shape[1])),
               np.zeros(targets.shape[1])]
    first = [np.zeros_like(w) for w in weights]
    second = [np.zeros_like(w) for w in weights]
    for epoch in range(1, 101):
        w, bias, v, output_bias = weights
        z = features @ w + bias
        activation = np.maximum(z, 0.)
        logits = activation @ v + output_bias
        error = operator.T @ ((softmax(operator @ logits, axis=1) - targets) / len(targets))
        dh = (error @ v.T) * (z > 0)
        grads = [features.T @ dh + .001 * w, dh.sum(axis=0),
                 activation.T @ error + .001 * v, error.sum(axis=0)]
        for i, g in enumerate(grads):
            first[i] = .9 * first[i] + .1 * g
            second[i] = .999 * second[i] + .001 * (g * g)
            weights[i] -= .01 * first[i] / (1 - .9 ** epoch) / (np.sqrt(second[i] / (1 - .999 ** epoch)) + 1e-8)
    w, bias, v, output_bias = weights
    return np.maximum(features @ w + bias, 0.) @ v + output_bias


def trial(job):
    name, seed = job
    graph, x, y = graph_and_attributes(name)
    train, nodes = split_indices(y, seed, 1024)
    classes = np.unique(y)
    targets = (y[train, None] == classes).astype(float)
    results = []
    for steps in (10, 128):
        logits = train_encoder(x, targets, training_operator(graph, train, steps), seed)
        scores = (logits - logits.min()) / max(1e-12, np.ptp(logits))
        history = RoundedHistory(graph, scores, nodes, 256, ORDERS)
        labels = history.labels(T0)
        ids = np.arange(len(labels))
        if np.any(history.test_point(ids, labels, T0)[0] <= 0):
            raise RuntimeError("Graph-trained reference label is unresolved")
        finite = logits
        degree = np.diff(graph.indptr)
        for _ in range(steps):
            finite = (1 - T0) * logits + T0 * (graph @ finite) / degree[:, None]
        clear_coefficients()
        _, stable, witness = evaluate(history, labels, "rebased", *BAND, np.inf, max_depth=4)[-1]
        results.append(dict(dataset=name, seed=seed, training_steps=steps, audited=len(labels),
                            correct=int(np.sum(classes[labels] == y[nodes])),
                            finite_agree=int(np.sum(finite[nodes].argmax(axis=1) == labels)),
                            stable=stable, witnessed=witness, unresolved=len(labels) - stable - witness))
    return results


if __name__ == "__main__":
    jobs = product(("cora", "citeseer", "pubmed", "amazon_electronics_photo"), range(60, 64))
    with ProcessPoolExecutor(12) as pool:
        rows = [row for group in pool.map(trial, jobs) for row in group]
    write_csv(Path("results/reviewer/trained.csv"), rows)
    print(f"Completed {len(rows)} graph-trained model fits", flush=True)
