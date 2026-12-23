"""Train a signed polynomial diffusion head and certify its damping path."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from itertools import product
from math import comb
from pathlib import Path

from experiments import LEARNERS, graph_and_attributes, initial_scores, split_indices
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from review_certificate import RoundedHistory, U
from review_experiments import write_csv


def bernstein_weights(gamma, a, b):
    a, b = Fraction(a), Fraction(b)
    h = len(gamma) - 1
    return np.array([
        [float(Fraction(float(weight)) * sum(
            a ** (k - s) * (b - a) ** s * Fraction(comb(k, s) * comb(j, s), comb(h, s))
            for s in range(min(j, k) + 1)
        )) for k, weight in enumerate(gamma)]
        for j in range(h + 1)
    ])


def fit_head(walks, targets):
    def objective(gamma):
        logits = 20 * (walks @ gamma)
        normalizer = logsumexp(logits, axis=1)
        rows = np.arange(len(targets))
        loss = (normalizer - logits[rows, targets]).mean() + .01 * (gamma @ gamma)
        residual = np.exp(logits - normalizer[:, None])
        residual[rows, targets] -= 1
        gradient = 20 * np.einsum("nc,nck->k", residual, walks) / len(targets) + .02 * gamma
        return loss, gradient

    fit = minimize(objective, np.zeros(walks.shape[-1]), jac=True, method="L-BFGS-B")
    if not fit.success or not np.any(fit.x):
        raise RuntimeError(f"Invalid polynomial fit: {fit.message}")
    return fit.x / np.abs(fit.x).sum()


def audit(walk_margins, gamma, pad):
    n = len(walk_margins)
    outcomes = np.zeros(n, dtype=np.int8)
    witnesses = np.zeros(n, dtype=bool)
    for t in (.5, 1.):
        weights = bernstein_weights(gamma, t, t)[:1]
        witnesses |= (walk_margins @ weights.T).min(axis=(1, 2)) < -pad

    def visit(ids, a, b, depth):
        coefficients = walk_margins[ids] @ bernstein_weights(gamma, a, b).T
        passing = coefficients.min(axis=(1, 2)) > pad
        unresolved = ids[~passing]
        if unresolved.size == 0:
            return passing
        middle = (a + b) / 2
        point = bernstein_weights(gamma, middle, middle)[:1]
        negative = (walk_margins[unresolved] @ point.T).min(axis=(1, 2)) < -pad
        witnesses[unresolved[negative]] = True
        if depth:
            left = visit(unresolved[~negative], a, middle, depth - 1)
            right = visit(unresolved[~negative], middle, b, depth - 1)
            passing[np.flatnonzero(~passing)[~negative]] = left & right
        return passing

    candidates = np.flatnonzero(~witnesses)
    outcomes[candidates[visit(candidates, .5, 1., 5)]] = 1
    if np.any(outcomes[witnesses]):
        raise RuntimeError("Polynomial certificate conflicts with point witness")
    outcomes[witnesses] = -1
    return outcomes


def run(job):
    dataset, learner, seed = job
    graph, features, targets = graph_and_attributes(dataset)
    train, nodes = split_indices(targets, seed, 768)
    scores, classes = initial_scores(features, targets, train, learner, seed)
    rng = np.random.default_rng(seed)
    allowed = np.ones(len(targets), dtype=bool)
    allowed[np.r_[train, nodes]] = False
    head_nodes = []
    for label in classes:
        pool = np.flatnonzero(allowed & (targets == label))
        head_nodes.extend(rng.choice(pool, min(20, len(pool)), replace=False))
    full = np.r_[head_nodes, nodes]
    history = RoundedHistory(graph, scores, full, 9, (1,))
    split = len(head_nodes)
    gamma = fit_head(history.walks[:split], np.searchsorted(classes, targets[head_nodes]))
    walks = history.walks[split:]
    labels = (walks @ gamma).argmax(axis=1)
    margins = walks[np.arange(len(nodes)), labels, None] - walks
    other = np.arange(len(classes))[None, :] != labels[:, None]
    margins = margins[other].reshape(len(nodes), len(classes) - 1, len(gamma))
    # Exact rational transforms are rounded once. Their row one-norms
    # are <= 2, since the basis coefficients of t^k are in [0,1].
    assert np.abs(gamma).sum() < 1.01
    pad = 4 * history.walk_error + 128 * len(gamma) * U
    if np.any((margins @ gamma).min(axis=1) <= pad):
        raise RuntimeError("Polynomial reference winner is unresolved")
    flags = audit(margins, gamma, pad)
    return dict(dataset=dataset, learner=learner, seed=seed, audited=len(nodes),
                certified=int((flags == 1).sum()), witnessed=int((flags == -1).sum()),
                unresolved=int((flags == 0).sum()), negatives=int((gamma < 0).sum()),
                correct=int((classes[labels] == targets[nodes]).sum()),
                coefficients=" ".join(float(x).hex() for x in gamma))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    datasets = ("cora", "citeseer", "pubmed", "amazon_electronics_photo")
    jobs = list(product(datasets, LEARNERS, range(96, 100)))
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(run, jobs))
    output = Path("results/followup")
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "polynomial.csv", rows)
    print(f"Completed {len(rows)} signed polynomial fits")


if __name__ == "__main__":
    main()
