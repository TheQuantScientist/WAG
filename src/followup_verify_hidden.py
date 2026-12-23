"""Verify grid misses and sample the Cora figure with independent sparse solves."""

import csv
from functools import lru_cache
from pathlib import Path

import numpy as np

from experiments import independent_scores
from followup import model
from review_experiments import T0, write_csv


@lru_cache(maxsize=1)
def load(dataset, learner, seed):
    graph, scores, _, _, _ = model(dataset, learner, seed, 1024)
    return graph, scores


def verify(row):
    seed, node, count = (int(row[k]) for k in ("seed", "node", "resolution"))
    graph, sources = load(row["dataset"], row["learner"], seed)
    solved, _ = independent_scores(graph, sources, T0)
    reference = solved[node].argmax()

    def point(t):
        scores, error = independent_scores(graph, sources, t)
        margin = scores[node, reference] - np.max(np.delete(scores[node], reference))
        return margin, 2 * error

    endpoints = (.75, .9375) if count == 9 else (0., .984375)
    grid_lower = min(margin - error for margin, error in map(point, np.linspace(*endpoints, count)))
    t = float(row["witness"])
    margin, error = point(t)
    if grid_lower <= 0 or margin + error >= 0:
        raise RuntimeError(f"Independent solver failed to reproduce {row}")
    details = dict(row, independent_grid_lower=grid_lower, independent_witness_upper=margin + error)
    samples = []
    if row["dataset"] == "cora" and count == 257:
        a, b = (float(row[k]) for k in ("left", "right"))
        for t in sorted(set(np.r_[np.linspace(a, b, 33), t])):
            value, radius = point(t)
            samples.append(dict(t=t, margin=value, error=radius))
    return details, samples


def main():
    output = Path("results/followup")
    verified, samples = [], []
    for name in ("hidden_wide_cases.csv", "replay_witnesses.csv"):
        with (output / name).open(newline="") as input_file:
            for row in csv.DictReader(input_file):
                details, points = verify(row)
                verified.append(details)
                samples.extend(points)
    write_csv(output / "independent_hidden.csv", verified)
    write_csv(output / "cora_hidden_curve.csv", samples)
    print(f"Verified {len(verified)} grid misses with independent sparse solves")


if __name__ == "__main__":
    main()
