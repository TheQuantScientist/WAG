"""Paired split-block bootstrap for the final audit comparisons."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def paired_reduction(rows, baseline, proposal, quantity, denominator):
    pairs = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = row["dataset"], row["seed"], row["learner"], row.get("repeat", "0")
        pairs[key][row["method"]].append(row)
    by_graph_seed = defaultdict(list)
    for (graph, seed, _, _), pair in pairs.items():
        a, b = (pair[m] for m in (baseline, proposal))
        if len(a) != 1 or len(b) != 1 or a[0][denominator] != b[0][denominator]:
            raise ValueError(f"Incomplete or unequal paired split: {graph}, {seed}")
        by_graph_seed[graph, seed].append(
            (quantity(a[0]) - quantity(b[0]), int(a[0][denominator]))
        )
    graph_blocks = defaultdict(list)
    for (graph, _), parts in sorted(by_graph_seed.items()):
        graph_blocks[graph].append(np.sum(parts, axis=0))
    rng = np.random.default_rng(44279)
    trials = np.zeros((20000, 2))
    observed = np.zeros(2)
    for blocks in graph_blocks.values():
        values = np.array(blocks)
        samples = rng.integers(len(values), size=(len(trials), len(values)))
        trials += values[samples].sum(axis=1)
        observed += values.sum(axis=0)
    limits = np.quantile(100 * trials[:, 0] / trials[:, 1], [.025, .975])
    return dict(baseline=baseline, proposal=proposal, split_blocks=len(by_graph_seed),
                difference_pp=100 * observed[0] / observed[1], lo95_pp=limits[0], hi95_pp=limits[1])


def unresolved(row):
    return int(row["audited"]) - int(row["stable"]) - int(row["witnessed"])


def main():
    output = Path("results/followup")
    timed = load(output / "final_baselines.csv")
    replay = load(output / "replay.csv")
    fresh = load(Path("results/follow_up/public.csv"))
    fresh = [r for r in fresh if r["band"] == "wide" and r["depth"] == "4"
             and int(r["seed"]) >= 12 and r["method"] in {"signed_walk", "adaptive"}]
    results = [dict(metric="wide-depth4", **paired_reduction(
        fresh, "signed_walk", "adaptive", unresolved, "audited"))]
    for time in ("0.025", "0.075", "0.225"):
        selected = [r for r in timed if r["budget"] == time]
        for method in ("signed", "direct", "interval", "direct-full"):
            pair = [r for r in selected if r["method"] in {method, "rebased"}]
            results.append(dict(metric=time, **paired_reduction(
                pair, method, "rebased", unresolved, "audited")))
    for method in ("margin", "nine_point"):
        pair = [r for r in replay if r["method"] in {method, "certified"}]
        for metric in ("changed", "correct"):
            results.append(dict(metric=metric, **paired_reduction(
                pair, method, "certified", lambda r: int(r[metric]), "accepted")))
    with (output / "split_uncertainty.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
