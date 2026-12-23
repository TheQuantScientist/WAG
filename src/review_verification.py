"""Independent rational checks for the rounded audit."""

from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from itertools import repeat
from pathlib import Path
import argparse
import csv

from verification import exact_diffusion, np, csr_matrix
from review_certificate import RoundedHistory, down, up


def check(seed, interval_horner=False, full_direct=False):
    rng = np.random.default_rng(np.random.SeedSequence([99173, seed]))
    n = int(rng.integers(3, 10))
    c = int(rng.integers(2, 6))
    A = (rng.random((n, n)) < .35).astype(int)
    if seed % 2 == 0:
        A = np.maximum(A, A.T)
    np.fill_diagonal(A, 1)
    scores = rng.integers(0, 257, (n, c)) / 256
    exact_scores = [[Fraction(x) for x in row] for row in scores]
    ids = np.arange(n)
    degrees = (1, 4, 12, 48) if seed % 2 == 0 else (2, 6, 24, 64)
    history = RoundedHistory(csr_matrix(A.astype(float)), scores, ids,
                             (128, 256, 512, 1024)[seed % 4], degrees)
    if seed % 3 == 0:
        a, b = .875, 1 - 2. ** (-(5 + seed % 48))
    else:
        a, b = sorted(rng.choice(np.arange(128) / 128, 2, replace=False))
    values = np.linspace(a, b, 9)
    labels = history.labels(float(values[4]))
    bounds = [history.box(ids, labels, a, b, h, method)
              for h in degrees for method in ("rebased", "separate", "direct")]
    bounds.append(history.box(ids, labels, a, b, degrees[0], "signed"))
    if interval_horner:
        bounds.append(history.box(ids, labels, a, b, degrees[0], "interval"))
    if full_direct:
        bounds.append(history.box(ids, labels, a, b, degrees[0], "direct-full"))
    for t in values:
        exact = exact_diffusion(A, exact_scores, Fraction(float(t)))
        lower_truth = down(down(exact[ids, labels, None]) - up(exact))
        upper_truth = up(up(exact[ids, labels, None]) - down(exact))
        lower_truth[ids, labels] = upper_truth[ids, labels] = np.inf
        lo, hi = history.test_point(ids, labels, float(t))
        if (np.any(np.asarray(bounds) > lower_truth.min(axis=1))
                or np.any(lo > lower_truth.min(axis=1)) or np.any(hi < upper_truth.min(axis=1))):
            raise RuntimeError(f"Rounded envelope failed on exact trial {seed}, t={t}")
    return dict(seed=seed, nodes=n, points=len(values),
                interval_checks=n * len(values) * len(bounds),
                point_checks=2 * n * len(values))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval-horner", action="store_true")
    parser.add_argument("--full-direct", action="store_true")
    parser.add_argument("--trials", type=int, default=320)
    args = parser.parse_args()
    with ProcessPoolExecutor(8) as pool:
        rows = list(pool.map(check, range(args.trials), repeat(args.interval_horner), repeat(args.full_direct)))
    if args.full_direct:
        path = Path("results/followup/final_rational.csv")
    else:
        path = Path("results/followup/rational.csv" if args.interval_horner else "results/reviewer/rational.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), sum(row["interval_checks"] for row in rows),
          sum(row["point_checks"] for row in rows), flush=True)
