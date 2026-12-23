"""Reproduce the graph benchmark and independent sparse-solve audit."""

import os

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
from pathlib import Path
from time import perf_counter, process_time
import warnings

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import LinearOperator, bicgstab, gmres
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import normalize

from certificate import WalkHistory, certify, grid_witness

ROOT = Path(__file__).resolve().parents[1]
DATASETS = (
    "cora", "citeseer", "pubmed", "amazon_electronics_photo", "amazon_electronics_computers",
    "ms_academic_cs", "amazon_ratings", "roman_empire",
)
BANDS = {"wide": (.25, .9375), "medium": (.625, .9375), "high": (.8125, .96875)}
REFERENCE = .875
LEARNERS = ("logistic", "mlp")
HOPS = 256


@lru_cache(maxsize=1)
def graph_and_attributes(name):
    with np.load(ROOT / "data" / f"{name}.npz", allow_pickle=False) as raw:
        if "node_features" in raw:
            features = raw["node_features"].astype(np.float64)
            labels = raw["node_labels"].astype(int)
            edges = raw["edges"]
            if edges.shape[0] == 2:
                edges = edges.T
            a = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(labels), len(labels))).tocsr()
        else:
            a = csr_matrix((raw["adj_data"], raw["adj_indices"], raw["adj_indptr"]), shape=raw["adj_shape"])
            features = csr_matrix((raw["attr_data"], raw["attr_indices"], raw["attr_indptr"]), shape=raw["attr_shape"])
            labels = raw["labels"].astype(int)
    a = a.maximum(a.T).astype(np.float64)
    a.data.fill(1.)
    a.setdiag(1.)
    a.sort_indices()
    return a, normalize(features.astype(np.float64), norm="l2"), labels


def split_indices(y, seed, audit_count):
    rng = np.random.default_rng(np.random.SeedSequence([15695, seed]))
    train = np.concatenate([rng.permutation(np.flatnonzero(y == label))[:20] for label in np.unique(y)])
    test = rng.permutation(np.setdiff1d(np.arange(len(y)), train))[:audit_count]
    return rng.permutation(train), test


def initial_scores(features, y, train, learner, seed):
    if learner == "logistic":
        model = LogisticRegression(C=4., max_iter=250, random_state=seed)
    else:
        model = MLPClassifier(hidden_layer_sizes=(64,), learning_rate_init=.01, alpha=.001,
                              max_iter=140, tol=1e-5, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(features[train], y[train])
    return model.predict_proba(features), model.classes_


def independent_scores(graph, initial, t):
    deg = np.asarray(graph.sum(axis=1)).ravel()
    operator = LinearOperator(graph.shape, matvec=lambda x: x - t * ((graph @ x) / deg), dtype=np.float64)
    right = (1 - t) * initial
    result = np.empty_like(initial)
    for c in range(initial.shape[1]):
        answer, status = bicgstab(operator, right[:, c], rtol=1e-12, atol=1e-13)
        if status != 0:
            answer, status = gmres(operator, right[:, c], rtol=1e-12, atol=1e-13)
        if status != 0:
            raise RuntimeError(f"Independent linear solver failed at {t}")
        result[:, c] = answer
    residual = right - result + t * ((graph @ result) / deg[:, None])
    error = np.max(np.abs(residual)) / (1 - t) + 1e-10
    if error > 1e-7:
        raise RuntimeError(f"Independent audit residual is too large ({error})")
    return result, float(error)


def direct_audit(graph, initial, ids, ref, stable, witness, interval, seed):
    rng = np.random.default_rng(np.random.SeedSequence([731, seed]))
    solved_at = np.r_[interval, np.sort(rng.uniform(*interval, size=11))]
    checks = 0
    largest_error = 0.
    for t in solved_at:
        exact, error = independent_scores(graph, initial, t)
        tested = exact[ids[stable]]
        incumbent = tested[np.arange(len(tested)), ref[stable]]
        if np.any(tested.max(axis=1) > incumbent + 2 * error):
            raise RuntimeError("Sparse solve contradicted an invariance certificate")
        checks += len(tested)
        largest_error = max(largest_error, error)

    witnessed_nodes = rng.permutation(np.flatnonzero(np.isfinite(witness)))[:10]
    for t in np.unique(witness[witnessed_nodes]):
        exact, error = independent_scores(graph, initial, t)
        to_check = witnessed_nodes[witness[witnessed_nodes] == t]
        tested = exact[ids[to_check]]
        incumbent = tested[np.arange(len(tested)), ref[to_check]]
        if np.any(tested.max(axis=1) <= incumbent + 2 * error):
            raise RuntimeError("Sparse solve did not confirm a witness")
        largest_error = max(largest_error, error)
    return checks, len(witnessed_nodes), largest_error


def run_job(job):
    dataset, seed, learner, audit_count, depth, follow_up, symmetric = job
    a, features, y = graph_and_attributes(dataset)
    train, test = split_indices(y, seed, audit_count)
    clock = process_time()
    initial, classes = initial_scores(features, y, train, learner, seed)
    fit_cpu = process_time() - clock
    if symmetric:
        initial = initial / np.sqrt(np.asarray(a.sum(axis=1)).ravel()[:, None])
    clock = process_time()
    degrees = (2, 4, 6, 12, 24, 48) if follow_up else (2, 4, 6)
    history = WalkHistory.from_graph(a, initial, test, hops=HOPS, degrees=degrees)
    history_cpu = process_time() - clock
    anchor = history.point_interval(np.arange(len(test)), REFERENCE)[0]
    nominal = np.argmax(anchor, axis=1)
    truth = y[test] == classes[nominal]
    edge_left, edge_right = a.nonzero()
    real_edges = edge_left != edge_right
    homophily = float(np.mean(y[edge_left[real_edges]] == y[edge_right[real_edges]]))
    rows, independent = [], []
    for band_name, interval in BANDS.items():
        runs = {}
        grid_clock = process_time()
        check_grid = grid_witness(history, nominal, interval, points=65)
        coarse = grid_witness(history, nominal, interval, points=9)
        grid_cpu = process_time() - grid_clock
        variants = [("bernstein", 6), ("signed_walk", 6), ("lipschitz", 6)]
        if follow_up:
            variants.extend([("adaptive", 6), ("hybrid", 6)])
            variants.remove(("lipschitz", 6))
        elif band_name == "wide" and seed < 2:
            variants.extend([("bernstein", 2), ("bernstein", 4)])
        for method, order in variants:
            clock = process_time()
            start = perf_counter()
            series = certify(history, nominal, interval, method, depth, degree=order)
            elapsed = perf_counter() - start
            cpu = process_time() - clock
            runs[method, order] = series
            for level, (status, points, visits) in enumerate(series):
                if np.any((status == 1) & np.isfinite(check_grid)):
                    raise RuntimeError(f"Reference scan contradicted {method} certificate on {dataset}, seed {seed}")
                stable = status == 1
                unstable = status == -1
                rows.append(dict(dataset=dataset, seed=seed, learner=learner, band=band_name, method=method,
                                 degree=order if method == "bernstein" else 0, depth=level, audited=len(test),
                                 train=len(train), classes=len(classes), nodes=len(y), edges=(a.nnz - len(y)) // 2,
                                 graph_homophily=homophily,
                                 stable=int(stable.sum()), witnessed=int(unstable.sum()), unresolved=int((status == 0).sum()),
                                 stable_correct=int(np.sum(stable & truth)), nominal_correct=int(truth.sum()),
                                 grid9_witnessed=int(np.isfinite(coarse).sum()),
                                 grid65_witnessed=int(np.isfinite(check_grid).sum()),
                                 missed_grid9=int(np.sum(unstable & ~np.isfinite(coarse))),
                                 missed_grid65=int(np.sum(unstable & ~np.isfinite(check_grid))),
                                 box_node_visits=visits, fit_cpu=fit_cpu, history_cpu=history_cpu,
                                 method_cpu=cpu, method_elapsed=elapsed, grid_cpu=grid_cpu))
        certificate_method = "adaptive" if follow_up else "bernstein"
        main, witness, _ = runs[certificate_method, 6][-1]
        for (variant, order), series in runs.items():
            verdict = series[-1][0]
            if np.any(main * verdict == -1):
                raise RuntimeError(f"Opposite certificates from {variant} and Bernstein on {dataset}, seed {seed}")
        if seed == (24 if symmetric else 12 if follow_up else 0) and band_name == "wide":
            checked, changes, error = direct_audit(a, initial, test, nominal, main == 1, witness, interval, seed)
            independent.append(dict(dataset=dataset, learner=learner, stable_node_point_checks=checked,
                                    witnesses_checked=changes, residual_error_bound=error))
    return rows, independent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--learners", nargs="+", choices=LEARNERS, default=list(LEARNERS))
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--follow-up", action="store_true")
    parser.add_argument("--symmetric", action="store_true")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--audits", type=int, default=1024)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = [(graph, seed, model, args.audits, args.depth, args.follow_up, args.symmetric)
            for seed in range(args.first_seed, args.first_seed + args.seeds)
            for graph in args.datasets for model in args.learners]
    with (args.output / "public.csv").open("w", encoding="utf-8", newline="") as output, \
            (args.output / "independent_audit.csv").open("w", encoding="utf-8", newline="") as audit, \
            ProcessPoolExecutor(max_workers=args.workers) as pool:
        audit_writer = None
        for i, (rows, direct) in enumerate(pool.map(run_job, jobs)):
            if i == 0:
                writer = csv.DictWriter(output, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            output.flush()
            if direct:
                if audit_writer is None:
                    audit_writer = csv.DictWriter(audit, fieldnames=list(direct[0]))
                    audit_writer.writeheader()
                audit_writer.writerows(direct)
                audit.flush()
            if i == 0 or (i + 1) % 8 == 0 or i + 1 == len(jobs):
                print(f"Finished {i + 1} of {len(jobs)} graph/classifier splits", flush=True)


if __name__ == "__main__":
    main()
