"""Check rounded audit scalability on the ogbn-arxiv temporal split."""

from concurrent.futures import ProcessPoolExecutor
import gzip
from pathlib import Path
from time import process_time

from experiments import initial_scores, normalize, coo_matrix, np
from review_certificate import RoundedHistory
from review_experiments import BAND, ORDERS, T0, evaluate, write_csv


def load_features(path):
    features = np.empty((169343, 128), dtype=np.float64)
    with gzip.open(path, "rt", encoding="ascii") as source:
        for start in range(0, len(features), 8192):
            size = min(8192, len(features) - start)
            block = np.loadtxt(source, delimiter=",", dtype=np.float64, max_rows=size, ndmin=2)
            if block.shape != (size, features.shape[1]):
                raise ValueError("Unexpected ogbn-arxiv feature dimensions")
            features[start:start + size] = block
        if next(source, None) is not None:
            raise ValueError("Unexpected extra ogbn-arxiv feature rows")
    return features


def load_arxiv_split(seed):
    root = Path("data/ogbn-arxiv")
    edges = np.loadtxt(root / "edge.csv.gz", delimiter=",", dtype=np.int32)
    features = load_features(root / "node-feat.csv.gz")
    labels = np.loadtxt(root / "node-label.csv.gz", delimiter=",", dtype=np.int32)
    year = np.loadtxt(root / "node_year.csv.gz", delimiter=",", dtype=np.int32)
    if (features.shape != (169343, 128) or edges.shape != (1166243, 2)
            or labels.shape != year.shape or labels.shape != (169343,)
            or len(np.unique(labels)) != 40):
        raise ValueError("Unexpected ogbn-arxiv input dimensions")
    graph = coo_matrix((np.ones(len(edges)), edges.T), shape=(len(labels), len(labels))).tocsr()
    graph = graph.maximum(graph.T)
    graph.setdiag(1.)
    graph.data.fill(1.)
    graph.sort_indices()
    rng = np.random.default_rng(seed)
    train = np.concatenate([
        rng.permutation(np.flatnonzero((labels == c) & (year < 2018)))[:20]
        for c in np.unique(labels)
    ])
    nodes = rng.choice(np.flatnonzero(year >= 2019), 1024, replace=False)
    scores, classes = initial_scores(normalize(features, norm="l2", copy=False), labels, train, "logistic", seed)
    return graph, scores, nodes, classes, labels, year


def trial(seed):
    graph, scores, nodes, classes, labels, _ = load_arxiv_split(seed)
    start = process_time()
    history = RoundedHistory(graph, scores, nodes, 256, ORDERS)
    cache_cpu = process_time() - start
    reference = history.labels(T0)
    if np.any(history.test_point(np.arange(len(nodes)), reference, T0)[0] <= 0):
        raise RuntimeError("An arxiv reference label could not be certified")
    start = process_time()
    _, stable, witness = evaluate(history, reference, "rebased", *BAND, np.inf, max_depth=4)[-1]
    return dict(seed=seed, nodes=len(labels), nonzeros=graph.nnz, audited=len(nodes),
                correct=int((classes[reference] == labels[nodes]).sum()), stable=stable,
                witness=witness, unresolved=len(nodes) - stable - witness,
                cache_cpu=cache_cpu, audit_cpu=process_time() - start)


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        rows = []
        for row in pool.map(trial, range(60, 64)):
            rows.append(row)
            print(row, flush=True)
            write_csv(Path("results/reviewer/arxiv.csv"), rows)
