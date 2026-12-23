"""Audit a three-node graph over a continuous interval of diffusion strengths."""

from experiments import np, csr_matrix
from rebuttal_audit import restart_audit
from review_certificate import RoundedHistory
from review_experiments import ORDERS


def main():
    adjacency = csr_matrix([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]])
    scores = np.array([[0.8, 0.2], [0.1, 0.9], [0.1, 0.9]])
    history = RoundedHistory(adjacency, scores, np.arange(3), 256, ORDERS)
    labels = history.labels(0.875)
    outcomes, witnesses, _ = restart_audit(history, labels, (0.25, 0.9375))
    for node, (label, outcome, witness) in enumerate(zip(labels, outcomes, witnesses, strict=True)):
        status = {1: "invariant", -1: "change found", 0: "unresolved"}[int(outcome)]
        point = f" at t={witness:g}" if outcome == -1 else ""
        print(f"Node {node}: reference class {label}, {status}{point}")


if __name__ == "__main__":
    main()
