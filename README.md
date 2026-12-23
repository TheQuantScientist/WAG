<div align="center">

# When Are Graph Diffusion Predictions Invariant?

### Sharp Limits and Continuous Certificates

Research code and benchmark artifacts for continuous audits of frozen graph classifiers.

[Paper](paper/main.tex) · [Technical appendix](paper/technical_appendix.tex) · [Quick start](#quick-start) · [Reproduce](#reproduce-the-experiments) · [Results](#results-and-artifacts)

</div>

## Overview

A frozen graph classifier can assign different labels as the propagation strength changes. WAG audits a node over an entire closed interval. It returns a certificate of strict label invariance, a parameter value where a competitor wins, or an unresolved verdict within the audit budget.

The method rebases restart diffusion at the left endpoint of each interval, reuses a cache of sparse graph walks, and bounds pairwise margins with positive mixtures and Bernstein coefficients. The paper gives a sharp exact-score sampling limit on path graphs and evaluates the rounded implementation against signed walks, direct Bernstein, and other verification methods.

| Evaluation | Result |
| :--- | :--- |
| Restart diffusion at matched subdivision depth | **102** unresolved decisions with rebasing versus **3,086** with signed walks, out of 196,608. |
| Matched 75 ms audit budget | **0.021%** unresolved with rebasing versus **55.071%** with full-cache-degree direct Bernstein. |
| Finite-step APPNP | All **16,384** audited decisions resolved for the original 10-step inference recurrence. |
| Continuous accuracy on fresh validation bands | **67.63%** held-out floor, up from **65.65%** with fixed whole-band labels, and a **67.71%** upper bound. |
| Guarded inference rollout | **31.48%** fewer sparse propagation rounds. Both held-out targets met on **95 of 122** changed fits. |
| Auditing decoded scores | Original-label agreement certified on **92.24%** of decisions at 8 bits and **91.89%** at 6 bits across the full bands. |

The rollout figures count sparse iterations. Timing comparisons in the main paper report their own cache and audit boundaries. Accuracy guarantees apply to the evaluated labeled cohorts.

<details>
<summary><strong>How a continuous audit works</strong></summary>

```mermaid
flowchart LR
    A["Frozen scores and fixed graph"] --> B["Cache sparse walks"]
    B --> C["Rebase on a parameter interval"]
    C --> D["Bound pairwise margins"]
    D --> E["Certify invariance"]
    D --> F["Verify a point witness"]
    D --> G["Subdivide or abstain"]
    G --> C
```

Positive lower bounds certify a unique winner across a box. A verified negative margin supplies a counterexample. When both checks are inconclusive, the audit can subdivide. Its budget may expire with some decisions unresolved.

</details>

## Quick start

Clone the repository and enter it.

```bash
git clone https://github.com/TheQuantScientist/WAG.git
cd WAG
```

Run the included exact certificate checker with Python 3.12. This first check uses the standard library and the bundled three-node JSON example.

```bash
python check_certificate.py results/followup/certificate_example.json
```

### Install the CPU experiment environment

<details open>
<summary><strong>Linux and macOS</strong></summary>

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

</details>

<details>
<summary><strong>Windows PowerShell</strong></summary>

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

</details>

<details>
<summary><strong>Try the rounded auditor on a three-node graph</strong></summary>

Run this from the repository root in Python after installing the dependencies. The graph is unweighted, each row includes a self-loop, and the starting scores are fixed.

```python
import numpy as np
from scipy.sparse import csr_matrix

from rebuttal_audit import restart_audit
from review_certificate import RoundedHistory
from review_experiments import ORDERS

adjacency = csr_matrix([[1.0, 1.0, 0.0],
                        [1.0, 1.0, 1.0],
                        [0.0, 1.0, 1.0]])
scores = np.array([[0.8, 0.2], [0.1, 0.9], [0.1, 0.9]])
history = RoundedHistory(adjacency, scores, np.arange(3), 256, ORDERS)
reference = history.labels(0.875)
verdicts, witnesses, _ = restart_audit(history, reference, (0.25, 0.9375))

print(reference.tolist())           # [1, 1, 1]
print(verdicts.tolist())            # [-1, 1, 1]
print(witnesses[verdicts == -1])    # [0.25]
```

`1` means certified invariant, `-1` means a strict counterexample, and `0` means unresolved. Read the witness strength for rows with verdict `-1`. The rounded restart implementation expects stored binary64 scores in `[0, 1]`, a canonical unweighted CSR adjacency with no empty rows, and `0 <= t < 1`.

</details>

## Reproduce the experiments

Run commands from the repository root. Download and verify the eight public graph archives against [the committed manifest](data_manifest.txt).

```bash
python fetch_data.py
```

Run the technical appendix's 128-fit audit on CPU. An explicit output directory keeps the released tables available for comparison.

```bash
python appendix_experiments.py --workers 8 --output results/local/appendix
```

Use fewer workers to reduce peak memory. The appendix run trains logistic and MLP encoders across eight split seeds per graph and writes the continuous accuracy, per-class recall, rollout, quantization, and independent sparse-solve results.

<details>
<summary><strong>Main-paper restart benchmarks and numerical checks</strong></summary>

```bash
python experiments.py --workers 8 --follow-up --seeds 24 --output results/local/restart
python followup.py final_baselines --workers 1 --seeds 2 --start 88
python final_verify.py
python review_verification.py --interval-horner --full-direct
```

The first command writes `public.csv` and `independent_audit.csv` under its output directory. Selecting seeds 12 through 23 in `public.csv` gives the fresh depth-matched cohort. The second command writes the serial deadline comparison to `results/followup/final_baselines.csv`. Run it on an idle machine and compare numerical outcomes separately from runtime when the hardware differs. The verification script writes its exact-small-graph comparison to `results/followup/final_rational.csv`.

</details>

<details>
<summary><strong>Validation replay and finite-step graph models</strong></summary>

```bash
python rebuttal_audit.py replay --workers 8
python rebuttal_models.py legacy --workers 4
python rebuttal_models.py verify
python rebuttal_models.py modern --workers 4
python rebuttal_models.py gpr --workers 4
```

These commands write to `results/rebuttal/`. The legacy run covers the frozen 10-step APPNP inference model, and `verify` runs separate exact polynomial checks. Run `modern` before `gpr` because the GPR selection step uses a restart-initialized reference from the training output.

</details>

<details>
<summary><strong>Large graphs, original raw rows, and optional tools</strong></summary>

- `python followup.py million --workers 1 --seeds 3` reproduces the synthetic million-node CPU run and writes `results/followup/million.csv`.
- For ogbn-arxiv, place `edge.csv.gz`, `node-feat.csv.gz`, `node-label.csv.gz`, and `node_year.csv.gz` in `data/ogbn-arxiv/`. Use the [pinned raw-data mirror](https://huggingface.co/datasets/genghaobuaa/ogbn-arxiv/tree/88c49bc43f30a81e542eb1047f5a6d1479cb8133/raw_data/ogbn_arxiv/raw). Then run `python review_arxiv.py` for the temporal audit or `python rebuttal_audit.py arxiv --workers 2` for validation-selected intervals.
- Expand the [benchmark row archive](results/benchmark_rows.zip) in a clean checkout with `python -m zipfile -e results/benchmark_rows.zip .`. This restores the original CSV paths used by `final_statistics.py`, `report.py`, and the historical near-tie audit.
- The optional PRISM baseline uses Java and a Windows PRISM library directory containing `prism.jar`. After creating `data/reviewer-tools/`, run `python review_prism.py --java PATH_TO_JAVA_EXE --prism-lib PATH_TO_PRISM_LIB`.

</details>

## Results and artifacts

| What to inspect | Where to find it |
| :--- | :--- |
| Main-paper source and supplement | [Manuscript](paper/main.tex) · [Technical appendix](paper/technical_appendix.tex) · [Proof audit](proof_audit.md) |
| Restart baselines and uncertainty | [Fresh depth-matched summary](results/summary_fresh_wide.csv) · [Serial deadlines](results/followup/final_baselines.csv) · [Split-block intervals](results/followup/split_uncertainty.csv) |
| Numerical soundness | [Exact rational checks](results/followup/final_rational.csv) · [Certificate example](results/followup/certificate_example.json) · [Finite APPNP checks](results/rebuttal/appnp_exact_checks.csv) |
| Accuracy and rollout | [Split summaries](results/appendix/splits.csv) · [Cell bounds](results/appendix/cells.csv) · [Class recall](results/appendix/class_recall.csv) · [Rollout decisions](results/appendix/rollout.csv) |
| Storage precision and independent checks | [Uniform error budgets](results/appendix/quantization.csv) · [Decoded-score audit](results/appendix/decoded_artifact.csv) · [Sparse-solve checks](results/appendix/sparse_checks.csv) |
| Data and evaluation design | [Graph manifest](data_manifest.txt) · [Experimental protocol](protocol.md) · [Larger raw CSVs](results/benchmark_rows.zip) |

<details>
<summary><strong>Code map</strong></summary>

| Component | Entry points |
| :--- | :--- |
| Walk histories and interval bounds | [certificate.py](certificate.py) · [review_certificate.py](review_certificate.py) |
| Classifier fits, parameter sweeps, and replay | [experiments.py](experiments.py) · [followup.py](followup.py) · [rebuttal_audit.py](rebuttal_audit.py) |
| Independent and exact verification | [check_certificate.py](check_certificate.py) · [final_verify.py](final_verify.py) · [review_verification.py](review_verification.py) |
| APPNP and signed polynomial filters | [rebuttal_models.py](rebuttal_models.py) · [followup_polynomial.py](followup_polynomial.py) |
| Technical appendix evaluation | [appendix_experiments.py](appendix_experiments.py) |

</details>

## Cite the artifact

```bibtex
@misc{wag_graph_diffusion,
  author       = {{TheQuantScientist}},
  title        = {When Are Graph Diffusion Predictions Invariant?
                  Sharp Limits and Continuous Certificates},
  howpublished = {\url{https://github.com/TheQuantScientist/WAG}},
  note         = {Manuscript and research code}
}
```

