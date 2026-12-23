<div align="center">

# WAG

**When Are Graph Diffusion Predictions Invariant?**  
Sharp Limits and Continuous Certificates

[Quick start](#quick-start) · [Benchmarks](#benchmarks) · [Reproduce](#reproduce) · [Code and data](#code-and-data)

<img src="docs/wag-architecture.png" alt="The WAG workflow fixes a graph and reference labels, caches sparse walks, rebases the diffusion to bound pairwise margins, then certifies invariance, verifies a change, or reports an unresolved interval." width="100%">

</div>

WAG checks **whether a node keeps its reference label throughout an interval of propagation strengths**. It certifies strict invariance with rounded pairwise margin bounds, returns a strength at which another class wins, or reports an unresolved decision. One sparse walk cache supports multiple interval queries.

## Quick start

Clone the repository. The exact example uses only the Python 3.12 standard library and bundled inputs.

```bash
git clone https://github.com/TheQuantScientist/WAG.git
cd WAG
python src/check_certificate.py results/followup/certificate_example.json
```

<details open>
<summary><strong>Install the CPU environment and run the rounded demo</strong></summary>

Linux and macOS

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/demo.py
```

Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/demo.py
```

The rounded demo audits three nodes on `[0.25, 0.9375]` and finds a change for node 0.

```text
Node 0: reference class 1, change found at t=0.25
Node 1: reference class 1, invariant
Node 2: reference class 1, invariant
```

</details>

## Benchmarks

| Evaluation | Observed result |
| :--- | :--- |
| Restart diffusion at matched subdivision depth | **102** unresolved decisions with rebasing versus **3,086** with signed walks out of 196,608. |
| Matched 75 ms audit budget | **0.021%** unresolved with rebasing versus **55.071%** with direct Bernstein at full cache degree. |
| Finite-step APPNP | All **16,384** decisions for the original 10-step inference recurrence resolved. |
| Continuous accuracy | **67.63%** held-out floor versus **65.65%** from fixed whole-band labels. The upper bound is **67.71%**. |
| Guarded inference | **31.48%** fewer sparse propagation rounds. Both held-out targets met on **95 of 122** changed fits. |
| Decoded scores | Label agreement certified on **92.24%** of decisions at 8 bits and **91.89%** at 6 bits across the full bands. |

The rollout counts sparse iterations. The deadline comparison measures audit time with a shared walk cache. Accuracy guarantees apply to the evaluated labeled cohorts.

## Reproduce

Run these commands from the repository root using the Python environment above. On Windows, use `.\.venv\Scripts\python.exe` wherever a recipe uses `python`.

```bash
python src/fetch_data.py
python src/appendix_experiments.py --workers 8 --output results/local/appendix
```

The downloader checks all eight graph archives against the [committed data manifest](data_manifest.txt). The appendix run uses 128 graph–encoder–split fits and records interval accuracy, per-class recall, rollout decisions, quantization, and independent sparse-solve checks. Choose fewer workers to reduce peak memory.

<details>
<summary><strong>Restart baselines and numerical checks</strong></summary>

```bash
python src/experiments.py --workers 8 --follow-up --seeds 24 --output results/local/restart
python src/followup.py final_baselines --workers 1 --seeds 2 --start 88
python src/final_verify.py
python src/review_verification.py --interval-horner --full-direct
```

The fresh depth-matched cohort uses seeds 12–23 in `results/local/restart/public.csv`. The serial timing run writes `results/followup/final_baselines.csv`. Run it on an idle machine. Numerical checks are in `results/followup/final_rational.csv`.

</details>

<details>
<summary><strong>Validation replay, APPNP, and GPR</strong></summary>

```bash
python src/rebuttal_audit.py replay --workers 8
python src/rebuttal_models.py legacy --workers 4
python src/rebuttal_models.py verify
python src/rebuttal_models.py modern --workers 4
python src/rebuttal_models.py gpr --workers 4
```

Outputs go to `results/rebuttal/`. Run `modern` before `gpr` to generate the restart-initialized reference used by the GPR selection step.

</details>

<details>
<summary><strong>Large graphs, raw rows, and optional tools</strong></summary>

- Run `python src/followup.py million --workers 1 --seeds 3` for the synthetic million-node benchmark.
- For ogbn-arxiv, place `edge.csv.gz`, `node-feat.csv.gz`, `node-label.csv.gz`, and `node_year.csv.gz` from the [pinned data mirror](https://huggingface.co/datasets/genghaobuaa/ogbn-arxiv/tree/88c49bc43f30a81e542eb1047f5a6d1479cb8133/raw_data/ogbn_arxiv/raw) in `data/ogbn-arxiv/`. Run `python src/review_arxiv.py` for the temporal audit or `python src/rebuttal_audit.py arxiv --workers 2` for validation-selected intervals.
- In a clean checkout, run `python -m zipfile -e results/benchmark_rows.zip .` to restore the raw CSV paths used by `src/final_statistics.py`, `src/report.py`, and the historical near-tie audit.
- For the optional Windows PRISM baseline, create `data/reviewer-tools/` and run `python src/review_prism.py --java PATH_TO_JAVA_EXE --prism-lib PATH_TO_PRISM_LIB` with the library directory containing `prism.jar`.

</details>

## Code and data

| Area | Start here |
| :--- | :--- |
| Audit implementation | [Walk histories](src/certificate.py) · [Rounded bounds](src/review_certificate.py) · [Validation and replay](src/rebuttal_audit.py) |
| Verification | [Exact checker](src/check_certificate.py) · [Rational tests](src/final_verify.py) · [Proof audit](proof_audit.md) |
| Main benchmarks | [Depth comparison](results/summary_fresh_wide.csv) · [Deadline comparison](results/followup/final_baselines.csv) · [APPNP checks](results/rebuttal/appnp_exact_checks.csv) |
| Appendix benchmarks | [Run script](src/appendix_experiments.py) · [Accuracy bounds](results/appendix/splits.csv) · [Class recall](results/appendix/class_recall.csv) · [Rollout](results/appendix/rollout.csv) · [Decoded scores](results/appendix/decoded_artifact.csv) |
| Data provenance | [Manifest](data_manifest.txt) · [Protocol](protocol.md) · [Raw CSV archive](results/benchmark_rows.zip) |

