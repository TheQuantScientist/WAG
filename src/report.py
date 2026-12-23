"""Generate numerical tables and figures directly from the experiment logs."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MANUSCRIPT_ASSETS = RESULTS / "manuscript_assets"
NAMES = {
    "amazon_electronics_computers": "Computers",
    "amazon_electronics_photo": "Photo",
    "amazon_ratings": "Amazon Ratings",
    "citeseer": "CiteSeer",
    "cora": "Cora",
    "ms_academic_cs": "Coauthor CS",
    "pubmed": "PubMed",
    "roman_empire": "Roman Empire",
}
METHODS = {
    "adaptive": ("Adaptive Bernstein", "#006f54", "^", "-."),
    "signed_walk": ("Signed walk", "#ad4a00", "s", "--"),
    "bernstein": ("Fixed degree 6", "#006291", "o", "-"),
    "hybrid": ("Hybrid", "#6b4c91", "d", ":"),
}


def rates(frame):
    return frame.assign(unresolved_pct=100 * frame.unresolved / frame.audited,
                        stable_pct=100 * frame.stable / frame.audited,
                        witnessed_pct=100 * frame.witnessed / frame.audited)


def latex_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(" & ".join(str(item) for item in row) + " \\\\\n")


def comparison_plots(fresh, scaling):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "axes.linewidth": .8})
    location = MANUSCRIPT_ASSETS / "figures"
    fig, ax = plt.subplots(figsize=(3.45, 2.30), layout="constrained")
    for name in ("hybrid", "bernstein", "signed_walk", "adaptive"):
        plot_data = fresh[(fresh.band == "wide") & (fresh.method == name)].groupby("depth").unresolved_pct.mean()
        label, color, marker, style = METHODS[name]
        ax.plot(plot_data.index, plot_data, label=label, color=color, marker=marker,
                linestyle=style, markersize=3.5, linewidth=1.35)
    ax.set(xlabel="Maximum bisection depth", ylabel="Unresolved nodes (%)",
           xticks=np.arange(5), yscale="log", ylim=(.035, 120))
    ax.grid(axis="y", which="major", color="#dadfe2", linewidth=.5)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.29),
              ncol=2, fontsize=7.1, columnspacing=1.1)
    fig.savefig(location / "resolution.pdf", bbox_inches="tight")
    fig.savefig(location / "resolution.png", bbox_inches="tight", dpi=210)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.45, 2.0), layout="constrained")
    groups = scaling.groupby("nodes")
    for key, color, marker, label in (
        ("history_cpu", "#273841", "o", "Shared walk history"),
        ("bernstein_cpu", "#086f70", "^", "Fixed-degree Bernstein audit"),
        ("signed_walk_cpu", "#b55434", "s", "Signed-walk audit"),
    ):
        med = groups[key].median()
        low, high = groups[key].quantile(.25), groups[key].quantile(.75)
        ax.plot(med.index, med, color=color, marker=marker, markersize=3.4, label=label)
        ax.fill_between(med.index, np.maximum(low, .01), high, color=color, alpha=.12)
    ax.set(xscale="log", yscale="log", xlabel="Graph nodes", ylabel="Process CPU seconds")
    ax.grid(axis="y", which="major", color="#dadfe2", linewidth=.5)
    ax.legend(frameon=False, fontsize=7.1)
    fig.savefig(location / "scaling.pdf", bbox_inches="tight")
    plt.close(fig)


def tail_summaries():
    tail = pd.read_csv(RESULTS / "tail_benchmark.csv")
    grouped = tail.groupby(["band", "hops", "depth", "method"])
    summary = grouped[["audited", "unresolved", "box_visits"]].sum()
    summary["unresolved_pct"] = 100 * summary.unresolved / summary.audited
    summary["visits_per_node"] = summary.box_visits / summary.audited
    summary.to_csv(RESULTS / "summary_tail.csv")

    profile = pd.read_csv(RESULTS / "radius_profile.csv").groupby("radius")[
        ["audited", "lower_invariant", "upper_invariant"]].sum()
    profile["lower_pct"] = 100 * profile.lower_invariant / profile.audited
    profile["upper_pct"] = 100 * profile.upper_invariant / profile.audited
    profile.to_csv(RESULTS / "summary_radius.csv")

    cache = pd.read_csv(RESULTS / "radius_cache.csv").groupby(["radius", "hops"])[
        ["audited", "stable", "witnessed", "unresolved"]].sum()
    cache["unresolved_pct"] = 100 * cache.unresolved / cache.audited
    cache.to_csv(RESULTS / "summary_radius_cache.csv")


def main():
    for name in ("tables", "figures"):
        (MANUSCRIPT_ASSETS / name).mkdir(parents=True, exist_ok=True)
    primary = rates(pd.read_csv(RESULTS / "public.csv"))
    full_followup = rates(pd.read_csv(RESULTS / "follow_up" / "public.csv"))
    validation = full_followup.query("seed >= 12")
    normalized = rates(pd.read_csv(RESULTS / "symmetric" / "public.csv"))
    scaling = pd.read_csv(RESULTS / "scaling.csv")
    lifting = pd.read_csv(RESULTS / "lifting.csv")
    query_time = pd.read_csv(RESULTS / "timing.csv")
    base = primary.query("degree in [0, 6]")
    focus = validation.query("band == 'wide' & depth == 3")
    per_graph = focus.pivot_table(index="dataset", columns="method", values="unresolved_pct").reindex(NAMES)
    per_graph.to_csv(RESULTS / "summary_fresh_wide.csv")
    rows = [(NAMES[name], f"{r.bernstein:.2f}", f"{r.signed_walk:.2f}", f"{r.adaptive:.2f}")
            for name, r in per_graph.iterrows()]
    latex_rows(MANUSCRIPT_ASSETS / "tables" / "graphs.tex", rows)

    initial_focus = base.query("band == 'wide' & depth == 3")
    primary_summary = initial_focus.pivot_table(index="dataset", columns="method", values="unresolved_pct")
    primary_summary.to_csv(RESULTS / "summary_primary.csv")
    primary_pairs = initial_focus.pivot(index=["dataset", "learner", "seed"], columns="method", values="unresolved_pct")

    fresh_summary = validation.query("depth == 4").groupby(["band", "method"])[
        ["unresolved_pct", "stable_pct", "witnessed_pct", "method_cpu", "history_cpu"]].mean()
    sym_summary = normalized.query("depth == 4").groupby(["band", "method"])[
        ["unresolved_pct", "stable_pct", "witnessed_pct", "method_cpu", "history_cpu"]].mean()
    fresh_summary.to_csv(RESULTS / "summary_fresh.csv")
    sym_summary.to_csv(RESULTS / "summary_symmetric.csv")

    times = query_time.pivot(index=["dataset", "learner", "band", "repeat"], columns="method", values="seconds")
    avg_walk = query_time.groupby(["dataset", "learner", "band"]).walk_seconds.first()
    time_cells = times.groupby(["dataset", "learner", "band"]).median()
    time_cells["walk"] = avg_walk
    time_cells["warm_speedup"] = time_cells.signed_walk / time_cells.adaptive
    time_cells["cold_speedup"] = (time_cells.signed_walk + time_cells.walk) / (time_cells.adaptive + time_cells.walk)
    time_cells.to_csv(RESULTS / "summary_timing.csv")

    band_rows = []
    for band in ("wide", "medium", "high"):
        our = fresh_summary.loc[band, "adaptive"]
        signed = fresh_summary.loc[band, "signed_walk"]
        sym_our = sym_summary.loc[band, "adaptive"]
        sym_signed = sym_summary.loc[band, "signed_walk"]
        timing = time_cells.xs(band, level="band")
        band_rows.append((band.title(), f"{signed.unresolved_pct:.3f}", f"{our.unresolved_pct:.3f}",
                          f"{sym_signed.unresolved_pct:.3f}", f"{sym_our.unresolved_pct:.3f}",
                          f"{timing.warm_speedup.median():.2f}"))
    latex_rows(MANUSCRIPT_ASSETS / "tables" / "bands.tex", band_rows)

    for name in ("lifting", "signed", "adaptive"):
        lifting[f"{name}_pct"] = 100 * lifting[f"{name}_stable"] / lifting.audited
    lift_summary = lifting.groupby("band")[["lifting_pct", "signed_pct", "adaptive_pct",
                                           "lifting_cpu", "signed_cpu", "adaptive_cpu"]].mean()
    lift_summary.to_csv(RESULTS / "summary_lifting.csv")
    comparison_plots(validation, scaling)
    tail_summaries()

    print("Primary median paired improvement over Lipschitz:",
          (primary_pairs.lipschitz - primary_pairs.bernstein).median())
    print("Primary by graph\n", primary_summary.round(3))
    print("Fresh split depth 3 by graph\n", per_graph.round(3))
    print("Fresh depth 4\n", fresh_summary.round(5))
    print("Symmetric depth 4\n", sym_summary.round(5))
    print("Root certificate comparison\n", lift_summary.round(5))
    print("Serial cache timing medians\n", time_cells.groupby("band")[["warm_speedup", "cold_speedup"]].median())


if __name__ == "__main__":
    main()
