"""Materialize paper-style figures + tables for the efficiency report.

Figures (saved to `reports/figures/` as PDF + PNG):

  * `fig_main`    — paper Fig. 6 analog. Two panels (fwd, bwd), four
                    context buckets {8k, 16k, 32k, 64k}, stacked NSA
                    bar (selection / compression+window) vs FA2 dense,
                    coral speedup-ratio arrows.
  * `fig_layer`   — layer-level latency vs context length, log-log
                    line plot. Single NSA curve plus both FA2
                    baselines (cuda-FA2 + Triton-FA2).
  * `fig_memory`  — peak GPU memory vs context length, layer level.

CSV tables (alongside the figures):

  * `table_layer.csv`    — per-(T, layer impl) fwd/bwd/fwdbwd/peak
  * `table_kernel.csv`   — per-(T, kernel impl) same
  * `table_speedup.csv`  — derived ratios

The "NSA" line/bar in every figure uses the chunked-routing
implementation. The chunked variant is bit-identical to production
routing (`tests/test_chunked_routing_parity.py`) and matches its
wallclock to within run-to-run noise; the only difference is peak
memory, where chunked drops the routing-score buffer. We treat it as
the canonical "NSA" implementation for the report — the
unchunked-vs-chunked distinction is implementation noise that does
not belong in the paper's figures.

Reads `reports/report_bench_a100.json`. Run from the repo root:

    python plots/make_efficiency_figures.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_JSON = REPO_ROOT / "reports" / "report_bench_a100.json"
FIG_DIR = REPO_ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Paper-aesthetic matplotlib defaults.

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.linestyle": "--",
    "grid.alpha": 0.45,
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "figure.dpi": 100,
    "savefig.dpi": 200,
    "pdf.fonttype": 42,            # embed as TrueType for editable PDFs
    "ps.fonttype": 42,
})

# Color palette tuned to the paper's Fig. 6.
COLOR_FA2 = "#3373b8"          # blue (FA2 dense, paper-style stacked bar)
COLOR_SELECTION = "#e6892b"    # orange (NSA sparse-selection kernel)
COLOR_CMP_WIN = "#3eb547"      # green (NSA compression + window)
COLOR_ARROW = "#e89195"        # salmon (speedup callout)
COLOR_NSA_LAYER = "#1f4e79"    # darker blue for layer-level NSA
COLOR_FA_TRITON = "#d8741e"    # darker orange (Triton-FA2 layer)
COLOR_FA_CUDA = "#3eb547"      # green (cuda-FA2 layer)


# --------------------------------------------------------------------------- #
# Data loading.

with open(BENCH_JSON) as f:
    DATA = json.load(f)
ALL_T = sorted(int(t) for t in DATA["contexts"])
ALL_T_ARR = np.array(ALL_T)

# "NSA" in every figure / table refers to the chunked-routing variant; see
# this module's docstring for the rationale.
NSA_LAYER_KEY = "triton_nsa_chunked"


def series(slot: str, impl: str, key: str, ts=None) -> np.ndarray:
    ts = ts or ALL_T
    out = []
    for T in ts:
        cell = DATA["contexts"][str(T)][slot].get(impl, {})
        v = cell.get(key)
        out.append(np.nan if v is None else v)
    return np.array(out, dtype=float)


# --------------------------------------------------------------------------- #
# Figure 1: paper-style stacked bar (Fig. 6 analog).

def make_fig_main() -> None:
    """Two-panel stacked bar chart — paper Fig. 6 layout."""
    panel_T = [8192, 16384, 32768, 65536]

    sel_fwd = series("kernel", "ours_selection", "fwd_ms",    panel_T)
    sel_fbw = series("kernel", "ours_selection", "fwdbwd_ms", panel_T)
    cmp_fwd = series("kernel", "compression",   "fwd_ms",    panel_T)
    cmp_fbw = series("kernel", "compression",   "fwdbwd_ms", panel_T)
    win_fwd = series("kernel", "window",        "fwd_ms",    panel_T)
    win_fbw = series("kernel", "window",        "fwdbwd_ms", panel_T)
    fa_fwd  = series("kernel", "triton_fa2",    "fwd_ms",    panel_T)
    fa_fbw  = series("kernel", "triton_fa2",    "fwdbwd_ms", panel_T)

    sel_bwd = sel_fbw - sel_fwd
    cmp_bwd = cmp_fbw - cmp_fwd
    win_bwd = win_fbw - win_fwd
    fa_bwd  = fa_fbw  - fa_fwd

    nsa_fwd_total = sel_fwd + cmp_fwd + win_fwd
    nsa_bwd_total = sel_bwd + cmp_bwd + win_bwd

    speedup_fwd = fa_fwd / nsa_fwd_total
    speedup_bwd = fa_bwd / nsa_bwd_total

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.5))
    width = 0.35
    x = np.arange(len(panel_T))
    nsa_x = x + width / 2 + 0.02
    fa_x  = x - width / 2 - 0.02

    for ax, fa_y, sel_y, cw_y, ratio, title in [
        (axes[0], fa_fwd, sel_fwd, cmp_fwd + win_fwd, speedup_fwd, "Forward Time Comparison"),
        (axes[1], fa_bwd, sel_bwd, cmp_bwd + win_bwd, speedup_bwd, "Backward Time Comparison"),
    ]:
        ax.bar(fa_x, fa_y, width, color=COLOR_FA2, label="FlashAttention-2",
               edgecolor="white", linewidth=0.5)
        ax.bar(nsa_x, sel_y, width, color=COLOR_SELECTION,
               label="Sparse Attention Kernel", edgecolor="white", linewidth=0.5)
        ax.bar(nsa_x, cw_y, width, bottom=sel_y, color=COLOR_CMP_WIN,
               label="Compression + Window Attention",
               edgecolor="white", linewidth=0.5)

        for i in range(len(panel_T)):
            fa_top = fa_y[i]
            nsa_top = sel_y[i] + cw_y[i]
            if ratio[i] >= 1.0:
                ax.annotate(
                    "", xy=(nsa_x[i] + width * 0.55, nsa_top * 1.03),
                    xytext=(nsa_x[i] + width * 0.55, fa_top * 0.97),
                    arrowprops=dict(arrowstyle="<->", color=COLOR_ARROW,
                                    lw=1.4, shrinkA=0, shrinkB=0),
                )
                label_y = (fa_top + nsa_top) / 2
            else:
                label_y = nsa_top * 1.08
            ax.text(nsa_x[i] + width * 0.6, label_y,
                    f"{ratio[i]:.1f}×",
                    color=COLOR_ARROW, fontsize=9.5, fontweight="bold",
                    va="center", ha="left")

        ax.set_xticks(x)
        ax.set_xticklabels([f"{int(t/1024)}k" for t in panel_T])
        ax.set_ylabel("Time (ms)")
        ax.set_title(title)
        ymax = max(max(fa_y), max(sel_y + cw_y)) * 1.15
        ax.set_ylim(bottom=0, top=ymax)
        ax.tick_params(axis="x", which="both", length=0)

    axes[0].legend(loc="upper left", frameon=False, handlelength=1.4)
    fig.tight_layout()
    save_fig(fig, "fig_main")


# --------------------------------------------------------------------------- #
# Figure 2: layer-level latency vs T (line, log-log).

def make_fig_layer() -> None:
    # ACM 2-column \figure* spans the full 7.16" text width; render wider
    # at higher aspect (~3:1) so panels feel landscape, then LaTeX scales
    # to width=\textwidth without distortion. PDF/PNG saved at 200 dpi.
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.2))

    series_specs = [
        (NSA_LAYER_KEY,    "NSA layer",                  COLOR_NSA_LAYER, "o", 2.0),
        ("full_cuda_fa2",  "Full attention (cuda-FA2)",  COLOR_FA_CUDA,   "s", 1.6),
        ("full_triton_fa2","Full attention (Triton-FA2)", COLOR_FA_TRITON, "^", 1.6),
    ]
    for impl, label, color, marker, lw in series_specs:
        fwd = series("layer", impl, "fwd_ms")
        fb  = series("layer", impl, "fwdbwd_ms")
        axes[0].plot(ALL_T_ARR, fwd, marker=marker, color=color, lw=lw,
                     markersize=5.5, label=label)
        axes[1].plot(ALL_T_ARR, fb,  marker=marker, color=color, lw=lw,
                     markersize=5.5, label=label)

    for ax, ylabel, title in [
        (axes[0], "Forward latency (ms)", "Forward"),
        (axes[1], "Forward + Backward latency (ms)", "Forward + Backward"),
    ]:
        # Log x (context length spans 6×; log keeps spacing even). Linear y
        # so absolute speedup is visually obvious — log scale visually
        # collapses a 4× ratio into a small gap.
        ax.set_xscale("log")
        ax.set_xlabel("Context length T")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xticks(ALL_T_ARR)
        ax.get_xaxis().set_major_formatter(plt.FuncFormatter(
            lambda x, _: f"{int(x/1024)}k" if x >= 1024 else str(int(x))
        ))
        ax.grid(False)

    axes[0].legend(loc="upper left", frameon=False, handlelength=1.6)
    fig.tight_layout()
    save_fig(fig, "fig_layer")


# --------------------------------------------------------------------------- #
# Figure 3: peak memory.

def make_fig_memory() -> None:
    fig, ax = plt.subplots(figsize=(4.3, 3.2))

    series_specs = [
        (NSA_LAYER_KEY,    "NSA layer",                   COLOR_NSA_LAYER, "o"),
        ("full_cuda_fa2",  "Full attention (cuda-FA2)",   COLOR_FA_CUDA, "s"),
        ("full_triton_fa2","Full attention (Triton-FA2)", COLOR_FA_TRITON, "^"),
    ]
    for impl, label, color, marker in series_specs:
        peak = series("layer", impl, "peak_bytes") / 2**30
        ax.plot(ALL_T_ARR, peak, marker=marker, color=color, lw=1.6,
                markersize=5.5, label=label)

    ax.set_xscale("log")
    ax.set_xlabel("Context length T")
    ax.set_ylabel("Peak GPU memory (GiB)")
    ax.set_title("Peak memory during forward+backward")
    ax.set_xticks(ALL_T_ARR)
    ax.get_xaxis().set_major_formatter(plt.FuncFormatter(
        lambda x, _: f"{int(x/1024)}k" if x >= 1024 else str(int(x))
    ))
    ax.legend(loc="upper left", frameon=False, handlelength=1.6)
    fig.tight_layout()
    save_fig(fig, "fig_memory")


# --------------------------------------------------------------------------- #
# CSV tables.

def write_csv(path: Path, rows: list) -> None:
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows(rows)
    print(f"  wrote {path.relative_to(REPO_ROOT)}")


def make_tables() -> None:
    layer_impls = [(NSA_LAYER_KEY, "NSA"),
                   ("full_cuda_fa2", "Full(cuda-FA2)"),
                   ("full_triton_fa2", "Full(Triton-FA2)")]
    rows = [["T", "impl", "fwd_ms", "bwd_ms", "fwdbwd_ms", "peak_GiB"]]
    for impl_key, impl_label in layer_impls:
        for T in ALL_T:
            cell = DATA["contexts"][str(T)]["layer"].get(impl_key, {})
            fwd = cell.get("fwd_ms")
            fbw = cell.get("fwdbwd_ms")
            peak = cell.get("peak_bytes")
            if fwd is None or fbw is None:
                rows.append([T, impl_label, "", "", "",
                             "" if peak is None else f"{peak/2**30:.3f}"])
            else:
                rows.append([T, impl_label, f"{fwd:.3f}", f"{fbw - fwd:.3f}",
                             f"{fbw:.3f}",
                             "" if peak is None else f"{peak/2**30:.3f}"])
    write_csv(FIG_DIR / "table_layer.csv", rows)

    kernel_impls = [("ours_selection", "ours selection"),
                    ("triton_fa2", "Triton-FA2"),
                    ("cuda_fa2", "cuda-FA2"),
                    ("compression", "NSA compression"),
                    ("window", "NSA window")]
    rows = [["T", "impl", "fwd_ms", "bwd_ms", "fwdbwd_ms", "peak_GiB"]]
    for impl_key, impl_label in kernel_impls:
        for T in ALL_T:
            cell = DATA["contexts"][str(T)]["kernel"].get(impl_key, {})
            fwd = cell.get("fwd_ms")
            fbw = cell.get("fwdbwd_ms")
            peak = cell.get("peak_bytes")
            if fwd is None or fbw is None:
                rows.append([T, impl_label, "", "", "",
                             "" if peak is None else f"{peak/2**30:.3f}"])
            else:
                rows.append([T, impl_label, f"{fwd:.3f}", f"{fbw - fwd:.3f}",
                             f"{fbw:.3f}",
                             "" if peak is None else f"{peak/2**30:.3f}"])
    write_csv(FIG_DIR / "table_kernel.csv", rows)

    rows = [[
        "T",
        "NSA_layer_fwd_speedup_vs_TritonFA2",
        "NSA_layer_bwd_speedup_vs_TritonFA2",
        "NSA_layer_fwdbwd_speedup_vs_TritonFA2",
        "ours_kernel_fwd_speedup_vs_TritonFA2",
        "ours_kernel_bwd_speedup_vs_TritonFA2",
    ]]
    for T in ALL_T:
        L = DATA["contexts"][str(T)]["layer"]
        K = DATA["contexts"][str(T)]["kernel"]
        nsa = L.get(NSA_LAYER_KEY, {})
        tfa = L.get("full_triton_fa2", {})
        nsa_fwd = nsa.get("fwd_ms"); tfa_fwd = tfa.get("fwd_ms")
        nsa_fbw = nsa.get("fwdbwd_ms"); tfa_fbw = tfa.get("fwdbwd_ms")

        def ratio(num, den):
            if num is None or den is None or den == 0:
                return ""
            return f"{num/den:.3f}"

        nsa_bwd = (nsa_fbw - nsa_fwd) if nsa_fwd is not None and nsa_fbw is not None else None
        tfa_bwd = (tfa_fbw - tfa_fwd) if tfa_fwd is not None and tfa_fbw is not None else None

        ours = K.get("ours_selection", {})
        ours_fwd = ours.get("fwd_ms"); ours_fbw = ours.get("fwdbwd_ms")
        ours_bwd = (ours_fbw - ours_fwd) if ours_fwd and ours_fbw else None

        kfa = K.get("triton_fa2", {})
        kfa_fwd = kfa.get("fwd_ms"); kfa_fbw = kfa.get("fwdbwd_ms")
        kfa_bwd = (kfa_fbw - kfa_fwd) if kfa_fwd and kfa_fbw else None

        rows.append([
            T,
            ratio(tfa_fwd, nsa_fwd),
            ratio(tfa_bwd, nsa_bwd),
            ratio(tfa_fbw, nsa_fbw),
            ratio(kfa_fwd, ours_fwd),
            ratio(kfa_bwd, ours_bwd),
        ])
    write_csv(FIG_DIR / "table_speedup.csv", rows)


# --------------------------------------------------------------------------- #
# Driver.

def save_fig(fig, name: str) -> None:
    for ext in ("pdf", "png"):
        path = FIG_DIR / f"{name}.{ext}"
        fig.savefig(path, dpi=200, bbox_inches="tight")
        print(f"  wrote {path.relative_to(REPO_ROOT)}")
    plt.close(fig)


if __name__ == "__main__":
    print("[1/3] fig_main (paper Fig.6 analog)")
    make_fig_main()
    print("[2/3] fig_layer (line, log-log)")
    make_fig_layer()
    print("[3/3] fig_memory (line, linear)")
    make_fig_memory()
    print("[csv] tables")
    make_tables()
    print(f"\nAll outputs in {FIG_DIR.relative_to(REPO_ROOT)}")
