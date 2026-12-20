"""The README's figures, drawn from the raw result files: python bench/plots.py [--out bench/figures].

latency.svg: seconds to fine-map one region against the number of variants, every run and the median.
throughput.svg: regions per hour against how many regions share a block.
stages.svg: where one region's time goes, at one block size.
memory.svg: peak memory against the number of variants.
accuracy.svg: the largest PIP difference from susieR in each fit of every comparison.
"""
import argparse
import glob
import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))

from bench import load_rows  # noqa: E402

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COLOR = {"susie-torch, H200": "#257de0", "R, OpenBLAS": "#f47230", "R, MKL": "#f47230",
         "susie-torch, CPU": "#00b894", "R, reference BLAS": "#f2a600", "susie-torch, RTX 4070 Laptop": "#ee7fac"}
OTHER_GPU = "#6a4ce2"
STAGE_COLORS = {"load": "#a3a3a3", "ld_check": "#6b6b6b", "fit": "#333333"}
FLOAT32 = "#008a17"
STAGE_NAMES = {"load": "Load", "ld_check": "LD check", "fit": "Fit"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 10, "svg.fonttype": "none", "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8, "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white", "lines.linewidth": 1.6, "lines.markersize": 6,
})


def series(r):
    """The name an engine and device go by in every figure."""
    if r["mode"] == "batch":
        dev = r["device"]
        if dev.startswith("CPU"):
            return "susie-torch, CPU"
        for key, name in (("H200", "susie-torch, H200"), ("4070", "susie-torch, RTX 4070 Laptop")):
            if key in dev:
                return name
        return f"susie-torch, {dev.replace('NVIDIA ', '')}"
    if r["engine"].startswith("susie-torch"):
        return "susie-torch, CPU"
    blas = (r["env"].get("blas") or "").lower()
    if "openblas" in blas or (not blas and "OpenBLAS" in r["engine"]):
        return "R, OpenBLAS"
    if "mkl" in blas:
        return "R, MKL"
    return "R, reference BLAS"


def color(name):
    return COLOR.get(name, OTHER_GPU)


def marker(name):
    return "^" if name.startswith("R") else "s" if name.endswith("CPU") else "o"


def total(r):
    return sum(s["seconds"] for s in r["stages"].values()) if r["mode"] == "cli" else r["seconds"]


def by(rows, key):
    out = {}
    for r in rows:
        out.setdefault(key(r), []).append(r)
    return out


def log_axes(ax, xs):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_locator(FixedLocator(sorted(xs)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(LogLocator(base=10))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.grid(True, which="major", axis="both")
    ax.grid(False, which="minor")


def end_labels(ax, ends, pad=1.08):
    """Name each line at its right end, nudged apart so no two names overlap."""
    placed = []
    for x, y, text, c in sorted(ends, key=lambda e: e[1]):
        while placed and y / placed[-1] < 1.45:
            y = placed[-1] * 1.45
        placed.append(y)
        ax.annotate(text, (x * pad, y), color=INK, fontsize=9, va="center", ha="left", annotation_clip=False)


def save(fig, out, name):
    fig.savefig(out / f"{name}.{FORMAT[0]}", dpi=200)


def title(fig, main, sub):
    h = fig.get_figheight()
    fig.text(0.01, 1 - 0.12 / h, main, fontsize=12, fontweight="bold", color=INK, va="top")
    fig.text(0.01, 1 - 0.40 / h, sub, fontsize=9, color=INK2, va="top")


def top(fig, inches=0.95):
    return 1 - inches / fig.get_figheight()


def latency(rows, out):
    one = [r for r in rows if r["mode"] == "cli" or (r["mode"] == "batch" and r["G"] == 1 and r["masks"] == "none")]
    if not one:
        return
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ends = []
    for name, rs in sorted(by(one, series).items()):
        c = color(name)
        pts = by(rs, lambda r: r["p"])
        xs = sorted(pts)
        med = [statistics.median(total(r) for r in pts[x]) for x in xs]
        for x in xs:
            ax.scatter([x] * len(pts[x]), [total(r) for r in pts[x]], s=10, color=c, alpha=0.45, linewidths=0,
                       zorder=3)
        ax.plot(xs, med, color=c, marker=marker(name), markeredgecolor="white", markeredgewidth=1.2, zorder=4,
                label=name)
        ends.append((xs[-1], med[-1], name, c))
    log_axes(ax, {r["p"] for r in one})
    ax.set_xlabel("Variants in the LD block")
    ax.set_ylabel("Seconds for one region")
    end_labels(ax, ends)
    ax.legend(loc="upper left", fontsize=9, handlelength=1.6)
    title(fig, "Time to fine-map one region",
          "Load, LD check and fit; n = 200,000, L = 10. Dots are runs, lines join their medians.")
    fig.subplots_adjust(left=0.09, right=0.76, top=top(fig), bottom=0.12)
    save(fig, out, "latency")
    plt.close(fig)


def throughput(rows, out, panel_sizes):
    batched = [r for r in rows if r["mode"] == "batch" and r["masks"] == "none"]
    if not batched:
        return
    have = sorted({r["p"] for r in batched})
    panels = [p for p in panel_sizes if p in have] or have[-2:]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.9 * len(panels) + 0.6, 4.8), sharey=True, squeeze=False)
    legend = {}
    for ax, p in zip(axes[0], panels):
        here = [r for r in batched if r["p"] == p]
        Gs = sorted({r["G"] for r in here})
        for name, rs in sorted(by(here, series).items()):
            c = color(name)
            pts = by(rs, lambda r: r["G"])
            xs = sorted(pts)
            med = [3600 * statistics.median(r["fits_per_second"] for r in pts[x]) for x in xs]
            for x in xs:
                ax.scatter([x] * len(pts[x]), [3600 * r["fits_per_second"] for r in pts[x]], s=10, color=c,
                           alpha=0.45, linewidths=0, zorder=3)
            legend[name] = ax.plot(xs, med, color=c, marker=marker(name), markeredgecolor="white",
                                   markeredgewidth=1.2, zorder=4, label=name)[0]
        refs = [(f"{name}, one region at a time", 3600 / statistics.median(total(r) for r in rs), color(name))
                for name, rs in sorted(by([r for r in rows if r["mode"] == "cli" and r["p"] == p and
                                           series(r).startswith("R")], series).items())]
        refs += [(f"{name}, {P} regions at once", 3600 * statistics.median(r["fits_per_second"] for r in rs),
                  color(name)) for (name, P, T), rs in sorted(by(
                      [r for r in rows if r["mode"] == "parallel" and r["p"] == p],
                      lambda r: (series(r), r["processes"], r["threads"])).items())]
        for text, rate, c in refs:
            ax.axhline(rate, color=c, linewidth=1.2, zorder=2)
            ax.annotate(text, (Gs[0], rate), xytext=(0, 3), textcoords="offset points", fontsize=8.5, color=INK,
                        va="bottom")
        log_axes(ax, Gs)
        ax.set_xlim(Gs[0] / 1.5, Gs[-1] * 1.5)
        ax.set_title(f"{p:,} variants", fontsize=10, color=INK, loc="left")
        ax.set_xlabel("Regions sharing the block")
    axes[0][0].set_ylabel("Regions per hour")
    fig.legend(handles=list(legend.values()), loc="lower center", ncol=min(3, len(legend)), fontsize=9,
               bbox_to_anchor=(0.5, 0.0))
    title(fig, "Regions fine-mapped per hour when many share one LD block",
          "susie-torch fits each batch with one LD check; R fits each region in its own run.")
    fig.subplots_adjust(left=0.10, right=0.97, top=top(fig, 1.05), bottom=0.24, wspace=0.12)
    save(fig, out, "throughput")
    plt.close(fig)


def stages(rows, out, size):
    one = [r for r in rows if r["p"] == size and (r["mode"] == "cli" or (r["mode"] == "batch" and r["G"] == 1 and
                                                                         r["masks"] == "none"))
           and series(r) != "R, reference BLAS"]
    if not one:
        return
    groups = by(one, series)
    names = sorted(groups, key=lambda n: -statistics.median(total(r) for r in groups[n]))
    fig, ax = plt.subplots(figsize=(7.6, 0.55 * len(names) + 2.0))
    for i, name in enumerate(names):
        left = 0.0
        for stage in ("load", "ld_check", "fit"):
            w = statistics.median(r["stages"][stage]["seconds"] for r in groups[name])
            ax.barh(i, w, left=left, height=0.56, color=STAGE_COLORS[stage], edgecolor="white", linewidth=1.5,
                    label=STAGE_NAMES[stage] if i == 0 else None)
            left += w
        ax.annotate(f"{left:,.0f} s" if left >= 10 else f"{left:.1f} s", (left, i), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(names)), names)
    ax.tick_params(axis="y", length=0, labelsize=9.5, labelcolor=INK)
    ax.invert_yaxis()
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    ax.set_xlabel("Seconds (median)")
    ax.spines["left"].set_visible(False)
    ax.legend(loc="lower right", ncol=3, fontsize=9, bbox_to_anchor=(1.0, 1.0))
    title(fig, f"Where the time goes, {size:,} variants", "One region, median seconds per step. R with reference "
          "BLAS is left out: its LD check alone is far longer.")
    fig.subplots_adjust(left=0.30, right=0.93, top=top(fig, 1.15), bottom=0.7 / fig.get_figheight())
    save(fig, out, "stages")
    plt.close(fig)


def memory(rows, out):
    one = [r for r in rows if r["mode"] == "cli" or (r["mode"] == "batch" and r["G"] == 1 and r["masks"] == "none")]
    if not one:
        return
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for name, rs in sorted(by(one, series).items()):
        c = color(name)
        pts = by(rs, lambda r: r["p"])
        xs = sorted(pts)
        peak = [max(r.get("peak_host_gib") or r.get("peak_device_gib") for r in pts[x]) for x in xs]
        ax.plot(xs, peak, color=c, marker=marker(name), markeredgecolor="white", markeredgewidth=1.2, label=name)
    log_axes(ax, {r["p"] for r in one})
    ax.set_xlabel("Variants in the LD block")
    ax.set_ylabel("Peak memory (GiB)")
    ax.legend(loc="upper left", fontsize=9)
    title(fig, "Peak memory for one region", "Resident memory on the CPU; allocated device memory on a GPU.")
    fig.subplots_adjust(left=0.09, right=0.97, top=top(fig), bottom=0.12)
    save(fig, out, "memory")
    plt.close(fig)


ACCURACY = [  # file, row label, precision
    ("sim-refblas-cpu-float64", "Simulated regions, susieR 0.12.35, reference BLAS · CPU", "float64"),
    ("sim-openblas-cpu-float64", "Simulated regions, susieR 0.12.35, OpenBLAS · CPU", "float64"),
    ("sim-susier0142-cpu-float64", "Simulated regions, susieR 0.14.2 · CPU", "float64"),
    ("batch-cpu-float64", "Masked columns in batches · CPU", "float64"),
    ("sim-refblas-cuda-float64", "Simulated regions, susieR 0.12.35, reference BLAS · GPU", "float64"),
    ("sim-openblas-cuda-float64", "Simulated regions, susieR 0.12.35, OpenBLAS · GPU", "float64"),
    ("sim-susier0142-cuda-float64", "Simulated regions, susieR 0.14.2 · GPU", "float64"),
    ("batch-cuda-float64", "Masked columns in batches · GPU", "float64"),
    ("sim-refblas-cpu-float32", "Simulated regions, susieR 0.12.35 · CPU", "float32"),
    ("batch-cpu-float32", "Masked columns in batches · CPU", "float32"),
    ("sim-refblas-cuda-float32", "Simulated regions, susieR 0.12.35 · GPU", "float32"),
    ("batch-cuda-float32", "Masked columns in batches · GPU", "float32"),
]
FLOOR = 1e-16
FORMAT = ["svg"]


def accuracy(results, out):
    present = [(f, label, prec) for f, label, prec in ACCURACY if (results / f"{f}.jsonl").exists()]
    if not present:
        return
    fig, ax = plt.subplots(figsize=(7.6, 0.36 * len(present) + 2.0))
    for i, (f, label, prec) in enumerate(present):
        d = [json.loads(line).get("max_dpip") for line in (results / f"{f}.jsonl").read_text().splitlines()]
        d = [max(x, FLOOR) for x in d if x is not None]
        jitter = [((k * 0.618) % 1 - 0.5) * 0.5 for k in range(len(d))]
        ax.scatter(d, [i + j for j in jitter], s=9, color=COLOR["susie-torch, H200"] if prec == "float64" else
                   FLOAT32, alpha=0.55, linewidths=0, zorder=3)
        ax.annotate(f"{len(d)} fits, largest {max(d):.1e}".replace("e-0", "e-"), (3e-5, i), va="center",
                    fontsize=8.5, color=INK2, annotation_clip=False)
    ax.axvline(1e-6, color=INK, linewidth=1.0, zorder=2)
    ax.annotate("criterion, 1e-6", (1e-6, -0.9), xytext=(4, 0), textcoords="offset points", fontsize=8.5, color=INK,
                annotation_clip=False)
    ax.set_xscale("log")
    ax.set_xlim(FLOOR / 3, 2e-5)
    ax.xaxis.set_major_locator(FixedLocator([1e-16, 1e-14, 1e-12, 1e-10, 1e-8, 1e-6]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "≤ 1e-16" if v <= FLOOR else
                                               f"{v:.0e}".replace("e-0", "e-")))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks(range(len(present)), [label for _, label, _ in present])
    ax.tick_params(axis="y", length=0, labelsize=8.5, labelcolor=INK)
    for i, (_, _, prec) in enumerate(present):
        if i and prec != present[i - 1][2]:
            ax.axhline(i - 0.5, color=AXIS, linewidth=0.8)
    ax.set_ylim(len(present) - 0.4, -1.3)
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Largest PIP difference from susieR in a fit (log scale)")
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=COLOR["susie-torch, H200"], label="float64"),
               plt.Line2D([], [], marker="o", linestyle="", color=FLOAT32, label="float32")]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, fontsize=9)
    title(fig, "susie-torch against susieR, fit by fit", "Each dot is one fit's largest PIP difference; the GPU is "
          "the RTX 4070 Laptop.")
    fig.subplots_adjust(left=0.47, right=0.80, top=top(fig, 1.2), bottom=0.11)
    save(fig, out, "accuracy")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="*", help="benchmark JSON-lines files (default: bench/results/*.jsonl)")
    ap.add_argument("--validation", default=str(ROOT / "validation" / "results"))
    ap.add_argument("--out", default=str(ROOT / "bench" / "figures"))
    ap.add_argument("--stage-size", type=int, default=12000)
    ap.add_argument("--throughput-sizes", default="4000,12000")
    ap.add_argument("--format", choices=["svg", "png", "pdf"], default="svg")
    args = ap.parse_args()
    FORMAT[0] = args.format
    files = args.results or sorted(glob.glob(str(ROOT / "bench" / "results" / "*.jsonl")))
    rows = [r for r in load_rows([f for f in files if not Path(f).name.startswith("ld-schur")]) if "stages" in r or
            r["mode"] == "parallel"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    latency(rows, out)
    throughput(rows, out, [int(s) for s in args.throughput_sizes.split(",")])
    stages(rows, out, args.stage_size)
    memory(rows, out)
    accuracy(Path(args.validation), out)
    print("\n".join(str(p) for p in sorted(out.glob(f"*.{args.format}"))))


if __name__ == "__main__":
    main()
