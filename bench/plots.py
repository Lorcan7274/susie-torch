"""The README's figures, drawn from the raw result files: python bench/plots.py [results ...].

one_region.svg: seconds to fine-map one region against block size, whole run and model fit alone.
many_regions.svg: regions per hour against how many regions share one block, with the LD check and without.
accuracy.svg: the largest PIP difference from susieR in each fit of every comparison, float64 and float32.
Each also comes as NAME-dark.svg, for GitHub's dark mode.
"""
import argparse
import glob
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))

from bench import load_rows  # noqa: E402

# pitayasmoothie's colours and a sea green, which the palette validator passes together on each theme's panels (the
# dark ones are brighter than its lightness band, as the theme draws them); R with reference BLAS is grey context
THEMES = {
    "light": (ROOT / "bench" / "pitayasmoothie-light.mplstyle", {
        "R, reference BLAS": "#8c8c8c", "R, OpenBLAS": "#18c0c4", "susie_fast": "#f3907e",
        "susie-torch, CPU": "#7A76C2", "susie-torch, RTX 4070 Laptop": "#2e8b57", "susie-torch, H200": "#f62196"}),
    "dark": (ROOT / "bench" / "pitayasmoothie-dark.mplstyle", {
        "R, reference BLAS": "#9a9a9a", "R, OpenBLAS": "#18c0c4", "susie_fast": "#f3907e",
        "susie-torch, CPU": "#A267F5", "susie-torch, RTX 4070 Laptop": "#2e8b57", "susie-torch, H200": "#f62196"}),
}
FONT = ROOT / "bench" / "fonts" / "Overpass-Regular.ttf"
ENGINES = dict(THEMES["light"][1])
SHOWN = ["R, reference BLAS", "R, OpenBLAS", "susie_fast", "susie-torch, CPU", "susie-torch, H200"]
FORMAT = ["svg"]
SUFFIX = [""]


def style(theme="light"):
    """Each figure is drawn twice, the dark copy for readers in dark mode, both on a transparent page."""
    plt.rcdefaults()
    font_manager.fontManager.addfont(str(FONT))
    sheet, colors = THEMES[theme]
    plt.style.use(sheet)
    ENGINES.update(colors)
    SUFFIX[0] = "" if theme == "light" else "-dark"
    plt.rcParams.update({
        "figure.facecolor": "none", "savefig.facecolor": "none",
        "font.family": "sans-serif", "font.sans-serif": ["Overpass"], "mathtext.fontset": "custom",
        **{f"mathtext.{k}": "Overpass" for k in ("rm", "it", "bf", "bfit", "sf", "tt", "cal")},
        "axes.formatter.use_mathtext": True, "axes.unicode_minus": True, "svg.fonttype": "path",
        "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "lines.linewidth": 1.5, "lines.markersize": 3.8,
        "savefig.bbox": "tight", "savefig.dpi": 200, "svg.hashsalt": "susie-torch",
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
    if r["engine"].startswith("susie_fast"):
        return "susie_fast"
    blas = (r["env"].get("blas") or "").lower()
    if "openblas" in blas or (not blas and "OpenBLAS" in r["engine"]):
        return "R, OpenBLAS"
    if "mkl" in blas:
        return "R, MKL"
    return "R, reference BLAS"


def frame(rows):
    """One row per run: engine, block size, batch size and the seconds of each step. A GPU run's load includes
    reading the block from disk and copying it to the device, which the harness times once per block."""
    out = []
    for r in rows:
        st = r.get("stages", {})
        sec = {k: st[k]["seconds"] if k in st else math.nan for k in ("load", "ld_check", "fit")}
        # runs over several regions share one read of the block from disk, as command-line runs share the page cache
        read = 0.0 if "region" in r else (r.get("read_seconds") or 0)
        extra = read + (r.get("load_seconds") or 0) if r["mode"] == "batch" else 0.0
        sec["load"] = (0.0 if math.isnan(sec["load"]) else sec["load"]) + extra
        seconds = r.get("seconds", math.nan) + extra
        out.append({"engine": series(r), "mode": r["mode"], "p": r["p"], "G": r["G"], "masks": r.get("masks", "none"),
                    "checked": r.get("ld_check", True) if r["mode"] == "parallel" else "ld_check" in st, **sec,
                    "whole": sum(sec.values()) if "ld_check" in st else math.nan,
                    "unchecked": sec["load"] + sec["fit"] if "ld_check" not in st else math.nan, "seconds": seconds,
                    "region": r.get("region", math.nan),
                    "fps": r["G"] / seconds if r["mode"] == "batch" else r.get("fits_per_second", math.nan),
                    "processes": r.get("processes", 1)})
    return pd.DataFrame(out)


def one_region_runs(df):
    """Runs that fit one region: the command line on a CPU, and batches of one on a GPU; only the runs over several
    regions where there are any."""
    gpu = (df["mode"] == "batch") & (df["G"] == 1) & (df["masks"] == "none") & (df["engine"] != "susie-torch, CPU")
    one = df[(df["mode"] == "cli") | gpu]
    return one[one["region"].notna()] if one["region"].notna().any() else one


def over_regions(part, column):
    """By block size, the median over regions of each region's median run, and those region medians; or, for runs
    of a single region, the median run and no region medians."""
    if part["region"].notna().any():
        each = part.groupby(["p", "region"])[column].median()
        return each.groupby(level="p").median(), each
    return part.groupby("p")[column].median(), None


def thousands(v, _):
    return f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"


def plain(v, _):
    return f"{v:,g}"


def finish(fig, axes, title):
    """One framed legend under the panels, for every line drawn in them, and the figure's title above."""
    seen = {}
    for ax in axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(label, handle)
    fig.suptitle(title)
    fig.legend(list(seen.values()), list(seen), loc="lower center",
               ncol=min(len(seen), 3), bbox_to_anchor=(0.5, 0.0), columnspacing=1.5)
    rows = math.ceil(len(seen) / 3)
    fig.tight_layout(rect=(0, 0.03 + 0.065 * rows, 1, 0.97), w_pad=2.0)


def save(fig, out, name):
    fig.savefig(out / f"{name}{SUFFIX[0]}.{FORMAT[0]}", metadata={"Date": None} if FORMAT[0] == "svg" else None)
    plt.close(fig)


def one_region(df, out):
    one = one_region_runs(df)
    if one.empty:
        return
    regions = int(one.groupby(["engine", "p"])["region"].nunique().max())
    suffix = f", median of {regions} regions" if regions > 1 else ""
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4))
    for ax, column, title in zip(axes, ("whole", "fit"), ("Load, LD check and fit", "Model fit only")):
        for name in SHOWN:
            unchecked = column == "whole" and name == "susie_fast"
            col = "unchecked" if unchecked else column
            part = one[one["engine"] == name].dropna(subset=[col])
            if part.empty:
                continue
            med, each = over_regions(part, col)
            if each is not None:
                ax.scatter(each.index.get_level_values("p"), each.values, s=6, color=ENGINES[name], alpha=0.35,
                           linewidths=0, zorder=2)
            ax.plot(med.index, med.values, marker="o", color=ENGINES[name], linestyle="--" if unchecked else "-",
                    markerfacecolor="none" if unchecked else ENGINES[name],
                    label=f"{name}, load and fit (no LD check)" if unchecked else name, zorder=3)
        ax.set_yscale("log")
        ax.xaxis.set_major_locator(FixedLocator(sorted(one["p"].unique())))
        ax.xaxis.set_major_formatter(FuncFormatter(thousands))
        ax.yaxis.set_major_formatter(FuncFormatter(plain))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set(title=title + suffix, xlabel="Variants in the LD block", ylabel="Seconds per region")
    finish(fig, axes, "susie-torch benchmark: one region")
    save(fig, out, "one_region")


def batch_rate(runs, column):
    """Regions per hour of one batch size: the median run's, or over several regions the median region's."""
    rate = 3600 * runs["G"] / runs[column]
    if runs["region"].notna().any():
        return rate[runs["region"].notna()].groupby(runs["region"]).median().median()
    return rate.median()


def many_regions(df, out, size):
    batched = df[(df["mode"] == "batch") & (df["masks"] == "none") & (df["p"] == size)]
    if batched.empty:
        return
    par = df[(df["mode"] == "parallel") & (df["p"] == size)]
    G = sorted(batched["G"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4))
    for ax, checked, title in zip(axes, (True, False), ("LD check and fit", "Model fit only")):
        for name in SHOWN:
            part = batched[batched["engine"] == name]
            if part.empty:
                continue
            med = pd.Series({G: batch_rate(runs, "seconds" if checked else "fit") for G, runs in part.groupby("G")})
            ax.plot(med.index, med.values, marker="o", color=ENGINES[name], label=f"{name}, one batch")
        for (name, P), part in par[par["checked"] == checked].groupby(["engine", "processes"]):  # noqa: E712
            ax.axhline(3600 * part["fps"].median(), color=ENGINES.get(name, "#444444"), linestyle="--",
                       label=f"{name}, {int(P)} runs at once")
        ax.set(xscale="log", yscale="log", title=title, xlabel="Regions sharing the block",
               ylabel="Regions per hour")
        ax.xaxis.set_major_locator(FixedLocator(G))
        ax.xaxis.set_major_formatter(FuncFormatter(plain))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_formatter(FuncFormatter(plain))
    finish(fig, axes, f"susie-torch benchmark: many regions on one {size:,}-variant LD block")
    save(fig, out, "many_regions")


COMPARISONS = [  # file-name prefix, row of the figure
    ("loci-ad", "Alzheimer's disease GWAS,\n20 loci, UK Biobank LD"),
    ("sim-defaults", "Simulated, susie_rss\nat its defaults"),
    ("sim-refblas", "Simulated, susieR 0.12.35,\nreference BLAS"),
    ("sim-openblas", "Simulated, susieR 0.12.35,\nOpenBLAS"),
    ("sim-susier0142", "Simulated, susieR 0.14.2"),
    ("batch", "Masked columns in batches,\nUK Biobank and simulated LD"),
]
DEVICES = {"CPU": "susie-torch, CPU", "RTX 4070 Laptop": "susie-torch, RTX 4070 Laptop", "H200": "susie-torch, H200"}


def validation_rows(folder, gpu):
    """Each fit's largest PIP difference in the comparison files of folder; cuda files are the GPU named gpu's."""
    recs = []
    every_block = any(Path(folder).glob("batch-cuda-*.jsonl"))
    for path in sorted(Path(folder).glob("*.jsonl")):
        stem = path.stem
        if "run-as" in stem or "approx" in stem or ("cpu" not in stem and "cuda" not in stem):
            continue
        if stem.startswith("batch-16k") and every_block:
            continue
        row = next((label for prefix, label in COMPARISONS if stem.startswith(prefix)), None)
        if row is None:
            continue
        device = "CPU" if "-cpu-" in stem else gpu
        for line in path.read_text().splitlines():
            d = json.loads(line).get("max_dpip") if line.strip() else None
            if d is not None:
                recs.append({"row": row, "precision": "float32" if "float32" in stem else "float64",
                             "device": device, "dpip": d})
    return recs


def zero_and_log(ax, low, high):
    """A log axis from low to high, with exact matches in a column of their own, labelled 0 and set apart by a gap;
    returns where that column is."""
    zero = low / 1e3
    ax.set(xscale="log", xlim=(zero / 3, high))
    ax.axvspan(zero * 3, low / 3, color=plt.rcParams["grid.color"], linewidth=0, zorder=0.6)
    ticks = [10.0 ** e for e in range(-6, round(math.log10(low)) - 1, -6)][::-1]
    ax.xaxis.set_major_locator(FixedLocator([zero, *ticks]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if v == zero else f"$10^{{{round(math.log10(v))}}}$"))
    ax.xaxis.set_minor_locator(NullLocator())
    return zero


def accuracy(sources, out):
    df = pd.DataFrame([r for folder, gpu in sources for r in validation_rows(folder, gpu)])
    if df.empty:
        return
    rows = [label for _, label in COMPARISONS if label in set(df["row"])]
    devices = [d for d in DEVICES if d in set(df["device"])]
    nonzero = df.loc[df["dpip"] > 0, "dpip"]
    low = 10.0 ** (math.floor(math.log10(nonzero.min())) - 1)
    high = max(1e-5, 10.0 ** math.ceil(math.log10(df["dpip"].max())))
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 0.55 * len(rows) + 1.2), sharey=True)
    labelled = set()
    for ax, precision in zip(axes, ("float64", "float32")):
        zero = zero_and_log(ax, low, high)
        part = df[df["precision"] == precision]
        for i, row in enumerate(rows):
            for j, device in enumerate(devices):
                d = part[(part["row"] == row) & (part["device"] == device)]["dpip"]
                offset = (j - (len(devices) - 1) / 2) * 0.22
                jitter = [((k * 0.618) % 1 - 0.5) * 0.16 for k in range(len(d))]
                label = DEVICES[device] if len(d) and device not in labelled else None
                if label:
                    labelled.add(device)
                ax.scatter(d.where(d > 0, zero), [i + offset + x for x in jitter], s=4, alpha=0.6, linewidths=0,
                           color=ENGINES[DEVICES[device]], label=label, zorder=2)
            if part[part["row"] == row].empty:
                ax.text(1e-20, i, "not run", va="center", fontsize=8, color="#888888")
        ax.axvline(1e-6, color=plt.rcParams["text.color"], linewidth=0.8, linestyle="--", label="1e-6 criterion")
        ax.set(ylim=(len(rows) - 0.5, -0.5), title=precision, xlabel="Largest PIP difference from susieR")
        ax.set_yticks(range(len(rows)), rows)
    finish(fig, axes, "Agreement with susieR, one point per fit")
    for handle in fig.legends[0].legend_handles:
        if hasattr(handle, "set_sizes"):
            handle.set_sizes([16])
            handle.set_alpha(1)
    save(fig, out, "accuracy")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="*", help="benchmark JSON-lines files (default: bench/results/*.jsonl)")
    ap.add_argument("--validation", default=str(ROOT / "validation" / "results"))
    ap.add_argument("--validation-gpu", default="RTX 4070 Laptop", help="the GPU the --validation results came from")
    ap.add_argument("--h200-validation", default=str(ROOT / "validation" / "results" / "h200"),
                    help="a folder of comparison results from the H200 job")
    ap.add_argument("--out", default=str(ROOT / "bench" / "figures"))
    ap.add_argument("--size", type=int, default=12000, help="block size of the many-regions figure")
    ap.add_argument("--format", choices=["svg", "png", "pdf"], default="svg")
    args = ap.parse_args()
    FORMAT[0] = args.format
    files = [f for f in (args.results or sorted(glob.glob(str(ROOT / "bench" / "results" / "*.jsonl"))))
             if not Path(f).name.startswith("ld-schur")]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = frame(load_rows(files))
    sources = [(args.validation, args.validation_gpu)]
    if args.h200_validation and Path(args.h200_validation).is_dir():
        sources.append((args.h200_validation, "H200"))
    for theme in THEMES:
        style(theme)
        one_region(df, out)
        many_regions(df, out, args.size)
        accuracy(sources, out)
    print("\n".join(str(p) for p in sorted(out.glob(f"*.{args.format}"))))


if __name__ == "__main__":
    main()
