"""The README's figures, drawn with seaborn from the raw result files: python bench/plots.py [results ...].

speed.svg: (a) seconds for one region, load, LD check and fit; (b) the fit alone; (c) regions per hour when
many share a block, with the LD check; (d) the same, fit alone. Medians, with bars spanning every run.
breakdown.svg: (a) where one region's time goes at one block size; (b) peak memory.
accuracy.svg: the largest PIP difference from susieR in each fit of every comparison, float64 and float32.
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
import seaborn as sns  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))

from bench import load_rows  # noqa: E402

# seaborn's colour-blind palette, checked as a set; R with reference BLAS is grey context, and every engine
# also has its own marker
ENGINES = {
    "R, reference BLAS": ("#8c8c8c", "v"),
    "R, OpenBLAS": ("#de8f05", "^"),
    "R, MKL": ("#de8f05", "^"),
    "susie_fast": ("#cc78bc", "P"),
    "susie-torch, CPU": ("#029e73", "s"),
    "susie-torch, RTX 4070 Laptop": ("#56b4e9", "D"),
    "susie-torch, H200": ("#0173b2", "o"),
}
OTHER_GPU = ("#0173b2", "o")
STAGES = {"load": ("Load", "#bdbdbd"), "ld_check": ("LD check", "#737373"), "fit": ("Fit", "#252525")}
INK, INK2 = "#1a1a1a", "#555555"
FORMAT = ["svg"]


def style():
    sns.set_theme(context="paper", style="ticks", font_scale=1.15, rc={
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "svg.fonttype": "none", "axes.edgecolor": "#444444", "axes.linewidth": 0.8, "axes.labelcolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.titlesize": 11, "legend.frameon": False, "lines.linewidth": 1.5,
        "lines.markersize": 5.5, "errorbar.capsize": 0, "axes.grid": True, "axes.grid.axis": "y",
        "grid.color": "#ececec", "grid.linewidth": 0.7, "savefig.dpi": 200, "savefig.bbox": "tight",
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


def look(name):
    return ENGINES.get(name, OTHER_GPU)


def frame(rows):
    """One row per run: engine, block size, batch size and the seconds of each step."""
    out = []
    for r in rows:
        st = r.get("stages", {})
        sec = {k: st[k]["seconds"] if k in st else math.nan for k in STAGES}
        out.append({"engine": series(r), "mode": r["mode"], "p": r["p"], "G": r["G"], "masks": r.get("masks", "none"),
                    "ld_check": r.get("ld_check", True) if r["mode"] == "parallel" else "ld_check" in st,
                    **sec, "whole": sum(s["seconds"] for s in st.values()) if "ld_check" in st else math.nan,
                    "seconds": r.get("seconds", math.nan), "fps": r.get("fits_per_second", math.nan),
                    "processes": r.get("processes", 1),
                    "peak": r.get("peak_host_gib") or r.get("peak_device_gib")})
    return pd.DataFrame(out)


def one_region(df):
    """Runs that fit one region: the command line on a CPU, and batches of one on a GPU."""
    gpu = (df["mode"] == "batch") & (df["G"] == 1) & (df["masks"] == "none") & (df["engine"] != "susie-torch, CPU")
    return df[(df["mode"] == "cli") | gpu]


def order(names):
    return [n for n in ENGINES if n in set(names)] + sorted(set(names) - set(ENGINES))


def log_axes(ax, xs, ylabel, xlabel):
    ax.set(xscale="log", yscale="log", xlabel=xlabel, ylabel=ylabel)
    ax.xaxis.set_major_locator(FixedLocator(sorted(set(xs))))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(LogLocator(base=10))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,g}"))
    ax.tick_params(which="minor", length=2)


def lines(ax, df, x, y, names):
    """Each engine's median against x, with a bar from its fastest to its slowest run."""
    for name in names:
        part = df[df["engine"] == name]
        if part.empty:
            continue
        color, mark = look(name)
        sns.lineplot(data=part, x=x, y=y, estimator="median", errorbar=("pi", 100), err_style="bars", color=color,
                     marker=mark, markersize=6 if mark != "P" else 7, markeredgecolor="white", markeredgewidth=0.6,
                     ax=ax, label=name, legend=False, err_kws={"elinewidth": 1.0})


def references(ax, refs, x):
    """Horizontal lines for engines that fit one region per run, each named just above it, or below where two
    lines are close."""
    last = None
    for rate, name, text in sorted(refs, reverse=True):
        color, _ = look(name)
        ax.axhline(rate, color=color, linewidth=1.2, zorder=1)
        below = last is not None and last / rate < 1.6
        ax.annotate(text, (x, rate), xytext=(2, 2 if not below else -2), textcoords="offset points", fontsize=8.5,
                    color=INK2, va="top" if below else "bottom")
        last = rate


def letter(ax, text):
    ax.set_title(text, loc="left", fontsize=11, fontweight="bold", pad=8)


def save(fig, out, name):
    fig.savefig(out / f"{name}.{FORMAT[0]}")
    plt.close(fig)


def speed(df, out, size):
    one = one_region(df)
    if one.empty:
        return
    batched = df[(df["mode"] == "batch") & (df["masks"] == "none")]
    sizes = sorted(batched["p"].unique())
    size = size if size in sizes else (sizes[-1] if sizes else None)
    rows = 2 if size else 1
    fig, axes = plt.subplots(rows, 2, figsize=(9.2, 3.9 * rows), squeeze=False)
    names = order(df["engine"])

    ax = axes[0][0]
    lines(ax, one.dropna(subset=["whole"]), "p", "whole", names)
    log_axes(ax, one["p"], "Seconds", "Variants in the LD block")
    letter(ax, "a   One region: load, LD check and fit")
    ax = axes[0][1]
    lines(ax, one, "p", "fit", names)
    log_axes(ax, one["p"], "Seconds", "Variants in the LD block")
    letter(ax, "b   One region: the fit alone")

    if size:
        here = batched[batched["p"] == size].assign(whole_rate=lambda d: 3600 * d["G"] / d["seconds"],
                                                   fit_rate=lambda d: 3600 * d["G"] / d["fit"])
        G = sorted(here["G"].unique())
        par = df[(df["mode"] == "parallel") & (df["p"] == size)]
        cli = df[(df["mode"] == "cli") & (df["p"] == size)]
        for col, (y, title, with_ld) in enumerate((("whole_rate", "with the LD check", True),
                                                   ("fit_rate", "the fit alone", False))):
            ax = axes[1][col]
            lines(ax, here, "G", y, names)
            refs = []
            for name in order(set(par["engine"]) | set(cli["engine"])):
                if name.startswith("susie-torch") or (with_ld and name == "susie_fast"):
                    continue
                p_runs = par[(par["engine"] == name) & (par["ld_check"] == with_ld)]
                c_runs = cli[cli["engine"] == name]
                if not p_runs.empty:
                    P = int(p_runs["processes"].iloc[0])
                    refs.append((3600 * p_runs["fps"].median(), name, f"{name}, {P} runs at once"))
                elif not c_runs.empty:
                    secs = c_runs["whole"] if with_ld else c_runs["load"] + c_runs["fit"]
                    if secs.notna().any():
                        refs.append((3600 / secs.median(), name, f"{name}, one run at a time"))
            references(ax, refs, G[0])
            log_axes(ax, G, "Regions per hour", "Regions sharing the block")
            ax.set_xlim(G[0] / 1.6, G[-1] * 1.6)
            letter(ax, f"{'cd'[col]}   {size:,} variants, {title}")

    handles = [plt.Line2D([], [], color=look(n)[0], marker=look(n)[1], markeredgecolor="white", label=n)
               for n in names]
    fig.legend(handles=handles, loc="lower center", ncol=math.ceil(len(handles) / math.ceil(len(handles) / 5)),
               bbox_to_anchor=(0.5, -0.06), columnspacing=1.6, handlelength=2.2)
    sns.despine(fig)
    fig.tight_layout(h_pad=2.2, w_pad=2.0)
    save(fig, out, "speed")


def breakdown(df, out, size):
    one = one_region(df)
    at = one[one["p"] == size]
    if at.empty:
        return
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.2, 3.6), gridspec_kw={"width_ratios": [1.25, 1]})
    names = [n for n in order(at["engine"]) if n != "R, reference BLAS"]
    med = at.groupby("engine")[list(STAGES)].median().reindex(names)
    med = med.loc[med.sum(axis=1, skipna=True).sort_values(ascending=False).index]
    left = pd.Series(0.0, index=med.index)
    for stage, (label, color) in STAGES.items():
        w = med[stage].fillna(0.0)
        ax.barh(range(len(med)), w, left=left, height=0.62, color=color, edgecolor="white", linewidth=1.2,
                label=label)
        left += w
    for i, (name, total) in enumerate(left.items()):
        note = " (no LD check)" if math.isnan(med.loc[name, "ld_check"]) else ""
        ax.annotate(f"{total:,.0f} s{note}" if total >= 10 else f"{total:.1f} s{note}", (total, i), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(med)), med.index)
    ax.invert_yaxis()
    ax.set(xlabel="Seconds (median)", ylabel="")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, left.max() * 1.32)
    ax.legend(loc="center right", fontsize=8.5, handlelength=1.2)
    letter(ax, f"a   Where the time goes, {size:,} variants")

    for name in order(one["engine"]):
        part = one[one["engine"] == name].groupby("p")["peak"].max()
        color, mark = look(name)
        bx.plot(part.index, part.values, color=color, marker=mark, markeredgecolor="white", markeredgewidth=0.6,
                label=name)
    log_axes(bx, one["p"], "Peak memory (GiB)", "Variants in the LD block")
    letter(bx, "b   Peak memory, one region")
    handles, labels = bx.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=math.ceil(len(handles) / math.ceil(len(handles) / 5)),
               bbox_to_anchor=(0.5, -0.1), columnspacing=1.6)
    sns.despine(fig, left=False)
    sns.despine(ax=ax, left=True)
    fig.tight_layout(w_pad=2.5)
    save(fig, out, "breakdown")


ACCURACY = [  # file stem, comparison, precision, device
    ("sim-refblas-cpu-float64", "Simulated regions, susieR 0.12.35, reference BLAS", "float64", "CPU"),
    ("sim-openblas-cpu-float64", "Simulated regions, susieR 0.12.35, OpenBLAS", "float64", "CPU"),
    ("sim-susier0142-cpu-float64", "Simulated regions, susieR 0.14.2", "float64", "CPU"),
    ("batch-cpu-float64", "Masked columns fitted in batches", "float64", "CPU"),
    ("sim-refblas-cuda-float64", "Simulated regions, susieR 0.12.35, reference BLAS", "float64", "GPU"),
    ("sim-openblas-cuda-float64", "Simulated regions, susieR 0.12.35, OpenBLAS", "float64", "GPU"),
    ("sim-susier0142-cuda-float64", "Simulated regions, susieR 0.14.2", "float64", "GPU"),
    ("batch-cuda-float64", "Masked columns fitted in batches", "float64", "GPU"),
    ("sim-refblas-cpu-float32", "Simulated regions, susieR 0.12.35, reference BLAS", "float32", "CPU"),
    ("batch-cpu-float32", "Masked columns fitted in batches", "float32", "CPU"),
    ("sim-refblas-cuda-float32", "Simulated regions, susieR 0.12.35, reference BLAS", "float32", "GPU"),
    ("batch-cuda-float32", "Masked columns fitted in batches", "float32", "GPU"),
]
FLOOR = 1e-16


def accuracy(results, out, gpu_name):
    recs = []
    for stem, comparison, precision, device in ACCURACY:
        path = results / f"{stem}.jsonl"
        if path.exists():
            for line in path.read_text().splitlines():
                d = json.loads(line).get("max_dpip")
                if d is not None:
                    recs.append({"comparison": comparison, "precision": precision, "device": device,
                                 "dpip": max(d, FLOOR)})
    if not recs:
        return
    df = pd.DataFrame(recs)
    rows = list(dict.fromkeys(c for _, c, _, _ in ACCURACY))
    palette = {"CPU": look("susie-torch, CPU")[0], "GPU": look(f"susie-torch, {gpu_name}")[0]}
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), sharey=True)
    for ax, precision, tag in zip(axes, ("float64", "float32"), "ab"):
        sns.stripplot(data=df[df["precision"] == precision], x="dpip", y="comparison", hue="device", order=rows,
                      hue_order=["CPU", "GPU"], palette=palette, dodge=True, jitter=0.28, size=2.6, alpha=0.6,
                      log_scale=True, ax=ax, legend=tag == "a")
        ax.axvline(1e-6, color=INK, linewidth=0.9)
        ax.annotate("criterion, 1e-6", (1e-6, -0.62), xytext=(-3, 0), textcoords="offset points", ha="right",
                    va="center", fontsize=8.5, color=INK2)
        ax.set_ylim(len(rows) - 0.5, -0.85)
        here = set(df.loc[df["precision"] == precision, "comparison"])
        for i, row in enumerate(rows):
            if row not in here:
                ax.annotate("not run", (FLOOR / 2, i), va="center", fontsize=8.5, color="#9a9a9a")
        ax.set_xlim(FLOOR / 4, 1e-5)
        ax.xaxis.set_major_locator(FixedLocator([1e-16, 1e-13, 1e-10, 1e-7]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "≤1e-16" if v <= FLOOR else
                                                   f"{v:.0e}".replace("e-0", "e-")))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set(xlabel="Largest PIP difference from susieR in a fit", ylabel="")
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
        ax.tick_params(axis="y", length=0)
        n = (df["precision"] == precision).sum()
        letter(ax, f"{tag}   {precision}, {n:,} fits")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].get_legend().remove()
    fig.legend(handles, ["susie-torch, CPU" if lab == "CPU" else f"susie-torch, {gpu_name}" for lab in labels],
               loc="lower center", bbox_to_anchor=(0.6, -0.1), ncol=2, markerscale=2.2, handletextpad=0.2)
    sns.despine(fig, left=True)
    fig.tight_layout(w_pad=1.5)
    save(fig, out, "accuracy")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="*", help="benchmark JSON-lines files (default: bench/results/*.jsonl)")
    ap.add_argument("--validation", default=str(ROOT / "validation" / "results"))
    ap.add_argument("--out", default=str(ROOT / "bench" / "figures"))
    ap.add_argument("--size", type=int, default=12000, help="block size of the batch and breakdown panels")
    ap.add_argument("--validation-gpu", default="RTX 4070 Laptop", help="the GPU the validation results came from")
    ap.add_argument("--format", choices=["svg", "png", "pdf"], default="svg")
    args = ap.parse_args()
    FORMAT[0] = args.format
    style()
    files = args.results or sorted(glob.glob(str(ROOT / "bench" / "results" / "*.jsonl")))
    rows = load_rows([f for f in files if not Path(f).name.startswith("ld-schur")])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for old in ("latency", "throughput", "stages", "memory"):
        (out / f"{old}.{args.format}").unlink(missing_ok=True)
    df = frame(rows)
    speed(df, out, args.size)
    breakdown(df, out, args.size)
    accuracy(Path(args.validation), out, args.validation_gpu)
    print("\n".join(str(p) for p in sorted(out.glob(f"*.{args.format}"))))


if __name__ == "__main__":
    main()
