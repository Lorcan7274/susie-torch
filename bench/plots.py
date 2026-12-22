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
    """One row per run: engine, block size, batch size and the seconds of each step. A GPU run's load includes
    reading the block from disk and copying it to the device, which the harness times once per block."""
    out = []
    for r in rows:
        st = r.get("stages", {})
        sec = {k: st[k]["seconds"] if k in st else math.nan for k in STAGES}
        extra = (r.get("read_seconds") or 0) + (r.get("load_seconds") or 0) if r["mode"] == "batch" else 0.0
        sec["load"] = (0.0 if math.isnan(sec["load"]) else sec["load"]) + extra
        seconds = r.get("seconds", math.nan) + extra
        out.append({"engine": series(r), "mode": r["mode"], "p": r["p"], "G": r["G"], "masks": r.get("masks", "none"),
                    "checked": r.get("ld_check", True) if r["mode"] == "parallel" else "ld_check" in st,
                    **sec, "whole": sum(sec[k] for k in STAGES) if "ld_check" in st else math.nan,
                    "seconds": seconds,
                    "fps": r["G"] / seconds if r["mode"] == "batch" else r.get("fits_per_second", math.nan),
                    "cpu_seconds": r.get("cpu_seconds", math.nan), "processes": r.get("processes", 1),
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
    """Each engine's median against x, joined by a line, and every run as a small dot."""
    for name in names:
        part = df[df["engine"] == name].dropna(subset=[y])
        if part.empty:
            continue
        color, mark = look(name)
        ax.scatter(part[x], part[y], s=9, color=color, alpha=0.45, linewidths=0, zorder=2)
        sns.lineplot(data=part, x=x, y=y, estimator="median", errorbar=None, color=color, marker=mark,
                     markersize=6 if mark != "P" else 7, markeredgecolor="white", markeredgewidth=0.6, ax=ax,
                     label=name, legend=False, zorder=3)


def references(ax, refs, x):
    """Horizontal lines for engines that fit one region per run, each named just above its right end, or below
    where two lines are close."""
    last = None
    for rate, name, text in sorted(refs, reverse=True):
        color, _ = look(name)
        ax.axhline(rate, color=color, linewidth=1.2, zorder=1)
        below = last is not None and last / rate < 1.6
        ax.annotate(text, (x, rate), xytext=(0, 2 if not below else -2), textcoords="offset points", fontsize=8.5,
                    color=INK2, va="top" if below else "bottom", ha="right")
        last = rate


def letter(ax, text):
    ax.set_title(text, loc="left", fontsize=11, fontweight="bold", pad=8)


# Titles state each panel's finding, worked out from the data drawn under them, so they cannot disagree with it.
def who(name):
    """How an engine is named in a title."""
    if name.startswith("susie-torch, "):
        device = name.split(", ", 1)[1]
        return "susie-torch on the CPU" if device == "CPU" else f"the {device}"
    return name


def cap(text):
    return text[:1].upper() + text[1:]


def number(v):
    return f"{v:,.0f}" if v >= 10 else f"{v:.1f}" if v >= 1 else f"{v:.2f}"


def ceil_1sf(x):
    """x rounded up to one significant figure, as 3e-8."""
    e = math.floor(math.log10(x))
    m = math.ceil(x / 10**e - 1e-9)
    return f"{1 if m == 10 else m}e{e + 1 if m == 10 else e}".replace("e-0", "e-")


def leader(medians):
    """The engine with the lowest value at every x, or None; medians is indexed by (engine, x)."""
    best = medians.groupby(level=1).idxmin()
    names = {name for name, _ in best}
    return names.pop() if len(names) == 1 else None


def save(fig, out, name):
    fig.savefig(out / f"{name}.{FORMAT[0]}")
    plt.close(fig)


def speed(df, out, size, oom):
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
    best = leader(one.dropna(subset=["whole"]).groupby(["engine", "p"])["whole"].median())
    letter(ax, f"a   {cap(who(best))} is fastest at every block size" if best else
           "a   Time per region grows with block size")
    ax = axes[0][1]
    lines(ax, one, "p", "fit", names)
    log_axes(ax, one["p"], "Seconds", "Variants in the LD block")
    fits = one.groupby(["engine", "p"])["fit"].median()
    best = fits.xs(one["p"].max(), level=1).idxmin()
    lo, hi = fits.xs(best, level=0).min(), fits.xs(best, level=0).max()
    letter(ax, f"b   {cap(who(best))} fits every block in {number(lo)} to {number(hi)} s"
           if hi < 1 else "b   The fit's time depends on the iterations a region needs")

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
                p_runs = par[(par["engine"] == name) & (par["checked"] == with_ld)]
                c_runs = cli[cli["engine"] == name]
                if not p_runs.empty:
                    P = int(p_runs["processes"].iloc[0])
                    refs.append((3600 * p_runs["fps"].median(), name, f"{name}, {P} runs at once"))
                elif not c_runs.empty:
                    secs = c_runs["whole"] if with_ld else c_runs["load"] + c_runs["fit"]
                    if secs.notna().any():
                        refs.append((3600 / secs.median(), name, f"{name}, one run at a time"))
            references(ax, refs, max(G) * 1.5)
            failed = oom[(oom["p"] == size) & (oom["masks"] == "none")]
            log_axes(ax, sorted(set(G) | set(failed["G"])), "Regions per hour", "Regions sharing the block")
            for _, f in failed.iterrows():
                ax.annotate("out of\nmemory", (f["G"], 0.97), xycoords=("data", "axes fraction"), ha="center",
                            va="top", fontsize=7.5, color=look(f["engine"])[0])
            ax.set_xlim(G[0] / 1.6, G[-1] * 1.6)
            rates = here.groupby(["engine", "G"])[y].median()
            top = rates.xs(max(G), level=1).idxmax()
            if with_ld:
                text = f"With the LD check, batches reach {rates[(top, max(G))]:,.0f} an hour"
            else:
                floor = max([r for r, _, _ in refs], default=0)
                leads = leader(-rates) == top and rates.xs(top, level=0).min() > floor
                text = (f"Without it, {who(top)} leads at every batch size" if leads else
                        "Without it, batching still raises the rate")
            letter(ax, f"{'cd'[col]}   {text}")

    handles = [plt.Line2D([], [], color=look(n)[0], marker=look(n)[1], markeredgecolor="white", label=n)
               for n in names]
    fig.legend(handles=handles, loc="lower center", ncol=math.ceil(len(handles) / math.ceil(len(handles) / 5)),
               bbox_to_anchor=(0.5, -0.06), columnspacing=1.6, handlelength=2.2)
    sns.despine(fig)
    fig.tight_layout(h_pad=2.2, w_pad=2.0)
    save(fig, out, "speed")


def bars(ax, items, unit, better, base):
    """Horizontal bars, best first, each labelled with its value and its factor against base; a bar far longer
    than the rest is cut at the axis edge and its label starts with an ellipsis."""
    items = sorted(items, key=lambda i: i[1], reverse=better == "higher")
    values = [v for _, v in items]
    rest = sorted(values)[-2] if len(values) > 1 else values[0]
    edge = max(values) if max(values) <= 20 * rest else 1.6 * rest
    ref = dict(items).get(base)
    for i, (name, v) in enumerate(items):
        ax.barh(i, min(v, edge), height=0.6, color=look(name)[0], edgecolor="white", linewidth=1.0)
        text = (f"{v:,.0f}" if v >= 10 else f"{v:.2g}") + f" {unit}"
        if ref and name != base:
            factor = v / ref if better == "higher" else ref / v
            shown = factor if factor >= 1 else 1 / factor
            shown = f"{shown:,.0f}" if shown >= 10 else f"{shown:.1f}"
            text += f"   {shown}× {'faster' if factor >= 1 else 'slower'}"
        ax.annotate(("… " if v > edge else "") + text, (min(v, edge), i), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(items)), [n for n, _ in items])
    ax.invert_yaxis()
    ax.set_xlim(0, edge * 1.45)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.tick_params(axis="y", length=0, labelsize=9.5, labelcolor=INK)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,g}"))


def headline(df, out, size, batch_size):
    """Two numbers per engine: seconds for one region, and regions per hour when many share a block."""
    one = one_region(df).dropna(subset=["whole"])
    sizes = [p for p in sorted(one["p"].unique(), reverse=True) if one[one["p"] == p]["engine"].nunique() > 1]
    if not sizes:
        return
    size = size if size in sizes else sizes[0]
    at = one[one["p"] == size].groupby("engine")["whole"].median()
    rates = {}
    # a batch of one is one region, the first, which converges sooner than most; R's runs at once cover 16
    batched = df[(df["mode"] == "batch") & (df["masks"] == "none") & (df["p"] == batch_size) & (df["G"] >= 8)]
    par = df[(df["mode"] == "parallel") & (df["p"] == batch_size)]
    for checked, column in ((True, "fps"), (False, "fit_fps")):
        rate = {}
        for name, part in batched.assign(fit_fps=batched["G"] / batched["fit"]).groupby("engine"):
            best = part.groupby("G")[column].median()
            rate[f"{name}, batches of {int(best.idxmax()):,}"] = (name, 3600 * best.max())
        for (name, P), part in par[par["checked"] == checked].groupby(["engine", "processes"]):  # noqa
            rate[f"{name}, {int(P)} runs at once"] = (name, 3600 * part["fps"].median())
        rates[checked] = rate
    panels = [r for r in (rates[True], rates[False]) if r]
    heights = [0.42 * len(at) + 0.9] + [0.42 * len(r) + 0.9 for r in panels]
    fig, axes = plt.subplots(len(heights), 1, figsize=(8.4, sum(heights) + 0.3), squeeze=False,
                             gridspec_kw={"height_ratios": heights})
    ax = axes[0][0]
    r_fast = min((n for n in at.index if n.startswith("R")), key=at.get, default=None)
    bars(ax, list(at.items()), "s", "lower", r_fast)
    ax.set_xlabel("Seconds, median of runs")
    best = at.idxmin()
    letter(ax, f"a   {cap(who(best))} fits a {size:,}-variant region in {number(at[best])} s")
    for i, (checked, rate) in enumerate((k, v) for k, v in rates.items() if v):
        bx = axes[i + 1][0]
        for label, (name, _) in rate.items():
            ENGINES.setdefault(label, look(name))
        named = {label: v for label, (_, v) in rate.items()}
        r_best = max((label for label in named if label.startswith("R")), key=named.get, default=None)
        bars(bx, list(named.items()), "per hour", "higher", r_best)
        bx.set_xlabel("Regions per hour, median of runs")
        top = max(named, key=named.get)
        factor = f"{named[top] / named[r_best]:,.0f}×" if r_best else None
        if checked:
            text = (f"On a shared {batch_size:,}-variant block, {who(rate[top][0])} reaches {factor} R's best rate"
                    if factor else f"Regions per hour on a shared {batch_size:,}-variant block")
        else:
            text = f"Without the LD check, the lead is still {factor}" if factor else "Without the LD check"
        letter(bx, f"{'bc'[i]}   {text}")
    sns.despine(fig, left=True)
    fig.tight_layout(h_pad=1.5)
    save(fig, out, "headline")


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
    ax.set(xlabel=f"Seconds for one {size:,}-variant region (median)", ylabel="")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, left.max() * 1.32)
    ax.legend(loc="center right", fontsize=8.5, handlelength=1.2)
    share = (med["ld_check"] / med.sum(axis=1)).dropna()
    letter(ax, "a   The LD check takes most of each run" if (share > 0.5).all() else "a   Time by step")

    for name in order(one["engine"]):
        part = one[one["engine"] == name].groupby("p")["peak"].max()
        color, mark = look(name)
        bx.plot(part.index, part.values, color=color, marker=mark, markeredgecolor="white", markeredgewidth=0.6,
                label=name)
    log_axes(bx, one["p"], "Peak memory (GiB)", "Variants in the LD block")
    top = one[one["p"] == one["p"].max()]["peak"].max()
    letter(bx, f"b   Every engine needs under {math.ceil(top)} GiB")
    handles, labels = bx.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=math.ceil(len(handles) / math.ceil(len(handles) / 5)),
               bbox_to_anchor=(0.5, -0.1), columnspacing=1.6)
    sns.despine(fig, left=False)
    sns.despine(ax=ax, left=True)
    fig.tight_layout(w_pad=2.5)
    save(fig, out, "breakdown")


COMPARISONS = [  # file-name prefix, row of the figure
    ("sim-refblas", "Simulated regions, susieR 0.12.35, reference BLAS"),
    ("sim-openblas", "Simulated regions, susieR 0.12.35, OpenBLAS"),
    ("sim-susier0142", "Simulated regions, susieR 0.14.2"),
    ("batch", "Masked columns fitted in batches"),
]
FLOOR = 1e-16


def validation_rows(folder, gpu):
    """Each fit's largest PIP difference in the comparison files of folder; cuda files are the GPU named gpu's."""
    recs = []
    for path in sorted(Path(folder).glob("*.jsonl")):
        stem = path.stem
        if "run-as" in stem or "approx" in stem or ("cpu" not in stem and "cuda" not in stem):
            continue
        row = next((label for prefix, label in COMPARISONS if stem.startswith(prefix)), None)
        if row is None or not path.read_text().strip():
            continue
        precision = "float32" if "float32" in stem else "float64"
        device = "susie-torch, CPU" if "-cpu-" in stem else f"susie-torch, {gpu}"
        for line in path.read_text().splitlines():
            d = json.loads(line).get("max_dpip") if line.strip() else None
            if d is not None:
                recs.append({"comparison": row, "precision": precision, "device": device, "dpip": max(d, FLOOR)})
    return recs


def accuracy(sources, out):
    df = pd.DataFrame([r for folder, gpu in sources for r in validation_rows(folder, gpu)])
    if df.empty:
        return
    rows = [label for _, label in COMPARISONS]
    devices = [d for d in ENGINES if d in set(df["device"])]
    palette = {d: look(d)[0] for d in devices}
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.0 + 0.25 * len(devices)), sharey=True)
    for ax, precision, tag in zip(axes, ("float64", "float32"), "ab"):
        sns.stripplot(data=df[df["precision"] == precision], x="dpip", y="comparison", hue="device", order=rows,
                      hue_order=devices, palette=palette, dodge=True, jitter=0.28, size=2.6, alpha=0.6,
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
        d = df.loc[df["precision"] == precision, "dpip"]
        over = int((d > 1e-6).sum())
        letter(ax, f"{tag}   Every {precision} fit is within {ceil_1sf(d.max())}" if not over else
               f"{tag}   {over} of {len(d):,} {precision} fits exceed 1e-6")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].get_legend().remove()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.6, -0.1), ncol=len(devices), markerscale=2.2,
               handletextpad=0.2)
    sns.despine(fig, left=True)
    fig.tight_layout(w_pad=1.5)
    save(fig, out, "accuracy")


PEAKS = {"H200": [(67, "FP64 tensor-core peak"), (34, "FP64 peak")]}


def kernel_rows(paths):
    out = []
    for path in paths:
        for line in Path(path).read_text().splitlines():
            r = json.loads(line) if line.strip() else {}
            if r.get("kind") == "kernel":
                out.append({"engine": series({"mode": "batch", "device": r["device"]}), "p": r["p"],
                            "eigh": r["eigh_seconds"], "tflops": r["gemm_tflops"]})
    return pd.DataFrame(out)


def kernels(df, out):
    """eigh alone and the device's float64 matrix-product rate, against its peak where it is published."""
    if df.empty:
        return
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.2, 3.8))
    names = order(df["engine"])
    lines(ax, df, "p", "eigh", names)
    log_axes(ax, df["p"], "Seconds", "Variants in the LD block")
    eigh = df.groupby(["engine", "p"])["eigh"].median()
    fastest = eigh.xs(df["p"].max(), level=1).idxmin()
    letter(ax, f"a   Eigendecomposition takes {number(eigh[(fastest, df['p'].max())])} s at {df['p'].max():,} variants")
    lines(bx, df, "p", "tflops", names)
    log_axes(bx, df["p"], "TFLOP/s", "Rows of the matrix")
    bx.set_yscale("linear")
    bx.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(10))
    bx.set_ylim(0, max(75, df["tflops"].max() * 1.1))
    for name in names:
        for key, peaks in PEAKS.items():
            if key in name:
                for value, text in peaks:
                    bx.axhline(value, color=look(name)[0], linewidth=0.9, alpha=0.7)
                    bx.annotate(f"{text}, {value} TFLOP/s", (df["p"].min(), value), xytext=(2, 2),
                                textcoords="offset points", fontsize=8.5, color=INK2)
    rated = [(n, k) for n in names for k in PEAKS if k in n]
    if rated:
        name, key = rated[0]
        pct = 100 * df[(df["engine"] == name) & (df["p"] == df["p"].max())]["tflops"].median() / PEAKS[key][0][0]
        letter(bx, f"b   Matrix products reach {pct:.0f}% of the {key}'s float64 peak")
    else:
        letter(bx, "b   Float64 matrix-product rate")
    handles = [plt.Line2D([], [], color=look(n)[0], marker=look(n)[1], markeredgecolor="white", label=n)
               for n in names]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, -0.08))
    sns.despine(fig)
    fig.tight_layout(w_pad=2.5)
    save(fig, out, "kernels")


def out_of_memory(paths):
    rows = []
    for path in paths:
        for line in Path(path).read_text().splitlines():
            r = json.loads(line) if line.strip() else {}
            if r.get("kind") == "out_of_memory":
                rows.append({"engine": series(r), "p": r["p"], "G": r["G"], "masks": r["masks"]})
    return pd.DataFrame(rows, columns=["engine", "p", "G", "masks"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="*", help="benchmark JSON-lines files (default: bench/results/*.jsonl)")
    ap.add_argument("--validation", default=str(ROOT / "validation" / "results"))
    ap.add_argument("--validation-gpu", default="RTX 4070 Laptop", help="the GPU the --validation results came from")
    ap.add_argument("--h200-validation", default=str(ROOT / "validation" / "results" / "h200"),
                    help="a folder of comparison results from the H200 job")
    ap.add_argument("--out", default=str(ROOT / "bench" / "figures"))
    ap.add_argument("--size", type=int, default=16000, help="block size of the one-region headline")
    ap.add_argument("--batch-size", type=int, default=12000, help="block size of the batch panels and breakdown")
    ap.add_argument("--format", choices=["svg", "png", "pdf"], default="svg")
    args = ap.parse_args()
    FORMAT[0] = args.format
    style()
    files = [f for f in (args.results or sorted(glob.glob(str(ROOT / "bench" / "results" / "*.jsonl"))))
             if not Path(f).name.startswith("ld-schur")]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = frame(load_rows(files))
    headline(df, out, args.size, args.batch_size)
    speed(df, out, args.batch_size, out_of_memory(files))
    breakdown(df, out, args.batch_size)
    kernels(kernel_rows(files), out)
    sources = [(args.validation, args.validation_gpu)]
    if args.h200_validation and Path(args.h200_validation).is_dir():
        sources.append((args.h200_validation, "H200"))
    accuracy(sources, out)
    print("\n".join(str(p) for p in sorted(out.glob(f"*.{args.format}"))))


if __name__ == "__main__":
    main()
