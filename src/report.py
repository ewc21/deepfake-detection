"""Tables and figures from the sweep results (Phase 3 robustness, Phase 5 generalization).

    python -m src.report                         # reads <runs-root>/baseline_*/<run>/eval/sweep_*.csv
    python -m src.report --runs-root /mnt/group/outputs

Uses the newest run per (experiment, seed) and reports mean ± sample std over seeds.

Writes (small files, committed):
  <out>/robustness/robustness_runs.csv      every run x condition row
  <out>/robustness/robustness_summary.csv   mean/std per experiment x corruption x severity
  <out>/robustness/robustness.md            AUROC and accuracy tables per corruption
  <out>/robustness/robustness_auroc.png     metric vs. severity, one panel per corruption
  <out>/robustness/robustness_accuracy.png
  <out>/generalization/generalization_runs.csv, generalization_summary.csv, generalization.md
<out> defaults to --runs-root.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

from .metrics import mean_std
from .paths import PROJECT_ROOT
from .config import load_eval_suites as load_suites  # no torch import: runs on any machine

TASK_ORDER = ["faceswap", "text2img", "combined", "inpainting"]
# Validated categorical palette (dataviz reference, slots 1-3; all-pairs CVD checks pass on the
# light surface). Color = task; line style + marker = variant (secondary encoding).
TASK_COLORS = {"faceswap": "#2a78d6", "text2img": "#eb6834", "combined": "#1baf7a"}
VARIANT_STYLE = {False: dict(ls="-", marker="o"), True: dict(ls="--", marker="s")}
INK, INK_2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
METRICS = ("auroc", "accuracy", "f1")


def collect(runs_root: Path, suite: str) -> pd.DataFrame:
    frames = [pd.read_csv(f) for f in sorted(runs_root.glob(f"baseline_*/*/eval/sweep_{suite}.csv"))]
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    # newest run per (experiment, seed): run folder names start with a timestamp
    newest = df.groupby(["experiment", "seed"])["run"].transform("max")
    return df[df["run"] == newest].reset_index(drop=True)


def variant(harmonized: bool) -> str:
    return "harmonized" if harmonized else "plain"


def _order(df: pd.DataFrame, task_col: str) -> pd.DataFrame:
    rank = {t: i for i, t in enumerate(TASK_ORDER)}
    return df.assign(_t=df[task_col].map(lambda t: rank.get(t, 99))).sort_values(
        ["_t", "harmonized"]).drop(columns="_t")


def summarise(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(keys, dropna=False, sort=False):
        row = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        row["n_seeds"] = int(g["seed"].nunique())
        for m in METRICS:
            s = mean_std(g[m].tolist())
            row[f"{m}_mean"], row[f"{m}_std"] = s["mean"], s["std"]
        rows.append(row)
    return pd.DataFrame(rows)


def fmt(mean: float, std: float) -> str:
    return f"{mean:.4f} ± {std:.4f}"


# ----------------------------------------------------------------------------- robustness
def robustness(df: pd.DataFrame, out: Path, suites: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "robustness_runs.csv", index=False)
    summ = summarise(df, ["experiment", "train_task", "harmonized", "corruption", "value"])
    summ = _order(summ, "train_task")
    summ.to_csv(out / "robustness_summary.csv", index=False)

    corr = suites["robustness"]["corruptions"]
    lines = ["# Robustness (Phase 3)", "",
             "Each model on its own task's test split. Mean ± std over seeds; threshold 0.5 for accuracy.", ""]
    for metric in ("auroc", "accuracy"):
        lines += [f"## {metric.upper() if metric == 'auroc' else 'Accuracy'}", ""]
        for name, c in corr.items():
            vals = c["values"]
            lines += [f"### {c['label']}", "",
                      "| model | clean | " + " | ".join(str(v) for v in vals) + " |",
                      "|---|---|" + "---|" * len(vals)]
            for (exp, task, harm), g in summ.groupby(["experiment", "train_task", "harmonized"], sort=False):
                clean = g[g["corruption"] == "clean"]
                cells = [fmt(clean[f"{metric}_mean"].iloc[0], clean[f"{metric}_std"].iloc[0]) if len(clean) else "–"]
                for v in vals:
                    r = g[(g["corruption"] == name) & (g["value"].astype(float) == float(v))]
                    cells.append(fmt(r[f"{metric}_mean"].iloc[0], r[f"{metric}_std"].iloc[0]) if len(r) else "–")
                lines.append(f"| {task} {variant(harm)} | " + " | ".join(cells) + " |")
            lines.append("")
    (out / "robustness.md").write_text("\n".join(lines), encoding="utf-8")
    for metric in ("auroc", "accuracy"):
        plot_robustness(summ, corr, metric, out / f"robustness_{metric}.png")


def plot_robustness(summ: pd.DataFrame, corr: dict, metric: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(corr)
    ncols = 3
    nrows = (len(names) + ncols - 1) // ncols
    # Shared y-axis so the size of a drop can be compared across corruptions at a glance.
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.4 * ncols, 3.4 * nrows), squeeze=False, sharey=True)
    fig.patch.set_facecolor(SURFACE)
    for ax, name in zip(axes.flat, names):
        c = corr[name]
        ax.set_facecolor(SURFACE)
        for (exp, task, harm), g in summ.groupby(["experiment", "train_task", "harmonized"], sort=False):
            clean = g[g["corruption"] == "clean"]
            pts = g[g["corruption"] == name][["value", f"{metric}_mean", f"{metric}_std"]].copy()
            if len(clean):
                pts.loc[len(pts)] = [c["identity"], clean[f"{metric}_mean"].iloc[0], clean[f"{metric}_std"].iloc[0]]
            pts["value"] = pts["value"].astype(float)
            pts = pts.sort_values("value")
            if pts.empty:
                continue
            color = TASK_COLORS.get(task, INK_2)
            st = VARIANT_STYLE[bool(harm)]
            ax.plot(pts["value"], pts[f"{metric}_mean"], color=color, lw=2, ls=st["ls"], marker=st["marker"],
                    ms=6, markeredgecolor=SURFACE, markeredgewidth=1.5, label=f"{task} ({variant(harm)})", zorder=3)
            ax.fill_between(pts["value"], pts[f"{metric}_mean"] - pts[f"{metric}_std"],
                            pts[f"{metric}_mean"] + pts[f"{metric}_std"], color=color, alpha=0.12, lw=0)
        # Severity increases to the right: reverse axes whose parameter shrinks with severity.
        if name != "brightness" and float(c["identity"]) > max(float(v) for v in c["values"]):
            ax.invert_xaxis()
        ax.axvline(float(c["identity"]), color=AXIS, lw=1, ls=":", zorder=1)
        ax.set_title(c["label"], color=INK, fontsize=10, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        ax.tick_params(colors=MUTED, labelcolor=INK_2, labelsize=8)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
    for ax in list(axes.flat)[len(names):]:
        ax.set_visible(False)

    # One y-range for all panels (sharey), wide enough for EVERY curve incl. its std band —
    # set once after plotting so no panel's worst drop is clipped.
    plotted = summ[summ["corruption"].isin(["clean", *names])]
    lowest = float((plotted[f"{metric}_mean"] - plotted[f"{metric}_std"]).min())
    bottom = max(0.0, (int(lowest * 20) / 20) - 0.03)  # round down to 0.05, plus margin
    axes.flat[0].set_ylim(bottom, 1.01)
    if bottom < 0.5:  # balanced classes: 0.5 = chance for both AUROC and accuracy
        for ax in list(axes.flat)[:len(names)]:
            ax.axhline(0.5, color=MUTED, lw=1, ls="--", zorder=1)
        axes.flat[0].text(axes.flat[0].get_xlim()[0], 0.5, " chance", va="bottom", ha="left",
                          color=MUTED, fontsize=7)

    title = "AUROC" if metric == "auroc" else "Accuracy @0.5"
    fig.suptitle(f"{title} under test-time corruptions (dotted line = clean; band = ±1 std over seeds)",
                 x=0.01, y=0.995, ha="left", color=INK, fontsize=11)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", ncol=min(len(labels), 6), frameon=False, fontsize=8,
               labelcolor=INK_2, bbox_to_anchor=(0.005, 0.955))  # own row below the title: no overlap
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


# ----------------------------------------------------------------------------- generalization
def generalization(df: pd.DataFrame, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "generalization_runs.csv", index=False)
    summ = summarise(df, ["experiment", "train_task", "harmonized", "eval_task"])
    extra = [c for c in df.columns if c.startswith(("recall_", "auroc_")) or c == "specificity"]
    for c in extra:  # per-fake-type means (e.g. combined test split broken down by type)
        summ[f"{c}_mean"] = summ.apply(lambda r: df[(df["experiment"] == r["experiment"]) &
                                                    (df["eval_task"] == r["eval_task"])][c].mean(), axis=1)
    summ = _order(summ, "train_task")
    summ.to_csv(out / "generalization_summary.csv", index=False)

    eval_tasks = [t for t in TASK_ORDER if t in set(df["eval_task"])]
    lines = ["# Cross-task generalization (Phase 5)", "",
             "Rows: trained model. Columns: clean TEST split of each task (same real test images; "
             "fakes of that task's type). Diagonal = in-distribution. Mean ± std over seeds.", ""]
    for metric, title in (("auroc", "AUROC"), ("accuracy", "Accuracy @0.5")):
        lines += [f"## {title}", "", "| trained on | " + " | ".join(eval_tasks) + " |",
                  "|---|" + "---|" * len(eval_tasks)]
        for (exp, task, harm), g in summ.groupby(["experiment", "train_task", "harmonized"], sort=False):
            cells = []
            for t in eval_tasks:
                r = g[g["eval_task"] == t]
                cell = fmt(r[f"{metric}_mean"].iloc[0], r[f"{metric}_std"].iloc[0]) if len(r) else "–"
                cells.append(f"**{cell}**" if t == task else cell)
            lines.append(f"| {task} {variant(harm)} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["Accuracy on another task's split mixes real-image specificity with fake recall; "
              "AUROC is the threshold-free comparison.", ""]
    (out / "generalization.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", default=os.environ.get("DFF_OUTPUT_ROOT", "outputs"))
    ap.add_argument("--out", default=None, help="Output folder (default: --runs-root)")
    ap.add_argument("--suites-file", default=None, help="Default: configs/eval_suites.yaml")
    args = ap.parse_args(argv)
    runs_root = Path(args.runs_root)
    runs_root = runs_root if runs_root.is_absolute() else PROJECT_ROOT / runs_root
    out = Path(args.out) if args.out else runs_root
    suites = load_suites(Path(args.suites_file) if args.suites_file else None)
    wrote = False
    rob = collect(runs_root, "robustness")
    if not rob.empty:
        robustness(rob, out / "robustness", suites)
        print(f"robustness: {rob['experiment'].nunique()} experiments, {rob['run'].nunique()} runs, "
              f"{len(rob)} rows -> {out / 'robustness'}")
        wrote = True
    gen = collect(runs_root, "generalization")
    if not gen.empty:
        generalization(gen, out / "generalization")
        print(f"generalization: {gen['run'].nunique()} runs -> {out / 'generalization'}")
        print((out / "generalization" / "generalization.md").read_text(encoding="utf-8"))
        wrote = True
    if not wrote:
        print(f"No sweep results under {runs_root}. Run: python -m src.sweep --suite robustness")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
