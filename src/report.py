"""Tables and figures from the sweep results (Phase 3 robustness, Phase 4 augmentation,
Phase 5 generalization).

    python -m src.report                         # reads <runs-root>/{baseline,augment}_*/<run>/eval/sweep_*.csv
    python -m src.report --runs-root /mnt/group/outputs

Uses the newest run per (experiment, seed) and reports mean ± sample std over seeds.
A model = task x preprocessing (plain | harmonized) x training (baseline | augmented).

Writes (small files, committed):
  <out>/robustness/robustness_runs.csv, robustness_summary.csv
  <out>/robustness/robustness.md                   AUROC/accuracy tables per corruption, all models
  <out>/robustness/robustness_{auroc,accuracy}.png Phase 3 figure: BASELINE models only
  <out>/augmentation/augmentation.md               Phase 4: clean vs. corrupted, baseline vs. augmented
  <out>/augmentation/augmentation_summary.csv
  <out>/augmentation/augmentation_{auroc,accuracy}.png  per-task curves, all 4 variants
  <out>/augmentation/augmentation_tradeoff.png     clean AUROC vs. mean corrupted AUROC (arrows: baseline -> aug)
  <out>/generalization/generalization_runs.csv, generalization_summary.csv, generalization.md
(augmentation/ only when augmented runs exist). <out> defaults to --runs-root.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

from .config import load_eval_suites as load_suites  # no torch import: runs on any machine
from .metrics import mean_std
from .paths import PROJECT_ROOT

TASK_ORDER = ["faceswap", "text2img", "combined", "inpainting"]
EXPERIMENT_GLOBS = ("baseline_*", "augment_*")
MODEL_KEYS = ["experiment", "train_task", "harmonized", "augmented"]
# Validated categorical palette (dataviz reference, slots 1-3; all-pairs CVD checks pass on the
# light surface; a 4th slot would not). Identity is never color alone: line style + marker too.
TASK_COLORS = {"faceswap": "#2a78d6", "text2img": "#eb6834", "combined": "#1baf7a"}
PREP_COLORS = {False: "#2a78d6", True: "#eb6834"}            # Phase 4 figures: plain / harmonized
HARM_STYLE = {False: dict(ls="-", marker="o"), True: dict(ls="--", marker="s")}   # Phase 3 figure
AUG_STYLE = {False: dict(ls="-", marker="o", filled=True), True: dict(ls="--", marker="^", filled=False)}
TASK_MARKER = {False: "o", True: "s"}                          # trade-off plot: plain / harmonized
INK, INK_2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
METRICS = ("auroc", "accuracy", "f1")


# ----------------------------------------------------------------------------- helpers
def collect(runs_root: Path, suite: str) -> pd.DataFrame:
    files = sorted(f for g in EXPERIMENT_GLOBS for f in runs_root.glob(f"{g}/*/eval/sweep_{suite}.csv"))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if "augmented" not in df.columns:  # sweeps written before Phase 4 had no such column
        df["augmented"] = False
    df["augmented"] = df["augmented"].fillna(False).astype(bool)
    df["harmonized"] = df["harmonized"].astype(bool)
    # newest run per (experiment, seed): run folder names start with a timestamp
    newest = df.groupby(["experiment", "seed"])["run"].transform("max")
    return df[df["run"] == newest].reset_index(drop=True)


def variant(harmonized: bool, augmented: bool = False) -> str:
    return ("harmonized" if harmonized else "plain") + (" + aug" if augmented else "")


def _order(df: pd.DataFrame, task_col: str) -> pd.DataFrame:
    rank = {t: i for i, t in enumerate(TASK_ORDER)}
    return df.assign(_t=df[task_col].map(lambda t: rank.get(t, 99))).sort_values(
        ["_t", "augmented", "harmonized"], kind="stable").drop(columns="_t").reset_index(drop=True)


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


def _style_axis(ax, title: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    ax.tick_params(colors=MUTED, labelcolor=INK_2, labelsize=8)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)


def _curve(g: pd.DataFrame, name: str, c: dict, metric: str) -> pd.DataFrame:
    """Points of one model for one corruption, with the clean result at the identity value."""
    clean = g[g["corruption"] == "clean"]
    pts = g[g["corruption"] == name][["value", f"{metric}_mean", f"{metric}_std"]].copy()
    if len(clean):
        pts.loc[len(pts)] = [c["identity"], clean[f"{metric}_mean"].iloc[0], clean[f"{metric}_std"].iloc[0]]
    pts["value"] = pts["value"].astype(float)
    return pts.sort_values("value")


def _finish_corruption_axis(ax, name: str, c: dict) -> None:
    # Severity increases to the right: reverse axes whose parameter shrinks with severity.
    if name != "brightness" and float(c["identity"]) > max(float(v) for v in c["values"]):
        ax.invert_xaxis()
    ax.axvline(float(c["identity"]), color=AXIS, lw=1, ls=":", zorder=1)


def _shared_ylim(axes, summ: pd.DataFrame, metric: str, names: list[str]) -> None:
    """One y-range for all panels, wide enough for every curve incl. its std band (set once,
    after plotting, so nothing is clipped), plus a chance line at 0.5 when it is in range."""
    plotted = summ[summ["corruption"].isin(["clean", *names])]
    lowest = float((plotted[f"{metric}_mean"] - plotted[f"{metric}_std"]).min())
    bottom = max(0.0, (int(lowest * 20) / 20) - 0.03)
    visible = [ax for ax in axes if ax.get_visible()]
    visible[0].set_ylim(bottom, 1.01)
    if bottom < 0.5:  # balanced classes: 0.5 = chance for both AUROC and accuracy
        for ax in visible:
            ax.axhline(0.5, color=MUTED, lw=1, ls="--", zorder=1)
        visible[0].text(visible[0].get_xlim()[0], 0.5, " chance", va="bottom", ha="left", color=MUTED, fontsize=7)


def _title_and_legend(fig, title: str, handles, labels, top: float) -> None:
    fig.suptitle(title, x=0.01, y=0.995, ha="left", color=INK, fontsize=11)
    # handlelength: long enough that dashed vs. solid line samples are distinguishable
    fig.legend(handles, labels, loc="upper left", ncol=min(len(labels), 6), frameon=False, fontsize=8,
               labelcolor=INK_2, bbox_to_anchor=(0.005, top), handlelength=4.5)  # own row below the title


# ----------------------------------------------------------------------------- robustness
def robustness(df: pd.DataFrame, out: Path, suites: dict) -> pd.DataFrame:
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "robustness_runs.csv", index=False)
    summ = _order(summarise(df, [*MODEL_KEYS, "corruption", "value"]), "train_task")
    summ.to_csv(out / "robustness_summary.csv", index=False)

    corr = suites["robustness"]["corruptions"]
    lines = ["# Robustness (Phase 3 / Phase 4)", "",
             "Each model on its own task's test split. Mean ± std over seeds; threshold 0.5 for accuracy.", ""]
    for metric in ("auroc", "accuracy"):
        lines += [f"## {'AUROC' if metric == 'auroc' else 'Accuracy'}", ""]
        for name, c in corr.items():
            vals = c["values"]
            lines += [f"### {c['label']}", "",
                      "| model | clean | " + " | ".join(str(v) for v in vals) + " |",
                      "|---|---|" + "---|" * len(vals)]
            for (exp, task, harm, aug), g in summ.groupby(MODEL_KEYS, sort=False):
                clean = g[g["corruption"] == "clean"]
                cells = [fmt(clean[f"{metric}_mean"].iloc[0], clean[f"{metric}_std"].iloc[0]) if len(clean) else "–"]
                for v in vals:
                    r = g[(g["corruption"] == name) & (g["value"].astype(float) == float(v))]
                    cells.append(fmt(r[f"{metric}_mean"].iloc[0], r[f"{metric}_std"].iloc[0]) if len(r) else "–")
                lines.append(f"| {task} {variant(harm, aug)} | " + " | ".join(cells) + " |")
            lines.append("")
    (out / "robustness.md").write_text("\n".join(lines), encoding="utf-8")
    base = summ[~summ["augmented"]]
    if not base.empty:  # the Phase 3 figure stays baseline-only
        for metric in ("auroc", "accuracy"):
            plot_robustness(base, corr, metric, out / f"robustness_{metric}.png")
    return summ


def plot_robustness(summ: pd.DataFrame, corr: dict, metric: str, path: Path) -> None:
    """Phase 3: all baseline models, one panel per corruption. Color = task, style = plain/harmonized."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(corr)
    ncols = 3
    nrows = (len(names) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.4 * ncols, 3.4 * nrows), squeeze=False, sharey=True)
    fig.patch.set_facecolor(SURFACE)
    for ax, name in zip(axes.flat, names):
        c = corr[name]
        for (exp, task, harm, aug), g in summ.groupby(MODEL_KEYS, sort=False):
            pts = _curve(g, name, c, metric)
            if pts.empty:
                continue
            color, st = TASK_COLORS.get(task, INK_2), HARM_STYLE[bool(harm)]
            ax.plot(pts["value"], pts[f"{metric}_mean"], color=color, lw=2, ls=st["ls"], marker=st["marker"],
                    ms=6, markeredgecolor=SURFACE, markeredgewidth=1.5, label=f"{task} ({variant(harm)})", zorder=3)
            ax.fill_between(pts["value"], pts[f"{metric}_mean"] - pts[f"{metric}_std"],
                            pts[f"{metric}_mean"] + pts[f"{metric}_std"], color=color, alpha=0.12, lw=0)
        _finish_corruption_axis(ax, name, c)
        _style_axis(ax, c["label"])
    for ax in list(axes.flat)[len(names):]:
        ax.set_visible(False)
    _shared_ylim(list(axes.flat), summ, metric, names)
    title = "AUROC" if metric == "auroc" else "Accuracy @0.5"
    _title_and_legend(fig, f"{title} under test-time corruptions (dotted line = clean; band = ±1 std over seeds)",
                      *axes.flat[0].get_legend_handles_labels(), top=0.955)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


# ----------------------------------------------------------------------------- augmentation (Phase 4)
def augmentation(summ: pd.DataFrame, out: Path, suites: dict) -> None:
    """Baseline vs. augmented: clean performance and mean/worst performance under corruptions."""
    out.mkdir(parents=True, exist_ok=True)
    corr = suites["robustness"]["corruptions"]
    rows = []
    for (exp, task, harm, aug), g in summ.groupby(MODEL_KEYS, sort=False):
        clean = g[g["corruption"] == "clean"]
        cor = g[g["corruption"] != "clean"]
        if clean.empty or cor.empty:
            continue
        row = {"experiment": exp, "train_task": task, "harmonized": harm, "augmented": aug,
               "variant": variant(harm, aug), "n_conditions": len(cor)}
        for m in ("auroc", "accuracy"):
            row[f"clean_{m}"] = float(clean[f"{m}_mean"].iloc[0])
            row[f"mean_corrupted_{m}"] = float(cor[f"{m}_mean"].mean())
            row[f"worst_{m}"] = float(cor[f"{m}_mean"].min())
            for name in corr:  # per-corruption mean over its 5 severities
                row[f"{name}_{m}"] = float(cor.loc[cor["corruption"] == name, f"{m}_mean"].mean())
        rows.append(row)
    table = _order(pd.DataFrame(rows), "train_task")
    table.to_csv(out / "augmentation_summary.csv", index=False)

    lines = ["# Augmentation training (Phase 4)", "",
             "Each model on its own task's test split; corrupted = mean over the 30 corrupted conditions",
             "(6 corruptions × 5 severities; training only saw mild-moderate strengths, ≈ levels 1-3).",
             "Values are means over seeds. Δ = augmented − baseline (same task and preprocessing).", ""]
    for m, title in (("auroc", "AUROC"), ("accuracy", "Accuracy @0.5")):
        lines += [f"## {title}", "",
                  "| task | preprocessing | clean base | clean aug | Δ clean | corrupted base | corrupted aug "
                  "| Δ corrupted | worst base | worst aug |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for (task, harm), g in table.groupby(["train_task", "harmonized"], sort=False):
            b, a = g[~g["augmented"]], g[g["augmented"]]
            if b.empty or a.empty:
                continue
            b, a = b.iloc[0], a.iloc[0]
            lines.append(
                f"| {task} | {variant(harm)} | {b[f'clean_{m}']:.4f} | {a[f'clean_{m}']:.4f} | "
                f"{a[f'clean_{m}'] - b[f'clean_{m}']:+.4f} | {b[f'mean_corrupted_{m}']:.4f} | "
                f"{a[f'mean_corrupted_{m}']:.4f} | {a[f'mean_corrupted_{m}'] - b[f'mean_corrupted_{m}']:+.4f} | "
                f"{b[f'worst_{m}']:.4f} | {a[f'worst_{m}']:.4f} |")
        lines.append("")
        lines += [f"### {title}: per-corruption mean (base → aug)", "",
                  "| task | preprocessing | " + " | ".join(corr) + " |", "|---|---|" + "---|" * len(corr)]
        for (task, harm), g in table.groupby(["train_task", "harmonized"], sort=False):
            b, a = g[~g["augmented"]], g[g["augmented"]]
            if b.empty or a.empty:
                continue
            cells = [f"{b.iloc[0][f'{n}_{m}']:.3f} → {a.iloc[0][f'{n}_{m}']:.3f}" for n in corr]
            lines.append(f"| {task} | {variant(harm)} | " + " | ".join(cells) + " |")
        lines.append("")
    (out / "augmentation.md").write_text("\n".join(lines), encoding="utf-8")
    for metric in ("auroc", "accuracy"):
        plot_augmentation_curves(summ, corr, metric, out / f"augmentation_{metric}.png")
    plot_tradeoff(table, out / "augmentation_tradeoff.png")


def plot_augmentation_curves(summ: pd.DataFrame, corr: dict, metric: str, path: Path) -> None:
    """Rows = tasks, columns = corruptions. Color = preprocessing, solid/filled = baseline,
    dashed/hollow triangle = augmented."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(corr)
    tasks = [t for t in TASK_ORDER if t in set(summ["train_task"])]
    fig, axes = plt.subplots(len(tasks), len(names), figsize=(3.3 * len(names), 2.9 * len(tasks)),
                             squeeze=False, sharey=True)
    fig.patch.set_facecolor(SURFACE)
    for ti, task in enumerate(tasks):
        for ci, name in enumerate(names):
            ax, c = axes[ti, ci], corr[name]
            for (exp, t, harm, aug), g in summ[summ["train_task"] == task].groupby(MODEL_KEYS, sort=False):
                pts = _curve(g, name, c, metric)
                if pts.empty:
                    continue
                color, st = PREP_COLORS[bool(harm)], AUG_STYLE[bool(aug)]
                ax.plot(pts["value"], pts[f"{metric}_mean"], color=color, lw=1.8, ls=st["ls"], marker=st["marker"],
                        ms=5, markerfacecolor=color if st["filled"] else SURFACE,
                        markeredgecolor=SURFACE if st["filled"] else color, markeredgewidth=1.3,
                        label=variant(harm, aug), zorder=3)
                ax.fill_between(pts["value"], pts[f"{metric}_mean"] - pts[f"{metric}_std"],
                                pts[f"{metric}_mean"] + pts[f"{metric}_std"], color=color, alpha=0.10, lw=0)
            _finish_corruption_axis(ax, name, c)
            _style_axis(ax, f"{task} · {c['label']}" if ci == 0 else c["label"])
            ax.title.set_fontsize(8.5)
    _shared_ylim(list(axes.flat), summ, metric, names)
    handles, labels = {}, []
    for ax in axes.flat:  # unique legend entries across panels
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in handles:
                handles[lab] = h
                labels.append(lab)
    order = [lab for lab in ("plain", "harmonized", "plain + aug", "harmonized + aug") if lab in handles]
    title = "AUROC" if metric == "auroc" else "Accuracy @0.5"
    _title_and_legend(fig, f"{title}: baseline vs. augmentation-trained models, per task "
                           f"(dotted line = clean; band = ±1 std over seeds)",
                      [handles[lab] for lab in order], order, top=0.965)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=180, facecolor=SURFACE)
    plt.close(fig)


def plot_tradeoff(table: pd.DataFrame, path: Path) -> None:
    """x = clean AUROC, y = mean AUROC over corrupted conditions; arrow baseline -> augmented.
    Color = task, marker = preprocessing (circle plain, square harmonized), hollow = augmented."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    labels: list[tuple[float, float, str]] = []
    for (task, harm), g in table.groupby(["train_task", "harmonized"], sort=False):
        color, marker = TASK_COLORS.get(task, INK_2), TASK_MARKER[bool(harm)]
        pts = {bool(a): (r["clean_auroc"], r["mean_corrupted_auroc"]) for a, r in
               zip(g["augmented"], g.to_dict("records"))}
        if False in pts and True in pts:
            ax.annotate("", xy=pts[True], xytext=pts[False],
                        arrowprops=dict(arrowstyle="->", color=color, lw=1.5, shrinkA=6, shrinkB=6), zorder=2)
        for aug, (x, y) in pts.items():
            ax.plot(x, y, marker=marker, ms=9, ls="none", color=color,
                    markerfacecolor=SURFACE if aug else color, markeredgecolor=color if aug else SURFACE,
                    markeredgewidth=2, label=f"{task} {variant(harm, aug)}", zorder=3)
        if True in pts:
            labels.append((pts[True][0], pts[True][1], f"{task} ({variant(harm)})"))
    # Direct labels at the augmented end of each arrow, placed in axes fractions so they never
    # collide: points in the right 20% of the plot get their label on the left; a label that would
    # sit within 4% (height) of an already placed nearby label is moved down until it is clear.
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)  # freeze limits so the fractions stay valid
    placed: list[tuple[float, float]] = []
    for x, y, text in sorted(labels, key=lambda t: -t[1]):
        fx, fy = (x - x0) / (x1 - x0), (y - y0) / (y1 - y0)
        right = fx > 0.8
        ty = fy + 0.02
        while any(abs(px - fx) < 0.3 and abs(py - ty) < 0.04 for px, py in placed):
            ty -= 0.045
        placed.append((fx, ty))
        ax.annotate(text, (x, y), xytext=(fx - 0.025 if right else fx + 0.025, ty), textcoords="axes fraction",
                    ha="right" if right else "left", va="center", fontsize=7.5, color=INK_2)
    ax.set_xlabel("Clean AUROC", color=INK_2, fontsize=9)
    ax.set_ylabel("Mean AUROC over 30 corrupted conditions", color=INK_2, fontsize=9)
    _style_axis(ax, "")
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    ax.spines["left"].set_visible(True)
    ax.spines["left"].set_color(AXIS)
    fig.suptitle("Clean vs. corrupted AUROC: arrow = baseline → augmentation training", x=0.01, y=0.99,
                 ha="left", color=INK, fontsize=11)
    ax.text(0.01, 0.01, "filled = baseline, hollow = augmented; circle = plain, square = harmonized",
            transform=ax.transAxes, fontsize=7, color=MUTED, va="bottom")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


# ----------------------------------------------------------------------------- generalization
def generalization(df: pd.DataFrame, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "generalization_runs.csv", index=False)
    summ = summarise(df, [*MODEL_KEYS, "eval_task"])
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
        for (exp, task, harm, aug), g in summ.groupby(MODEL_KEYS, sort=False):
            cells = []
            for t in eval_tasks:
                r = g[g["eval_task"] == t]
                cell = fmt(r[f"{metric}_mean"].iloc[0], r[f"{metric}_std"].iloc[0]) if len(r) else "–"
                cells.append(f"**{cell}**" if t == task else cell)
            lines.append(f"| {task} {variant(harm, aug)} | " + " | ".join(cells) + " |")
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
        summ = robustness(rob, out / "robustness", suites)
        print(f"robustness: {rob['experiment'].nunique()} experiments, {rob['run'].nunique()} runs, "
              f"{len(rob)} rows -> {out / 'robustness'}")
        if summ["augmented"].any():
            augmentation(summ, out / "augmentation", suites)
            print(f"augmentation: -> {out / 'augmentation'}")
            print((out / "augmentation" / "augmentation.md").read_text(encoding="utf-8").split("###")[0])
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
