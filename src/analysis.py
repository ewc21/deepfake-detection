"""Phase 5 error analysis: which images do the detectors get wrong, and why?

    python -m src.analysis                      # uses outputs/ (committed results) + the local dataset
    python -m src.analysis --no-images          # no dataset needed: skip image grids; grayscale from file mode
    python -m src.analysis --runs-root /mnt/group/outputs

No torch needed: everything comes from files already produced by Phases 2-4:
  <experiment>/<run>/predictions_test.csv   clean test predictions (every model, every seed)
  robustness/robustness_runs.csv            error counts per corruption condition
  generalization/generalization_runs.csv    error rates per evaluation task / fake type
  data/metadata/file_index.csv.gz           image format, colour mode, size (committed)

Writes <out>/analysis/ (default out = --runs-root), small files that are committed:
  analysis.md                        the tables below, with counts
  errors_by_property.csv / .png      false-positive rate on REAL images by image property
  errors_by_condition.csv            FPR / FNR (per fake type) for every model x corruption condition
  errors_by_condition_{fpr,fnr}.png  heatmaps (baseline + augmented models x conditions)
  examples/<experiment>_{fp,fn}.csv  most confident CONSISTENT mistakes (wrong in every seed)
  examples/<experiment>_{fp,fn}.png  image grids of the top examples (needs the dataset)

Definitions (threshold 0.5): false positive = real image called fake; false negative = fake image
called real. FPR = FP / real images; FNR = FN / fake images. A "consistent" mistake is an image
misclassified by every seed of a model; it is ranked by the seed-mean probability.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import METADATA_DIR, PROJECT_ROOT

EXPERIMENT_PREFIXES = ("baseline_", "augment_")
TASK_ORDER = ["faceswap", "text2img", "combined"]
INK, INK_2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
# Sequential blue ramp (dataviz reference palette, steps 100 -> 700) for magnitude heatmaps.
SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
PREP_COLORS = {False: "#2a78d6", True: "#eb6834"}  # plain / harmonized (validated categorical slots 1-2)
YEAR = re.compile(r"_(\d{4})\.\w+$")


# ----------------------------------------------------------------------------- loading
def experiment_label(exp: str) -> str:
    """baseline_faceswap_harmonized -> 'faceswap harmonized'; augment_combined -> 'combined plain + aug'."""
    aug = exp.startswith("augment_")
    rest = exp.split("_", 1)[1]
    harm = rest.endswith("_harmonized")
    task = rest[: -len("_harmonized")] if harm else rest
    return f"{task} {'harmonized' if harm else 'plain'}{' + aug' if aug else ''}"


def load_predictions(runs_root: Path) -> pd.DataFrame:
    """Clean test predictions of the newest run per (experiment, seed)."""
    frames = []
    for exp in sorted(p for p in runs_root.iterdir() if p.is_dir() and p.name.startswith(EXPERIMENT_PREFIXES)):
        newest: dict[int, Path] = {}
        for run in sorted(exp.iterdir()):
            f = run / "predictions_test.csv"
            if f.exists():
                seed = int(re.search(r"_s(\d+)_", run.name).group(1))
                newest[seed] = f  # sorted by timestamp -> later wins
        for seed, f in newest.items():
            df = pd.read_csv(f)
            df["experiment"], df["seed"] = exp.name, seed
            frames.append(df)
    if not frames:
        raise FileNotFoundError(f"No predictions_test.csv under {runs_root}")
    return pd.concat(frames, ignore_index=True)


GRAY_CACHE = PROJECT_ROOT / "outputs" / "cache" / "grayscale_pixels.csv"


def _is_gray_pixels(path: Path) -> bool:
    """True if the image LOOKS grayscale: on a 64x64 thumbnail, the colour channels differ by
    < 3 levels on average. Catches black-and-white photos stored as RGB files (common), which
    the stored colour mode misses."""
    from PIL import Image

    with Image.open(path) as im:
        a = np.asarray(im.convert("RGB").resize((64, 64)), dtype=np.int16)
    return float((np.abs(a[..., 0] - a[..., 1]) + np.abs(a[..., 1] - a[..., 2])).mean()) / 2 < 3


def grayscale_by_pixels(relpaths: list[str], dataset_root: Path) -> dict[str, bool]:
    """Pixel-based grayscale flag for the given images, cached in outputs/cache (gitignored)."""
    cache = pd.read_csv(GRAY_CACHE) if GRAY_CACHE.exists() else pd.DataFrame(columns=["relpath", "gray"])
    known = dict(zip(cache["relpath"], cache["gray"].astype(bool)))
    todo = [r for r in relpaths if r not in known]
    for i, r in enumerate(todo, 1):
        known[r] = _is_gray_pixels(dataset_root / r)
        if i % 1000 == 0:
            print(f"  grayscale check {i}/{len(todo)}")
    if todo:
        GRAY_CACHE.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"relpath": list(known), "gray": list(known.values())}).to_csv(GRAY_CACHE, index=False)
    return {r: known[r] for r in relpaths}


def image_properties(index: pd.DataFrame, gray_pixels: dict[str, bool] | None = None) -> pd.DataFrame:
    """Per-image properties used to explain errors on REAL images. `grayscale` comes from the
    pixels when available (see grayscale_by_pixels), else from the stored colour mode."""
    p = index[["relpath", "format", "mode", "width", "height"]].copy()
    w, h = p["width"].astype(float), p["height"].astype(float)
    stored_gray = p["mode"].isin(["L", "LA", "1", "I", "I;16"])
    if gray_pixels:
        looks_gray = p["relpath"].map(gray_pixels)
        stored_gray = looks_gray.where(looks_gray.notna(), stored_gray).astype(bool)
    p["grayscale"] = stored_gray.map({True: "grayscale", False: "colour"})
    short = np.minimum(w, h)
    p["size"] = pd.cut(short, [0, 150, 300, 450, 1e9], right=False,
                       labels=["< 150 px", "150-299 px", "300-449 px", ">= 450 px"]).astype(str)
    ar = w / h
    p["aspect"] = np.select([ar < 0.9, ar > 1.1], ["portrait", "landscape"], "square-ish")
    years = p["relpath"].str.extract(YEAR)[0].astype(float)
    p["photo_year"] = pd.cut(years, [0, 1970, 2000, 2010, 3000], right=False,
                             labels=["before 1970", "1970-1999", "2000-2009", "2010 or later"]).astype(str)
    p["file_format"] = p["format"].fillna("unknown")
    return p.drop(columns=["format", "mode", "width", "height"])


PROPERTIES = ["file_format", "grayscale", "size", "aspect", "photo_year"]


# ----------------------------------------------------------------------------- analyses
def errors_by_property(pred: pd.DataFrame, props: pd.DataFrame) -> pd.DataFrame:
    """FPR on real images per property value: mean ± std over seeds, with image counts."""
    real = pred[pred["label"] == 0].merge(props, on="relpath", how="left")
    real["fp"] = (real["pred"] == 1).astype(int)
    rows = []
    for exp, g in real.groupby("experiment"):
        for prop in PROPERTIES:
            per_seed = g.groupby([prop, "seed"]).agg(_rate=("fp", "mean"), _n=("fp", "size")).reset_index()
            for val, s in per_seed.groupby(prop):
                rows.append({"experiment": exp, "model": experiment_label(exp), "property": prop, "value": val,
                             "n_images": int(s["_n"].iloc[0]), "fpr_mean": s["_rate"].mean(),
                             "fpr_std": s["_rate"].std(ddof=1) if len(s) > 1 else 0.0,
                             "overall_fpr": g.groupby("seed")["fp"].mean().mean()})
    return pd.DataFrame(rows)


def errors_by_type(pred: pd.DataFrame) -> pd.DataFrame:
    """Clean FNR per fake type and FPR, mean over seeds."""
    rows = []
    for (exp, seed), g in pred.groupby(["experiment", "seed"]):
        real = g[g["label"] == 0]
        row = {"experiment": exp, "seed": seed, "fpr": float((real["pred"] == 1).mean())}
        for ft, f in g[g["label"] == 1].groupby("fake_type"):
            row[f"fnr_{ft}"] = float((f["pred"] == 0).mean())
        rows.append(row)
    df = pd.DataFrame(rows)
    out = df.groupby("experiment").mean(numeric_only=True).drop(columns="seed").reset_index()
    out.insert(1, "model", out["experiment"].map(experiment_label))
    return out


def errors_by_condition(rob: pd.DataFrame) -> pd.DataFrame:
    """FPR and FNR (overall and per fake type) per model x corruption condition, mean over seeds."""
    r = rob.copy()
    r["fpr"] = 1 - r["specificity"]
    r["fnr"] = r["fn"] / (r["fn"] + r["tp"])
    for c in [c for c in r.columns if c.startswith("recall_")]:
        r["fnr_" + c[len("recall_"):]] = 1 - r[c]
    cols = ["fpr", "fnr"] + [c for c in r.columns if c.startswith("fnr_")]
    g = r.groupby(["experiment", "corruption", "value"], dropna=False)[cols].mean().reset_index()
    g.insert(1, "model", g["experiment"].map(experiment_label))
    return g


def consistent_mistakes(pred: pd.DataFrame, n_seeds: int) -> pd.DataFrame:
    """Images misclassified by EVERY seed of a model, with the seed-mean probability."""
    wrong = pred.assign(wrong=(pred["pred"] != pred["label"]).astype(int))
    agg = wrong.groupby(["experiment", "relpath", "label", "fake_type"]).agg(
        prob_fake=("prob_fake", "mean"), n_wrong=("wrong", "sum"), n_seeds=("seed", "nunique")).reset_index()
    return agg[(agg["n_wrong"] == agg["n_seeds"]) & (agg["n_seeds"] >= min(n_seeds, 2))]


def seed_agreement(pred: pd.DataFrame) -> pd.DataFrame:
    """Of all images a model gets wrong in at least one seed, how many does it get wrong in all seeds?"""
    wrong = pred.assign(wrong=(pred["pred"] != pred["label"]).astype(int))
    agg = wrong.groupby(["experiment", "relpath"]).agg(n_wrong=("wrong", "sum"), n=("seed", "nunique")).reset_index()
    rows = []
    for exp, g in agg.groupby("experiment"):
        any_wrong = (g["n_wrong"] > 0).sum()
        all_wrong = ((g["n_wrong"] == g["n"]) & (g["n_wrong"] > 0)).sum()
        rows.append({"experiment": exp, "model": experiment_label(exp), "wrong_in_any_seed": int(any_wrong),
                     "wrong_in_all_seeds": int(all_wrong),
                     "share_consistent": all_wrong / any_wrong if any_wrong else float("nan")})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- figures
def _model_order(models) -> list[str]:
    def key(m):
        task = m.split()[0]
        return (TASK_ORDER.index(task) if task in TASK_ORDER else 9, "+ aug" in m, "harmonized" in m)
    return sorted(set(models), key=key)


def plot_property(prop_df: pd.DataFrame, path: Path) -> None:
    """FPR on real images by property; one panel per property, baseline models only."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = prop_df[~prop_df["model"].str.contains(r"\+ aug")]
    models = _model_order(df["model"])
    fig, axes = plt.subplots(1, len(PROPERTIES), figsize=(4.0 * len(PROPERTIES), 4.2), sharey=True)
    fig.patch.set_facecolor(SURFACE)
    markers = {"faceswap": "o", "text2img": "^", "combined": "s"}
    for ax, prop in zip(axes, PROPERTIES):
        sub = df[df["property"] == prop]
        values = [v for v in VALUE_ORDER.get(prop, sorted(sub["value"].unique())) if v in set(sub["value"])]
        x = np.arange(len(values))
        offsets = np.linspace(-0.27, 0.27, len(models))
        for mi, model in enumerate(models):
            s = sub[sub["model"] == model].set_index("value").reindex(values)
            harm = "harmonized" in model
            ax.errorbar(x + offsets[mi], s["fpr_mean"], yerr=s["fpr_std"], fmt=markers[model.split()[0]],
                        ms=6, color=PREP_COLORS[harm], elinewidth=1.2, capsize=2,
                        markerfacecolor=PREP_COLORS[harm], markeredgecolor=SURFACE, label=model, zorder=3)
        counts = sub.drop_duplicates("value").set_index("value").reindex(values)["n_images"]
        ax.set_xticks(x, [f"{v}\n(n={int(n)})" for v, n in zip(values, counts)], fontsize=7, rotation=0)
        ax.set_facecolor(SURFACE)
        ax.set_title(prop.replace("_", " "), loc="left", color=INK, fontsize=10)
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        ax.tick_params(colors=MUTED, labelcolor=INK_2, labelsize=8)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
    axes[0].set_ylabel("False-positive rate on real test images", color=INK_2, fontsize=9)
    fig.suptitle("When are REAL photos flagged as fake? (clean test set, mean ± std over 3 seeds; "
                 "n = real test images in each group)", x=0.01, y=0.995, ha="left", color=INK, fontsize=11)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", ncol=6, frameon=False, fontsize=8, labelcolor=INK_2,
               bbox_to_anchor=(0.005, 0.95))
    fig.text(0.995, 0.955, "marker = task (circle faceswap, triangle text2img, square combined); "
             "color = blue plain / orange harmonized", ha="right", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(path, dpi=180, facecolor=SURFACE)
    plt.close(fig)


VALUE_ORDER = {
    "file_format": ["JPEG", "PNG", "GIF", "MPO"],
    "grayscale": ["colour", "grayscale"],
    "size": ["< 150 px", "150-299 px", "300-449 px", ">= 450 px"],
    "aspect": ["portrait", "square-ish", "landscape"],
    "photo_year": ["before 1970", "1970-1999", "2000-2009", "2010 or later"],
}


def plot_condition_heatmap(cond: pd.DataFrame, metric: str, suites: dict, path: Path) -> None:
    """Rows = models, columns = conditions (clean + corruption levels); cell = error rate."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    corr = suites["robustness"]["corruptions"]
    cols = [("clean", None)] + [(n, float(v)) for n, c in corr.items() for v in c["values"]]
    col_labels = ["clean"] + [f"{n.replace('gaussian_', '')} {v:g}" for n, v in cols[1:]]
    models = _model_order(cond["model"])
    mat = np.full((len(models), len(cols)), np.nan)
    for i, m in enumerate(models):
        sub = cond[cond["model"] == m]
        for j, (n, v) in enumerate(cols):
            r = sub[(sub["corruption"] == n) & ((sub["value"].isna()) if v is None else (sub["value"].astype(float) == v))]
            if len(r):
                mat[i, j] = r[metric].iloc[0]
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
    fig, ax = plt.subplots(figsize=(0.42 * len(cols) + 3, 0.42 * len(models) + 1.8))
    fig.patch.set_facecolor(SURFACE)
    im = ax.imshow(mat, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(len(models)):
        for j in range(len(cols)):
            if not np.isnan(mat[i, j]):
                v = mat[i, j]
                ax.text(j, i, f"{v * 100:.0f}", ha="center", va="center", fontsize=6.5,
                        color=SURFACE if v > 0.45 else INK)
    ax.set_xticks(range(len(cols)), col_labels, rotation=90, fontsize=7, color=INK_2)
    ax.set_yticks(range(len(models)), models, fontsize=8, color=INK_2)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    # thin separators between corruption families
    for j, (n, _) in enumerate(cols[1:], 1):
        if j == 1 or cols[j - 1][0] != n:
            ax.axvline(j - 0.5, color=SURFACE, lw=2)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.ax.tick_params(labelsize=7, colors=MUTED)
    cb.outline.set_visible(False)
    what = ("False-positive rate (real images called fake)" if metric == "fpr"
            else "False-negative rate (fake images called real)")
    fig.suptitle(f"{what} by test condition, % (mean over 3 seeds; threshold 0.5)",
                 x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=180, facecolor=SURFACE)
    plt.close(fig)


def example_grid(examples: pd.DataFrame, props: pd.DataFrame, dataset_root: Path, title: str, path: Path,
                 n: int = 8) -> None:
    """Grid of example images, squashed to a square like the model input, with captions."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    ex = examples.head(n).merge(props, on="relpath", how="left")
    if ex.empty:
        return
    cols = min(n, len(ex))
    fig, axes = plt.subplots(1, cols, figsize=(1.9 * cols, 2.55), squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for ax, r in zip(axes[0], ex.itertuples()):
        with Image.open(dataset_root / r.relpath) as im:
            ax.imshow(np.asarray(im.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)))
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        cap = f"p(fake)={r.prob_fake:.2f}\n{r.fake_type}"
        if r.label == 0:
            cap += f" · {r.grayscale} · {r.photo_year}" if isinstance(r.grayscale, str) else ""
        ax.set_title(cap, fontsize=6.5, color=INK_2)
    for ax in axes[0][len(ex):]:
        ax.set_visible(False)
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


# ----------------------------------------------------------------------------- report
def _md_table(df: pd.DataFrame, cols: list[str], fmt: dict | None = None) -> list[str]:
    fmt = fmt or {}
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        d = r._asdict()
        lines.append("| " + " | ".join(fmt.get(c, "{}").format(d[c]) if pd.notna(d[c]) else "–" for c in cols) + " |")
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", default=os.environ.get("DFF_OUTPUT_ROOT", "outputs"))
    ap.add_argument("--out", default=None, help="Output folder (default: --runs-root)")
    ap.add_argument("--no-images", action="store_true", help="Skip example-image grids (no dataset needed)")
    ap.add_argument("--dataset-root", default=None)
    ap.add_argument("--n-examples", type=int, default=8)
    ap.add_argument("--file-index", default=None, help="Default: data/metadata/file_index.csv.gz")
    args = ap.parse_args(argv)

    from .config import load_eval_suites

    runs_root = Path(args.runs_root)
    runs_root = runs_root if runs_root.is_absolute() else PROJECT_ROOT / runs_root
    out = (Path(args.out) if args.out else runs_root) / "analysis"
    (out / "examples").mkdir(parents=True, exist_ok=True)

    pred = load_predictions(runs_root)
    n_seeds = int(pred.groupby("experiment")["seed"].nunique().max())
    dataset_root = None
    if not args.no_images:
        from .paths import resolve_dataset_root
        try:
            dataset_root = resolve_dataset_root(args.dataset_root)
        except FileNotFoundError as exc:
            print(f"[analysis] no dataset ({exc}); grayscale from stored colour mode, no image grids")
    gray = None
    if dataset_root is not None:
        real_paths = sorted(pred.loc[pred["label"] == 0, "relpath"].unique())
        gray = grayscale_by_pixels(real_paths, dataset_root)
    index_path = Path(args.file_index) if args.file_index else METADATA_DIR / "file_index.csv.gz"
    props = image_properties(pd.read_csv(index_path, dtype={"mode": str}), gray)
    by_prop = errors_by_property(pred, props)
    by_prop.to_csv(out / "errors_by_property.csv", index=False)
    by_type = errors_by_type(pred)
    by_type.to_csv(out / "errors_by_type.csv", index=False)
    agree = seed_agreement(pred)

    rob_path = runs_root / "robustness" / "robustness_runs.csv"
    cond = None
    if rob_path.exists():
        cond = errors_by_condition(pd.read_csv(rob_path))
        cond.to_csv(out / "errors_by_condition.csv", index=False)
        suites = load_eval_suites()
        for metric in ("fpr", "fnr"):
            plot_condition_heatmap(cond, metric, suites, out / f"errors_by_condition_{metric}.png")
    plot_property(by_prop, out / "errors_by_property.png")

    # --- consistent mistakes + example grids
    mistakes = consistent_mistakes(pred, n_seeds)
    for exp, g in mistakes.groupby("experiment"):
        fp = g[g["label"] == 0].sort_values("prob_fake", ascending=False)
        fn = g[g["label"] == 1].sort_values("prob_fake", ascending=True)
        fp.head(50).to_csv(out / "examples" / f"{exp}_fp.csv", index=False)
        fn.head(50).to_csv(out / "examples" / f"{exp}_fn.csv", index=False)
        if dataset_root is not None:
            label = experiment_label(exp)
            example_grid(fp, props, dataset_root, f"{label}: most confident false positives "
                         f"(REAL photos called fake in all {n_seeds} seeds)", out / "examples" / f"{exp}_fp.png",
                         args.n_examples)
            example_grid(fn, props, dataset_root, f"{label}: most confident false negatives "
                         f"(FAKES called real in all {n_seeds} seeds)", out / "examples" / f"{exp}_fn.png",
                         args.n_examples)

    # --- markdown report
    L = ["# Error analysis (Phase 5)", "",
         "Threshold 0.5. FPR = real images called fake / real images; FNR = fakes called real / fakes.",
         "Clean results use each model's own task test split (4,500 real + 4,500 fake images).", "",
         "## Clean errors by fake type (mean over seeds)", ""]
    type_cols = ["model", "fpr"] + [c for c in by_type.columns if c.startswith("fnr_")]
    bt = by_type.assign(_o=by_type["model"].map({m: i for i, m in enumerate(_model_order(by_type["model"]))}))
    L += _md_table(bt.sort_values("_o"), type_cols, {c: "{:.3f}" for c in type_cols[1:]})
    L += ["", "## Seed agreement: are mistakes systematic?", "",
          "Images wrong in at least one seed vs. wrong in all seeds (consistent = hard for the model, not seed noise).", ""]
    ag = agree.assign(_o=agree["model"].map({m: i for i, m in enumerate(_model_order(agree["model"]))}))
    L += _md_table(ag.sort_values("_o"), ["model", "wrong_in_any_seed", "wrong_in_all_seeds", "share_consistent"],
                   {"share_consistent": "{:.2f}"})
    L += ["", "## False-positive rate on REAL images by image property (baseline models)", "",
          "Mean over seeds; n = real test images in the group. Overall FPR in the last column.", ""]
    for prop in PROPERTIES:
        sub = by_prop[(by_prop["property"] == prop) & ~by_prop["model"].str.contains(r"\+ aug")]
        values = [v for v in VALUE_ORDER.get(prop, sorted(sub["value"].unique())) if v in set(sub["value"])]
        counts = sub.drop_duplicates("value").set_index("value")["n_images"]
        L += [f"### {prop.replace('_', ' ')}", "",
              "| model | " + " | ".join(f"{v} (n={int(counts[v])})" for v in values) + " | overall |",
              "|---|" + "---|" * (len(values) + 1)]
        for m in _model_order(sub["model"]):
            s = sub[sub["model"] == m].set_index("value")
            L.append(f"| {m} | " + " | ".join(f"{s.at[v, 'fpr_mean']:.3f}" for v in values) +
                     f" | {s['overall_fpr'].iloc[0]:.3f} |")
        L.append("")
    if cond is not None:
        L += ["## Error direction under corruption", "",
              "Change vs. clean in FPR and FNR at the strongest level of each corruption (mean over seeds).",
              "Positive ΔFNR = more fakes slip through; positive ΔFPR = more real photos flagged.", ""]
        suites = load_eval_suites()
        rows = []
        for m in _model_order(cond["model"]):
            sub = cond[cond["model"] == m]
            clean = sub[sub["corruption"] == "clean"].iloc[0]
            for n, c in suites["robustness"]["corruptions"].items():
                strongest = c["values"][-1] if n != "brightness" else None
                levels = [c["values"][0], c["values"][-1]] if n == "brightness" else [strongest]
                for v in levels:
                    r = sub[(sub["corruption"] == n) & (sub["value"].astype(float) == float(v))]
                    if len(r):
                        rows.append({"model": m, "condition": f"{n} {v:g}",
                                     "dFPR": r["fpr"].iloc[0] - clean["fpr"], "dFNR": r["fnr"].iloc[0] - clean["fnr"]})
        d = pd.DataFrame(rows)
        piv_fpr = d.pivot(index="model", columns="condition", values="dFPR")
        piv_fnr = d.pivot(index="model", columns="condition", values="dFNR")
        conds = list(dict.fromkeys(d["condition"]))
        for name, piv in (("ΔFPR (real → fake)", piv_fpr), ("ΔFNR (fake → real)", piv_fnr)):
            L += [f"### {name}", "", "| model | " + " | ".join(conds) + " |", "|---|" + "---|" * len(conds)]
            for m in _model_order(piv.index):
                L.append(f"| {m} | " + " | ".join(f"{piv.at[m, c]:+.2f}" for c in conds) + " |")
            L.append("")
    L += ["## Example mistakes", "",
          "`examples/<experiment>_fp.png|csv` and `_fn.png|csv`: the most confident consistent mistakes "
          "(wrong in every seed), ranked by seed-mean p(fake).", ""]
    (out / "analysis.md").write_text("\n".join(L), encoding="utf-8")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
