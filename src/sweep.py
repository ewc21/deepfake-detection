"""Evaluate saved checkpoints under many test conditions (Phase 3 robustness, Phase 5
cross-task generalization). Resumable at the level of single conditions.

    python -m src.sweep --suite robustness          # every run, own task, clean + corruptions
    python -m src.sweep --suite generalization      # every run, clean test split of every task
    python -m src.sweep --suite robustness --experiments baseline_faceswap --seeds 0
    python -m src.sweep --suite robustness --runs-root /mnt/group/outputs --num-workers 8

Suites are defined in configs/eval_suites.yaml. Runs are found under --runs-root
(default $DFF_OUTPUT_ROOT, else outputs/): experiments named baseline_* or augment_*, newest run per seed,
which must contain metrics.json, config.yaml and checkpoints/best.pt.

Per run it writes
  <run>/eval/sweep_<suite>.csv            one row per condition (small; committed)
  <run>/eval/<suite>/<condition>.csv.gz   per-image predictions (stay in the bucket; for
                                          error analysis in Phase 5)
and skips conditions already present in the CSV, so an interrupted sweep continues where it
stopped. Models are evaluated with the preprocessing they were trained with (incl. harmonize).
Build tables and figures afterwards with:  python -m src.report
"""
from __future__ import annotations

import argparse
import copy
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from .config import is_augmented, is_harmonized, load_eval_suites
from .data.transforms import condition_name
from .device import resolve_device
from .engine import load_split, make_loader, predict
from .metrics import compute_metrics
from .models import build_model
from .paths import CONFIG_DIR, PROJECT_ROOT, resolve_dataset_root
from .seed import set_seed

log = logging.getLogger("sweep")
SUITES = ("robustness", "generalization")
EXPERIMENT_PREFIXES = ("baseline_", "augment_")  # Phase 2 baselines and Phase 4 augmented models


def load_suites(path: Path | None = None) -> dict:
    return load_eval_suites(path)


def suite_conditions(suite: str, suites: dict, train_task: str) -> list[dict]:
    """List of {eval_task, spec, condition, corruption, value} for one run."""
    if suite == "robustness":
        conds = [dict(eval_task=train_task, spec=None, corruption="clean", value=None)]
        for name, c in suites["robustness"]["corruptions"].items():
            for v in c["values"]:
                conds.append(dict(eval_task=train_task, spec={"name": name, c["param"]: v},
                                  corruption=name, value=v))
    elif suite == "generalization":
        conds = [dict(eval_task=t, spec=None, corruption="clean", value=None)
                 for t in suites["generalization"]["eval_tasks"]]
    else:
        raise ValueError(f"Unknown suite {suite!r}; choose from {SUITES}")
    for c in conds:
        c["condition"] = f"{c['eval_task']}__{condition_name(c['spec'])}"
    return conds


def find_runs(runs_root: Path, experiments: list[str] | None, seeds: list[int] | None) -> list[Path]:
    """Newest finished run (with a checkpoint) per (experiment, seed)."""
    found: dict[tuple[str, int], Path] = {}
    exp_dirs = sorted(p for p in runs_root.iterdir() if p.is_dir() and p.name.startswith(EXPERIMENT_PREFIXES))
    if experiments:
        exp_dirs = [p for p in exp_dirs if p.name in set(experiments)]
        missing = set(experiments) - {p.name for p in exp_dirs}
        if missing:
            raise FileNotFoundError(f"Experiments not found under {runs_root}: {sorted(missing)}")
    for exp in exp_dirs:
        for run in sorted(exp.iterdir()):  # names start with a timestamp -> later wins
            if not (run / "metrics.json").exists() or not (run / "checkpoints" / "best.pt").exists():
                continue
            seed = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))["seed"]
            if seeds is None or seed in seeds:
                found[(exp.name, seed)] = run
    return [found[k] for k in sorted(found)]


def per_type_metrics(df: pd.DataFrame, probs: np.ndarray, labels: np.ndarray, idxs: np.ndarray,
                     threshold: float) -> dict:
    """Recall and AUROC per fake type (vs. all real images), e.g. for the combined task."""
    from sklearn.metrics import roc_auc_score

    types = df["fake_type"].to_numpy()[idxs]
    real = labels == 0
    out = {"specificity": float(((probs < threshold) & real).sum() / max(real.sum(), 1))}
    for ft in sorted(set(types[labels == 1])):
        m = (types == ft) & (labels == 1)
        out[f"recall_{ft}"] = float((probs[m] >= threshold).mean())
        y = np.r_[np.zeros(real.sum()), np.ones(m.sum())]
        out[f"auroc_{ft}"] = float(roc_auc_score(y, np.r_[probs[real], probs[m]]))
    return out


def sweep_run(run: Path, suite: str, suites: dict, root: Path, ctx, num_workers: int | None,
              save_predictions: bool) -> int:
    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    if num_workers is not None:
        cfg = copy.deepcopy(cfg)
        cfg["data"]["num_workers"] = num_workers
    out_csv = run / "eval" / f"sweep_{suite}.csv"
    done = set(pd.read_csv(out_csv)["condition"]) if out_csv.exists() else set()
    todo = [c for c in suite_conditions(suite, suites, cfg["task"]) if c["condition"] not in done]
    if not todo:
        log.info("[skip] %s/%s: all %s conditions done", run.parent.name, run.name, suite)
        return 0

    state = torch.load(run / "checkpoints" / "best.pt", map_location="cpu")
    model = build_model(state["model_name"], pretrained=False)
    model.load_state_dict(state["model"])
    model.to(ctx.device)
    thr = cfg["eval"]["threshold"]
    harmonized, augmented = is_harmonized(cfg), is_augmented(cfg)
    log.info("[run] %s/%s: %d/%d conditions to do", run.parent.name, run.name, len(todo),
             len(todo) + len(done))

    for i, c in enumerate(todo, 1):
        t0 = time.time()
        set_seed(cfg["seed"], cfg["train"]["deterministic"])
        df = load_split(cfg, c["eval_task"], "test", cfg["seed"])
        loader = make_loader(root, df, cfg, ctx, train=False, seed=cfg["seed"],
                             perturbations=[c["spec"]] if c["spec"] else None)
        probs, labels, idxs, _ = predict(model, loader, ctx)
        del loader  # shut down this condition's DataLoader workers
        m = compute_metrics(labels, probs, thr)
        row = {
            "experiment": run.parent.name, "run": run.name, "seed": cfg["seed"],
            "train_task": cfg["task"], "harmonized": harmonized, "augmented": augmented,
            "model": state["model_name"],
            "suite": suite, "condition": c["condition"], "eval_task": c["eval_task"],
            "corruption": c["corruption"], "value": c["value"],
            **{k: m[k] for k in ("n", "accuracy", "precision", "recall", "f1", "auroc")},
            "tn": m["confusion_matrix"][0][0], "fp": m["confusion_matrix"][0][1],
            "fn": m["confusion_matrix"][1][0], "tp": m["confusion_matrix"][1][1],
            **per_type_metrics(df, probs, labels, idxs, thr),
            "seconds": round(time.time() - t0, 1),
        }
        prev = pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame()
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_csv.with_suffix(".csv.tmp")  # write-then-rename: an interruption never leaves a half-written CSV
        pd.concat([prev, pd.DataFrame([row])], ignore_index=True).to_csv(tmp, index=False)
        os.replace(tmp, out_csv)
        if save_predictions:
            pred_dir = run / "eval" / suite
            pred_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"relpath": df["relpath"].to_numpy()[idxs], "fake_type": df["fake_type"].to_numpy()[idxs],
                          "label": labels, "prob_fake": np.round(probs, 5)}).sort_values("relpath").to_csv(
                pred_dir / f"{c['condition']}.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
        log.info("  [%d/%d] %-40s acc %.4f | auroc %.4f | %.0fs", i, len(todo), c["condition"],
                 m["accuracy"], m["auroc"], time.time() - t0)
    return len(todo)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", required=True, choices=SUITES)
    ap.add_argument("--runs-root", default=os.environ.get("DFF_OUTPUT_ROOT", "outputs"),
                    help="Folder with the experiment folders (default: $DFF_OUTPUT_ROOT, else outputs/)")
    ap.add_argument("--experiments", nargs="*", help="Default: every baseline_* and augment_* experiment")
    ap.add_argument("--seeds", type=int, nargs="*", help="Default: all seeds found")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "tpu", "mps", "cpu"])
    ap.add_argument("--num-workers", type=int, default=None, help="DataLoader workers (default: run config)")
    ap.add_argument("--no-predictions", action="store_true", help="Do not save per-image predictions")
    ap.add_argument("--dataset-root", default=None)
    ap.add_argument("--suites-file", default=None, help="Default: configs/eval_suites.yaml")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")

    runs_root = Path(args.runs_root)
    runs_root = runs_root if runs_root.is_absolute() else PROJECT_ROOT / runs_root
    runs = find_runs(runs_root, args.experiments, args.seeds)
    if not runs:
        log.error("No finished runs with checkpoints/best.pt under %s", runs_root)
        return 1
    suites = load_suites(Path(args.suites_file) if args.suites_file else None)
    root = resolve_dataset_root(args.dataset_root)
    ctx = resolve_device(args.device, "auto")
    log.info("Sweep '%s' over %d runs on %s", args.suite, len(runs), ctx.kind)
    start, total = time.time(), 0
    for run in runs:
        total += sweep_run(run, args.suite, suites, root, ctx, args.num_workers, not args.no_predictions)
    log.info("Done: %d conditions evaluated in %.1f min", total, (time.time() - start) / 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
