"""Phase 6 reproducibility check: do saved configs + checkpoints + committed split manifests
reproduce the reported numbers?

    python -m src.repro_check                       # re-evaluate seed 0 of every experiment (~13 s each)
    python -m src.repro_check --all                 # every run (36)
    python -m src.repro_check --retrain baseline_faceswap   # + retrain seed 0 from its saved config (~20 min)

1. Re-evaluation (exact): loads <run>/config.yaml and checkpoints/best.pt, re-runs src.evaluate on the
   test split from the committed manifests, and compares with the run's metrics.json. Evaluation is
   deterministic, so every metric must match (tolerance 1e-9).
2. Retraining (optional, approximate): trains the same seed again from the saved config.yaml into the
   experiment repro_<experiment>, then compares test metrics. Bit-identical training is NOT expected on
   TPU/GPU (bf16, non-deterministic kernels), so differences of the order of the seed-to-seed std count
   as reproduced.

Writes <runs-root>/reproducibility/repro_check.md and repro_check.csv (committed).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd
import yaml

from .paths import PROJECT_ROOT

KEYS = ("accuracy", "precision", "recall", "f1", "auroc")
PREFIXES = ("baseline_", "augment_")


def newest_runs(runs_root: Path, all_runs: bool, experiments: list[str] | None) -> list[Path]:
    found: dict[tuple[str, int], Path] = {}
    for exp in sorted(p for p in runs_root.iterdir() if p.is_dir() and p.name.startswith(PREFIXES)):
        if experiments and exp.name not in experiments:
            continue
        for run in sorted(exp.iterdir()):
            if (run / "metrics.json").exists() and (run / "checkpoints" / "best.pt").exists():
                seed = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))["seed"]
                found[(exp.name, seed)] = run
    keys = sorted(found)
    if not all_runs:
        keys = [k for k in keys if k[1] == min(s for e, s in keys if e == k[0])]  # lowest seed per experiment
    return [found[k] for k in keys]


def reevaluate(run: Path, device: str) -> dict:
    from .evaluate import main as evaluate_main

    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    rc = evaluate_main(["--run", str(run), "--split", "test", "--device", device])
    if rc != 0:
        raise RuntimeError(f"evaluate failed for {run}")
    new = json.loads((run / "eval" / f"{cfg['task']}_test_clean" / "metrics.json").read_text(encoding="utf-8"))
    old = json.loads((run / "metrics.json").read_text(encoding="utf-8"))["test"]
    diffs = {k: abs(new[k] - old[k]) for k in KEYS}
    same_cm = new["confusion_matrix"] == old["confusion_matrix"]
    return {"experiment": run.parent.name, "run": run.name, "seed": cfg["seed"], "check": "re-evaluate",
            **{f"saved_{k}": old[k] for k in KEYS}, **{f"new_{k}": new[k] for k in KEYS},
            "max_abs_diff": max(diffs.values()), "confusion_matrix_equal": same_cm,
            "reproduced": max(diffs.values()) <= 1e-9 and same_cm}


def retrain(run: Path, device: str, runs_root: Path) -> dict:
    from .train import main as train_main

    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    exp = f"repro_{run.parent.name}"
    rc = train_main(["--config", str(run / "config.yaml"), "--seeds", str(cfg["seed"]),
                     "--experiment", exp, "--device", device, "--skip-check",
                     "--set", f"output_root={runs_root}"])
    if rc != 0:
        raise RuntimeError(f"retraining failed for {run}")
    new_run = sorted(runs_root.glob(f"{exp}/*/metrics.json"))[-1].parent
    new = json.loads((new_run / "metrics.json").read_text(encoding="utf-8"))["test"]
    old = json.loads((run / "metrics.json").read_text(encoding="utf-8"))["test"]
    diffs = {k: abs(new[k] - old[k]) for k in KEYS}
    return {"experiment": run.parent.name, "run": run.name, "seed": cfg["seed"], "check": f"retrain -> {new_run.name}",
            **{f"saved_{k}": old[k] for k in KEYS}, **{f"new_{k}": new[k] for k in KEYS},
            "max_abs_diff": max(diffs.values()), "confusion_matrix_equal": new["confusion_matrix"] == old["confusion_matrix"],
            "reproduced": diffs["auroc"] <= 0.005 and diffs["accuracy"] <= 0.01}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", default=os.environ.get("DFF_OUTPUT_ROOT", "outputs"))
    ap.add_argument("--all", action="store_true", help="Re-evaluate every run, not only seed 0 per experiment")
    ap.add_argument("--experiments", nargs="*", help="Default: all baseline_* and augment_*")
    ap.add_argument("--retrain", nargs="*", default=[], metavar="EXPERIMENT",
                    help="Also retrain seed 0 of these experiments from their saved config (slow)")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "tpu", "mps", "cpu"])
    args = ap.parse_args(argv)

    root = Path(args.runs_root)
    root = root if root.is_absolute() else PROJECT_ROOT / root
    runs = newest_runs(root, args.all, args.experiments)
    if not runs:
        print(f"No runs with metrics.json + checkpoints/best.pt under {root}")
        return 1
    rows = [reevaluate(r, args.device) for r in runs]
    for exp in args.retrain:
        match = [r for r in newest_runs(root, False, [exp])]
        if not match:
            print(f"[retrain] no run for {exp}")
            continue
        rows.append(retrain(match[0], args.device, root))

    df = pd.DataFrame(rows)
    out = root / "reproducibility"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "repro_check.csv", index=False)
    ok = int(df["reproduced"].sum())
    lines = ["# Reproducibility check (Phase 6)", "",
             "Re-evaluate: saved checkpoint + saved config + committed test manifest must give IDENTICAL metrics.",
             "Retrain: same seed retrained from the saved config; small differences are expected on TPU/GPU.", "",
             "| experiment | run | check | saved AUROC | new AUROC | saved acc | new acc | max abs diff | CM equal | reproduced |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in df.itertuples():
        lines.append(f"| {r.experiment} | {r.run} | {r.check} | {r.saved_auroc:.6f} | {r.new_auroc:.6f} | "
                     f"{r.saved_accuracy:.6f} | {r.new_accuracy:.6f} | {r.max_abs_diff:.2e} | "
                     f"{'yes' if r.confusion_matrix_equal else 'no'} | {'YES' if r.reproduced else 'NO'} |")
    lines += ["", f"**{ok}/{len(df)} checks reproduced.**", ""]
    (out / "repro_check.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0 if ok == len(df) else 2


if __name__ == "__main__":
    sys.exit(main())
