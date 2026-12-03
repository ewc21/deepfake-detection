"""Phase 6 reproducibility check on a tiny synthetic run (CPU: re-evaluation and retraining are exact)."""
from __future__ import annotations

import pandas as pd

from src.config import load_config, load_tasks
from src.data.split import build_master, build_task_manifest
from src.device import resolve_device


def test_repro_check_reevaluate_and_retrain(synthetic_root, synthetic_index, tmp_path, monkeypatch):
    from src.repro_check import main as repro_main
    from src.train import train_one_seed

    monkeypatch.setenv("DFF_ROOT", str(synthetic_root))
    master, _ = build_master(synthetic_index, seed=1, ratios={"train": 0.7, "val": 0.15, "test": 0.15},
                             phash_max_distance=4)
    splits = tmp_path / "splits"
    (splits / "tasks").mkdir(parents=True)
    for name, task in load_tasks().items():
        build_task_manifest(master, task, seed=1).to_csv(splits / "tasks" / f"{name}.csv", index=False)
    runs_root = tmp_path / "outputs"
    cfg = load_config(task="faceswap", use_local=False, overrides=[
        "model.name=resnet18", "model.pretrained=false", "train.epochs=1", "train.batch_size=8",
        "eval.batch_size=16", "data.num_workers=0", "data.image_size=64"])
    cfg["splits_dir"], cfg["output_root"] = str(splits), str(runs_root)
    train_one_seed(cfg, seed=0, root=synthetic_root, ctx=resolve_device("cpu", "auto"))

    rc = repro_main(["--runs-root", str(runs_root), "--device", "cpu", "--retrain", "baseline_faceswap"])
    assert rc == 0
    df = pd.read_csv(runs_root / "reproducibility" / "repro_check.csv")
    assert len(df) == 2 and df["reproduced"].all()
    assert df.loc[df["check"] == "re-evaluate", "max_abs_diff"].iloc[0] == 0.0
    assert (runs_root / "repro_baseline_faceswap").is_dir()
