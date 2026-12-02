"""Phase 4: augmentation recipe, experiment naming, training and the baseline-vs-augmented report."""
from __future__ import annotations

import pickle
import random

import numpy as np
import pandas as pd
import yaml
from PIL import Image

from src.config import is_augmented, load_config
from src.data.transforms import build_transform


def test_augment_flag_builds_recipe_and_names():
    base = load_config(task="faceswap", use_local=False)
    assert not is_augmented(base) and base["experiment"] == "baseline_faceswap"
    assert base["data"]["train_perturbations"] == []  # spec baseline: no augmentation at all
    aug = load_config(task="combined", use_local=False,
                      overrides=["augment.enabled=true", "data.harmonize_real.enabled=true"])
    assert is_augmented(aug) and aug["experiment"] == "augment_combined_harmonized"
    (spec,) = aug["data"]["train_perturbations"]
    assert spec["name"] == "one_of" and spec["p"] == 0.5
    assert [c["name"] for c in spec["choices"]] == ["jpeg", "downscale", "center_crop", "gaussian_blur",
                                                   "brightness", "gaussian_noise"]
    assert "&id" not in yaml.safe_dump(aug)  # no YAML anchors in saved run configs


def test_recipe_applies_about_half_the_time_and_pickles():
    cfg = load_config(task="faceswap", use_local=False, overrides=["augment.enabled=true"])
    tf = build_transform(224, cfg["data"]["train_perturbations"])
    pickle.loads(pickle.dumps(tf))  # DataLoader workers on Windows/macOS (spawn)
    img = Image.fromarray(np.random.default_rng(0).integers(0, 256, (300, 200, 3), dtype=np.uint8))
    clean = build_transform(224)(img)
    random.seed(0)
    changed = np.mean([not bool((tf(img) == clean).all()) for _ in range(300)])
    assert 0.4 < changed < 0.65


def test_augmented_training_and_report(synthetic_root, synthetic_index, tmp_path):
    from src.data.split import build_master, build_task_manifest
    from src.config import load_tasks
    from src.device import resolve_device
    from src.report import main as report_main
    from src.sweep import find_runs, load_suites, sweep_run
    from src.train import train_one_seed

    master, _ = build_master(synthetic_index, seed=1, ratios={"train": 0.7, "val": 0.15, "test": 0.15},
                             phash_max_distance=4)
    splits = tmp_path / "splits"
    (splits / "tasks").mkdir(parents=True)
    for name, task in load_tasks().items():
        build_task_manifest(master, task, seed=1).to_csv(splits / "tasks" / f"{name}.csv", index=False)
    runs_root, ctx = tmp_path / "outputs", resolve_device("cpu", "auto")
    for aug in ("false", "true"):
        cfg = load_config(task="faceswap", use_local=False, overrides=[
            "model.name=resnet18", "model.pretrained=false", "train.epochs=1", "train.batch_size=8",
            "eval.batch_size=16", "data.num_workers=0", "data.image_size=64", f"augment.enabled={aug}"])
        cfg["splits_dir"], cfg["output_root"] = str(splits), str(runs_root)
        train_one_seed(cfg, seed=0, root=synthetic_root, ctx=ctx)

    runs = find_runs(runs_root, None, None)
    assert sorted(r.parent.name for r in runs) == ["augment_faceswap", "baseline_faceswap"]
    s = load_suites()
    small = {"robustness": {"corruptions": {k: {**v, "values": v["values"][:1]}
                                            for k, v in s["robustness"]["corruptions"].items()}},
             "generalization": {"eval_tasks": ["faceswap"]}}
    for run in runs:
        sweep_run(run, "robustness", small, synthetic_root, ctx, 0, False)
    rows = pd.concat(pd.read_csv(r / "eval" / "sweep_robustness.csv") for r in runs)
    assert set(rows["augmented"]) == {True, False}

    assert report_main(["--runs-root", str(runs_root)]) == 0
    aug_dir = runs_root / "augmentation"
    for f in ["augmentation.md", "augmentation_summary.csv", "augmentation_auroc.png",
              "augmentation_accuracy.png", "augmentation_tradeoff.png"]:
        assert (aug_dir / f).exists(), f
    summary = pd.read_csv(aug_dir / "augmentation_summary.csv")
    assert set(summary["variant"]) == {"plain", "plain + aug"}
    assert "Δ corrupted" in (aug_dir / "augmentation.md").read_text(encoding="utf-8")
    # the Phase 3 figure stays baseline-only, the robustness table lists both
    assert "faceswap plain + aug" in (runs_root / "robustness" / "robustness.md").read_text(encoding="utf-8")
