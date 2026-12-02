"""Phase 3/5: corruptions, sweep (incl. resume) and report, on synthetic data."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.data.split import build_master, build_task_manifest
from src.data.transforms import PERTURBATIONS, build_perturbations
from src.config import load_config, load_tasks
from src.device import resolve_device

CORRUPTIONS = ["jpeg", "downscale", "center_crop", "gaussian_blur", "brightness", "gaussian_noise"]


def _img(w=512, h=512, seed=0):
    return Image.fromarray(np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8))


@pytest.mark.parametrize("spec", [
    {"name": "jpeg", "quality": 10}, {"name": "downscale", "factor": 0.125}, {"name": "center_crop", "keep": 0.5},
    {"name": "gaussian_blur", "sigma": 5}, {"name": "brightness", "factor": 2.0}, {"name": "gaussian_noise", "sigma": 40},
])
def test_corruption_deterministic_rgb(spec):
    assert set(CORRUPTIONS) <= set(PERTURBATIONS)
    p = build_perturbations([spec])[0]
    img = _img(300, 200)
    a, b = p(img), p(img)
    assert a.mode == "RGB" and np.array_equal(np.asarray(a), np.asarray(b))  # test conditions are reproducible
    expected = (150, 100) if spec["name"] == "center_crop" else (300, 200)
    assert a.size == expected
    assert not np.array_equal(np.asarray(a.resize((300, 200))), np.asarray(img))  # actually changes the image


def test_noise_and_blur_scale_with_image_size():
    """A level must look the same after the final 224 resize, whatever the source resolution."""
    def after(im):
        return np.asarray(im.resize((224, 224), Image.Resampling.BILINEAR), float)
    noise = build_perturbations([{"name": "gaussian_noise", "sigma": 20}])[0]
    flat_small = Image.fromarray(np.full((512, 512, 3), 128, np.uint8))
    flat_big = Image.fromarray(np.full((768, 1024, 3), 128, np.uint8))
    assert after(noise(flat_small)).std() == pytest.approx(after(noise(flat_big)).std(), rel=0.05)
    edge = np.zeros((512, 512, 3), np.uint8)
    edge[:, 256:] = 255
    small = Image.fromarray(edge)
    big = small.resize((1024, 1024), Image.Resampling.NEAREST)
    blur = build_perturbations([{"name": "gaussian_blur", "sigma": 3}])[0]
    assert np.abs(after(blur(small)) - after(blur(big))).max() < 6


def test_train_time_ranges_sample():
    p = build_perturbations([{"name": "jpeg", "quality": [30, 95], "p": 1.0}])[0]
    assert p(_img()).size == (512, 512)


def test_sweep_resume_and_report(synthetic_root, synthetic_index, tmp_path):
    from src.report import main as report_main
    from src.sweep import find_runs, load_suites, sweep_run
    from src.train import train_one_seed

    # two tiny trained runs (plain + harmonized) with checkpoints
    master, _ = build_master(synthetic_index, seed=1, ratios={"train": 0.7, "val": 0.15, "test": 0.15},
                             phash_max_distance=4)
    splits = tmp_path / "splits"
    (splits / "tasks").mkdir(parents=True)
    for name, task in load_tasks().items():
        build_task_manifest(master, task, seed=1).to_csv(splits / "tasks" / f"{name}.csv", index=False)
    runs_root = tmp_path / "outputs"
    ctx = resolve_device("cpu", "auto")
    for harm in ("false", "true"):
        cfg = load_config(task="faceswap", use_local=False, overrides=[
            "model.name=resnet18", "model.pretrained=false", "train.epochs=1", "train.batch_size=8",
            "eval.batch_size=16", "data.num_workers=0", "data.image_size=64",
            f"data.harmonize_real.enabled={harm}"])
        cfg["splits_dir"], cfg["output_root"] = str(splits), str(runs_root)
        train_one_seed(cfg, seed=0, root=synthetic_root, ctx=ctx)

    runs = find_runs(runs_root, None, None)
    assert [r.parent.name for r in runs] == ["baseline_faceswap", "baseline_faceswap_harmonized"]
    suites = load_suites()
    small = {"robustness": {"corruptions": {k: {**v, "values": v["values"][:1]}
                                            for k, v in suites["robustness"]["corruptions"].items()}},
             "generalization": suites["generalization"]}
    n_cond = 1 + len(CORRUPTIONS)
    # first pass: 3 conditions only (simulated interruption), then resume
    partial = {"robustness": {"corruptions": dict(list(small["robustness"]["corruptions"].items())[:2])},
               "generalization": small["generalization"]}
    assert sweep_run(runs[0], "robustness", partial, synthetic_root, ctx, 0, True) == 3
    assert sweep_run(runs[0], "robustness", small, synthetic_root, ctx, 0, True) == n_cond - 3
    assert sweep_run(runs[0], "robustness", small, synthetic_root, ctx, 0, True) == 0  # nothing left
    for run in runs:
        sweep_run(run, "robustness", small, synthetic_root, ctx, 0, True)
        sweep_run(run, "generalization", small, synthetic_root, ctx, 0, False)

    rows = pd.read_csv(runs[0] / "eval" / "sweep_robustness.csv")
    assert len(rows) == n_cond and rows["condition"].is_unique
    assert (runs[0] / "eval" / "robustness" / "faceswap__clean.csv.gz").exists()
    gen = pd.read_csv(runs[1] / "eval" / "sweep_generalization.csv")
    assert set(gen["eval_task"]) == {"faceswap", "text2img", "combined", "inpainting"}
    assert gen["harmonized"].all()
    assert {"recall_insight", "recall_text2img"} <= set(gen.columns)  # per-type breakdown for combined

    assert report_main(["--runs-root", str(runs_root)]) == 0
    for f in ["robustness/robustness.md", "robustness/robustness_auroc.png", "robustness/robustness_accuracy.png",
              "robustness/robustness_summary.csv", "generalization/generalization.md"]:
        assert (runs_root / f).exists(), f
