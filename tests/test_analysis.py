"""Phase 5 error analysis on synthetic predictions (no torch, no training)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.analysis import consistent_mistakes, errors_by_property, experiment_label, image_properties
from src.analysis import main as analysis_main


def test_experiment_label():
    assert experiment_label("baseline_faceswap") == "faceswap plain"
    assert experiment_label("baseline_combined_harmonized") == "combined harmonized"
    assert experiment_label("augment_text2img_harmonized") == "text2img harmonized + aug"


def _fake_predictions(index: pd.DataFrame, root, rng):
    wiki = index[index["relpath"].str.startswith("wiki/")]["relpath"].tolist()[:20]
    fakes = [r.replace("wiki/", "insight/", 1) for r in wiki]
    for exp in ("baseline_faceswap", "augment_faceswap"):
        for seed in (0, 1, 2):
            run = root / exp / f"20261203-12000{seed}_s{seed}_me"
            run.mkdir(parents=True)
            probs = np.r_[rng.uniform(0, 0.4, 20), rng.uniform(0.6, 1, 20)]
            probs[0] = 0.99   # wiki[0]: real image, wrong in every seed -> consistent FP
            probs[20] = 0.01  # fakes[0]: fake image, wrong in every seed -> consistent FN
            if seed == 0:
                probs[1] = 0.9  # wiki[1]: wrong in one seed only -> NOT consistent
            pd.DataFrame({"relpath": wiki + fakes, "fake_type": ["real"] * 20 + ["insight"] * 20,
                          "source": [r[5:-4] for r in wiki] * 2, "label": [0] * 20 + [1] * 20,
                          "prob_fake": probs, "pred": (probs >= 0.5).astype(int)}).to_csv(
                run / "predictions_test.csv", index=False)
    return wiki, fakes


def test_analysis_end_to_end(synthetic_index, tmp_path):
    rng = np.random.default_rng(0)
    wiki, fakes = _fake_predictions(synthetic_index, tmp_path, rng)
    index_path = tmp_path / "index.csv.gz"
    synthetic_index.to_csv(index_path, index=False)
    assert analysis_main(["--runs-root", str(tmp_path), "--no-images", "--file-index", str(index_path)]) == 0
    out = tmp_path / "analysis"
    for f in ["analysis.md", "errors_by_property.csv", "errors_by_property.png", "errors_by_type.csv",
              "examples/baseline_faceswap_fp.csv", "examples/baseline_faceswap_fn.csv"]:
        assert (out / f).exists(), f
    fp = pd.read_csv(out / "examples" / "baseline_faceswap_fp.csv")
    fn = pd.read_csv(out / "examples" / "baseline_faceswap_fn.csv")
    assert fp["relpath"].tolist() == [wiki[0]]      # only the image wrong in ALL seeds
    assert fn["relpath"].tolist() == [fakes[0]]
    by_type = pd.read_csv(out / "errors_by_type.csv")
    row = by_type[by_type["experiment"] == "baseline_faceswap"].iloc[0]
    assert abs(row["fpr"] - (1 / 20 + 1 / 60)) < 1e-9  # wiki[0] always + wiki[1] in 1 of 3 seeds
    assert "Seed agreement" in (out / "analysis.md").read_text(encoding="utf-8")


def test_property_bins(synthetic_index):
    props = image_properties(synthetic_index.astype({"width": int, "height": int}))
    assert set(props["grayscale"]) <= {"colour", "grayscale"}
    wiki = props[props["relpath"].str.startswith("wiki/")]
    assert wiki["photo_year"].eq("2010 or later").all()  # synthetic wiki names end in _2010
    pred = pd.DataFrame({"relpath": props["relpath"].head(4), "label": 0, "pred": [1, 0, 0, 0],
                         "experiment": "baseline_faceswap", "seed": 0, "fake_type": "real", "prob_fake": 0.5})
    out = errors_by_property(pred, props)
    assert abs(out[out["property"] == "grayscale"]["overall_fpr"].iloc[0] - 0.25) < 1e-9
    # a single seed: every mistake is "consistent" only if at least 2 seeds exist -> none reported
    assert consistent_mistakes(pred, 3).empty
