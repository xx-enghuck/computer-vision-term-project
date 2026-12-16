"""Render the selected Set 1 panorama. The Set 2 example is E9's unaltered result."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import shutil

import pipeline as p
from experiments import write_table
from layout import FRAMES, PANORAMAS, measurement
from . import read_json


def render_set1(root):
    folder = root / FRAMES / "set1_05_frames"
    target = root / PANORAMAS
    target.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target, prefix=".render-") as tmp:
        config = SimpleNamespace(
            out=Path(tmp), reference=51, variant="v3", max_features=2500, refine_detector=False,
            ratio=0.75, threshold=3.0, trials=500, seed=0, band=50, save_alpha=False,
            no_normalize=False, no_refit=False, center_weight=False,
        )
        p.run_pipeline(folder, "sift", config)
        produced = config.out / "set1_05/sift/v3"
        report = read_json(produced / "summary.json")
        fields = ("from", "to", "matches", "inliers", "trials", "inlier_fraction", "median_inlier_error_px")
        write_table(target / "per_pair.csv", [
            {key: pair[key] for key in fields} for pair in report["pairs"]
        ])
        (produced / "panorama_inverse.png").replace(target / "set1.png")
        (produced / "summary.json").replace(target / "summary.json")


def keep_set2(root):
    dest = root / PANORAMAS
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(root / measurement("e9", "panorama.png"), dest / "set2.png")
