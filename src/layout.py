"""Project paths shared by replay, measurements and independent verification.

All generated paths are relative to a build root. A full build can use an
empty temporary root while the source videos and annotations stay read-only.
"""
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
VIDEOS = Path("data/videos")
FRAMES = Path("data/frames")
INPUTS = Path("data/experiment_inputs")
CHECKPOINTS = Path("data/checkpoints.json")
RESULTS = Path("results")
PANORAMAS = RESULTS / "final_panoramas"
DISCUSSION = RESULTS / "discussion"
MANIFEST = RESULTS / "manifest.json"
TAGS = ("e1a", "e1b", "e2", "e3", "e4", "e5", "e6", "e7", "e8", "e9")
FRAME_SETS = {
    "set1_frames": (1, None),
    "set2_frames": (2, None),
    "set1_05_frames": (1, 5),
}
PRIMARY = frozenset({"report.csv", "table.csv", "figure.png", "summary.json"})


def experiment_dir(tag):
    if tag not in TAGS:
        raise ValueError(f"Unknown experiment {tag}")
    return RESULTS / tag.capitalize()


def measurement(tag, filename):
    """Keep the report, default table, figure and settings in the first view."""
    folder = experiment_dir(tag)
    return folder / filename if filename in PRIMARY else folder / "details" / filename


def source_path(name):
    """Resolve the same source name for both computation and CSV citations."""
    if name == "checkpoints.json":
        return CHECKPOINTS
    if name == "experiments.py":
        return Path("src/experiments.py")
    section, filename = name.split("/", 1)
    if section in TAGS:
        return measurement(section, filename)
    if section in FRAME_SETS:
        return FRAMES / section / filename
    if section == "discussion":
        return DISCUSSION / filename
    if section == "final_panoramas":
        return PANORAMAS / filename
    raise ValueError(f"Unknown measurement source {name}")
