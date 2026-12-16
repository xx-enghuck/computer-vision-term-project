"""Build one report experiment and all the auxiliary data needed to read its table."""
import importlib
from pathlib import Path
import shutil
from types import SimpleNamespace

import experiments as exp
import pipeline as p
from . import read_json

INPUTS = p.ROOT / "inputs"


def run(tag: str, root: Path, dest: Path, variant="v0"):
    """Both the primary pass and supplemental pass read only this run's files."""
    source = INPUTS / tag
    spec = read_json(source / "prediction.json")
    prediction = spec["prediction"] if variant == "v0" else spec["supplementary"]["prediction"]
    out = dest / tag
    args = SimpleNamespace(
        experiment=tag, seed=0, max_features=2500, variant=variant, prediction=prediction,
        set1=root / "set1_frames", set2=root / "set2_frames", video=p.ROOT / "set1.MOV",
        points=p.ROOT / "checkpoints.json", out=dest, frame=None, labels=None,
        every_five=root / "final/set1_05_frames", feature_cache={} if tag == "e7" else None,
    )
    images = exp.run_experiment(args, report=True)
    for item in source.iterdir():
        if item.suffix in {".csv", ".json"}:
            shutil.copyfile(item, out / item.name)
    module = importlib.import_module("measurements." + tag)
    if tag == "e3":
        shutil.copyfile(args.points, out / "checkpoints_used.json")
        module.generate(out, images, read_json(args.points))
    elif tag == "e7":
        module.generate(out, args.feature_cache)
    elif tag == "e9":
        module.generate(out, root)
    elif tag == "e2":
        module.generate(out, images, variant)
        if variant == "v0":
            run(tag, root, out / "supplement_v3", variant="v3")
    else:
        module.generate(out, images)
    summary = read_json(out / "summary.json")
    summary["files"] = sorted(f.name for f in out.iterdir() if f.is_file() and f.name != "summary.json")
    exp.write_json(out / "summary.json", summary)
    print(f"{tag.upper()} {variant} complete", flush=True)
