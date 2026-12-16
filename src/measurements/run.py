"""Build one report experiment and all the auxiliary data needed to read its table."""
import importlib
from pathlib import Path
import shutil
from types import SimpleNamespace

import experiments as exp
from . import read_json
from layout import ROOT, INPUTS, CHECKPOINTS, FRAMES, VIDEOS, PRIMARY


def run(tag: str, root: Path, out: Path, variant="v0"):
    """Both the primary pass and supplemental pass read only this run's files."""
    source = ROOT / INPUTS / tag.capitalize()
    spec = read_json(source / "prediction.json")
    prediction = spec["prediction"] if variant == "v0" else spec["supplementary"]["prediction"]
    args = SimpleNamespace(
        experiment=tag, seed=0, max_features=2500, variant=variant, prediction=prediction,
        set1=root / FRAMES / "set1_frames", set2=root / FRAMES / "set2_frames",
        video=ROOT / VIDEOS / "set1.MOV",
        points=ROOT / CHECKPOINTS, out=out.parent, frame=None, labels=None,
        every_five=root / FRAMES / "set1_05_frames", feature_cache={} if tag == "e7" else None,
    )
    images = exp.run_experiment(args, report=True, target=out)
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
        module.generate(out, root / FRAMES)
    elif tag == "e2":
        module.generate(out, images, variant)
        if variant == "v0":
            run(tag, root, out / "details/supplement_v3", variant="v3")
    else:
        module.generate(out, images)
    summary = read_json(out / "summary.json")
    # Compute with flat files first. Keep only the four frequently used files
    # at the top of each experiment folder after its analyses finish.
    if variant == "v0":
        details = out / "details"
        details.mkdir(exist_ok=True)
        for file in list(out.iterdir()):
            if file.is_file() and file.name not in PRIMARY:
                file.rename(details / file.name)
    summary["files"] = sorted(f.relative_to(out).as_posix() for f in out.rglob("*")
                              if f.is_file() and f != out / "summary.json")
    exp.write_json(out / "summary.json", summary)
    print(f"{tag.upper()} {variant} complete", flush=True)
