"""Rebuild the panorama project from the two movies, labels and recorded plans."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import report_numbers as report
from results_page import markdown

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"
TAGS = report.TAGS
FRAME_SETS = {
    "set1_frames": (1, None),
    "set2_frames": (2, None),
    "final/set1_05_frames": (1, 5),
}
CONTROLS = ("e3", "e5", "e6", "e7")
COMMANDS = {
    "all": "Rebuild everything from the two source movies and recorded inputs",
    "verify": "Check generated data and recalculate the reported measurements",
    "extract": "Extract both base sets and the five-frame sequence",
    "final": "Render the two final panoramas",
    "discussion": "Compute the additional controls for the discussion",
    "e1a": "Harris and SIFT on adjacent frames and resized copies",
    "e1b": "SIFT descriptor variants and ablations",
    "e2": "Ratio test, including extended RANSAC runs",
    "e3": "DLT normalization and refitting on the ten check points",
    "e4": "RANSAC iteration and threshold sweep over ten seeds",
    "e5": "Warp direction, interpolation and hole counts",
    "e6": "Five blending widths and seam measurements",
    "e7": "Frame interval and cumulative geometric error",
    "e8": "First versus middle reference frame",
    "e9": "Parallax on the second video",
}


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest(root):
    """Include only generated data, and never record local absolute paths."""
    return {path.relative_to(root).as_posix(): sha(path)
            for path in sorted(root.rglob("*"))
            if path.is_file() and path != root / "manifest.json" and not path.name.startswith(".")}


def write_manifest(root):
    (root / "manifest.json").write_text(json.dumps(manifest(root), indent=2) + "\n", encoding="utf-8")


def require_frames(folder):
    meta = json.loads((folder / "summary.json").read_bytes())
    expected = meta["selection"]["chosen_src_frames"]
    found = [f["src_frame"] for f in meta["saved"]]
    if found != expected or not found:
        raise ValueError(f"Incomplete extraction in {folder}")
    if sorted(p.name for p in folder.glob("frame_*")) != [f["file"] for f in meta["saved"]]:
        raise ValueError(f"Missing or extra images in {folder}")
    if not (folder / "manifest.csv").is_file():
        raise ValueError(f"Missing extraction manifest in {folder}")


def extract(root, relative):
    number, every = FRAME_SETS[relative]
    folder = root / relative
    video = f"set{number}.MOV"
    if not (ROOT / video).is_file():
        raise FileNotFoundError(f"Place the original {video} next to run.sh")
    cmd = [sys.executable, "-B", "extract_frames.py", video, "--set", str(number),
           "--out", str(folder)]
    if every is not None:
        cmd.extend(["--every", str(every)])
    subprocess.run(cmd, cwd=ROOT, check=True)
    require_frames(folder)


def dependencies(tag):
    if tag == "e7":
        return ("final/set1_05_frames",)
    if tag == "e9":
        return ("set1_frames", "set2_frames")
    return ("set1_frames",)


def experiment(root, tag):
    from measurements.run import run
    run(tag, root, root / "experiments")
    numbers = report.calculated(root, [tag])
    path = root / "experiments" / tag / "report.csv"
    report.save_numbers(path, numbers)
    print(f"{tag.upper()}  {sum(r[0] == '표' for r in numbers)} report values → {path.name}", flush=True)


def run_job(root, tag):
    if tag == "final":
        from measurements.final import render_set1
        render_set1(root)
    else:
        experiment(root, tag)


def complete(root):
    """Do not carry a combined table across an incomplete or inconsistent build."""
    needed = [root / "experiments" / tag / "report.csv" for tag in TAGS]
    needed.extend([root / "final/set1.png", root / "final/set2.png",
                   root / "discussion/measurements/by_seed.csv"])
    combined = root / "report_numbers.csv"
    overview = root / "RESULTS.md"
    if all(path.is_file() for path in needed):
        rows = report.calculated(root)
        report.save_numbers(combined, rows)
        overview.write_text(markdown(rows), encoding="utf-8")
        print(f"Report: {sum(r[0] == '표' for r in rows)} table values in {combined.name}", flush=True)
    else:
        combined.unlink(missing_ok=True)
        overview.unlink(missing_ok=True)
    write_manifest(root)


def build_all(root, workers):
    """Always start with a new directory, even if a previous output exists."""
    from measurements import discussion, final
    for relative in FRAME_SETS:
        extract(root, relative)
    order = ("e7", "final", "e2", "e1a", "e1b", "e3", "e4", "e5", "e6", "e8", "e9")
    if workers == 1:
        for tag in order:
            run_job(root, tag)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            jobs = [pool.submit(run_job, root, tag) for tag in order]
            for job in jobs:
                job.result()
    final.keep_set2(root)
    discussion.generate(root)
    complete(root)
    if not (root / "report_numbers.csv").is_file():
        raise ValueError("Incomplete build")


def publish(stage, target):
    """Replace one generated directory, keeping the prior copy until the new one is ready."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink():
        raise ValueError(f"Output directory cannot be a symlink: {target}")
    with TemporaryDirectory(prefix=".output-previous-", dir=ROOT) as old:
        backup = Path(old) / "previous"
        if target.exists():
            target.rename(backup)
        try:
            stage.rename(target)
        except BaseException:
            if backup.exists():
                backup.rename(target)
            raise


def ensure_frames(root, relative, temp, force=False):
    target = root / relative
    if not force and (target / "summary.json").is_file():
        require_frames(target)
        return
    extract(temp, relative)
    publish(temp / relative, target)


def single_experiment(tag, temp):
    from measurements.final import keep_set2
    for relative in dependencies(tag):
        ensure_frames(OUTPUT, relative, temp)
    # A single flag reads only its input frames. No other experiment needs to exist.
    from measurements.run import run
    run(tag, OUTPUT, temp / "experiments")
    directory = temp / "experiments" / tag
    publish(directory, OUTPUT / "experiments" / tag)
    report.save_numbers(OUTPUT / "experiments" / tag / "report.csv", report.calculated(OUTPUT, [tag]))
    if tag == "e9":
        keep_set2(OUTPUT)


def build_one(action, temp):
    from measurements import discussion, final
    OUTPUT.mkdir(exist_ok=True)
    if action in TAGS:
        single_experiment(action, temp)
    elif action == "extract":
        for relative in FRAME_SETS:
            ensure_frames(OUTPUT, relative, temp, force=True)
    elif action == "final":
        ensure_frames(OUTPUT, "final/set1_05_frames", temp)
        if not (OUTPUT / "experiments/e9/panorama.png").is_file():
            single_experiment("e9", temp)
        final.render_set1(OUTPUT)
        final.keep_set2(OUTPUT)
    elif action == "discussion":
        for tag in CONTROLS:
            if not (OUTPUT / "experiments" / tag / "report.csv").is_file():
                single_experiment(tag, temp)
        discussion.generate(OUTPUT)
    complete(OUTPUT)


@contextmanager
def build_lock():
    path = ROOT / ".output.lock"
    try:
        locked = path.open("x", encoding="ascii")
    except FileExistsError:
        raise RuntimeError("Another build is active. Check .output.lock before retrying.") from None
    try:
        with locked:
            locked.write(str(os.getpid()))
        yield
    finally:
        path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    for tag, help_text in COMMANDS.items():
        group.add_argument("--"+tag, dest="action", action="store_const", const=tag, help=help_text)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=2,
                        help="Maximum parallel processes for --all (default 2)")
    if len(sys.argv) == 1:
        parser.print_help()
        return
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without Python optimization so all numeric checks execute.")
    if args.action == "verify":
        from verify import verify
        try:
            verify(OUTPUT)
        except (OSError, ValueError, KeyError) as exc:
            parser.exit(1, f"FAIL  {exc}\n")
        return
    try:
        import cv2, numpy, PIL
    except ImportError as exc:
        parser.error(f"{exc}. Install requirements.txt in the project environment.")
    if OUTPUT.is_symlink():
        parser.error("The output directory must be local.")
    with build_lock(), TemporaryDirectory(prefix=".output-build-", dir=ROOT) as temp:
        stage = Path(temp) / "new"
        stage.mkdir()
        if args.action == "all":
            build_all(stage, args.jobs)
            publish(stage, OUTPUT)
        else:
            build_one(args.action, stage)
    print(f"Completed --{args.action} in output/", flush=True)


if __name__ == "__main__":
    main()
