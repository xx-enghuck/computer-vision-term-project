"""Compare a generated tree to the previously checked submission, using only the standard library."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import report_numbers as report
from results_page import markdown
from layout import FRAMES, FRAME_SETS, MANIFEST, RESULTS, ROOT, SRC, experiment_dir


def digest(rows):
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify(root):
    from reproduce import manifest, require_frames, sha
    reference = json.loads((SRC / "reference.json").read_bytes())
    check((root / MANIFEST).is_file(), "Missing output manifest. Run ./run.sh --all first.")
    stored = json.loads((root / MANIFEST).read_bytes())
    actual = manifest(root)
    changed = [n for n in sorted(stored.keys() | actual.keys()) if stored.get(n) != actual.get(n)]
    check(not changed, f"Files differ from the generated manifest: {changed[:8]}")
    for name, expected in reference["source_sha256"].items():
        check(sha(ROOT / name) == expected, f"Source input changed: {name}")
    print(f"OK  {len(actual)} generated files plus manifest, two source videos, assignment scripts and checkpoints")

    # Check against a separate fingerprint taken before this clean build.
    # Decode gzip before hashing to ignore the timestamp used by earlier compressors.
    different = []
    for name, expected in reference["output_sha256"].items():
        path = root / name
        if not path.is_file():
            different.append(name)
            continue
        observed = (hashlib.sha256(gzip.decompress(path.read_bytes())).hexdigest()
                    if name.endswith(".gz") else actual.get(name))
        if observed != expected:
            different.append(name)
    for name, fields in reference["control_columns"].items():
        with (root / name).open(encoding="utf-8-sig", newline="") as stream:
            values = [[row[field] for field in fields["columns"]] for row in csv.DictReader(stream)]
        if digest(values) != fields["digest"]:
            different.append(name)

    for folder in FRAME_SETS:
        require_frames(root / FRAMES / folder)
    counts = [len(list((root / FRAMES / folder).glob("frame_*.jpg"))) for folder in FRAME_SETS]
    check(counts == [3, 4, 103], f"Unexpected extraction sizes: {counts}")

    total = 0
    for tag in report.TAGS:
        folder = root / experiment_dir(tag)
        rows = report.Data(root).rows(f"{tag}/table.csv")
        check(len(rows) == reference["table_rows"][tag], f"{tag}: wrong row count")
        total += len(rows)
        summary = json.loads((folder / "summary.json").read_bytes())
        check(summary["experiment"] == tag and summary["rows"] == len(rows), f"{tag}: inconsistent metadata")
        check(all((folder / item).is_file() for item in summary["files"]), f"{tag}: missing output")
        check((ROOT / summary["prediction_file"]).read_bytes() == (folder / "details/prediction.json").read_bytes(),
              f"{tag}: prediction differs from its input")
        for field in ("folder", "video", "checkpoints"):
            check(field not in summary or (ROOT / summary[field]).exists(), f"{tag}: unresolved {field}")
        check((folder / "figure.png").is_file(), f"{tag}: missing figure")

    calculated = report.calculated(root)
    evidence = {file for row in calculated for file in row[-1].split(" + ")}
    missing = sorted(file for file in evidence if not (ROOT / file).is_file())
    check(not missing, f"Missing files cited in report_numbers.csv: {missing}")
    check((root / RESULTS / "RESULTS.md").read_text(encoding="utf-8") == markdown(calculated),
          "RESULTS.md is stale")
    for category, expected in reference["report_values"].items():
        numbers = [list(row[:5]) for row in calculated if row[0] == category]
        check(len(numbers) == expected["count"] and digest(numbers) == expected["digest"],
              f"Reported measurements changed in {category}. Compare results/report_numbers.csv.")
    with TemporaryDirectory() as tmp:
        file = Path(tmp) / "numbers.csv"
        report.save_numbers(file, calculated)
        check(file.read_bytes() == (root / RESULTS / "report_numbers.csv").read_bytes(), "Combined report is stale")
        for tag in report.TAGS:
            report.save_numbers(file, report.calculated(root, [tag]))
            check(file.read_bytes() == (root / experiment_dir(tag) / "report.csv").read_bytes(),
                  f"{tag}: report.csv is stale")
    print(f"OK  {len(report.TAGS)} experiments, {total} primary rows, "
          f"{sum(r[0] == '표' for r in calculated)} table values and {sum(r[0] == '보조' for r in calculated)} supporting values")
    check(not different, f"Strict reference mismatch in {len(different)} files: {different[:8]}. "
          "Check codec, operating system and NumPy build before interpreting numeric differences.")
    print("OK  3 + 4 + 103 JPEGs, extraction summaries, statistics and both panoramas")
    print("PASS  Clean-build reference checks complete.")
