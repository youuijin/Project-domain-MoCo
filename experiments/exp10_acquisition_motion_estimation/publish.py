"""Copy the native pilot tables and figures into the requested output directory."""

import argparse
import csv
import shutil
from pathlib import Path

from simulation_environment.common import ENV, read_json, write_json

HERE = Path(__file__).resolve().parent
TABLES = ("acquisition_validation", "detection_results", "adaptive_frames", "reference_selection",
          "motion_estimation", "temporal_tracking", "total_runtime")


def combine(paths, destination):
    columns, rows = {}, []
    for path in paths:
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            columns.update(dict.fromkeys(reader.fieldnames))
            rows.extend(reader)
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--excerpt", type=Path)
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    if args.source.resolve()==args.output.resolve():
        parser.error("Source and output must be different directories")
    args.output.mkdir(parents=True, exist_ok=True)
    for table in TABLES:
        paths = [args.source/f"{table}.csv"]
        if args.excerpt and table in ("temporal_tracking","total_runtime"):
            paths.append(args.excerpt/f"{table}.csv")
        combine(paths,args.output/f"{table}.csv")
    native = read_json(args.source/"progress.json")
    status = native["status"]
    required = {f"{case}/{trajectory}" for case in ("brainweb","shepp_logan")
                for trajectory in ("stationary","sudden","gradual","complex")}
    missing = sorted(required - set(native["completed"]))
    if status=="complete" and missing:
        status = "partial"
    progress = dict(status=status, completed=native["completed"], not_completed=missing,
                    native_run=native, native_source=str(args.source))
    unavailable = {}
    for case in sorted({item.split("/")[0] for item in missing}):
        activity = ENV/"phantoms"/case/"activity.nii.gz"
        if not activity.is_file():
            unavailable[case] = str(activity)
    if unavailable:
        progress["unavailable_activity"] = unavailable
    if args.excerpt:
        progress["tracking_excerpt"] = read_json(args.excerpt/"progress.json")
    write_json(args.output/"progress.json",progress)
    if (args.source/"figures").is_dir():
        shutil.copytree(args.source/"figures",args.output/"figures",dirs_exist_ok=True)


if __name__=="__main__":
    main()
