"""Command line interface for the local inspector."""

import argparse
import json
import sys
from pathlib import Path

from .backup import inspect_backups


def main(argv=None):
    parser = argparse.ArgumentParser(prog="aeroprep", description="Inspect CVAT image task backups.")
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="Check one or more full backup ZIPs")
    inspect.add_argument("backups", type=Path, nargs="+", metavar="ZIP")
    inspect.add_argument("--report", type=Path, help="Write the detailed JSON report to this path")
    args = parser.parse_args(argv)

    if args.report and args.report.suffix.lower() != ".json":
        parser.error("--report requires a .json path")

    report = inspect_backups(args.backups)
    for task in report["tasks"]:
        print(
            f"{task['archive']}: {task['frame_count']} images, "
            f"{len(task['labels'])} classes, {len(task['unlabeled_frames'])} unlabeled, "
            f"{len(task['warnings'])} warnings"
        )
    for failure in report["errors"]:
        print(f"{failure['archive']}: {failure['message']}", file=sys.stderr)
    print(f"Exact duplicate groups: {len(report['exact_duplicate_groups'])}")

    if args.report:
        try:
            with args.report.open("x", encoding="utf-8") as output:
                json.dump(report, output, ensure_ascii=True, allow_nan=False, indent=2)
                output.write("\n")
        except OSError as error:
            print(f"Cannot write report: {error}", file=sys.stderr)
            return 2
        print(f"Report: {args.report}")
    return int(bool(report["errors"]))


if __name__ == "__main__":
    sys.exit(main())
