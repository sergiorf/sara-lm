"""Move the verified extra copies listed in a duplicate audit on Windows."""

import argparse
import json
import os
from pathlib import Path

from audit_library_duplicates import sha256


def checked_file(value, library, size, digest, seen):
    path = Path(value)
    if not path.is_absolute() or not path.is_relative_to(library):
        raise ValueError(f"File is outside the audited library: {path}")
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError(f"Expected an ordinary file in the audited library: {path}")
    if path in seen:
        raise ValueError(f"File appears more than once in the report: {path}")
    seen.add(path)
    if path.stat().st_size != size or sha256(path) != digest:
        raise ValueError(f"File differs from the audit: {path}")
    return path


def build_plan(report, quarantine):
    library = Path(report["source"])
    if not library.is_absolute() or library.resolve(strict=True) != library or not library.is_dir():
        raise ValueError(f"Expected an ordinary library directory: {library}")
    if quarantine.is_relative_to(library):
        raise ValueError("Choose a quarantine folder outside the audited library.")
    if quarantine.exists() or not quarantine.parent.is_dir():
        raise ValueError("Choose a new quarantine folder whose parent already exists.")
    if quarantine.parent.stat().st_dev != library.stat().st_dev:
        raise ValueError("Choose a quarantine folder on the same volume as the library.")

    seen = set()
    moves = []
    for group in report["groups"]:
        size = group["size_bytes"]
        digest = group["sha256"]
        checked_file(group["keep_candidate"], library, size, digest, seen)
        for value in group["duplicate_candidates"]:
            extra = checked_file(value, library, size, digest, seen)
            if extra.stat().st_dev != quarantine.parent.stat().st_dev:
                raise ValueError(f"File is on a different volume: {extra}")
            moves.append((extra, quarantine / extra.relative_to(library)))
    return moves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="JSON from audit_library_duplicates.py")
    parser.add_argument("--quarantine", type=Path, required=True, help="New folder outside the library")
    parser.add_argument("--apply", action="store_true", help="Move files after verification")
    args = parser.parse_args()

    moved = 0
    try:
        if args.apply and os.name != "nt":
            raise ValueError("Apply requires Windows, where rename refuses to overwrite.")
        report = json.loads(args.report.read_text(encoding="utf-8-sig"))
        quarantine = args.quarantine.resolve()
        moves = build_plan(report, quarantine)
        if args.apply and moves:
            quarantine.mkdir()
        for source, target in moves:
            if args.apply:
                target.parent.mkdir(parents=True, exist_ok=True)
                source.rename(target)
                moved += 1
                print(f"Moved: {source} -> {target}")
            else:
                print(f"Would move: {source} -> {target}")
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(f"Stopped after moving {moved} file(s): {error}") from None

    if args.apply:
        print(f"Moved {moved} duplicate file(s).")
    else:
        print(f"Preview: {len(moves)} verified duplicate file(s). No files moved.")


if __name__ == "__main__":
    main()
