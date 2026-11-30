"""Report byte-for-byte duplicate files in a local document library.

The script is deliberately read-only. It first groups files by size and only
hashes files whose size occurs more than once, avoiding unnecessary I/O for
large libraries.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path


COPY_MARKERS = (
    re.compile(r"\s+\(\d+\)$", re.IGNORECASE),
    re.compile(r"\s+\[B\d+(?:-[^\]]+)?\]$", re.IGNORECASE),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Find exact duplicate files without modifying the source library."
    )
    parser.add_argument("source", type=Path, help="Library directory to scan")
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional JSON report path (parent directory must already exist)",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def keep_score(path: Path) -> tuple[int, int, str]:
    """Prefer names without obvious download/copy suffixes, then shorter names."""
    stem = path.stem
    marker_count = sum(bool(pattern.search(stem)) for pattern in COPY_MARKERS)
    return marker_count, len(path.name), str(path).casefold()


def build_report(source: Path) -> dict[str, object]:
    files = sorted(path for path in source.rglob("*") if path.is_file())
    by_size: dict[int, list[Path]] = defaultdict(list)
    for path in files:
        by_size[path.stat().st_size].append(path)

    by_hash: dict[str, list[Path]] = defaultdict(list)
    hashed_count = 0
    for same_size in by_size.values():
        if len(same_size) < 2:
            continue
        for path in same_size:
            by_hash[sha256(path)].append(path)
            hashed_count += 1

    groups = []
    recoverable_bytes = 0
    for digest, matches in sorted(by_hash.items()):
        if len(matches) < 2:
            continue
        ordered = sorted(matches, key=keep_score)
        size = ordered[0].stat().st_size
        recoverable_bytes += size * (len(ordered) - 1)
        groups.append(
            {
                "sha256": digest,
                "size_bytes": size,
                "keep_candidate": str(ordered[0]),
                "duplicate_candidates": [str(path) for path in ordered[1:]],
            }
        )

    return {
        "source": str(source.resolve()),
        "method": "file size followed by SHA-256; exact byte duplicates only",
        "file_count": len(files),
        "hashed_file_count": hashed_count,
        "duplicate_group_count": len(groups),
        "redundant_file_count": sum(
            len(group["duplicate_candidates"]) for group in groups
        ),
        "recoverable_bytes": recoverable_bytes,
        "groups": groups,
    }


def main() -> None:
    args = parse_args()
    source = args.source.resolve()
    if not source.is_dir():
        raise SystemExit(f"Source directory does not exist: {source}")

    report = build_report(source)
    rendered = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
