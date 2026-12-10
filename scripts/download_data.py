"""Download the MutaBench Hugging Face dataset splits and verify distributable artifacts."""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mutabench.data import (  # noqa: E402
    SPLIT_PATTERNS,
    download_split,
    sha256_file as sha,
    verify_pinned_artifacts as verify_artifacts,
)

__all__ = ["sha", "verify_artifacts", "main"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--split",
        choices=sorted(SPLIT_PATTERNS),
        default=None,
        help="Dataset split to fetch (default: full unless --tables-only is set)",
    )
    parser.add_argument(
        "--tables-only",
        action="store_true",
        help="Fetch query/label tables and manifests without large archives",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output directory")
    split = args.split or ("tables" if args.tables_only else "full")
    res = download_split(split=split, output_dir=args.output)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
