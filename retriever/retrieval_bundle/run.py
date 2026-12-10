"""Build deduplicated Top-5 references from saved group-role/region predictions."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from retrieval_bundle.references import build
else:
    from .references import build


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--predictions", type=Path, required=True,
        help="Saved inference JSON array; source_context_path files must be accessible",
    )
    parser.add_argument(
        "--context-root", type=Path,
        help="Base directory for relative source_context_path entries (default: current directory)",
    )
    parser.add_argument(
        "--pool", type=Path, required=True,
        help="train candidate pool (retrieval_pool_train.json)",
    )
    parser.add_argument(
        "--output", type=Path, required=True,
        help="Top-5 JSON destination; an existing file is replaced",
    )
    parser.add_argument(
        "--audit", type=Path, required=True,
        help="Provenance and clipping/supplied-salvage report",
    )
    parser.add_argument(
        "--dedup-unit", choices=("text_element", "word"), default="text_element",
        help="what the 0.7 text-overlap de-duplication counts: whole text elements (what the "
             "released test references were built with) or words",
    )
    args = parser.parse_args(argv)
    build(args.predictions, args.pool, args.output, args.audit, context_root=args.context_root,
          dedup_unit=args.dedup_unit)


if __name__ == "__main__":
    main()
