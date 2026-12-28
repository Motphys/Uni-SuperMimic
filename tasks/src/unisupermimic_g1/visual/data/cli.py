"""Command-line PHP dataset conversion and split helpers."""

from __future__ import annotations

import argparse

from .pack import pack_motion_library
from .php import convert_directory, split_clips
from .validate import validate_split


def main(argv: list[str] | None = None) -> None:
    """Convert PHP bundles or create a deterministic train/test split."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    convert = subparsers.add_parser("convert")
    convert.add_argument("--input", required=True)
    convert.add_argument("--output", required=True)
    convert.add_argument("--prefix", required=True)
    convert.add_argument("--max-sink", type=float, default=None)
    convert.add_argument("--overwrite", action="store_true")
    split = subparsers.add_parser("split")
    split.add_argument("--input", required=True)
    split.add_argument("--output", required=True)
    split.add_argument("--every", type=int, default=10)
    split.add_argument("--offset", type=int, default=4)
    validate = subparsers.add_parser("validate")
    validate.add_argument("--input", required=True)
    validate.add_argument("--expected-clips", type=int, default=None)
    validate.add_argument("--expected-variants", type=int, default=None)
    pack = subparsers.add_parser("pack")
    pack.add_argument("--input", required=True)
    pack.add_argument("--output", required=True)
    pack.add_argument("--expected-clips", type=int, default=None)
    args = parser.parse_args(argv)
    if args.command == "convert":
        print(
            convert_directory(
                args.input,
                args.output,
                args.prefix,
                max_sink=args.max_sink,
                overwrite=args.overwrite,
            )
        )
    elif args.command == "split":
        print(split_clips(args.input, args.output, every=args.every, offset=args.offset))
    elif args.command == "validate":
        print(
            validate_split(
                args.input,
                expected_clips=args.expected_clips,
                expected_variants=args.expected_variants,
            )
        )
    else:
        print(pack_motion_library(args.input, args.output, expected_clips=args.expected_clips))


if __name__ == "__main__":
    main()
