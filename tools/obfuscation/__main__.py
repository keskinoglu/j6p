"""Obfuscate sensitive values in a file so it can serve as a development fixture."""

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

from tools.obfuscation.pdf_format import obfuscate_pdf
from tools.sensitive_data_detection import Finding

Obfuscator = Callable[[Path, Path], list[Finding]]

OBFUSCATORS_BY_SUFFIX: dict[str, Obfuscator] = {
    ".pdf": obfuscate_pdf,
}


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument(
        "-o", "--output", type=Path, help="default: <source>.obfuscated<suffix>"
    )
    args = parser.parse_args(argv)

    suffix = args.source.suffix.lower()
    obfuscator = OBFUSCATORS_BY_SUFFIX.get(suffix)
    if obfuscator is None:
        supported = ", ".join(OBFUSCATORS_BY_SUFFIX)
        parser.error(f"unsupported file type {suffix!r}; supported: {supported}")
    destination = args.output or args.source.with_suffix(f".obfuscated{suffix}")

    remaining = obfuscator(args.source, destination)

    print(f"Wrote {destination}")
    for finding in remaining:
        print(f"Still present: {finding.kind}")
    return 1 if remaining else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
