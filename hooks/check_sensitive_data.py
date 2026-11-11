"""Block commits containing IBANs, US bank numbers, or personal terms."""

import argparse
import re
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from tools.sensitive_data_detection import Finding, find_sensitive_data

ALLOW_MARKER = "sensitive-data: allow"

HUNK_HEADER = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)")


@dataclass(frozen=True)
class _AddedLines:
    """Consecutive lines one commit added to one file."""

    commit: str
    path: str
    first_line_number: int
    content: str


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", help="files (git pathspecs with --history)")
    parser.add_argument("--history", action="store_true", help="scan all git history")
    args = parser.parse_args(argv)

    check = check_commit_history if args.history else check_files
    reports = list(check(args.paths))
    for report in reports:
        print(report)
    if reports:
        print(f"\nAppend '{ALLOW_MARKER}' to a line to accept a false positive.")
    return 1 if reports else 0


def check_files(paths: list[str]) -> Iterator[str]:
    """Report sensitive data in the current content of each file."""
    for path in paths:
        content = Path(path).read_text(encoding="utf-8", errors="replace")
        yield from _report_findings(path, content, first_line_number=1)


def check_commit_history(pathspecs: list[str]) -> Iterator[str]:
    """Report sensitive data in lines added by any commit on any branch."""
    for added in _blocks_of_added_lines(pathspecs):
        location = f"{added.commit}:{added.path}"
        yield from _report_findings(location, added.content, added.first_line_number)


def _report_findings(
    location: str, content: str, first_line_number: int
) -> Iterator[str]:
    """Skip findings on lines carrying ALLOW_MARKER."""
    lines = content.split("\n")
    for finding in find_sensitive_data(content):
        line_index = content.count("\n", 0, finding.start)
        if ALLOW_MARKER in lines[line_index]:
            continue
        yield format_report(f"{location}:{first_line_number + line_index}", finding)


def _blocks_of_added_lines(pathspecs: list[str]) -> Iterator[_AddedLines]:
    """Parse `git log -p` into runs of consecutive '+' lines."""
    log = subprocess.run(
        ["git", "log", "--all", "-p", "--no-color", "--format=commit %h", "--", "."]
        + pathspecs,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    ).stdout
    commit = path = ""
    line_number = 0
    block_start = 0
    block: list[str] = []
    for line in log.splitlines():
        if line.startswith("+") and not line.startswith("+++ "):
            if not block:
                block_start = line_number
            block.append(line[1:])
            line_number += 1
            continue
        if block:
            yield _AddedLines(commit, path, block_start, "\n".join(block))
            block = []
        if line.startswith("commit "):
            commit = line.removeprefix("commit ")
        elif line.startswith("+++ "):
            path = line.removeprefix("+++ ").removeprefix("b/")
        elif hunk := HUNK_HEADER.match(line):
            line_number = int(hunk.group(1))
        elif line.startswith(" "):
            line_number += 1
    if block:
        yield _AddedLines(commit, path, block_start, "\n".join(block))


def format_report(location: str, finding: Finding) -> str:
    return f"{location}: {finding.kind} {mask(finding.value)}"


def mask(value: str) -> str:
    """Keep CI logs from re-leaking what was found."""
    if len(value) <= 6:
        return "*" * len(value)
    return value[:2] + "*" * (len(value) - 4) + value[-2:]


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
