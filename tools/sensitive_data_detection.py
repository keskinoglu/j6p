"""Find IBANs, US bank numbers, and personal terms in text."""

import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cache
from itertools import chain
from pathlib import Path

_SENSITIVE_TERMS_FILE = Path(".sensitive-terms")

# Total IBAN length per country, from the SWIFT IBAN Registry.
_IBAN_LENGTHS = {
    "AD": 24, "AE": 23, "AL": 28, "AT": 20, "AZ": 28, "BA": 20, "BE": 16,
    "BG": 22, "BH": 22, "BR": 29, "BY": 28, "CH": 21, "CR": 22, "CY": 28,
    "CZ": 24, "DE": 22, "DK": 18, "DO": 28, "EE": 20, "EG": 29, "ES": 24,
    "FI": 18, "FO": 18, "FR": 27, "GB": 22, "GE": 22, "GI": 23, "GL": 18,
    "GR": 27, "GT": 28, "HR": 21, "HU": 28, "IE": 22, "IL": 23, "IQ": 23,
    "IS": 26, "IT": 27, "JO": 30, "KW": 30, "KZ": 20, "LB": 28, "LC": 32,
    "LI": 21, "LT": 20, "LU": 20, "LV": 21, "MC": 27, "MD": 24, "ME": 22,
    "MK": 19, "MR": 27, "MT": 31, "MU": 30, "NL": 18, "NO": 15, "PK": 24,
    "PL": 28, "PS": 29, "PT": 25, "QA": 29, "RO": 24, "RS": 22, "SA": 24,
    "SC": 31, "SE": 24, "SI": 19, "SK": 24, "SM": 27, "ST": 25, "SV": 28,
    "TL": 23, "TN": 24, "TR": 26, "UA": 29, "VA": 22, "VG": 24, "XK": 20,
}  # fmt: skip

# Zero-width lookahead so every start position is tried, including overlapping ones.
_IBAN_CANDIDATE = re.compile(r"(?<![A-Z0-9])(?=([A-Z]{2}\d{2}(?: ?[A-Z0-9]){11,32}))")
_ROUTING_NUMBER_CANDIDATE = re.compile(r"(?<![\d.])\d{9}(?!\d)")
_ROUTING_NUMBER_PREFIXES = {
    *range(1, 13),  # Federal Reserve banks
    *range(21, 33),  # thrift institutions
    *range(61, 73),  # electronic transactions
    80,  # traveler's cheques
}
# US account numbers have no standard format or checksum; below 8 digits
# this matches years, form numbers, and amounts.
_ACCOUNT_NUMBER_CANDIDATE = re.compile(r"(?<![\d.])\d{8,17}(?!\d)")

# A hyphen ending a line, or an invisible soft hyphen anywhere, joins the word
# around it; any other whitespace run, line breaks included, counts as one space.
_LINE_BREAK_OR_WHITESPACE = re.compile(r"­[^\S\n]*(?:\n\s*)?|-[^\S\n]*\n\s*|\s+")


@dataclass(frozen=True)
class Finding:
    """A sensitive value at start:end of the text it was found in."""

    kind: str
    value: str  # as joined: "Jane Pub-\nlic" is reported as "Jane Public"
    start: int
    end: int

    def overlaps(self, other: "Finding") -> bool:
        return self.start < other.end and other.start < self.end


def find_sensitive_data(text: str) -> list[Finding]:
    """Find sensitive values in text order."""
    joined, original_offsets = _join_broken_lines(text)
    # Most specific first: an IBAN also contains an account-number-like run.
    candidates = chain(
        find_ibans(joined),
        find_routing_numbers(joined),
        find_account_numbers(joined),
        find_sensitive_terms(joined),
    )
    kept: list[Finding] = []
    for finding in candidates:
        if not any(finding.overlaps(earlier) for earlier in kept):
            kept.append(finding)
    in_text_order = sorted(kept, key=lambda finding: finding.start)
    return [_in_original_text(finding, original_offsets) for finding in in_text_order]


def _join_broken_lines(text: str) -> tuple[str, list[int]]:
    """Return the joined text and, per joined character, its offset in text."""
    joined: list[str] = []
    original_offsets: list[int] = []
    position = 0
    for match in _LINE_BREAK_OR_WHITESPACE.finditer(text):
        joined.extend(text[position : match.start()])
        original_offsets.extend(range(position, match.start()))
        if match.group()[0].isspace():
            joined.append(" ")
            original_offsets.append(match.start())
        position = match.end()
    joined.extend(text[position:])
    original_offsets.extend(range(position, len(text)))
    return "".join(joined), original_offsets


def _in_original_text(finding: Finding, original_offsets: list[int]) -> Finding:
    return Finding(
        finding.kind,
        finding.value,
        original_offsets[finding.start],
        original_offsets[finding.end - 1] + 1,
    )


def find_ibans(text: str) -> Iterable[Finding]:
    r"""Find IBANs with a valid country length and checksum in text as given.

    Single spaces between characters are allowed (# = digit):
    Found:  "DE####################", "DE## #### #### #### #### ##"
    Missed: "DE## ####\n#### #### #### ##", "DE##  #### #### #### #### ##"
    """
    for match in _IBAN_CANDIDATE.finditer(text):
        compact = match.group(1).replace(" ", "")
        expected_length = _IBAN_LENGTHS.get(compact[:2])
        if expected_length and _is_valid_iban(compact[:expected_length]):
            end = _end_of_compact_prefix(text, match.start(), expected_length)
            yield Finding("IBAN", compact[:expected_length], match.start(), end)


def _is_valid_iban(compact: str) -> bool:
    """Check country length and ISO 13616 mod-97 checksum."""
    if len(compact) != _IBAN_LENGTHS.get(compact[:2]):
        return False
    rearranged = compact[4:] + compact[:4]
    return int("".join(str(int(char, 36)) for char in rearranged)) % 97 == 1


def _end_of_compact_prefix(text: str, start: int, length: int) -> int:
    end = start
    while length:
        if text[end] != " ":
            length -= 1
        end += 1
    return end


def find_routing_numbers(text: str) -> Iterable[Finding]:
    r"""Find 9-digit US routing numbers with a valid ABA checksum in text as given.

    (# = digit)
    Found:  "#########", "routing:#########"
    Missed: "####-\n#####", "### ### ###", "1.#########"
    """
    for match in _ROUTING_NUMBER_CANDIDATE.finditer(text):
        if _is_valid_routing_number(match.group()):
            yield Finding("US routing number", match.group(), *match.span())


def _is_valid_routing_number(digits: str) -> bool:
    """Check ABA prefix range and 3-7-1 weighted checksum."""
    if int(digits[:2]) not in _ROUTING_NUMBER_PREFIXES:
        return False
    weights = (3, 7, 1) * 3
    return sum(w * int(d) for w, d in zip(weights, digits)) % 10 == 0


def find_account_numbers(text: str) -> Iterable[Finding]:
    r"""Find runs of 8-17 digits, possible US account numbers, in text as given.

    (# = digit)
    Found:  "###########", "acct:###########"
    Missed: "#####-\n######", "#### #### ###", "#######", "1.########"
    """
    for match in _ACCOUNT_NUMBER_CANDIDATE.finditer(text):
        yield Finding("possible US account number", match.group(), *match.span())


def find_sensitive_terms(text: str) -> Iterable[Finding]:
    r"""Find whole-word, case-insensitive .sensitive-terms matches in text as given.

    With the term "Jane Public":
    Found:  "Jane Public", "JANE PUBLIC,"
    Missed: "Jane\nPublic", "Jane  Public", "Jane Pub-\nlic", "JanePublic"
    """
    pattern = _sensitive_terms_pattern()
    if pattern is None:
        return
    for match in pattern.finditer(text):
        yield Finding("sensitive term", match.group(), *match.span())


@cache
def _sensitive_terms_pattern() -> re.Pattern[str] | None:
    """Read and compile once; callers check many chunks."""
    # Terms get the same whitespace collapsing as the text they're matched against.
    terms = [" ".join(term.split()) for term in _load_sensitive_terms()]
    if not terms:
        return None
    return re.compile(
        r"\b(?:" + "|".join(map(re.escape, terms)) + r")\b", re.IGNORECASE
    )


def _load_sensitive_terms() -> list[str]:
    if not _SENSITIVE_TERMS_FILE.is_file():
        return []
    text = _SENSITIVE_TERMS_FILE.read_text(encoding="utf-8")
    lines = (line.strip() for line in text.splitlines())
    return [line for line in lines if line and not line.startswith("#")]
