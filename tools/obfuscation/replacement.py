"""Replace sensitive values with recognizable, shape-preserving sequences."""

from collections.abc import Callable
from string import ascii_lowercase

DIGIT_SEQUENCE = "1234567890"  # sensitive-data: allow

Replacer = Callable[[str], str]


def make_offset_sequence_replacer() -> Replacer:
    """Return a replacer that gives each distinct value its own offset sequence."""
    offsets_by_value: dict[str, int] = {}

    def replace(value: str) -> str:
        offset = offsets_by_value.setdefault(value.casefold(), len(offsets_by_value))
        return _offset_sequence(value, offset)

    return replace


def is_offset_sequence(value: str) -> bool:
    """Tell whether value looks like the output of an offset-sequence replacer."""
    letters = [char.lower() for char in value if char.isalpha()]
    digits = [char for char in value if char.isdecimal()]
    if not letters and not digits:
        return False
    return _is_cyclic_run(letters, ascii_lowercase) and _is_cyclic_run(
        digits, DIGIT_SEQUENCE
    )


def _offset_sequence(value: str, offset: int) -> str:
    letter_position = digit_position = offset
    replaced: list[str] = []
    for char in value:
        if char.isalpha():
            letter = ascii_lowercase[letter_position % len(ascii_lowercase)]
            replaced.append(letter.upper() if char.isupper() else letter)
            letter_position += 1
        elif char.isdecimal():
            replaced.append(DIGIT_SEQUENCE[digit_position % len(DIGIT_SEQUENCE)])
            digit_position += 1
        else:
            replaced.append(char)
    return "".join(replaced)


def _is_cyclic_run(chars: list[str], alphabet: str) -> bool:
    if not chars:
        return True
    if any(char not in alphabet for char in chars):
        return False
    start = alphabet.index(chars[0])
    return all(
        char == alphabet[(start + step) % len(alphabet)]
        for step, char in enumerate(chars)
    )
