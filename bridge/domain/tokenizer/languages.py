"""Which language each word of a row is in.

A row is one string. Its words are its maximal runs of non-whitespace, and every word
carries a language code. Both tokenizers and the dataset read a row through this module, so
they cannot disagree about where a word starts or which language it is in.

A word's code may carry a pronunciation number, ``EN:2``: which of the pronunciations its
language's lexicon lists for that word phonology uses, counted from 1. The number is not
part of the language, so ``EN`` and ``EN:2`` are one language.
"""

import re
import unicodedata
from collections.abc import Sequence

SUPPORTED_LANGUAGES = ("EN", "ES")
# The code of a row whose language was never given. It covers a whole row or none of it.
UNSPECIFIED = "--"

# One row's languages as a caller writes them: one code for every word (``"EN"``), one code
# per word (``"EN EN ES"``, or a list or tuple of codes), or ``None`` for unspecified. A
# real code may carry a pronunciation number (``"EN EN:2 ES"``).
type RowLanguages = str | Sequence[str | None] | None
# The languages of one tokenizer call: one entry per row, or ``None`` for no language at all.
type Languages = Sequence[RowLanguages] | None

_WORD = re.compile(r"\S+")
_NUMBER = re.compile(r"[1-9][0-9]*")


def split_words(text: str) -> list[re.Match[str]]:
    """The words of ``text``, in order: each match is one word and knows its offset."""
    return list(_WORD.finditer(text))


def per_word_languages(text: str, languages: RowLanguages = None) -> tuple[str, ...]:
    """One upper-case language code per word of ``text``, each keeping the pronunciation
    number it was written with (``EN:2``). :func:`split_number` parts the two.

    A single code covers every word. ``None`` and ``"--"`` both mean unspecified, for the
    row or as a word's code, and unspecified is a property of the whole row: beside a real
    code it raises. A number belongs to one word, so a single numbered code covers a row
    of exactly one word. A row with no words still opens with a language token, so it takes one
    code and returns one.

    Raises ``ValueError`` for anything but a string, a list or a tuple, which are the forms
    whose order is the word order; for no code at all; for an unsupported code; for a
    count that is neither one nor the number of words; and for a number in a form
    :func:`split_number` refuses, or on a single code covering no word or several.
    """
    n_words = len(split_words(text))
    if languages is None:
        return (UNSPECIFIED,) * max(n_words, 1)
    if not isinstance(languages, str | list | tuple):
        raise ValueError(
            f"Languages are a string, a list or a tuple of codes, got {languages!r} for {text!r}"
        )

    codes = (
        languages.split()
        if isinstance(languages, str)
        else [UNSPECIFIED if code is None else code for code in languages]
    )
    if not codes:
        raise ValueError(f"No language code given for {text!r}")
    if not all(isinstance(code, str) for code in codes):
        raise ValueError(f"A language code is a string, got {languages!r} for {text!r}")
    codes = [code.upper() for code in codes]
    bare = {split_number(code)[0] for code in codes}
    invalid = sorted(bare - {*SUPPORTED_LANGUAGES, UNSPECIFIED})
    if invalid:
        raise ValueError(
            f"Invalid languages: {invalid}. Supported languages are: {list(SUPPORTED_LANGUAGES)}"
        )
    if UNSPECIFIED in bare and bare != {UNSPECIFIED}:
        raise ValueError(
            f"{UNSPECIFIED!r} means the whole row is unspecified and cannot sit beside a "
            f"language: {codes} for {text!r}"
        )
    if len(codes) == 1:
        if ":" in codes[0] and n_words != 1:
            raise ValueError(
                f"A pronunciation number belongs to one word, and {codes[0]!r} is the one "
                f"code for the {n_words} words of {text!r}"
            )
        return tuple(codes) * max(n_words, 1)
    if len(codes) != n_words:
        raise ValueError(f"{len(codes)} language codes for {n_words} words in {text!r}: {codes}")
    return tuple(codes)


def split_number(code: str) -> tuple[str, int]:
    """``"EN:2"`` as ``("EN", 2)``. A code with no number has 1, the first pronunciation
    its lexicon lists.

    Raises ``ValueError`` for anything after a colon but a positive decimal integer
    (``EN:0``, ``EN:x``, ``EN:1:2``, ``EN:``), for a number with no code (``:2``), and for
    a number on ``--``, which names no lexicon.
    """
    if ":" not in code:
        return code, 1
    bare, _, number = code.partition(":")
    if bare == UNSPECIFIED:
        raise ValueError(
            f"{UNSPECIFIED!r} names no lexicon, so it takes no pronunciation number: {code!r}"
        )
    # ``str.isdigit`` and ``int`` also accept digits outside ASCII, a sign and spaces.
    if not bare or not _NUMBER.fullmatch(number):
        raise ValueError(
            f"A pronunciation number is a language code, a colon and a positive whole "
            f"number, as in 'EN:2', got {code!r}"
        )
    return bare, int(number)


def per_row_languages(texts: list[str], languages: Languages = None) -> list[tuple[str, ...]]:
    """The per-word languages of every row of one tokenizer call.

    ``texts`` is a list of rows. ``languages`` is a list or tuple holding one entry per row,
    each in a form :func:`per_word_languages` accepts, or ``None`` to leave every row
    unspecified::

        ["no me", "la con"],  ["ES", "EN"]            "no me" in ES, "la con" in EN
        ["no me", "la con"],  ["ES EN", None]         "no" in ES, "me" in EN; "la con" unspecified
        ["no me", "la con"],  [("ES", "EN"), "EN"]    the same first row, "la con" in EN

    One string is not read as a code for every row: it raises, since a row's own entry may
    be a string of several codes.
    """
    _require_rows(texts)
    if languages is None:
        languages = [None] * len(texts)
    elif not isinstance(languages, list | tuple):
        raise ValueError(
            f"Languages are a list or a tuple with one entry per row, got {languages!r}"
        )
    elif len(languages) != len(texts):
        raise ValueError(f"{len(languages)} language entries for {len(texts)} rows")
    return [per_word_languages(row, entry) for row, entry in zip(texts, languages, strict=True)]


def read_rows(
    texts: list[str], languages: Languages = None
) -> list[tuple[str, tuple[str, ...], tuple[int, ...]]]:
    """Every row of one tokenizer call in Unicode NFC, beside the language of each word,
    as a bare code, and its pronunciation number.

    An accented letter can arrive as one code point or as its base letter followed by a
    combining mark. The character vocabulary and the lexicons hold the one code point, so
    a row is composed before either tokenizer reads it, and words are counted on the
    composed row. ``texts`` and ``languages`` are as for :func:`per_row_languages`.
    """
    _require_rows(texts)
    rows = [unicodedata.normalize("NFC", row) for row in texts]
    read = []
    for row, codes in zip(rows, per_row_languages(rows, languages), strict=True):
        parted = [split_number(code) for code in codes]
        read.append((row, tuple(c for c, _ in parted), tuple(n for _, n in parted)))
    return read


def _require_rows(texts: list[str]) -> None:
    if not isinstance(texts, list) or not all(isinstance(row, str) for row in texts):
        raise TypeError("The rows to encode are a list of strings")
