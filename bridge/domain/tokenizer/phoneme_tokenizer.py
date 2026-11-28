import functools
import json
import logging
import os
import re
import unicodedata

import torch

from bridge.core.phonreps import LANGUAGE_TOKENS, load_phoneme_table
from bridge.domain.datamodels.encodings import Target, Tokens, pad_rows
from bridge.domain.tokenizer.languages import (
    UNSPECIFIED,
    Languages,
    read_rows,
    split_words,
)
from bridge.utils import device_manager, get_project_root

logger = logging.getLogger(__name__)


@functools.cache
def _load_lexicon(directory: str, lang_codes: tuple[str, ...]) -> dict[str, dict[str, list]]:
    """Parse the pronunciation lexicons once per process.

    Reading them costs ~1 s and ~80 MB, and every ``PhonemeTokenizer`` wants the same
    result. The returned dict is shared, so callers must treat it as read-only.
    """
    return PhonemeTokenizer._read_multilingual_vocab(directory, lang_codes)


# Marks that are written and not spoken: sentence punctuation, quotes, brackets, the hyphen
# and the dashes. A symbol that stands for a word, such as ``&``, ``%`` or a digit, is not
# one: it has a pronunciation the lexicon would have to supply.
SILENT_MARKS = ".,;:!?\u00bf\u00a1'\"()[]{}-\u2013\u2014\u2026\u201c\u201d\u2018\u2019\u00ab\u00bb"
_JOINS = re.compile("[-\u2013\u2014]+")


def _lexicon_key(word: str) -> str:
    """The spelling a word is filed under and looked up by.

    Composed here as well as in ``read_rows``: a key is read from a lexicon file as
    written, and a caller's own file may hold it decomposed. The lexicons write the
    apostrophe as ``'``, so the typographic one (U+2019) is read as it.
    """
    return unicodedata.normalize("NFC", word.lower()).replace("\u2019", "'")


class PhonemeTokenizer:
    """PhonemeTokenizer converts words to phoneme *row* ids using per-language
    pronunciation lexicons (shipped under ``bridge/core/pronunciation_lexicons/``) and
    the phonetic feature table at ``bridge/core/phonreps.csv``.

    :meth:`encode_input` and :meth:`encode_target` emit ``(batch, sequence)`` row ids, the
    same shape the character tokenizer emits for orthography, and :meth:`decode` reads
    them back. A row's features are ``phoneme_table.features_of(row)``.

    The tokenizer is multilingual by default: supply ``lang_codes`` to control which
    language lexicons are loaded, and pass ``languages`` to either encoder to say which
    language each word is in.
    """

    def __init__(
        self,
        lang_codes: list[str] | None = None,
        custom_cmudict_path: str | None = None,
    ):
        self.device = device_manager.device
        # Recorded so a caller sharing this tokenizer can check it matches their config.
        self.custom_cmudict_path = custom_cmudict_path

        # Row ids from this table are every phonological id this tokenizer emits; see
        # PhonemeTable for the row-space / feature-space distinction.
        self.phoneme_table = load_phoneme_table(device=self.device)
        self._name_of_row = list(self.phoneme_table.row_index)

        # Shape: {word: {lang_code: [[phonemes], ...]}}. Shared across instances, so the
        # custom-dictionary overrides below copy rather than mutate it.
        self.pronunciation_dict = self._load_multilingual_vocab(lang_codes=lang_codes)

        # Optional custom CMU dict: same nested-by-language shape as the lexicons, used
        # to override / extend the bundled lexicons.
        custom_prons: dict = {}
        if custom_cmudict_path:
            if os.path.isfile(custom_cmudict_path):
                try:
                    with open(custom_cmudict_path) as f:
                        custom_prons = json.load(f)
                except Exception as e:
                    logger.warning(f"Failed to load custom CMU dict at {custom_cmudict_path}: {e}")
            else:
                logger.warning(f"Custom CMU dict not found at {custom_cmudict_path}")

        if custom_prons:
            self.pronunciation_dict = dict(self.pronunciation_dict)
            for word, langs in custom_prons.items():
                merged = dict(self.pronunciation_dict.get(_lexicon_key(word), {}))
                merged.update({lang.lower(): pron for lang, pron in langs.items()})
                self.pronunciation_dict[_lexicon_key(word)] = merged

        self.vocabulary_size = self.phoneme_table.vocab_size

    def _load_multilingual_vocab(
        self,
        directory: str | None = None,
        lang_codes: list[str] | None = None,
    ) -> dict[str, dict[str, list]]:
        """Cached wrapper. See :func:`_load_lexicon`."""
        if directory is None:
            directory = os.path.join(get_project_root(), "bridge/core/pronunciation_lexicons")
        return _load_lexicon(directory, tuple(lang_codes) if lang_codes else ("en", "es"))

    @staticmethod
    def _read_multilingual_vocab(
        directory: str,
        lang_codes: tuple[str, ...],
    ) -> dict[str, dict[str, list]]:
        """Load language-specific JSON lexicons into a unified ``{word: {lang: [variants]}}`` dict.

        Each file under ``directory`` is named ``<iso639_two_letter_code>.json`` and contains
        ``{word: [[phoneme, ...], ...]}`` (a list of variant pronunciations). Only files whose
        language code appears in ``lang_codes`` are loaded; the default is ``["en", "es"]``.
        """
        vocab: dict[str, dict[str, list]] = {}
        if not os.path.isdir(directory):
            logger.error(f"Pronunciation lexicon directory not found: {directory}")
            return vocab

        for filename in sorted(os.listdir(directory)):
            if not filename.endswith(".json"):
                continue
            lang_code = filename.rsplit(".", 1)[0].lower()
            if len(lang_code) != 2:
                logger.warning(
                    f"Skipping {filename}: filename stem must be a two-letter ISO 639 code."
                )
                continue
            if lang_code not in lang_codes:
                continue

            with open(os.path.join(directory, filename), encoding="utf-8") as f:
                lang_dict = json.load(f)

            for word, pronunciations in lang_dict.items():
                vocab.setdefault(_lexicon_key(word), {})[lang_code] = pronunciations

        return vocab

    def _spoken_as(self, word: str, lexicon: str) -> list[list[list[str]]] | None:
        """The lexicon entries a written word is spoken as, in order, each a list of
        pronunciations. ``None`` if the word cannot be spoken.

        The lexicon decides which marks belong to a word. Of the spellings left by taking
        :data:`SILENT_MARKS` off the word's two ends, the longest one the lexicon holds
        is the word: ``goin',`` is ``goin'``, ``mr.`` is ``mr.`` and ``(read)`` is
        ``read``. A mark inside a word is never taken out, so ``don't`` and ``o'clock``
        are looked up whole.

        A word of marks alone is spoken as nothing, an empty list. A word the lexicon
        does not hold whole is spoken as its parts when hyphens or dashes join it, one
        entry a part: ``well-known`` is ``well`` then ``known``.
        """
        key = _lexicon_key(word)
        whole = self.pronunciation_dict.get(key)
        if whole is not None and lexicon in whole:
            return [whole[lexicon]]
        core = key.strip(SILENT_MARKS)
        if not core:
            return []
        n_lead = len(key) - len(key.lstrip(SILENT_MARKS))
        lead, trail = key[:n_lead], key[n_lead + len(core) :]
        for kept in range(len(lead) + len(trail), -1, -1):
            for t in range(min(kept, len(trail)), max(kept - len(lead), 0) - 1, -1):
                spelling = lead[len(lead) - (kept - t) :] + core + trail[:t]
                entry = self.pronunciation_dict.get(spelling, {})
                if lexicon in entry:
                    return [entry[lexicon]]
        parts = _JOINS.split(core)
        if len(parts) == 1:
            return None
        spoken: list[list[list[str]]] = []
        for part in parts:
            entries = self._spoken_as(part, lexicon)
            if entries is None:
                return None
            spoken.extend(entries)
        return spoken

    def _get_phrase_phonemes(
        self, phrase: str, word_langs: tuple[str, ...], numbers: tuple[int, ...]
    ) -> list | None:
        """The phonemes of a row, each word looked up in its own language's lexicon.

        Spoken words are joined by ``[SPC]``, and word ``i`` contributes pronunciation
        ``numbers[i]`` of those its lexicon lists, counted from 1. :meth:`_spoken_as`
        says what a written word is spoken as, so a word of punctuation alone adds
        nothing, not even a ``[SPC]``. A spoken word whose language differs from the one
        before it has that language's token before its first phoneme, so after the
        ``[SPC]``. ``None`` if a word is missing from its language's lexicon, whichever
        other lexicons hold it: a word tagged with one language is never pronounced in
        another. An unspecified language reads the English lexicon.

        Raises ``ValueError`` for a number past the pronunciations a word has, and for a
        number past 1 on a word that is not spoken as one lexicon entry.
        """
        result: list = []
        language = word_langs[0]
        for i, word in enumerate(split_words(phrase)):
            lexicon = "en" if word_langs[i] == UNSPECIFIED else word_langs[i].lower()
            entries = self._spoken_as(word.group(), lexicon)
            if entries is None:
                logger.debug(f"No {lexicon} pronunciation for '{word.group()}'")
                return None
            listed = len(entries[0]) if len(entries) == 1 else 1
            if numbers[i] > listed:
                raise ValueError(
                    f"Pronunciation {numbers[i]} of {word.group()!r} in {word_langs[i]} was "
                    f"asked for, and the lexicon lists {listed}"
                    if len(entries) == 1
                    else f"Pronunciation {numbers[i]} of {word.group()!r} in {word_langs[i]} "
                    f"was asked for, and a number picks among the pronunciations of one "
                    f"lexicon entry: this word is spoken as {len(entries)}"
                )
            for entry in entries:
                if result:
                    result.append("[SPC]")
                if word_langs[i] != language:
                    language = word_langs[i]
                    result.append(f"[{language}]")
                result.extend(entry[numbers[i] - 1])
        return result

    def encode_input(self, texts: list[str], languages: Languages = None) -> Tokens | None:
        """Encode rows as what the phonological encoder reads.

        Each row is laid out as ``[LANG, BOS, ...phonemes, EOS, PAD, ...]``, where ``LANG``
        is the token of the first word's language, as orthography lays a row out::

            the word is gato        EN EN EN ES
            [EN] [BOS] DH AH0 [SPC] W ER1 D [SPC] IH1 Z [SPC] [ES] G AA0 T AO0 [EOS]

        The ids are *row-space* ids:
        indices into :class:`~bridge.core.phonreps.PhonemeTable`, i.e. "which phoneme", not
        "which feature". The model recovers the features by gathering from the same table;
        see the ``PhonemeTable`` docstring for the two id spaces.

        ``texts`` is a list of rows. ``languages`` says which language each word is in, one
        entry per row, in the forms
        :func:`~bridge.domain.tokenizer.languages.per_row_languages` accepts. Each word is
        looked up by its position in the row, so one spelling can be English in one place
        and Spanish in another. A word's code may carry a pronunciation number, counted
        from 1 in the order its lexicon lists them, and a bare code means 1::

            i read every day        EN EN:2 EN EN       "read" is R IY1 D, not R EH1 D

        Returns ``None`` if any word is missing from its language's pronunciation lexicon.
        Raises ``ValueError`` for a number past the pronunciations the lexicon lists for
        its word.
        """
        rows = self._rows(texts, languages)
        if rows is None:
            return None
        eos = self.phoneme_table.row_index["[EOS]"]
        return Tokens(*self._padded([[*row, eos] for row in rows]))

    def encode_target(self, texts: list[str], languages: Languages = None) -> Target | None:
        """Encode rows as what the phonological decoder is fed and scored against.

        The ids are ``[LANG, BOS, ...phonemes, PAD, ...]`` in row space. The labels are the
        same row one position on, ``[BOS, ...phonemes, EOS, PAD, ...]``, also in row space,
        so a language token inside a row is a label the decoder learns to emit. A padded
        position holds the ``[PAD]`` row, which is the loss ``ignore_index``.

        ``texts``, ``languages`` and the ``None`` return are as for :meth:`encode_input`.
        """
        rows = self._rows(texts, languages)
        if rows is None:
            return None
        ids, pad_mask = self._padded(rows)
        eos = self.phoneme_table.row_index["[EOS]"]
        labels, _ = self._padded([[*row[1:], eos] for row in rows])
        return Target(ids, pad_mask, labels)

    def _rows(self, texts: list[str], languages: Languages) -> list[list[int]] | None:
        """Each row as ``[LANG, BOS, ...phoneme row ids]``, unpadded, or ``None`` if a word
        has no pronunciation in its language.

        Every row's languages are resolved before any word is looked up, so an argument
        error in them raises whatever the lexicon holds.
        """
        table = self.phoneme_table
        rows = []
        for text, word_langs, numbers in read_rows(texts, languages):
            phonemes = self._get_phrase_phonemes(text, word_langs, numbers)
            if phonemes is None:
                return None
            rows.append(
                [
                    table.row_index[f"[{word_langs[0]}]"],
                    table.row_index["[BOS]"],
                    *(table.row_of(p) for p in phonemes),
                ]
            )
        return rows

    def _padded(self, rows: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        return pad_rows(rows, self.phoneme_table.row_index["[PAD]"], self.device)

    def decode(self, rows: list[list[int]]) -> list[list[str]]:
        """The name of each phoneme of each row, with ``"[SPC]"`` for a gap between words.
        ``[BOS]``, ``[EOS]``, ``[PAD]`` and the language tokens are left out.

        The input is row ids: what :meth:`encode_input` emits and what
        ``GenerationOutput.phon_tokens`` holds.
        """
        structural = ("[BOS]", "[EOS]", "[PAD]", *LANGUAGE_TOKENS)
        return [
            [name for name in (self._name_of_row[row] for row in ids) if name not in structural]
            for ids in rows
        ]

    def get_vocabulary_size(self) -> int:
        return self.vocabulary_size
