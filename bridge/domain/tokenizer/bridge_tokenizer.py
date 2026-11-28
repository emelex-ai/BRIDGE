"""BridgeTokenizer: the character tokenizer and the phoneme tokenizer behind one call.

Both tokenizers emit the same shape: a ``(batch, sequence)`` integer tensor of ids plus a
matching boolean pad mask. Only the id space differs. Character ids index the character
vocabulary; phoneme ids index rows of the feature table in ``phonreps.csv`` (*which
phoneme*, not which phonetic feature).

The PhonemeTokenizer reads the per-language pronunciation lexicons under
``bridge/core/pronunciation_lexicons/`` together with ``phonreps.csv``. A word has
phonology only if a lexicon holds it.

The BridgeTokenizer encodes the two sides of a training example separately:
``encode_input`` gives what the encoders read and ``encode_target`` gives what the decoders
are fed and scored against. A nonword, which no lexicon holds, encodes as an input with
orthography alone.
"""

import logging
from collections.abc import Sequence

import torch

from bridge.domain.datamodels.encodings import BridgeInput, BridgeTarget
from bridge.domain.tokenizer.character_tokenizer import CharacterTokenizer
from bridge.domain.tokenizer.languages import Languages
from bridge.domain.tokenizer.phoneme_tokenizer import PhonemeTokenizer
from bridge.utils import device_manager

logger = logging.getLogger(__name__)


class BridgeTokenizer:
    """Encodes each side of a training example in both modalities: ``encode_input`` for
    what the encoders read, ``encode_target`` for what the decoders are fed and scored
    against."""

    def __init__(
        self,
        custom_cmudict_path: str | None = None,
    ):
        self.device = device_manager.device
        self.custom_cmudict_path = custom_cmudict_path
        self.char_tokenizer = CharacterTokenizer()
        self.phoneme_tokenizer = PhonemeTokenizer(custom_cmudict_path=custom_cmudict_path)
        self.phon_table_fingerprint = self.phoneme_tokenizer.phoneme_table.fingerprint
        phon_rows = self.phoneme_tokenizer.phoneme_table.row_index
        self.phon_bos_row = phon_rows["[BOS]"]
        self.phon_pad_row = phon_rows["[PAD]"]
        self.phon_spc_row = phon_rows["[SPC]"]
        self.phon_eos_row = phon_rows["[EOS]"]
        self.orth_bos_id = self.char_tokenizer.char_2_idx["[BOS]"]
        self.orth_pad_id = self.char_tokenizer.char_2_idx["[PAD]"]
        self.orth_spc_id = self.char_tokenizer.char_2_idx[" "]
        self.orth_eos_id = self.char_tokenizer.char_2_idx["[EOS]"]
        self.orth_language_ids = tuple(
            self.char_tokenizer.char_2_idx[token] for token in self.char_tokenizer.language_tokens
        )

        logger.info(
            f"BridgeTokenizer initialized on device {self.device} "
            f"with vocabulary sizes - Orthographic: {self.char_tokenizer.get_vocabulary_size()}, "
            f"Phonological: {self.phoneme_tokenizer.get_vocabulary_size()}"
        )

    def encode_input(self, texts: list[str], languages: Languages = None) -> BridgeInput:
        """Encode rows as what the model reads.

        Args:
            texts: The rows to encode, a list of strings.
            languages: The language of every word: a list or tuple with one entry per row.
                An entry is one code for the whole row (``"ES"``), one code per word
                (``"EN EN ES"``, or a list or tuple of codes), or ``None``, which leaves
                the row unspecified: the ``"--"`` token orthographically and the English
                lexicon phonologically. Omitting ``languages`` leaves every row
                unspecified. Orthography marks each change of language inside a row;
                phonology looks each word up in its own language. A word's code may
                carry a pronunciation number (``"EN EN:2 EN"``): which of the
                pronunciations its lexicon lists phonology uses, counted from 1.
                Orthography does not read it.

        Returns:
            A :class:`BridgeInput` carrying orthography, and phonology when every word has
            a pronunciation in its language's lexicon. When one does not, ``phon`` is
            ``None``: a nonword is read through its spelling alone, and a pathway that
            reads phonology refuses the input by name.

        Raises:
            TypeError, ValueError: for rows or languages in the wrong form. An argument
                error raises and a missing pronunciation does not: "this word is not in
                the lexicon" is an ordinary data condition a caller must be able to
                handle, and "this language code does not exist" is a mistake to fix.
                Reporting both the same way leaves a caller unable to tell them apart.
                A pronunciation number past those the lexicon lists for its word is an
                argument error.
        """
        phon = self.phoneme_tokenizer.encode_input(texts, languages)
        if phon is None:
            logger.info("No pronunciation for %r in the lexicon; the input has no phon", texts)
        return BridgeInput(orth=self.char_tokenizer.encode_input(texts, languages), phon=phon)

    def encode_target(self, texts: list[str], languages: Languages = None) -> BridgeTarget | None:
        """Encode rows as what the model is taught to write.

        ``texts`` and ``languages`` are as for :meth:`encode_input`, and so are the
        argument errors. A target is scored in both modalities, so one without a
        pronunciation is not a target: the return is ``None`` if a word is missing from
        its language's lexicon.
        """
        phon = self.phoneme_tokenizer.encode_target(texts, languages)
        if phon is None:
            logger.info("No pronunciation for %r in the lexicon; there is no target", texts)
            return None
        return BridgeTarget(orth=self.char_tokenizer.encode_target(texts, languages), phon=phon)

    def orth_start(self, languages: Sequence[str | None]) -> torch.Tensor:
        """The ``(batch, 2)`` ``[LANG, BOS]`` rows that start orthographic generation.

        ``languages`` holds one code per row, the language of the first word the decoder
        is to write, or ``None`` for ``"--"``. Any later change of language is the
        decoder's to emit. This is what training feeds the orthographic decoder at
        positions 0 and 1: the ids of an empty target in that language.
        """
        return self.char_tokenizer.encode_target([""] * len(languages), languages).ids

    def phon_start(self, languages: Sequence[str | None]) -> torch.Tensor:
        """The ``(batch, 2)`` ``[LANG, BOS]`` rows that start phonological generation, as
        :meth:`orth_start` gives them for orthography."""
        start = self.phoneme_tokenizer.encode_target([""] * len(languages), languages)
        assert start is not None  # a row with no words has no word missing from a lexicon
        return start.ids

    def decode(
        self,
        ortho_indices: list[list[int]] | None = None,
        phono_indices: list[list[int]] | None = None,
    ) -> dict | None:
        """Decode either modality, or both.

        Args:
            ortho_indices: Rows of character ids.
            phono_indices: Rows of phoneme row ids, as ``encode_input`` returns and
                ``GenerationOutput.phon_tokens`` holds.

        Returns:
            A dict holding ``"orthographic"``, a list of strings, and ``"phonological"``,
            a list of phoneme names for each row, each only if its argument was given.
            ``None`` when neither was.
        """
        if ortho_indices is None and phono_indices is None:
            return None

        encodings: dict[str, list[str] | list[list[str]]] = {}
        if ortho_indices is not None:
            encodings["orthographic"] = self.char_tokenizer.decode(ortho_indices)
        if phono_indices is not None:
            encodings["phonological"] = self.phoneme_tokenizer.decode(phono_indices)

        return encodings

    def decode_with_languages(
        self, ortho_indices: list[list[int]]
    ) -> list[tuple[str, list[str | None]]]:
        """Decode orthographic rows to ``(text, language of each word)``.

        See :meth:`CharacterTokenizer.decode_with_languages`.
        """
        return self.char_tokenizer.decode_with_languages(ortho_indices)

    def get_vocabulary_sizes(self) -> dict:
        return {
            "orthographic": self.char_tokenizer.get_vocabulary_size(),
            "phonological": self.phoneme_tokenizer.get_vocabulary_size(),
        }
