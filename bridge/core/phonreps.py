"""The phonological feature scheme: which phonetic features each phoneme carries.

`bridge/core/phonreps.csv` maps each phoneme to a binary feature vector. The names are
ARPAbet's, and the Spanish lexicon's own for the seven sounds ARPAbet lacks. Both the
tokenizer (to encode words) and the model (to embed phonemes, and to choose among them)
need it, and neither owns it. It is configuration of the feature scheme, not
state of any tokenizer.
"""

from __future__ import annotations

import functools
import hashlib
import os
from dataclasses import dataclass

import pandas as pd
import torch

from bridge.utils import get_project_root

_PHONREPS_CSV_RELATIVE = "bridge/core/phonreps.csv"

# Order is part of the row-id contract. See PhonemeTable.
SPECIAL_TOKENS: tuple[str, ...] = ("[BOS]", "[EOS]", "[UNK]", "[SPC]", "[PAD]")

# One token for each language code of `bridge/domain/tokenizer/languages.py`, `--` first.
# A phonological row opens with its first word's, and holds one again where the language
# changes.
LANGUAGE_TOKENS: tuple[str, ...] = ("[--]", "[EN]", "[ES]")

# The special tokens hold rows 86 to 90 and the language tokens rows 98 to 100, each block
# at the row that was next when it was added. A phoneme appended to the csv therefore takes
# a new row id and moves none. Row ids are held outside this module: in batches a caller
# keeps, and as literals in tests.
_FIRST_SPECIAL_ROW = 86
_FIRST_LANGUAGE_ROW = 98

# The tokens other than a phoneme that a label can hold, so the ones the decoder chooses
# between beside "a phoneme". `[--]` only opens a row, and `[PAD]` marks a position that
# is not scored.
PREDICTED_SPECIAL_TOKENS: tuple[str, ...] = ("[EOS]", "[UNK]", "[SPC]", "[BOS]", "[EN]", "[ES]")


# Every row that is not a phoneme, in the order of their feature columns.
_NOT_PHONEMES = (*SPECIAL_TOKENS, *LANGUAGE_TOKENS)


def row_normalize(multihot: torch.Tensor) -> torch.Tensor:
    """Scale each row of a non-negative tensor to sum to 1, so ``x @ W`` averages.

    An all-zero row stays zero instead of becoming NaN: ``phonreps.csv`` contains one
    featureless phoneme (``'_'``). Only that case is special-cased, so a row of fractional
    weights still normalizes rather than being left scaled down.
    """
    totals = multihot.sum(-1, keepdim=True)
    return multihot / totals.where(totals > 0, torch.ones_like(totals))


@dataclass(frozen=True, eq=False)
class PhonemeTable:
    """Every phoneme as a multi-hot row over the phonological feature vocabulary.

    BRIDGE uses two distinct integer spaces for phonology, and confusing them is the
    easiest way to break this code:

    * **row space** (``0 .. num_rows-1``): *which phoneme*. Every id the tokenizer emits,
      every label and every generated token is one of these.
    * **feature space** (``0 .. vocab_size-1``): *which phonetic feature*. The columns of
      this table and the rows of the model's phonological embedding.

    ``multihot[r, f]`` is 1 when phoneme ``r`` has feature ``f``, the bridge between them.

    Row order is the contract that lets the tokenizer and the model agree without talking
    to each other. :func:`row_names` defines it, and nothing else does.

    A phoneme's embedding is the mean of its active features' embeddings, which is linear
    in the embedding weight, so ``row_normalize(multihot) @ W`` yields *every* phoneme's
    embedding in one small matrix multiply, and embedding a batch becomes a table lookup.
    See ``docs/decisions/0002-phoneme-row-ids-replace-ragged-feature-lists.md``.
    """

    multihot: torch.Tensor
    row_index: dict[str, int]
    base_dim: int

    @property
    def num_rows(self) -> int:
        """Number of phonemes, including special tokens (row-space size)."""
        return self.multihot.shape[0]

    @property
    def vocab_size(self) -> int:
        """Number of phonological features, including special tokens (feature-space size)."""
        return self.multihot.shape[1]

    @property
    def fingerprint(self) -> str:
        """Stable digest of the feature scheme, for checkpoint provenance.

        Covers both the matrix and the row order, so reordering rows changes it even if
        the set of phonemes does not.
        """
        digest = hashlib.sha256()
        digest.update(",".join(self.row_index).encode())
        digest.update(self.multihot.detach().to("cpu", torch.uint8).numpy().tobytes())
        return digest.hexdigest()[:16]

    @functools.cached_property
    def phonetic_features(self) -> torch.Tensor:
        """The real phonemes' feature vectors, without the special-token rows or columns.

        The ``(phonemes, base_dim)`` block the decoder scores phonemes through. Row ``i`` is
        ``phonemes[i]``, which is not table row ``i`` past the special tokens. Shared
        between callers, so treat it as read-only.
        """
        rows = [self.row_index[phoneme] for phoneme in self.phonemes]
        return self.multihot[rows, : self.base_dim]

    @property
    def phonemes(self) -> list[str]:
        """The real phonemes, in table order, excluding special and language tokens."""
        return [name for name in self.row_index if name not in _NOT_PHONEMES]

    @functools.cached_property
    def output_slot(self) -> torch.Tensor:
        """Where each row sits among what the phonological decoder scores, ``(num_rows,)``.

        The decoder scores :attr:`phonemes`, in that order, then
        :data:`PREDICTED_SPECIAL_TOKENS`. A row it never writes holds the slot one past
        those. Shared between callers, so treat it as read-only.
        """
        scored = [*self.phonemes, *PREDICTED_SPECIAL_TOKENS]
        slots = torch.full((self.num_rows,), len(scored), device=self.multihot.device)
        slots[[self.row_index[name] for name in scored]] = torch.arange(
            len(scored), device=self.multihot.device
        )
        return slots

    def row_of(self, phoneme: str) -> int:
        """Row id for ``phoneme``, falling back to ``[UNK]`` for unknown phonemes."""
        return self.row_index.get(phoneme, self.row_index["[UNK]"])

    def feature_of(self, token: str) -> int:
        """Feature-space id of a special or language token: its own column after
        ``base_dim``."""
        return self.base_dim + _NOT_PHONEMES.index(token)

    def features_of(self, row: int) -> torch.Tensor:
        """Active feature indices of one row, the inverse of the multi-hot encoding."""
        return torch.nonzero(self.multihot[row]).flatten()


def row_names(phonemes: list[str]) -> list[str]:
    """The name of every table row, in row order, from the csv's phonemes in csv order.

    The csv's phonemes keep their order, with :data:`SPECIAL_TOKENS` and then
    :data:`LANGUAGE_TOKENS` each let in at a fixed row.
    """
    split = _FIRST_LANGUAGE_ROW - len(SPECIAL_TOKENS)
    return [
        *phonemes[:_FIRST_SPECIAL_ROW],
        *SPECIAL_TOKENS,
        *phonemes[_FIRST_SPECIAL_ROW:split],
        *LANGUAGE_TOKENS,
        *phonemes[split:],
    ]


def load_phoneme_table(device: torch.device | str = "cpu") -> PhonemeTable:
    """Build the phoneme -> feature multi-hot table from ``phonreps.csv``.

    Special tokens and language tokens occupy one dedicated feature each, appended after
    the phonetic features.

    Cached per device: the CSV is immutable configuration and every tokenizer and model
    wants the same table. The returned table is therefore shared, so treat it as read-only.
    The key is normalized first, or `"cpu"` and `torch.device("cpu")` would each build one.
    """
    return _load_phoneme_table(torch.device(device))


@functools.cache
def _load_phoneme_table(device: torch.device) -> PhonemeTable:
    dataframe = pd.read_csv(os.path.join(get_project_root(), _PHONREPS_CSV_RELATIVE))
    dataframe.set_index("phone", inplace=True)
    features = torch.tensor(dataframe.values, dtype=torch.float, device=device)

    phonemes = list(dataframe.index)
    names = row_names(phonemes)
    row_index = {name: row for row, name in enumerate(names)}

    base_dim = features.shape[1]
    multihot = torch.zeros(
        (len(names), base_dim + len(_NOT_PHONEMES)), dtype=torch.float, device=device
    )
    multihot[[row_index[phoneme] for phoneme in phonemes], :base_dim] = features
    for offset, token in enumerate(_NOT_PHONEMES):
        multihot[row_index[token], base_dim + offset] = 1.0

    return PhonemeTable(multihot=multihot, row_index=row_index, base_dim=base_dim)
