"""The semantics of the phonological embedding path.

A phoneme's embedding is the *mean of its active phonetic features'* embeddings and
nothing else: it carries no position, which is read inside self-attention.
:meth:`Model.embed_phon_tokens` takes ``(B, L)`` phoneme row ids and gathers from a
per-phoneme table computed once per call. Training and generation both feed the decoder
through it, so a generated token is embedded exactly as a trained one is.
"""

import pytest
import torch

from bridge.domain.datamodels import ModelConfig
from bridge.domain.model import Model
from tests.vocab import PHONEME_TABLE as TABLE
from tests.vocab import TEST_VOCAB as VOCAB

D_MODEL = 16


@pytest.fixture
def model():
    return Model(ModelConfig(vocab=VOCAB, d_model=D_MODEL, nhead=2, seed=11))


def rows_with_feature_counts() -> dict[int, int]:
    """One representative table row per distinct active-feature count."""
    counts = TABLE.multihot.sum(-1)
    return {int(c): int((counts == c).nonzero()[0]) for c in counts.unique()}


def test_output_shape_is_batch_by_seq_by_dmodel(model):
    assert model.embed_phon_tokens(torch.zeros((4, 3), dtype=torch.long)).shape == (4, 3, D_MODEL)


def test_row_ids_embed_as_the_mean_of_that_phonemes_features(model):
    # One phoneme per batch item.
    rows = torch.arange(TABLE.num_rows).unsqueeze(1)
    out = model.embed_phon_tokens(rows)

    for row in range(TABLE.num_rows):
        features = TABLE.features_of(row)
        if len(features) == 0:
            continue  # covered by test_featureless_phoneme_embeds_to_zero
        expected = model.phonology_embedding(features).mean(dim=0)
        assert torch.allclose(out[row, 0], expected, atol=1e-6), f"row {row}"


@pytest.mark.parametrize(
    "token", ["[BOS]", "[EOS]", "[UNK]", "[SPC]", "[PAD]", "[--]", "[EN]", "[ES]"]
)
def test_a_special_or_language_token_embeds_as_its_own_row_of_the_embedding(model, token):
    """Oracle: analytic. A special token or a language token has one column of its own and
    no phonetic feature, so its embedding is that one row of ``phonology_embedding``, and
    no phoneme's features enter it. Every padded position relies on this for ``[PAD]``."""
    out = model.embed_phon_tokens(torch.tensor([[TABLE.row_index[token]]]))
    assert torch.allclose(
        out[0, 0], model.phonology_embedding.weight[TABLE.feature_of(token)], atol=1e-6
    )


def test_a_phoneme_embeds_the_same_at_every_position(model):
    """Oracle: analytic. The embedding is a function of the phoneme alone, so one phoneme
    at 200 positions gives 200 equal vectors, bitwise. The control is a second phoneme,
    which must differ from the first."""
    by_row = model.embed_phon_tokens(torch.full((1, 200), 5))
    assert torch.equal(by_row, by_row[:, :1].expand_as(by_row))
    assert not torch.equal(model.embed_phon_tokens(torch.tensor([[6]]))[0, 0], by_row[0, 0])


def test_batch_items_are_independent(model):
    rows = torch.tensor([[1, 2], [9, 4]])
    both = model.embed_phon_tokens(rows)
    swapped = model.embed_phon_tokens(rows.flip(0))
    assert torch.allclose(both[0], swapped[1], atol=1e-6)
    assert torch.allclose(both[1], swapped[0], atol=1e-6)


def test_featureless_phoneme_embeds_to_zero_not_nan(model):
    """phonreps.csv contains one phoneme with no active features ('_').

    A ``mean()`` over its empty index tensor is NaN; the table path returns the zero
    vector, deliberately.
    """
    counts = TABLE.multihot.sum(-1)
    empty_rows = (counts == 0).nonzero().flatten()
    assert len(empty_rows) > 0, "expected a featureless phoneme in phonreps.csv"

    out = model.embed_phon_tokens(empty_rows[:1].unsqueeze(0))
    assert not out.isnan().any()
    assert torch.equal(out[0, 0], torch.zeros(D_MODEL))


@pytest.mark.parametrize("name", ["[EOS]", "[SPC]", "[--]", "[ES]", "K", "AE1"])
def test_gradient_reaches_a_tokens_own_feature_rows_and_no_others(model, name):
    """Oracle: analytic. The table path routes gradient back through the feature matrix,
    to the rows of the features the token has. So a special token or a language token
    trains no phonetic feature's embedding, and a phoneme trains neither's."""
    model.zero_grad(set_to_none=True)
    row = TABLE.row_index[name]
    model.embed_phon_tokens(torch.tensor([[row]])).sum().backward()

    grad = model.phonology_embedding.weight.grad
    assert grad is not None
    touched = grad.abs().sum(dim=1).nonzero().flatten().tolist()
    assert touched == TABLE.features_of(row).tolist()


def test_row_path_gradient_magnitude_reflects_the_mean_divisor(model):
    """The gradient per feature scales as one over the phoneme's feature count."""
    by_count = rows_with_feature_counts()
    counts = sorted(c for c in by_count if c > 0)
    assert len(counts) >= 2, "need phonemes with differing feature counts"

    magnitudes = {}
    for count in counts:
        row = by_count[count]
        feature = int(TABLE.features_of(row)[0])
        model.zero_grad(set_to_none=True)
        model.embed_phon_tokens(torch.tensor([[row]])).sum().backward()
        magnitudes[count] = model.phonology_embedding.weight.grad[feature].abs().sum().item()

    # Gradient per feature scales as 1/count, so count * magnitude is constant.
    scaled = [count * magnitudes[count] for count in counts]
    assert max(scaled) - min(scaled) < 1e-5, f"divisor is not the feature count: {magnitudes}"
