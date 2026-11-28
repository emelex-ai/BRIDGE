"""The two readers of the phonological decoder's state, against analytic oracles.

The kind reader chooses between "a phoneme" and each predicted special token, the two
language tokens a row can switch to among them. The phoneme reader scores the 31 phonetic
features, and a phoneme's score is the sum of the scores of the features it has. See
``docs/decisions/0019``.

Where a test needs particular scores it sets the readers' weights to zero and writes the
biases by hand, so the scores are the biases whatever the state is.
"""

import pandas as pd
import pytest
import torch
import torch.nn.functional as F

from bridge.core.phonreps import PREDICTED_SPECIAL_TOKENS
from bridge.domain.datamodels import ModelConfig
from bridge.domain.model import Model
from bridge.utils import get_project_root
from tests.vocab import PHONEME_TABLE as TABLE
from tests.vocab import TEST_VOCAB as VOCAB

D_MODEL = 32
ROW = TABLE.row_index
PHONEMES = TABLE.phonemes
PHONEME_ROWS = torch.tensor([ROW[name] for name in PHONEMES])
SPECIAL_ROWS = torch.tensor([ROW[token] for token in PREDICTED_SPECIAL_TOKENS])
NEVER_ROWS = torch.tensor([ROW["[--]"], ROW["[PAD]"]])
FEATURE_NAMES = [
    name.lstrip("#")
    for name in pd.read_csv(f"{get_project_root()}/bridge/core/phonreps.csv").columns[1:]
]


@pytest.fixture
def model():
    return Model(ModelConfig(vocab=VOCAB, d_model=D_MODEL, nhead=2, seed=3)).eval()


@pytest.fixture
def states():
    return torch.randn(50, D_MODEL, generator=torch.Generator().manual_seed(0))


def set_scores(model, *, kind=None, features=None):
    """Make the readers' scores these numbers for every state."""
    with torch.no_grad():
        if kind is not None:
            model.linear_phonology_kind.weight.zero_()
            model.linear_phonology_kind.bias.copy_(torch.as_tensor(kind, dtype=torch.float))
        if features is not None:
            model.linear_phonology_features.weight.zero_()
            model.linear_phonology_features.bias.copy_(features)


def feature_scores(**on: float) -> torch.Tensor:
    """31 scores, zero but for the features named."""
    scores = torch.zeros(TABLE.base_dim)
    for name, value in on.items():
        scores[FEATURE_NAMES.index(name)] = value
    return scores


def test_every_row_has_a_probability_and_they_sum_to_one(model, states):
    """Oracle: invariant. The two choices together are one distribution over the rows of
    the table. ``[--]`` and ``[PAD]`` are never labels, so they get exactly none: a row
    can open unspecified, and the decoder cannot switch to unspecified. Every other row
    is a phoneme or a predicted special token, and none of those is left out."""
    assert sorted([*PHONEME_ROWS.tolist(), *SPECIAL_ROWS.tolist(), *NEVER_ROWS.tolist()]) == list(
        range(TABLE.num_rows)
    )
    log_probs = model._phon_log_probs(states)
    assert log_probs.shape == (len(states), TABLE.num_rows) == (50, 101)
    assert torch.allclose(log_probs.exp().sum(-1), torch.ones(len(states)), atol=1e-5)
    assert bool((log_probs[:, NEVER_ROWS] == float("-inf")).all())
    assert bool(torch.isfinite(log_probs[:, PHONEME_ROWS]).all())
    assert bool(torch.isfinite(log_probs[:, SPECIAL_ROWS]).all())


def test_the_unspecified_language_and_padding_are_never_drawn(model, states):
    """Oracle: invariant. A row never given a language opens with ``[--]``, and no label
    holds it, so no way of choosing a token may write it. With every kind scored alike,
    10000 draws hold neither ``[--]`` nor ``[PAD]``. The control is ``[EN]`` and ``[ES]``,
    which a row can switch to: each is one kind in seven, and both are drawn."""
    set_scores(model, kind=[0.0] * 7)
    probs = model._phon_log_probs(states).exp()
    drawn = torch.multinomial(
        probs, 200, replacement=True, generator=torch.Generator().manual_seed(0)
    )

    assert not bool(torch.isin(drawn, NEVER_ROWS).any())
    assert bool((drawn == ROW["[EN]"]).any()) and bool((drawn == ROW["[ES]"]).any())
    assert torch.allclose(probs[:, ROW["[EN]"]], torch.full((len(states),), 1 / 7), atol=1e-6)


def test_the_kinds_are_a_softmax_of_the_kind_scores(model, states):
    """Oracle: analytic. A special token's probability is its kind's, and the phonemes
    share the probability of the kind "phoneme" between them."""
    probs = model._phon_log_probs(states).exp()
    kinds = torch.softmax(model.linear_phonology_kind(states), dim=-1)

    assert torch.allclose(probs[:, PHONEME_ROWS].sum(-1), kinds[:, 0], atol=1e-5)
    assert torch.allclose(probs[:, SPECIAL_ROWS], kinds[:, 1:], atol=1e-6)


def test_the_phoneme_reader_is_the_independent_model_asked_for_a_real_phoneme(model, states):
    """Oracle: analytic. Score each feature on its own, as 31 separate yes or no
    questions, and a feature vector's probability is a product of 31 terms. Keep only the
    vectors that are rows of the table and renormalise. That is the phoneme reader."""
    log_probs = model._phon_log_probs(states).double()
    among_phonemes = (
        log_probs[:, PHONEME_ROWS] - log_probs[:, PHONEME_ROWS].logsumexp(-1, True)
    ).exp()

    on = torch.sigmoid(model.linear_phonology_features(states).double()).unsqueeze(1)
    has = TABLE.phonetic_features.bool().unsqueeze(0)
    independent = torch.where(has, on, 1 - on).prod(-1)
    independent = independent / independent.sum(-1, keepdim=True)

    assert torch.allclose(among_phonemes, independent, atol=1e-6)


@pytest.mark.parametrize("voiced,voiceless", [("B", "P"), ("D", "T"), ("G", "K"), ("Z", "S")])
def test_a_feature_score_moves_every_phoneme_that_has_the_feature(model, states, voiced, voiceless):
    """Oracle: analytic. Each pair differs in ``voice`` alone, so with ``voice`` scored 2
    and every other feature 0 the voiced phoneme is ``e ** 2`` times as probable, for
    every pair at once. One number raised four phonemes."""
    set_scores(model, features=feature_scores(voice=2.0))
    log_probs = model._phon_log_probs(states)
    gap = log_probs[:, ROW[voiced]] - log_probs[:, ROW[voiceless]]
    assert torch.allclose(gap, torch.full_like(gap, 2.0), atol=1e-5)


def test_every_phoneme_can_be_made_the_most_probable(model, states):
    """Oracle: analytic. Score a phoneme's own features plus and every other minus, and
    its score beats each other phoneme's by the count of features they differ in. So the
    constraint to 31 scores leaves no phoneme out of reach."""
    features = TABLE.phonetic_features
    for index, name in enumerate(PHONEMES):
        set_scores(model, kind=[10.0, 0, 0, 0, 0, 0, 0], features=8.0 * (2 * features[index] - 1))
        chosen = model.choose_phon_rows(model._phon_log_probs(states[:2]))
        assert chosen.tolist() == [ROW[name]] * 2, name


@pytest.mark.parametrize("special", ["[EOS]", "[SPC]", "[UNK]", "[BOS]", "[EN]", "[ES]"])
def test_a_special_label_sends_no_gradient_to_the_feature_scorer(model, states, special):
    """Oracle: invariant. At a position labelled with a special token or a language token
    the loss is the kind reader's alone, so the feature scorer's gradient is exactly zero.
    A switch of language is therefore learnt as a kind, like ``[EOS]``. The control is a
    phoneme label, which must reach the feature scorer."""

    def gradients(label: str) -> tuple[torch.Tensor, torch.Tensor]:
        model.zero_grad(set_to_none=True)
        labels = torch.full((len(states),), ROW[label])
        F.nll_loss(model._phon_log_probs(states), labels).backward()
        return (
            model.linear_phonology_features.weight.grad.abs().sum(),
            model.linear_phonology_kind.weight.grad.abs().sum(),
        )

    feature_gradient, kind_gradient = gradients(special)
    assert feature_gradient == 0
    assert kind_gradient > 0
    assert gradients("K")[0] > 0


def test_the_kind_is_chosen_before_the_phoneme(model):
    """Oracle: analytic. The decoder is 60% sure a phoneme comes next and has not settled
    which: no one phoneme outweighs ``[EOS]`` at 40%. It writes its best phoneme. The
    single most probable row would have ended the word."""
    probs = torch.zeros(TABLE.num_rows)
    probs[ROW["[EOS]"]] = 0.40
    probs[ROW["K"]] = 0.15
    probs[[ROW[name] for name in ("T", "P", "S", "G", "D")]] = 0.09
    assert float(probs.sum()) == pytest.approx(1.0)

    assert int(model.choose_phon_rows(probs.log())) == ROW["K"]
    assert int(probs.argmax()) == ROW["[EOS]"]

    probs[ROW["[EOS]"]], probs[ROW["K"]] = 0.55, 0.0
    assert int(model.choose_phon_rows(probs.log())) == ROW["[EOS]"]


@pytest.mark.parametrize("deterministic", [True, False])
def test_generation_is_teacher_forcing_on_what_it_wrote(model, deterministic):
    """Oracle: invariant. Generation feeds a written token back through the embedding
    training uses, so feeding the decoder a generated row in one pass reproduces the
    probabilities each step saw. Row ids are compared exactly, and no row holds a token
    that is never written: ``[--]`` sits where the start put it and nowhere after.

    The six rows open in the three languages, twice over."""
    generator = torch.Generator().manual_seed(1)
    orth = torch.randint(0, VOCAB.orth_vocab_size, (6, 5), generator=generator)
    mask = torch.zeros_like(orth, dtype=torch.bool)
    memory = model.embed_o(orth, mask)
    start = torch.tensor([[ROW[token], ROW["[BOS]"]] for token in ("[--]", "[EN]", "[ES]")] * 2)

    torch.manual_seed(0)
    probs, tokens = model.phonology_decoder_loop(start, memory, 9, deterministic)

    assert tokens.shape[0] == 6 and torch.equal(tokens[:, :2], start)
    assert not bool((tokens[:, 2:] == ROW["[--]"]).any())

    padding = torch.zeros_like(tokens[:, :-1], dtype=torch.bool)
    forced = model._decode_phon(memory, tokens[:, :-1], padding).transpose(1, 2)
    for row, kept in enumerate(probs):
        # Two placeholders open a history, for [LANG] and [BOS]. Step i decoded the prefix
        # of length 2 + i and read its last position, which is position 1 + i of the pass.
        for step, seen in enumerate(kept[2:]):
            assert torch.allclose(forced[row, 1 + step].exp(), seen, atol=1e-5)
        if deterministic:
            written = tokens[row, 2 : len(kept)]
            assert torch.equal(model.choose_phon_rows(forced[row, 1 : len(kept) - 1]), written)
