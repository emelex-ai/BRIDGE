"""The autoregressive decoder loop, which both modalities share and which stays dense and
batched.

It cuts the ragged ``GenerationOutput`` shapes once at the end, and one invariant holds
only if that is done correctly and is covered nowhere else: the probabilities are
*genuinely ragged*. A sequence stops collecting distributions at its own EOS. Every other
generation test drives identical batch items, where a misaligned split is invisible
because all the lengths coincide.

Each test runs on both modalities. The loop takes ``max_new_tokens``, the most steps it
may take after the start. The tests here pass ``CAP`` and a row that never finishes runs
for exactly that many steps.
"""

import pytest
import torch

from bridge.domain.datamodels import ModelConfig
from bridge.domain.model import Model
from tests.vocab import PHONEME_TABLE, TEST_VOCAB

D_MODEL = 16
BATCH = 4
CAP = 29  # the most steps a loop may take after its start
MODALITIES = ["orth", "phon"]
# What each modality starts from, writes when it is not finishing, and finishes with.
START = {"orth": TEST_VOCAB.orth_bos_id, "phon": TEST_VOCAB.phon_bos_row}
NOT_EOS = {"orth": 7, "phon": PHONEME_TABLE.row_index["K"]}
EOS = {"orth": TEST_VOCAB.orth_eos_id, "phon": TEST_VOCAB.phon_eos_row}


@pytest.fixture
def model():
    model = Model(ModelConfig(vocab=TEST_VOCAB, d_model=D_MODEL, nhead=2, seed=5))
    model.eval()
    return model


@pytest.fixture
def prompt():
    """A fixed encoder memory, identical for every batch item.

    Identical items mean every item sees the same distribution at the same step, which is
    what lets the ragged-split assertions below compare rows across items.
    """
    return torch.linspace(-1, 1, D_MODEL).expand(BATCH, 1, D_MODEL).contiguous()


def run_loop(model, prompt, finish_at, modality):
    """Drive one modality's loop with its choice of token forced to emit EOS on a schedule.

    ``finish_at`` maps batch index -> the step at which that item first emits EOS. Items
    absent from the map never finish.
    """
    steps = {"n": 0}

    def forced(*_):
        step = steps["n"]
        steps["n"] += 1
        tokens = torch.full((BATCH,), NOT_EOS[modality], dtype=torch.long)
        for b, when in finish_at.items():
            if step == when:
                tokens[b] = EOS[modality]
        return tokens

    start = torch.full((BATCH, 1), START[modality], dtype=torch.long)
    if modality == "orth":
        model.ortho_sample = lambda probs, deterministic: forced().unsqueeze(-1)
        probs, tokens = model.orthography_decoder_loop(start, prompt, CAP, deterministic=True)
    else:
        model.choose_phon_rows = forced
        probs, tokens = model.phonology_decoder_loop(start, prompt, CAP, deterministic=True)
    return probs, tokens, steps["n"]


@pytest.mark.parametrize("modality", MODALITIES)
@pytest.mark.parametrize(
    ("finish_at", "expected_lengths"),
    [
        ({0: 0, 1: 2, 2: 5}, [2, 4, 7, 1 + CAP]),  # mixed, one item never finishing
        ({}, [1 + CAP] * 4),  # nobody finishes: one row per step, plus the start
        ({0: 0, 1: 0, 2: 0, 3: 0}, [2, 2, 2, 2]),  # all finish at once, loop breaks early
        # Three wait on a straggler, which finishes on the last step the cap allows.
        ({0: 3, 1: 3, 2: 3, 3: CAP - 1}, [5, 5, 5, 1 + CAP]),
    ],
)
def test_probs_stop_at_each_sequences_own_eos(model, prompt, modality, finish_at, expected_lengths):
    """An item finishing first at step ``k`` keeps ``k + 2`` rows: the start, then steps
    0..k. One that never finishes keeps ``1 + CAP``: the start, then every step the cap
    allows."""
    probs, _, steps = run_loop(model, prompt, finish_at, modality)
    assert [len(p) for p in probs] == expected_lengths
    assert steps == max(expected_lengths) - 1, "the loop ran a step past the last row's end"


@pytest.mark.parametrize("modality", MODALITIES)
def test_probs_rows_stay_aligned_to_their_step(model, prompt, modality):
    """The ragged cut must be a prefix per item, not a shifted or gathered slice.

    Every batch item shares a prompt, so at any given step they all see the same
    distribution. Item 0 keeps only its first row, item 3 keeps all of them, so if the
    split were misaligned, the rows they share would disagree.
    """
    probs, _, _ = run_loop(model, prompt, {0: 0, 1: 2, 2: 5}, modality)

    for b, row in enumerate(probs):
        assert torch.equal(row[0], probs[0][0]), f"item {b} has a different placeholder"
        assert row[0][START[modality]] == 1
        for step, kept in enumerate(row[1:]):
            assert torch.equal(kept, probs[3][1 + step]), f"item {b} step {step} misaligned"
            assert kept.sum().item() == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("modality", MODALITIES)
def test_a_finished_row_holds_its_eos_and_then_padding(model, prompt, modality):
    """Oracle: the schedule. A row that finishes at step ``k`` is the start, ``k`` tokens,
    ``[EOS]``, then ``[PAD]`` to the width the slowest row set."""
    pad = TEST_VOCAB.orth_pad_id if modality == "orth" else TEST_VOCAB.phon_pad_row
    _, tokens, _ = run_loop(model, prompt, {0: 0, 1: 2}, modality)
    start, other, eos = START[modality], NOT_EOS[modality], EOS[modality]

    assert tokens.shape == (BATCH, 1 + CAP)
    assert tokens[0].tolist() == [start, eos] + [pad] * (CAP - 1)
    assert tokens[1].tolist() == [start, other, other, eos] + [pad] * (CAP - 3)
    assert tokens[3].tolist() == [start] + [other] * CAP
