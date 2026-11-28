"""A decoder generates from the prefix it was trained on (issue #228).

``CharacterTokenizer`` lays every target out as ``[LANG, BOS, ...chars, PAD...]``, so
during teacher forcing ``[BOS]`` sits at position 1 and the position-0 slot holds the
language token of the row's first word. Generation is seeded with those same two
positions, which the caller builds with ``BridgeTokenizer.orth_start`` and passes as
``orth_start``. A lone ``[BOS]`` at position 0 would ask the decoder to continue from a
state it never saw in training and would withhold the language token entirely.

Phonology is laid out the same way, ``[LANG, BOS, ...phonemes, PAD...]`` in phoneme rows,
and seeded the same way, with ``BridgeTokenizer.phon_start`` passed as ``phon_start``. So
every test here runs on both modalities.

Two things are pinned here and they are different claims. The numbers under them were
measured on orthography.

**Register.** The seed is the same two positions training uses, so the decoder starts where it
was taught to start. Measured on a model trained to memorise a closed 8-word list: a lone
``[BOS]`` seed reproduced 5 of 8 and derailed on two words entirely, `table` coming out
`telephant`; seeding the training prefix reproduces 8 of 8.

**Conditioning.** Keeping the language token on the decoder is what lets ``p2o`` spell the
same phonemes differently per language, which is the whole reason a language token exists.
The lexicons contain 58 phoneme sequences shared by English and Spanish with different
spellings. Trained on those and generated twice, once per language seed: 110 of 116 correct
with the prefix, against 64 of 116 for a decoder with no language input, which also cannot
fit the training data at all (loss 0.168 against 0.0065) because one input maps to two
answers it has no way to tell apart.

Full numbers in ``docs/decisions/0008-generation-seeds-the-training-prefix.md``.
"""

import pytest
import torch

from bridge.domain.datamodels import BridgeInput, ModelConfig, VocabSpec
from bridge.domain.model import Model
from bridge.domain.model.model import MODALITIES, PATHWAY_IO, PATHWAYS
from bridge.domain.tokenizer import BridgeTokenizer

WORDS = ["long", "pencil", "hello world"]
# The most tokens a row may write after its start. These tests read the start, so it is small.
CAP = 6


@pytest.fixture(scope="module")
def tokenizer():
    return BridgeTokenizer()


@pytest.fixture(scope="module")
def model(tokenizer):
    built = Model(
        ModelConfig(vocab=VocabSpec.from_tokenizer(tokenizer), d_model=32, nhead=2, seed=5)
    )
    built.eval()
    return built


# Every (pathway, modality) pair in which the pathway writes the modality.
WRITES = sorted((p, m) for m in MODALITIES for p in PATHWAYS if m in PATHWAY_IO[p][1])
# The pathway that writes each modality without reading it, so with nothing of that
# modality in its input.
WRITES_WITHOUT_READING = {"orth": "p2o", "phon": "o2p"}


def names(tokenizer, modality, ids):
    """Token names of ``ids``. An orthographic language token is named by its bare code
    and a phonological one by its code in brackets."""
    if modality == "orth":
        return [tokenizer.char_tokenizer.idx_2_char[int(i)] for i in ids]
    return [list(tokenizer.phoneme_tokenizer.phoneme_table.row_index)[int(i)] for i in ids]


def start_names(modality, *codes):
    """The names of the two tokens a row starts with, for one row per language code."""
    spelled = {"orth": "{}", "phon": "[{}]"}[modality]
    return [[spelled.format(code), "[BOS]"] for code in codes]


def starts_in(tokenizer, languages) -> dict:
    """The start of each modality for one language code per row, as ``generate`` takes
    them by keyword."""
    return {
        "orth_start": tokenizer.orth_start(languages),
        "phon_start": tokenizer.phon_start(languages),
    }


@pytest.fixture(scope="module")
def inputs(tokenizer):
    return tokenizer.encode_input(WORDS)


@pytest.fixture(scope="module")
def starts(tokenizer):
    """The starts for rows with no language given, like ``WORDS``."""
    return starts_in(tokenizer, [None] * len(WORDS))


@pytest.mark.parametrize(("pathway", "modality"), WRITES)
def test_generation_opens_with_the_same_prefix_training_uses(
    tokenizer, model, inputs, starts, pathway, modality
):
    """The claim, stated as the equality it is.

    Not "starts with a language token then BOS", which a hand-built seed would also satisfy
    while drifting from the tokenizer. The generated prefix must equal the first two ids
    the tokenizer's own target for these words feeds the decoder, so the two cannot
    diverge.
    """
    target = tokenizer.encode_target(WORDS)
    assert target is not None
    expected_prefix = getattr(target, modality).ids[:, :2]
    assert torch.equal(starts[f"{modality}_start"], expected_prefix), (
        f"{modality}_start must be the training prefix"
    )

    result = model.generate(inputs, pathway, max_new_tokens=CAP, deterministic=True, **starts)

    opened = getattr(result, f"{modality}_tokens")[:, :2]
    assert torch.equal(opened, expected_prefix), (
        f"{pathway} opened with {opened.tolist()}, training uses {expected_prefix.tolist()}"
    )


@pytest.mark.parametrize("modality", MODALITIES)
def test_the_prefix_is_the_language_the_caller_asked_for(tokenizer, model, modality):
    """Conditioning, at the level this test can see it: the seed carries the caller's choice.

    Three languages over one input, so a seed that ignored the caller and hardcoded one
    token, or took the input's language, would fail: the input is English every time.
    Whether the trained model then *uses* the token is a question about training, measured
    for orthography in decision record 0008 rather than here, because it needs a trained
    model and a multilingual corpus.
    """
    english = tokenizer.encode_input(["no"], ["EN"])
    seen = {}
    for language in (None, "EN", "ES"):
        result = model.generate(
            english,
            WRITES_WITHOUT_READING[modality],
            max_new_tokens=CAP,
            deterministic=True,
            **starts_in(tokenizer, [language]),
        )
        seen[language] = names(tokenizer, modality, getattr(result, f"{modality}_tokens")[0, :2])

    assert seen == {
        None: start_names(modality, "--")[0],
        "EN": start_names(modality, "EN")[0],
        "ES": start_names(modality, "ES")[0],
    }, seen


@pytest.mark.parametrize("modality", MODALITIES)
def test_a_mixed_row_is_seeded_with_its_first_words_language(tokenizer, model, modality):
    """The seed is two positions, so it names one language: the first word's.

    Oracle: hand-written, and the target encoding. "no me" tagged ``ES EN`` and ``EN ES``
    differ only in which language comes first, and the decoder is fed that one first. A
    later change of language is the decoder's to emit; a seed naming the last word's
    language, or the row's most common one, would differ from what training feeds.
    """
    texts, languages = ["no me", "no me"], ["ES EN", "EN ES"]
    inputs = tokenizer.encode_input(texts, languages)
    starts = starts_in(tokenizer, ["ES", "EN"])
    target = getattr(tokenizer.encode_target(texts, languages), modality)
    assert torch.equal(starts[f"{modality}_start"], target.ids[:, :2])

    for pathway in (p for p, m in WRITES if m == modality):
        result = model.generate(inputs, pathway, max_new_tokens=CAP, deterministic=True, **starts)
        opened = [
            names(tokenizer, modality, row[:2]) for row in getattr(result, f"{modality}_tokens")
        ]
        assert opened == start_names(modality, "ES", "EN"), pathway


@pytest.mark.parametrize("modality", MODALITIES)
def test_an_input_without_a_modality_is_written_from_the_start_it_is_given(
    tokenizer, model, modality
):
    """``p2o`` writes orthography without reading any, and ``o2p`` phonology.

    The input can carry the other modality alone, and then nothing of the written one
    comes from the input at all: the first two tokens are the start the caller passed,
    for each row.
    """
    read = "phon" if modality == "orth" else "orth"
    one_sided = BridgeInput(**{read: getattr(tokenizer.encode_input(WORDS), read)})
    assert getattr(one_sided, modality) is None

    result = model.generate(
        one_sided,
        WRITES_WITHOUT_READING[modality],
        max_new_tokens=CAP,
        deterministic=True,
        **starts_in(tokenizer, [None, "ES", "EN"]),
    )

    opened = [names(tokenizer, modality, row[:2]) for row in getattr(result, f"{modality}_tokens")]
    assert opened == start_names(modality, "--", "ES", "EN")


@pytest.mark.parametrize(("pathway", "modality"), WRITES)
def test_the_probability_history_stays_aligned_with_the_tokens(
    model, inputs, starts, pathway, modality
):
    """One distribution per emitted token, including the seeded ones.

    A single row certain of BOS, under a two-token prefix, would leave the histories off
    by one, which is invisible unless something counts them. Each seeded row must be
    certain of the token actually seeded there, so this also catches a row built for the
    wrong token.
    """
    result = model.generate(inputs, pathway, max_new_tokens=CAP, deterministic=True, **starts)

    for item, (tokens, history) in enumerate(
        zip(
            getattr(result, f"{modality}_tokens"), getattr(result, f"{modality}_probs"), strict=True
        )
    ):
        assert len(history) <= tokens.shape[0]
        for position in range(2):
            row = history[position]
            assert torch.argmax(row).item() == tokens[position].item(), (
                f"{pathway} item {item}: seeded probability row {position} does not name "
                f"the token seeded there"
            )
            assert row.sum().item() == pytest.approx(1.0)


@pytest.mark.parametrize("modality", MODALITIES)
def test_seeding_the_decoder_directly_without_a_start_is_refused(model, inputs, modality):
    """``_generate`` is reachable on its own, and a missing start must say so.

    Silently falling back to a lone ``[BOS]`` would give any caller that bypasses
    ``generate`` a decoder started from a state it was never trained on.
    """
    read = "phon" if modality == "orth" else "orth"
    encoder_input = getattr(inputs, read)
    with pytest.raises(ValueError, match=f"needs {modality}_start"):
        model._generate(
            pathway=WRITES_WITHOUT_READING[modality],
            max_new_tokens=CAP,
            deterministic=True,
            **{
                f"{read}_enc_input": encoder_input.ids,
                f"{read}_enc_pad_mask": encoder_input.pad_mask,
            },
        )
