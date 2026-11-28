"""End-to-end generation against a real Model.

Every pathway, exercised through the public :meth:`Model.generate` entry point. The
assertions are structural: which fields a pathway populates, what shapes they carry, that
a deterministic run repeats, and what generation reads. It reads a ``BridgeInput``, the
``max_new_tokens`` that caps what it writes and, for each modality the pathway writes,
the start the caller names the output language with: ``orth_start`` or ``phon_start``. It
reads nothing else, and each of those is checked from both sides: what it must respond to,
and what it must not.
What the cap does is pinned in ``tests/domain/model/test_max_new_tokens.py``, that
generation agrees with teacher forcing in ``tests/domain/model/test_any_length.py``, and
the per-step mechanics in ``tests/domain/model/test_decoder_loops.py``.
"""

import inspect

import pytest
import torch

from bridge.domain.datamodels import (
    BridgeBatch,
    BridgeInput,
    GenerationOutput,
    ModelConfig,
    VocabSpec,
)
from bridge.domain.model import Model
from bridge.domain.model.model import MODALITIES, PATHWAY_IO, PATHWAYS
from bridge.domain.tokenizer import BridgeTokenizer

TOKENIZER = BridgeTokenizer()
WORDS = ["cat", "dog", "elephant"]
LANGUAGES = ["EN", "EN", "EN"]
# The most tokens a sequence may write after its start. The assertions here are about
# which fields are filled and what generation reads, so a few tokens are enough.
CAP = 6

# Which GenerationOutput fields each pathway is responsible for filling in.
ORTH_FIELDS = ("orth_tokens", "orth_probs")
PHON_FIELDS = ("phon_tokens", "phon_probs")
PRODUCES = {
    "o2p": PHON_FIELDS,
    "p2o": ORTH_FIELDS,
    "p2p": PHON_FIELDS,
    "o2o": ORTH_FIELDS,
    "op2op": ORTH_FIELDS + PHON_FIELDS,
}
FIELDS = {"orth": ORTH_FIELDS, "phon": PHON_FIELDS}
# The modality as a message about its start spells it.
WRITTEN = {"orth": "orthography", "phon": "phonology"}
# Every (pathway, modality) pair in which the pathway writes the modality, and every one
# in which it does not.
WRITES = [(p, m) for m in MODALITIES for p in PATHWAYS if m in PATHWAY_IO[p][1]]
DOES_NOT_WRITE = [(p, m) for m in MODALITIES for p in PATHWAYS if m not in PATHWAY_IO[p][1]]


def starts_in(languages) -> dict:
    """The start of each modality for one language code per row, as ``generate`` takes
    them by keyword."""
    return {
        "orth_start": TOKENIZER.orth_start(languages),
        "phon_start": TOKENIZER.phon_start(languages),
    }


@pytest.fixture(scope="module")
def model():
    vocab = VocabSpec.from_tokenizer(TOKENIZER)
    model = Model(ModelConfig(vocab=vocab, d_model=32, nhead=2, seed=11))
    model.eval()
    return model


@pytest.fixture(scope="module")
def inputs():
    inputs = TOKENIZER.encode_input(WORDS, LANGUAGES)
    assert inputs.phon is not None
    return inputs


@pytest.fixture(scope="module")
def starts():
    return starts_in(LANGUAGES)


@pytest.fixture(scope="module")
def generated(model, inputs, starts):
    return {
        pathway: model.generate(inputs, pathway, max_new_tokens=CAP, deterministic=True, **starts)
        for pathway in PATHWAYS
    }


def fields(output: GenerationOutput) -> dict:
    return {name: getattr(output, name) for name in ("global_encoding", *ORTH_FIELDS, *PHON_FIELDS)}


def same(a, b) -> bool:
    """Compare nested generation output, whose inner tensors are genuinely ragged."""
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, torch.Tensor):
        return a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b, strict=True))


@pytest.mark.parametrize("pathway", sorted(PRODUCES))
def test_each_pathway_fills_exactly_its_own_fields(generated, pathway):
    output = generated[pathway]

    assert isinstance(output, GenerationOutput)
    assert output.global_encoding.shape[0] == len(WORDS)
    for field in PRODUCES[pathway]:
        assert getattr(output, field) is not None, f"{pathway} should produce {field}"
    for field in set(ORTH_FIELDS + PHON_FIELDS) - set(PRODUCES[pathway]):
        assert getattr(output, field) is None, f"{pathway} should not produce {field}"


@pytest.mark.parametrize("pathway", sorted(PRODUCES))
def test_generated_batches_keep_their_alignment(generated, pathway):
    """One entry per input word, in every ragged field a pathway produces."""
    output = generated[pathway]

    for field in PRODUCES[pathway]:
        value = getattr(output, field)
        length = value.shape[0] if isinstance(value, torch.Tensor) else len(value)
        assert length == len(WORDS), f"{pathway}/{field}"


@pytest.mark.parametrize("pathway", sorted(PRODUCES))
def test_deterministic_generation_repeats(model, inputs, starts, generated, pathway):
    first = generated[pathway]
    second = model.generate(inputs, pathway, max_new_tokens=CAP, deterministic=True, **starts)
    assert first is not second

    for field in PRODUCES[pathway]:
        assert same(getattr(first, field), getattr(second, field)), f"{pathway}/{field}"


def test_an_unknown_pathway_is_rejected(model, inputs, starts):
    with pytest.raises(ValueError, match="Invalid pathway"):
        model.generate(inputs, "nonsense", max_new_tokens=CAP, deterministic=True, **starts)


@pytest.mark.parametrize("pathway", PATHWAYS)
def test_generation_responds_to_each_modality_it_reads_and_to_no_other(
    model, inputs, starts, generated, pathway
):
    """Oracle: ``PATHWAY_IO``, the table of what each pathway reads.

    The rows of one modality are rolled, so every row carries another row's tokens. The
    output must change exactly when the pathway reads that modality. ``global_encoding``
    is the whole of what a decoder sees of the input, so it is what is compared.
    """
    base = generated[pathway]
    for modality in ("orth", "phon"):
        part = getattr(inputs, modality)
        rolled = type(part)(part.ids.roll(1, dims=0), part.pad_mask.roll(1, dims=0))
        assert not torch.equal(rolled.ids, part.ids), "the roll must change the rows"
        other = {"orth": inputs.orth, "phon": inputs.phon, modality: rolled}
        moved = model.generate(
            BridgeInput(**other), pathway, max_new_tokens=CAP, deterministic=True, **starts
        )

        changed = not torch.equal(moved.global_encoding, base.global_encoding)
        assert changed == (modality in PATHWAY_IO[pathway][0]), (pathway, modality)


@pytest.mark.parametrize("pathway", PATHWAYS)
def test_a_target_changes_nothing_generation_returns(model, pathway, tmp_path):
    """Oracle: invariant. Two files hold the same inputs beside different targets, in
    another language and of another length. Generating from a batch of either gives the
    same output, field for field, since generation is handed the batch's input and has no
    way to reach its target.

    Read through the dataset on purpose: a dataset that built its inputs from the target
    columns would pass every repetition test and fail this one.
    """
    from bridge.domain.data import BridgeDataset
    from bridge.domain.datamodels import DatasetConfig

    header = "word_raw,language,target_raw,target_language\n"
    rows = [("no me", "ES"), ("la", "ES"), ("the word", "EN")]
    targets = {
        "same": [f"{text},{lang}" for text, lang in rows],
        "other": ["cat,EN", "the long word,EN", "sin son,ES"],
    }
    batches = {}
    for name, target_cells in targets.items():
        path = tmp_path / f"{name}.csv"
        path.write_text(
            header
            + "".join(f"{t},{g},{cell}\n" for (t, g), cell in zip(rows, target_cells, strict=True))
        )
        dataset = BridgeDataset(DatasetConfig(dataset_filepath=str(path)), tokenizer=TOKENIZER)
        batches[name] = dataset[0 : len(rows)]
    assert not same(batches["same"].target.orth.ids, batches["other"].target.orth.ids)
    assert not same(batches["same"].target.phon.ids, batches["other"].target.phon.ids)

    starts = starts_in(["ES", "ES", "EN"])
    outputs = [
        fields(
            model.generate(batch.input, pathway, max_new_tokens=CAP, deterministic=True, **starts)
        )
        for batch in batches.values()
    ]
    assert same(outputs[0], outputs[1])
    for field in PRODUCES[pathway]:
        assert outputs[0][field] is not None


def test_generation_takes_an_input_and_refuses_anything_else(model, inputs, starts):
    """Oracle: the rule. A target, or a whole batch, is not what an encoder reads, and
    handing one over raises instead of running on whichever tensors fit."""
    target = TOKENIZER.encode_target(WORDS, LANGUAGES)
    for wrong in (target, BridgeBatch(input=inputs, target=target), None, inputs.orth):
        with pytest.raises(TypeError, match="generate reads a BridgeInput, got"):
            model.generate(wrong, "o2o", max_new_tokens=CAP, deterministic=True, **starts)


@pytest.mark.parametrize("pathway", PATHWAYS)
@pytest.mark.parametrize("missing", ["orth", "phon"])
def test_a_pathway_reading_a_modality_the_input_lacks_raises_naming_both(
    model, inputs, starts, generated, pathway, missing
):
    """Oracle: ``PATHWAY_IO``. An input carrying one modality runs on the pathways that
    read only that one, and every other pathway refuses it at the boundary, naming the
    pathway and the modality, before any encoder runs."""
    carried = "phon" if missing == "orth" else "orth"
    one_sided = BridgeInput(**{carried: getattr(inputs, carried)})

    if missing in PATHWAY_IO[pathway][0]:
        message = f"pathway '{pathway}' reads {missing}, which this input does not carry"
        with pytest.raises(ValueError, match=message):
            model.generate(one_sided, pathway, max_new_tokens=CAP, deterministic=True, **starts)
    else:
        partial = model.generate(
            one_sided, pathway, max_new_tokens=CAP, deterministic=True, **starts
        )
        assert same(fields(generated[pathway]), fields(partial))


def test_a_nonword_is_read_through_its_spelling(model):
    """Oracle: ``PATHWAY_IO``. A nonword has no phonology, so it generates on the two
    pathways that read orthography alone and is refused by name on the other three."""
    nonwords = TOKENIZER.encode_input(["zxqvk", "blorf wug"], ["EN", "EN"])
    assert nonwords.phon is None
    starts = starts_in(["EN", "EN"])

    spoken = model.generate(nonwords, "o2p", max_new_tokens=CAP, deterministic=True, **starts)
    assert spoken.phon_tokens.shape[0] == 2
    spelled = model.generate(nonwords, "o2o", max_new_tokens=CAP, deterministic=True, **starts)
    assert spelled.orth_tokens.shape[0] == 2
    for pathway in ("p2o", "p2p", "op2op"):
        with pytest.raises(ValueError, match=f"pathway '{pathway}' reads phon"):
            model.generate(nonwords, pathway, max_new_tokens=CAP, deterministic=True, **starts)


# What each start holds for the codes ES, EN and none, written out by hand. Orthography:
# 8, 7 and 6 are ``ES``, ``EN`` and ``--``, and 0 is ``[BOS]``. Phonology: rows 100, 99 and
# 98 are ``[ES]``, ``[EN]`` and ``[--]``, and row 86 is ``[BOS]``.
START_IDS = {"orth": [[8, 0], [7, 0], [6, 0]], "phon": [[100, 86], [99, 86], [98, 86]]}


@pytest.mark.parametrize(("pathway", "modality"), WRITES)
def test_a_start_is_the_first_two_tokens_its_modality_writes(model, inputs, pathway, modality):
    """Oracle: analytic. Whatever is asked for comes back as columns 0 and 1, so the
    output language is the caller's choice and the input's language is not consulted:
    the input rows are all English, and each is started in a different language."""
    starts = starts_in(["ES", "EN", None])
    output = model.generate(inputs, pathway, max_new_tokens=CAP, deterministic=True, **starts)

    tokens = getattr(output, f"{modality}_tokens")
    assert torch.equal(tokens[:, :2], starts[f"{modality}_start"])
    assert tokens[:, :2].tolist() == START_IDS[modality]


@pytest.mark.parametrize(("pathway", "modality"), WRITES)
def test_changing_a_start_changes_only_what_its_modality_writes(
    model, inputs, starts, generated, pathway, modality
):
    """Oracle: invariant. A start feeds its own decoder and nothing else, so a different
    start leaves the encoding and every field of the other modality bitwise alike.

    The decoder reads it: the first distribution written, at index 2 of a row's history,
    differs between the two starts on every row. Indices 0 and 1 are placeholders for the
    start itself and would differ whatever the decoder did.
    """
    name = f"{modality}_start"
    spanish_start = starts_in(["ES"] * 3)[name]
    english = fields(generated[pathway])  # every row started in English
    spanish = fields(
        model.generate(
            inputs,
            pathway,
            max_new_tokens=CAP,
            deterministic=True,
            **{**starts, name: spanish_start},
        )
    )

    tokens, probs = FIELDS[modality]
    assert not same(english[tokens][:, 0], spanish[tokens][:, 0])
    for in_english, in_spanish in zip(english[probs], spanish[probs], strict=True):
        assert not torch.equal(in_english[2], in_spanish[2])
    other = "phon" if modality == "orth" else "orth"
    for field in ("global_encoding", *FIELDS[other]):
        assert same(english[field], spanish[field]), field


@pytest.mark.parametrize(
    ("pathway", "modality", "carried"),
    [
        *((pathway, modality, "both") for pathway, modality in WRITES),
        ("p2o", "orth", "phon"),
        ("o2o", "orth", "orth"),
        ("o2p", "phon", "orth"),
        ("p2p", "phon", "phon"),
    ],
)
def test_a_pathway_requires_the_start_of_each_modality_it_writes(
    model, inputs, starts, pathway, modality, carried
):
    """Oracle: the rule. Nothing about the output is taken from the input in silence, so
    leaving a start out raises, naming the pathway, the start and how to build one,
    whatever the input carries: both modalities, phonemes alone or a spelling alone. The
    other modality's start is given, so on ``op2op`` the one left out is the one named.
    The model is left in the mode it was in."""
    name = f"{modality}_start"
    given = inputs if carried == "both" else BridgeInput(**{carried: getattr(inputs, carried)})
    others = {key: value for key, value in starts.items() if key != name}
    model.train()
    try:
        with pytest.raises(ValueError) as raised:
            model.generate(given, pathway, max_new_tokens=CAP, deterministic=True, **others)
        assert model.training
    finally:
        model.eval()
    message = str(raised.value)
    assert f"pathway {pathway!r} writes {WRITTEN[modality]}" in message
    assert f"needs {name}" in message and f"BridgeTokenizer.{name}" in message


@pytest.mark.parametrize(("pathway", "modality"), DOES_NOT_WRITE)
def test_a_pathway_does_not_read_the_start_of_a_modality_it_does_not_write(
    model, inputs, starts, pathway, modality
):
    """Oracle: invariant. With a start, with another, or with none, the output is the same."""
    name = f"{modality}_start"
    others = {key: value for key, value in starts.items() if key != name}
    without = fields(
        model.generate(inputs, pathway, max_new_tokens=CAP, deterministic=True, **others)
    )
    for start in (starts[name], starts_in(["ES"] * 3)[name]):
        with_start = fields(
            model.generate(
                inputs, pathway, max_new_tokens=CAP, deterministic=True, **others, **{name: start}
            )
        )
        assert same(without, with_start)


def test_everything_after_the_pathway_is_keyword_only(model, inputs, starts):
    """Oracle: the signature. A positional third argument would be read as the cap, a
    start or the sampling mode depending on the order they were written in."""
    parameters = inspect.signature(Model.generate).parameters
    assert [name for name in parameters][:3] == ["self", "inputs", "pathway"]
    assert {
        name
        for name, parameter in parameters.items()
        if parameter.kind is inspect.Parameter.KEYWORD_ONLY
    } == {"max_new_tokens", "orth_start", "phon_start", "deterministic"}

    with pytest.raises(TypeError, match="positional"):
        model.generate(inputs, "o2o", CAP, starts["orth_start"], starts["phon_start"], True)
