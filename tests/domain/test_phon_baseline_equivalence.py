"""Asserts what the golden master ``tests/fixtures/phon_baseline.pt`` still says of a model.

The fixture is a behavioural fingerprint of the phonological path, recorded on the commit
before the phonological refactor (issue #221). This module rebuilds the same objects and
asserts every recorded value that still describes them.

**The fixture is immutable.** Regenerating it to make a test pass destroys the only thing
it is for. Seven groups of recorded values are superseded. Each is handled by reducing its
assertions here to what still holds, and the fixture is not touched.

**Orthographic generation.** Generation seeds the orthographic decoder with the
``[LANG, BOS]`` prefix training uses (issue #228, ``docs/decisions/0008``). The recording
seeded it with a lone ``[BOS]`` at position 0, so the recorded ``orth_tokens`` and
``orth_probs`` describe behaviour that was wrong. Measured at the commit that changed it,
the effect is bounded to exactly that:

===============  ==============  =============  ==============
pathway          global_encoding  orth_tokens    phonological
===============  ==============  =============  ==============
o2p              same             n/a            same
p2o              same             **moved**      n/a
p2p              same             n/a            same
op2op            same             **moved**      same
o2o              same             **moved**      n/a
===============  ==============  =============  ==============

``op2op`` is the load-bearing row: it generates both modalities from one encoding, and its
phonological output is unchanged while its orthographic output moved. Shapes are unchanged
throughout, ``(9, 30)`` and ``(9, 30, 109)``. The orthographic assertions below are reduced
to shape, and the seeded behaviour is pinned against analytic oracles in
``tests/domain/model/test_orth_generation_prefix.py``, not against a re-recording.

**The stand-in phonology.** The fixture records ``placeholder_phon``, the stand-in an
orthography-only encoding carried: one position per row, all of it padding. An input with
no phonology carries ``None`` there (``docs/decisions/0016``), so there is no tensor to
compare. The reduced assertion checks what the stand-in was for: an input with orthography
alone generates on a pathway that reads orthography alone, bitwise what an input carrying
both modalities generates there. Measured against the commit before that change,
generation from such an input is bitwise equal to generation from the stand-in encoding on
``o2p`` and ``o2o``, 729 of 729 recorded values. The behaviour of a missing modality is
pinned against ``PATHWAY_IO`` in ``tests/domain/model/test_generate.py``.

**Every value that passes through the model's weights.** Position is a rotation inside
self-attention, computed for any length, and the model holds no position table
(``docs/decisions/0017``). The recording was made by a model with two such tables of 30
rows. Without them a seed's draws fall differently across the parameters that remain, so
no recorded embedding, logit, encoding or generated token can be produced again. Measured
2026-11-23 against ``a3cb285``, the last commit with the tables, on CPU: with that commit's
tables zeroed and the rotation switched off, teacher-forced logits of the two models are
bitwise equal on all five pathways, 36 of 36 outputs over six models, so position is all
that moved.

The assertions on those values are reduced to what the recording still says about the
model: which outputs a pathway returns, their shapes and dtypes, which fields a generation
fills, that ids stay inside their vocabulary, and that a generated phonological sequence
opens with the recorded ``[BOS]``. Two kinds of recorded value are asserted exactly. One
is every tokenizer and vocabulary value. The other is the gradient of an embedded batch
with respect to the phonological embedding, which counts features and depends on no
weight. The recorded gradient of the position table has no parameter to be compared with;
its test checks that the recording is the count of rows per slot, and that the
phonological embedding is the only parameter an embedding reaches.

What the model computes is pinned against reference and analytic oracles in
``tests/domain/model/test_rotary_layers.py``, ``tests/domain/model/test_any_length.py`` and
``tests/domain/model/test_max_new_tokens.py``, not against a re-recording.

**The orthographic vocabulary size.** The recording holds ``orth_vocab_size`` 109: six
special tokens, three language tokens and the 100 characters of ``string.printable``. The
tokenizer's vocabulary is those 109 followed by 16 characters of Spanish (issue #237), so
its size is 125 and the recorded number is no longer the tokenizer's. Measured 2026-11-27
against ``3d28ee9``, the commit before that change, on CPU: none of the 109 moved, and
every row that decoded to its own text there encodes to the same ids, masks and labels,
258446 of 258446 rows over both lexicons, each tagged with its language and untagged,
and 4818 of 4818 mixed phrases. The reduced assertion reads the recorded number exactly,
as the size of the vocabulary before the characters ``SPANISH_CHARACTERS`` names, and
every other recorded vocabulary value as it always did. The model rebuilt here is still
built at the recorded size, which every id of the fixture's words is under, so the
recorded shapes ``(9, 30)`` and ``(9, 30, 109)`` are still the shapes it gives. The ids
of the added characters are pinned by hand in
``tests/domain/tokenizer/test_character_tokenizer.py``.

**The features of three phonemes.** The recording holds each phoneme of its nine words as
a set of feature columns, read from the table as it stood. Three of those rows are coded
differently now (``docs/decisions/0018``): ``AE1`` without ``back``, ``NG`` without
``alveolar`` and ``W`` with ``voice``. ``RECODED`` below writes the three out by hand,
old set to new. The feature sets and the targets are asserted exactly against the
recording with those sets rewritten, and the recording is checked to hold them at four
positions a side, so the rewrite is not vacuous: every other position is read as it always
was. The recorded gradient is first checked to be the count its test describes, taken over
the recorded sets, so nothing else it held is dropped. The model's gradient is then
compared with the same count over the rewritten sets.

**The phonological output.** The recording was made by a decoder that answered 35 yes or
no questions at each position, one for each feature column. The decoder now chooses a row
of the phoneme table (``docs/decisions/0019``), so four recorded forms describe outputs
that no longer exist:

* ``phon_pad_id``, ``phon_bos_id`` and ``phon_eos_id`` are feature columns, 35, 31 and 32.
  ``VocabSpec`` holds the rows of those tokens. Each recorded column is asserted to be the
  one feature of the row now held.
* ``phon_targets`` is ``(9, 10, 35)``, one class per feature. Labels are row ids, and their
  features, read from the table, are asserted against the recording exactly as before.
* Phonological logits are ``(9, 2, 10, 35)``. The model returns the log-probability of each
  of the table's rows, ``(9, rows, 10)``. The batch size, the sequence length and the dtype
  are still the recorded ones, and each position is checked to be a distribution.
* ``phon_tokens`` holds feature sets, ``phon_probs`` one probability per feature and
  ``phon_vecs`` the thresholded vector. The recording is first checked to say one thing
  three ways: the vectors are the probabilities above one half, and the tokens are the
  vectors' features after a ``[BOS]``, so nothing else it held is dropped. What still holds
  is asserted: the pathway fills its phonological fields, a row opens with the token whose
  one feature is the recorded ``[BOS]`` column, every id is a row of the table, and the
  probabilities have the recorded dtype. The recorded lengths are no longer asserted:
  every recorded row ended on its first step, which was a fact about those weights.

**The language token.** A phonological row opens with a language token and then ``[BOS]``,
as an orthographic row does (``docs/decisions/0020``), and the table has three more rows
and columns for the tokens. The recording's phonological sequences open with ``[BOS]``,
and its ``phon_vocab_size`` is 36. The fixture's words carry no language, so the token is
``[--]`` on every row. Each phonological tensor is therefore read from its second
position, where it lines up with the recording, and the first position is asserted to be
what it must: ``[--]`` in the ids, never padding, and ``[BOS]`` in the labels. The
recorded size is read exactly, as the count of feature columns before the three language
tokens. A generated row is asserted to open with ``[--]`` and then the recorded ``[BOS]``.

**Two differences of form are bridged, not asserted.** The fixture holds phonology as a
ragged ``list[list[Tensor]]`` of feature indices and the tokenizer returns a
``(batch, sequence)`` tensor of row ids; ``canon_features`` reduces both to one form. The
fixture names its tensors by the encoder and decoder that read them. The encoder's are the
ids and mask of the input, the decoder's are the ids and mask of the target, and the
recorded targets are the target's labels; ``FIELD_OF`` below is that mapping. The words
are encoded once as an input and once as a target, which is repetition, the task the
fixture recorded.

Runs on CPU: ``device_manager`` defaults to CPU, and CUDA reduction order differs.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from bridge.core.phonreps import LANGUAGE_TOKENS
from bridge.domain.datamodels import BridgeInput, ModelConfig, VocabSpec
from bridge.domain.model import Model
from bridge.domain.tokenizer.bridge_tokenizer import BridgeTokenizer
from bridge.domain.tokenizer.character_tokenizer import SPANISH_CHARACTERS

FIXTURE_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "phon_baseline.pt"

# Gradients diverge further than the forward pass under a reduction-order change: measured
# worst case is 3.8e-6 absolute, which clears the default rtol=1e-5 but not atol alone.
GRAD_ATOL, GRAD_RTOL = 1e-6, 1e-5


# Feature sets the recording holds that the table codes differently now, old to new, as
# feature columns. See "The features of three phonemes" in this module's docstring.
RECODED = {
    (14, 15, 17, 22, 29): (14, 15, 22, 29),  # AE1 without `back`
    (2, 4, 9, 14): (4, 9, 14),  # NG without `alveolar`
    (0, 11): (0, 11, 14),  # W with `voice`
}
# In the recording, per side: two AE1 ("at" twice), one NG ("long"), one W ("world").
RECODED_POSITIONS = 4


def recoded(features: list[list[tuple[int, ...]]]) -> list[list[tuple[int, ...]]]:
    return [[RECODED.get(position, position) for position in row] for row in features]


def recoded_targets(targets: torch.Tensor) -> tuple[torch.Tensor, int]:
    """``targets`` with each recoded feature set rewritten, and how many positions held one."""
    rewritten, positions = targets.clone(), 0
    for old, new in RECODED.items():
        before, after = (torch.zeros(targets.shape[-1], dtype=targets.dtype) for _ in range(2))
        before[list(old)] = 1
        after[list(new)] = 1
        held = (targets == before).all(dim=-1)
        rewritten[held] = after
        positions += int(held.sum())
    return rewritten, positions


def feature_counts(features: list[list[tuple[int, ...]]], columns: int) -> torch.Tensor:
    """Per feature column, the sum over positions holding it of one over that position's
    feature count: the gradient of an embedded batch's sum, in float64."""
    counts = torch.zeros(columns, dtype=torch.float64)
    for row in features:
        for position in row:
            for feature in position:
                counts[feature] += 1 / len(position)
    return counts


def canon_features(ids, tokenizer) -> list[list[tuple[int, ...]]]:
    """Per-position sorted feature-index tuples, from either form.

    The fixture holds a ragged ``list[list[Tensor]]`` of feature indices. The tokenizer and
    the model give a ``(B, L)`` tensor of phoneme row ids.
    """
    if isinstance(ids, torch.Tensor):
        table = tokenizer.phoneme_tokenizer.phoneme_table
        return [[tuple(sorted(table.features_of(int(r)).tolist())) for r in row] for row in ids]
    return [[tuple(sorted(int(v) for v in t.reshape(-1).tolist())) for t in row] for row in ids]


# How a recorded tensor name maps onto an example: the encoder reads the input, the decoder
# is fed the target.
FIELD_OF = {
    "enc_input_ids": ("input", "ids"),
    "enc_pad_mask": ("input", "pad_mask"),
    "dec_input_ids": ("target", "ids"),
    "dec_pad_mask": ("target", "pad_mask"),
}


def fed_field(example: dict, modality: str, field: str) -> torch.Tensor:
    """The tensor of an input or a target that the fixture's name ``<modality>_<field>``
    stands for, whole, as the model is fed it."""
    side, name = FIELD_OF[field]
    return getattr(getattr(example[side], modality), name)


def recorded_field(example: dict, modality: str, field: str) -> torch.Tensor:
    """The same tensor where it lines up with the recording: a phonological one from its
    second position, past the language token the recording does not have."""
    tensor = fed_field(example, modality, field)
    return tensor[:, 1:] if modality == "phon" else tensor


def phon_targets_of(example: dict) -> torch.Tensor:
    """The labels where they line up with the recording, past the ``[BOS]`` that the
    language token is scored against."""
    return example["target"].phon.labels[:, 1:]


def run_forward(model: Model, example: dict, pathway: str) -> dict[str, torch.Tensor]:
    parts = {
        f"{modality}_{side}": {
            f"{modality}_{side}_input": fed_field(example, modality, f"{side}_input_ids"),
            f"{modality}_{side}_pad_mask": fed_field(example, modality, f"{side}_pad_mask"),
        }
        for modality in ("orth", "phon")
        for side in ("enc", "dec")
    }
    needed = {
        "o2p": ("orth_enc", "phon_dec"),
        "p2o": ("phon_enc", "orth_dec"),
        "p2p": ("phon_enc", "phon_dec"),
        "op2op": ("orth_enc", "orth_dec", "phon_enc", "phon_dec"),
    }[pathway]
    kwargs = {k: v for name in needed for k, v in parts[name].items()}
    return model(task=pathway, **kwargs)


def recorded_cap(baseline: dict) -> int:
    """The most tokens a recorded generation wrote after its start.

    Every recorded orthographic row is 30 wide, the two tokens of ``[LANG, BOS]`` and 28
    more. A generation here is given the same 28, so it can be no wider than the recording.
    """
    widths = {
        recorded["orth_tokens"].shape[1]
        for recorded in baseline["generate"].values()
        if "orth_tokens" in recorded
    }
    assert widths == {30}, widths
    return 28


def assert_same_form(actual: torch.Tensor, recorded: torch.Tensor, name: str) -> None:
    assert actual.shape == recorded.shape, f"{name} shape"
    assert actual.dtype == recorded.dtype, f"{name} dtype"
    assert bool(torch.isfinite(actual).all()), f"{name} holds a non-finite value"


@pytest.fixture(scope="module")
def baseline() -> dict:
    if not FIXTURE_PATH.exists():
        pytest.skip(
            f"{FIXTURE_PATH.name} missing; regenerate with "
            "`uv run python tests/fixtures/capture_phon_baseline.py` on the pre-refactor commit"
        )
    return torch.load(FIXTURE_PATH, weights_only=False)


@pytest.fixture(scope="module")
def rebuilt(baseline):
    tokenizer = BridgeTokenizer()
    example = {
        "input": tokenizer.encode_input(baseline["words"]),
        "target": tokenizer.encode_target(baseline["words"]),
    }
    assert example["input"].phon is not None, "baseline words no longer encode"
    assert example["target"] is not None, "baseline words no longer encode"
    # The recording holds no language ids and no count of memory rows. The ids are the
    # tokenizer's. The count is one: every recorded ``global_encoding`` has one row.
    assert {g["global_encoding"].shape[1] for g in baseline["generate"].values()} == {1}
    model = Model(
        ModelConfig(
            vocab=VocabSpec(
                **{
                    k: v
                    for k, v in baseline["vocab"].items()
                    if k in VocabSpec.model_fields and k != "phon_vocab_size"
                },
                # The table's, not the recorded 36: the model is built on the live table.
                phon_vocab_size=tokenizer.get_vocabulary_sizes()["phonological"],
                orth_language_ids=tokenizer.orth_language_ids,
                phon_pad_row=tokenizer.phon_pad_row,
                phon_bos_row=tokenizer.phon_bos_row,
                phon_eos_row=tokenizer.phon_eos_row,
            ),
            d_model=baseline["d_model"],
            nhead=baseline["nhead"],
            d_embedding=1,
            seed=baseline["seed"],
        )
    )
    model.eval()
    return tokenizer, example, model


# Recorded fields that VocabSpec deliberately does not carry: nothing read them.
RETIRED_VOCAB_FIELDS = {"orth_spc_id", "phon_spc_id"}
# Recorded phonological ids are feature columns. VocabSpec holds the rows of the same tokens.
ROW_FIELD_OF = {
    "phon_pad_id": "phon_pad_row",
    "phon_bos_id": "phon_bos_row",
    "phon_eos_id": "phon_eos_row",
}


def test_vocab_spec_unchanged(baseline, rebuilt):
    """Superseded in five values; see this module's docstring. The recorded
    ``orth_vocab_size`` is the size before the Spanish characters, which sit after every
    entry it counted, and the recorded ``phon_vocab_size`` the size before the language
    tokens, likewise. The three recorded phonological ids are the feature columns of the
    rows the spec holds. Every other recorded value is the tokenizer's, exactly."""
    tokenizer, _, _ = rebuilt
    table = tokenizer.phoneme_tokenizer.phoneme_table
    current = VocabSpec.from_tokenizer(tokenizer).model_dump()
    for key, expected in baseline["vocab"].items():
        if key in RETIRED_VOCAB_FIELDS:
            assert key not in current, f"VocabSpec.{key} came back"
            continue
        if key == "orth_vocab_size":
            assert current[key] - len(SPANISH_CHARACTERS) == expected, f"VocabSpec.{key} changed"
            assert tokenizer.char_tokenizer.vocab[expected:] == list(SPANISH_CHARACTERS)
            continue
        if key == "phon_vocab_size":
            assert current[key] - len(LANGUAGE_TOKENS) == expected, f"VocabSpec.{key} changed"
            columns = [table.feature_of(token) for token in LANGUAGE_TOKENS]
            assert columns == list(range(expected, current[key]))
            continue
        if key in ROW_FIELD_OF:
            assert key not in current, f"VocabSpec.{key} came back"
            row = current[ROW_FIELD_OF[key]]
            assert table.features_of(row).tolist() == [expected], f"VocabSpec.{key} changed"
            continue
        assert current[key] == expected, f"VocabSpec.{key} changed"


@pytest.mark.parametrize(
    "field",
    ["orth_enc_input_ids", "orth_dec_input_ids", "orth_enc_pad_mask", "orth_dec_pad_mask"],
)
def test_orthographic_encoding_unchanged(baseline, rebuilt, field):
    _, example, _ = rebuilt
    actual = recorded_field(example, "orth", field.removeprefix("orth_"))
    assert torch.equal(actual, baseline["tok"][field])


@pytest.mark.parametrize("field", ["phon_enc_pad_mask", "phon_dec_pad_mask"])
def test_phonological_pad_masks_unchanged(baseline, rebuilt, field):
    _, example, _ = rebuilt
    actual = recorded_field(example, "phon", field.removeprefix("phon_"))
    assert torch.equal(actual, baseline["tok"][field])


@pytest.mark.parametrize("side", ["enc", "dec"])
def test_phonological_feature_sets_unchanged(baseline, rebuilt, side):
    """The load-bearing one: same features per position, whatever the storage.

    Superseded at three phonemes and at the first position; see this module's docstring."""
    tokenizer, example, _ = rebuilt
    table = tokenizer.phoneme_tokenizer.phoneme_table
    whole = fed_field(example, "phon", f"{side}_input_ids")
    assert bool((whole[:, 0] == table.row_index["[--]"]).all())
    assert not bool(fed_field(example, "phon", f"{side}_pad_mask")[:, 0].any())
    actual = canon_features(recorded_field(example, "phon", f"{side}_input_ids"), tokenizer)
    recorded = baseline["tok"][f"phon_{side}_features"]
    held = sum(position in RECODED for row in recorded for position in row)
    assert held == RECODED_POSITIONS
    assert actual == recoded(recorded)


def test_phon_targets_unchanged(baseline, rebuilt):
    """Superseded at three phonemes and in form; see this module's docstring. The labels
    are row ids, and the features of each row are compared with the recording."""
    tokenizer, example, _ = rebuilt
    table = tokenizer.phoneme_tokenizer.phoneme_table
    assert bool((example["target"].phon.labels[:, 0] == table.row_index["[BOS]"]).all())
    labels = phon_targets_of(example)
    pad_feature = baseline["vocab"]["phon_pad_id"]
    # One class per feature column but [PAD], and the [PAD] id throughout an unscored row.
    features = table.multihot[labels][..., :pad_feature].long()
    features[labels == table.row_index["[PAD]"]] = pad_feature

    expected, held = recoded_targets(baseline["tok"]["phon_targets"])
    assert held == RECODED_POSITIONS
    assert torch.equal(features, expected)


def test_an_input_without_phonology_generates_on_the_pathway_the_stand_in_served(baseline, rebuilt):
    """Superseded in part; see this module's docstring.

    The recorded stand-in is checked to be what the docstring says it was, all padding,
    so nothing it held is being dropped. Then the reason it existed is asserted: an input
    carrying orthography alone generates on ``o2p``. Oracle: invariant. ``o2p`` reads no
    phonology, so that input generates bitwise what the input carrying both generates,
    and it fills the fields the recording fills, in the recorded form.
    """
    tokenizer, example, model = rebuilt
    recorded = baseline["placeholder_phon"]
    rows = len(baseline["words"])
    pad_feature = (baseline["vocab"]["phon_pad_id"],)
    for side in ("enc", "dec"):
        assert recorded[f"{side}_features"] == [[pad_feature]] * rows
        assert recorded[f"{side}_pad_mask"].shape == (rows, 1)
        assert bool(recorded[f"{side}_pad_mask"].all())

    orthography_only = BridgeInput(orth=example["input"].orth)
    assert orthography_only.phon is None

    cap = recorded_cap(baseline)
    start = {"phon_start": tokenizer.phon_start([None] * rows), "deterministic": True}
    result = model.generate(orthography_only, "o2p", max_new_tokens=cap, **start)
    both = model.generate(example["input"], "o2p", max_new_tokens=cap, **start)
    expected = baseline["generate"]["o2p"]

    assert_same_form(result.global_encoding, expected["global_encoding"], "global_encoding")
    assert torch.equal(result.global_encoding, both.global_encoding)
    assert torch.equal(result.phon_tokens, both.phon_tokens)
    assert [len(row) for row in result.phon_probs] == [len(row) for row in both.phon_probs]
    assert all(
        torch.equal(a, b)
        for row, other in zip(result.phon_probs, both.phon_probs, strict=True)
        for a, b in zip(row, other, strict=True)
    )
    assert result.orth_tokens is None and "orth_tokens" not in expected


@pytest.mark.parametrize("side", ["enc", "dec"])
def test_embed_phon_tokens_has_the_recorded_form(baseline, rebuilt, side):
    """Superseded in part; see this module's docstring. The recorded values held a
    position vector and another draw of the weights. The shape and dtype still hold."""
    _, example, model = rebuilt
    ids = recorded_field(example, "phon", f"{side}_input_ids")
    assert_same_form(model.embed_phon_tokens(ids), baseline["embed"][side], f"embed/{side}")


def test_gradients_unchanged(baseline, rebuilt):
    """Superseded at three phonemes; see this module's docstring.

    The gradient of an embedded batch's sum with respect to the phonological embedding
    counts how often each feature is active, divided by its phoneme's feature count. No
    weight enters it and no position does. The recording is checked to be that count over
    the recorded feature sets, at the tolerance it has always had, ``GRAD_ATOL`` and
    ``GRAD_RTOL``. The model's gradient is compared, at the same tolerance, with the count
    over those sets recoded."""
    _, example, model = rebuilt
    recorded = baseline["grads"]["phonology_embedding"]
    features = baseline["tok"]["phon_dec_features"]

    def expected(sets):
        counts = feature_counts(sets, recorded.shape[0]).to(recorded.dtype)
        return counts[:, None].expand_as(recorded)

    assert torch.allclose(recorded, expected(features), atol=GRAD_ATOL, rtol=GRAD_RTOL)

    model.zero_grad(set_to_none=True)
    model.embed_phon_tokens(recorded_field(example, "phon", "dec_input_ids")).sum().backward()
    actual = model.phonology_embedding.weight.grad
    model.zero_grad(set_to_none=True)
    columns = recorded.shape[0]
    assert torch.allclose(
        actual[:columns], expected(recoded(features)), atol=GRAD_ATOL, rtol=GRAD_RTOL
    )
    # The columns of the language tokens, which the ids past the first position never hold.
    assert not bool(actual[columns:].any())


def test_the_recorded_position_gradient_has_no_parameter_left_to_reach(baseline, rebuilt):
    """Superseded; see this module's docstring.

    The recording holds the gradient of the same sum with respect to a table of 30
    position embeddings. It is checked to be what that would be, the number of rows in
    every slot the batch reaches and zero in the rest, so nothing else it held is being
    dropped. The model has no such table, and what holds in its place is asserted: the
    phonological embedding is the only parameter an embedding reaches.
    """
    _, example, model = rebuilt
    ids = recorded_field(example, "phon", "dec_input_ids")
    rows, width = ids.shape
    recorded = baseline["grads"]["phon_position_embedding"]
    assert recorded.shape == (30, baseline["d_model"])
    assert torch.equal(recorded[:width], torch.full_like(recorded[:width], rows))
    assert torch.equal(recorded[width:], torch.zeros_like(recorded[width:]))

    model.zero_grad(set_to_none=True)
    model.embed_phon_tokens(ids).sum().backward()
    reached = [name for name, parameter in model.named_parameters() if parameter.grad is not None]
    model.zero_grad(set_to_none=True)
    assert reached == ["phonology_embedding.weight"]


@pytest.mark.parametrize("pathway", ["o2p", "p2o", "p2p", "op2op"])
def test_forward_logits_have_the_recorded_form(baseline, rebuilt, pathway):
    """Superseded in part; see this module's docstring. The values moved with the weights.
    Which outputs the pathway returns still holds, and so do the shape and dtype of the
    orthographic ones. A phonological output keeps the recorded batch size, sequence
    length and dtype, and holds a distribution over the table's rows at each position."""
    tokenizer, example, model = rebuilt
    with torch.no_grad():
        actual = run_forward(model, example, pathway)
    expected = baseline["logits"][pathway]
    assert set(actual) == set(expected), f"{pathway} output keys changed"
    for key, want in expected.items():
        if key == "orth":
            assert_same_form(actual[key], want, f"{pathway}/{key}")
            continue
        words, _, length, _ = want.shape
        rows = tokenizer.phoneme_tokenizer.phoneme_table.num_rows
        # One position longer than the recording: the language token.
        assert actual[key].shape == (words, rows, length + 1), f"{pathway}/{key} shape"
        assert actual[key].dtype == want.dtype, f"{pathway}/{key} dtype"
        totals = actual[key].exp().sum(dim=1)
        assert torch.allclose(totals, torch.ones_like(totals), atol=1e-5), f"{pathway}/{key}"


@pytest.mark.parametrize("pathway", ["o2p", "p2o", "p2p", "op2op", "o2o"])
def test_generation_fills_the_recorded_fields(baseline, rebuilt, pathway):
    """Superseded in part; see this module's docstring. The generated values moved with
    the weights. What still holds of each recorded field is asserted: that the pathway
    fills it and no other, its dtype and its row count, that every id lies in its
    vocabulary, and for orthography its vector widths and the recorded length.

    The orthographic lengths are equal because the two models end their rows alike, which
    is a fact about these weights and not a rule: given the recorded cap, no orthographic
    row of either ends before it. Measured 2026-11-24 on CPU."""
    tokenizer, example, model = rebuilt
    words = len(baseline["words"])
    cap = recorded_cap(baseline)
    # The words carry no language, so orthography starts unspecified.
    start = tokenizer.orth_start([None] * words)
    result = model.generate(
        example["input"],
        pathway,
        max_new_tokens=cap,
        orth_start=start,
        phon_start=tokenizer.phon_start([None] * words),
        deterministic=True,
    )
    expected = baseline["generate"][pathway]
    vocab = baseline["vocab"]

    assert_same_form(result.global_encoding, expected["global_encoding"], "global_encoding")

    if "orth_tokens" in expected:
        assert result.orth_tokens is not None
        recorded_tokens, recorded_probs = expected["orth_tokens"], expected["orth_probs"]
        assert result.orth_tokens.dtype == recorded_tokens.dtype
        assert result.orth_tokens.shape == recorded_tokens.shape == (words, 2 + cap)
        assert torch.equal(result.orth_tokens[:, :2], start)
        assert int(result.orth_tokens.min()) >= 0
        assert int(result.orth_tokens.max()) < vocab["orth_vocab_size"]
        assert len(result.orth_probs) == words
        for row in result.orth_probs:
            assert len(row) == recorded_probs.shape[1]
            assert {step.shape for step in row} == {recorded_probs.shape[2:]}
            assert {step.dtype for step in row} == {recorded_probs.dtype}
    else:
        assert result.orth_tokens is None and result.orth_probs is None

    if "phon_tokens" in expected:
        recorded_probs, recorded_vecs = expected["phon_probs"], expected["phon_vecs"]
        bos = (vocab["phon_bos_id"],)
        # The recording says one thing three ways, so reading one of them drops nothing.
        assert torch.equal(recorded_vecs.bool(), recorded_probs > 0.5)
        for row, recorded_row in enumerate(expected["phon_tokens"]):
            on = tuple(recorded_vecs[row, 0].nonzero().flatten().tolist())
            assert [tuple(p) for p in recorded_row] == [bos, on or (vocab["phon_pad_id"],)]

        table = tokenizer.phoneme_tokenizer.phoneme_table
        assert result.phon_tokens is not None and result.phon_probs is not None
        assert result.phon_tokens.shape[0] == len(result.phon_probs) == words
        unspecified = (table.feature_of("[--]"),)
        assert canon_features(result.phon_tokens[:, :2], tokenizer) == [[unspecified, bos]] * words
        assert int(result.phon_tokens.min()) >= 0
        assert int(result.phon_tokens.max()) < table.num_rows
        steps = [step for row in result.phon_probs for step in row]
        assert {step.shape for step in steps} == {(table.num_rows,)}
        assert {step.dtype for step in steps} == {recorded_probs.dtype}
    else:
        assert result.phon_tokens is None and result.phon_probs is None
