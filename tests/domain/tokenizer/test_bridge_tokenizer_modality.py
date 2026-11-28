"""Pins a missing modality, the start of generation in each modality, and the tokenizer's ids.

Three properties nothing else asserts:

* **a missing modality is ``None``**: a nonword has no phonology, and the input says so by
  carrying ``None`` where the phonemes would be. No tensor stands in for it.
* **a data condition is not an argument error**: a word with no pronunciation gives
  ``None``; a language code that does not exist, or rows in the wrong form, raises.
* **``orth_start`` and ``phon_start`` are what training feeds each decoder first**:
  ``[LANG, BOS]``, the first two ids of any target whose first word is in that language.

Oracles: hand-written ids, the lexicon, and the target encoding itself for the start.
"""

import pytest
import torch

from bridge.domain.datamodels import BridgeInput
from bridge.domain.tokenizer import BridgeTokenizer

# A nonword: orthographically fine, absent from the pronunciation lexicon.
NONWORD = "blathe"
WORD = "cat"


@pytest.fixture(scope="module")
def tok():
    return BridgeTokenizer()


def test_the_nonword_is_in_no_lexicon(tok):
    """The premise of this module, checked against the lexicon itself."""
    assert NONWORD not in tok.phoneme_tokenizer.pronunciation_dict
    assert "en" in tok.phoneme_tokenizer.pronunciation_dict[WORD]


def test_a_nonword_input_carries_orthography_and_no_phonology(tok):
    """The reason an input may lack a modality: o2p generation from a pronounceable
    nonword."""
    inputs = tok.encode_input([NONWORD])
    assert isinstance(inputs, BridgeInput)
    assert inputs.phon is None
    assert len(inputs) == 1


def test_the_orthography_of_a_nonword_is_what_a_word_would_get(tok):
    """Oracle: the character tokenizer. Missing phonology changes nothing else."""
    inputs = tok.encode_input([WORD, NONWORD], ["EN", "ES"])
    want = tok.char_tokenizer.encode_input([WORD, NONWORD], ["EN", "ES"])
    assert inputs.phon is None
    assert torch.equal(inputs.orth.ids, want.ids)
    assert torch.equal(inputs.orth.pad_mask, want.pad_mask)


def test_a_nonword_gives_no_target(tok):
    assert tok.encode_target([NONWORD]) is None
    assert tok.encode_target([WORD, NONWORD]) is None


def test_the_phoneme_tokenizer_returns_none_for_a_nonword(tok):
    assert tok.phoneme_tokenizer.encode_input([WORD, NONWORD]) is None
    assert tok.phoneme_tokenizer.encode_target([WORD, NONWORD]) is None


def test_a_word_carries_both_modalities(tok):
    """The control for the tests above: ``None`` is not what every input carries."""
    inputs = tok.encode_input([WORD])
    assert inputs.orth is not None
    assert inputs.phon is not None


def test_an_unsupported_language_code_raises(tok):
    """A language BRIDGE does not have is the caller's mistake, not a data condition.

    A typo in a language code and a word absent from the pronunciation lexicon must not
    be the same return value, or a caller cannot tell them apart.
    """
    with pytest.raises(ValueError, match="Invalid languages"):
        tok.encode_input([WORD], ["FR"])
    with pytest.raises(ValueError, match="Invalid languages"):
        tok.encode_target([WORD], ["FR"])


def test_a_word_absent_from_the_lexicon_is_not_an_error(tok):
    """The control for the test above, and the reason its failure means what it claims.

    Same call shape, a supported language, a word with no pronunciation. If this raised
    too then ``None`` would mean nothing; if the test above returned ``None`` the two
    conditions would be conflated.
    """
    assert tok.encode_input(["zzqxwv"], ["EN"]).phon is None
    assert tok.encode_target(["zzqxwv"], ["EN"]) is None


def test_an_argument_error_is_raised_for_a_nonword_too(tok):
    """The argument is checked before the lexicon is read, so a nonword does not hide a
    bad language code behind a ``None``."""
    with pytest.raises(ValueError, match="Invalid languages"):
        tok.encode_input(["zzqxwv"], ["FR"])
    with pytest.raises(ValueError, match="Invalid languages"):
        tok.encode_target(["zzqxwv"], ["FR"])


@pytest.mark.parametrize("encoder", ["encode_input", "encode_target"])
def test_rows_are_a_list_of_strings(tok, encoder):
    """One form only: a bare string is not a one-row list."""
    with pytest.raises(TypeError, match="The rows to encode are a list of strings"):
        getattr(tok, encoder)(WORD)


@pytest.mark.parametrize("encoder", ["encode_input", "encode_target"])
def test_languages_are_one_entry_per_row(tok, encoder):
    """One form only: a list or tuple with an entry for each row. A lone code is not
    spread over the rows, and a wrong count raises."""
    encode = getattr(tok, encoder)
    with pytest.raises(ValueError, match="one entry per row, got 'EN'"):
        encode([WORD, "dog"], "EN")
    with pytest.raises(ValueError, match="1 language entries for 2 rows"):
        encode([WORD, "dog"], ["EN"])
    assert encode([WORD, "dog"], ("EN", None)) is not None


# The start of each modality for the codes ES, EN, none and es, written out by hand.
# Orthography: 6, 7 and 8 are ``--``, ``EN`` and ``ES``, and 0 is ``[BOS]``. Phonology: rows
# 98, 99 and 100 are ``[--]``, ``[EN]`` and ``[ES]``, and row 86 is ``[BOS]``.
STARTS = {
    "orth": [[8, 0], [7, 0], [6, 0], [8, 0]],
    "phon": [[100, 86], [99, 86], [98, 86], [100, 86]],
}


@pytest.mark.parametrize("modality", ["orth", "phon"])
def test_a_start_is_lang_then_bos_for_each_row(tok, modality):
    """Oracle: hand-written ids."""
    start = getattr(tok, f"{modality}_start")(["ES", "EN", None, "es"])
    assert start.tolist() == STARTS[modality]
    assert start.dtype == torch.long


@pytest.mark.parametrize("modality", ["orth", "phon"])
def test_a_start_is_what_training_feeds_the_decoder_first(tok, modality):
    """Oracle: the target encoding. Whatever follows, a target whose first word is in a
    language opens with that language's start, so generation continues from a state
    training produced. The third row changes language after its first word."""
    texts, languages = ["cat", "no me", "the gato"], ["EN", "ES", "EN ES"]
    target = getattr(tok.encode_target(texts, languages), modality)
    start = getattr(tok, f"{modality}_start")(["EN", "ES", "EN"])
    assert torch.equal(start, target.ids[:, :2])


@pytest.mark.parametrize("modality", ["orth", "phon"])
def test_a_start_takes_one_code_per_row(tok, modality):
    """It names the first word's language. Later words are the decoder's to write."""
    build = getattr(tok, f"{modality}_start")
    with pytest.raises(ValueError, match="2 language codes"):
        build(["EN ES"])
    with pytest.raises(ValueError, match="Invalid languages"):
        build(["FR"])
    with pytest.raises(ValueError, match="one entry per row"):
        build("EN")


def test_vocabulary_sizes_come_from_the_child_tokenizers(tok):
    sizes = tok.get_vocabulary_sizes()
    assert sizes["orthographic"] == tok.char_tokenizer.get_vocabulary_size()
    assert sizes["phonological"] == tok.phoneme_tokenizer.get_vocabulary_size()


def test_special_ids_are_read_from_the_child_tokenizers(tok):
    assert tok.orth_bos_id == tok.char_tokenizer.char_2_idx["[BOS]"]
    assert tok.orth_eos_id == tok.char_tokenizer.char_2_idx["[EOS]"]
    assert tok.orth_pad_id == tok.char_tokenizer.char_2_idx["[PAD]"]
    assert tok.orth_spc_id == tok.char_tokenizer.char_2_idx[" "]
    rows = tok.phoneme_tokenizer.phoneme_table.row_index
    assert tok.phon_bos_row == rows["[BOS]"]
    assert tok.phon_eos_row == rows["[EOS]"]
    assert tok.phon_pad_row == rows["[PAD]"]
    assert tok.phon_spc_row == rows["[SPC]"]


def test_phonological_labels_are_the_fed_phonemes_one_position_on(tok):
    """Oracle: the phoneme table. The decoder is fed ``[EN], [BOS], K, AE1, T`` and scored
    against ``[BOS], K, AE1, T, [EOS]``, each a row id."""
    table = tok.phoneme_tokenizer.phoneme_table
    target = tok.encode_target([WORD], ["EN"]).phon
    fed = [table.row_index[name] for name in ("[EN]", "[BOS]", "K", "AE1", "T")]

    assert target.ids.tolist() == [fed]
    assert target.labels.tolist() == [[*fed[1:], table.row_index["[EOS]"]]]


def test_padded_label_positions_carry_the_loss_ignore_index(tok):
    """Oracle: the rule. A padded position holds the ``[PAD]`` row, so the loss skips it."""
    target = tok.encode_target(["a", "elephant"], ["EN", "EN"]).phon
    assert bool(target.pad_mask[0].any()), "the short row must be padded"
    # A label is the token after the one fed, so the last position fed holds [EOS] as its
    # label, and everything after it is padding.
    last = int((~target.pad_mask[0]).sum()) - 1
    assert target.labels[0, last] == tok.phon_eos_row
    assert bool((target.labels[0, last + 1 :] == tok.phon_pad_row).all())
    assert bool((target.labels[1] != tok.phon_pad_row).all())


def test_decode_names_each_token_and_leaves_out_the_frame(tok):
    """Oracle: the names written out by hand. ``[BOS]``, ``[EOS]``, ``[PAD]`` and the
    language tokens frame a row and are not part of what it says; a gap between words is.
    The third row changes language, so a language token inside a row is left out too."""
    ids = tok.encode_input(["a cat", "at", "no me"], ["EN", "EN", "ES EN"]).phon.ids
    said = [["AH0", "[SPC]", "K", "AE1", "T"], ["AE1", "T"], ["N", "AO1", "[SPC]", "M", "IY1"]]
    assert tok.phoneme_tokenizer.decode(ids.tolist()) == said
    assert tok.decode(phono_indices=ids.tolist()) == {"phonological": said}


def test_decode_leaves_out_every_language_token_and_keeps_unk(tok):
    """Oracle: hand-written row ids. 98, 99 and 100 are ``[--]``, ``[EN]`` and ``[ES]``;
    86, 87 and 90 frame a row; 88 and 89 are ``[UNK]`` and ``[SPC]``, which a row says."""
    assert tok.phoneme_tokenizer.decode([[98, 86, 88, 89, 99, 66, 89, 100, 87, 90]]) == [
        ["[UNK]", "[SPC]", "K", "[SPC]"]
    ]
