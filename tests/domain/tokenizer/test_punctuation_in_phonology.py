"""Punctuation is written and not spoken: what phonology makes of a punctuated row.

The oracle for a spoken row is the same row written without its marks, encoded by the
same tokenizer, and compared bitwise. Where a mark belongs to the word, the phonemes are
written out by hand from ``en.json``.
"""

import pytest
import torch

from bridge.domain.tokenizer.bridge_tokenizer import BridgeTokenizer

SIDES = ["encode_input", "encode_target"]


@pytest.fixture(scope="module")
def tok():
    return BridgeTokenizer()


def phon(tok, side, text, languages="EN"):
    encoded = getattr(tok, side)([text], [languages])
    return encoded.phon


def phonemes(tok, text, languages="EN"):
    return tok.phoneme_tokenizer.decode(phon(tok, "encode_input", text, languages).ids.tolist())[0]


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(
    ("written", "spoken"),
    [
        ("round, white, rolls.", "round white rolls"),
        ('"good morning," said the cat!', "good morning said the cat"),
        ("(read)", "read"),
        ("wait... what?!", "wait what"),
        ("stop - now", "stop now"),
        ("stop \u2014 now", "stop now"),
        ("go\u2014now", "go now"),
        ("a well-known man", "a well known man"),
        ("\u201cgood\u201d \u2018morning\u2019", "good morning"),
        ("don\u2019t go", "don't go"),
        ("- stop", "stop"),
    ],
)
def test_a_punctuated_row_is_spoken_as_the_row_without_its_marks(tok, side, written, spoken):
    got, want = phon(tok, side, written), phon(tok, side, spoken)
    assert torch.equal(got.ids, want.ids)
    assert torch.equal(got.pad_mask, want.pad_mask)
    if side == "encode_target":
        assert torch.equal(got.labels, want.labels)


@pytest.mark.parametrize(
    ("written", "expected"),
    [
        # The lexicon holds each of these with its mark, and not as the bare word's sound.
        ("goin',", ["G", "OW1", "AH0", "N"]),
        ("'cause", ["K", "AH0", "Z"]),
        ("mr.", ["M", "IH1", "S", "T", "ER0"]),
        ('"mr."', ["M", "IH1", "S", "T", "ER0"]),
        ("what's", ["W", "AH1", "T", "S"]),
        ("what's?", ["W", "AH1", "T", "S"]),
        # Held whole, so it is one word and not "ice" then "cream".
        ("ice-cream", ["AY1", "S", "K", "R", "IY2", "M"]),
        ("...", []),
    ],
)
def test_the_lexicon_decides_which_marks_belong_to_a_word(tok, written, expected):
    assert phonemes(tok, written) == expected


@pytest.mark.parametrize("side", SIDES)
def test_orthography_keeps_every_mark(tok, side):
    text = '"round, white," said mr. brown-bear!'
    encoded = getattr(tok, side)([text], ["EN"])
    assert tok.decode(ortho_indices=encoded.orth.ids.tolist())["orthographic"] == [text]


@pytest.mark.parametrize("text", ["rock & roll", "i have 3 cats", "blorp-cat", "zzqxv,", "50%"])
def test_a_symbol_that_stands_for_a_word_is_not_silent(tok, text):
    assert tok.encode_input([text], ["EN"]).phon is None
    assert tok.encode_target([text], ["EN"]) is None


def test_a_pronunciation_number_reads_through_the_marks(tok):
    assert phonemes(tok, "i (read), daily.", "EN EN:2 EN") == (
        ["AY1", "[SPC]", "R", "IY1", "D", "[SPC]", "D", "EY1", "L", "IY0"]
    )


@pytest.mark.parametrize(("text", "languages"), [("well-known", "EN:2"), ("i - go", "EN EN:2 EN")])
def test_a_number_past_one_needs_a_word_spoken_as_one_entry(tok, text, languages):
    with pytest.raises(ValueError, match="one lexicon entry"):
        tok.encode_input([text], [languages])


def test_a_language_change_is_marked_at_the_next_spoken_word(tok):
    table = tok.phoneme_tokenizer.phoneme_table
    names = tok.phoneme_tokenizer._name_of_row

    def laid_out(text, languages):
        return [names[i] for i in phon(tok, "encode_input", text, languages).ids[0].tolist()]

    assert laid_out("the - gato", "EN EN ES") == laid_out("the gato", "EN ES")
    # The dash carries the change and is not spoken, so the next spoken word marks it.
    assert laid_out("the - gato", "EN ES ES") == laid_out("the gato", "EN ES")
    # The row opens in the language of its first word, spoken or not.
    assert laid_out("- gato", "EN ES")[:3] == ["[EN]", "[BOS]", "[ES]"]
    assert table.row_index["[ES]"] in phon(tok, "encode_input", "- gato", "EN ES").ids


def test_spanish_marks_are_silent(tok):
    got = phon(tok, "encode_input", "\u00bfqu\u00e9 dijo usted?", "ES")
    want = phon(tok, "encode_input", "qu\u00e9 dijo usted", "ES")
    assert torch.equal(got.ids, want.ids)
