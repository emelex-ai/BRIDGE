"""A language code may carry a pronunciation number: ``EN:2`` is the second pronunciation
the English lexicon lists for that word, counted from 1. A bare code means 1.

Oracle: analytic. Every expected phoneme is typed out below, read by hand from
``bridge/core/pronunciation_lexicons/en.json`` and ``es.json`` on 2026-11-28. No test reads
a lexicon or calls the tokenizer to learn what to expect. Where two encodings are compared
with each other, the comparison is a differential on one row with and without a number,
and ids, masks and labels are compared bitwise.
"""

import re

import pytest
import torch

from bridge.domain.tokenizer import BridgeTokenizer

# word, code, the pronunciation that code selects. The lexicon lists, in order:
#   read     R EH1 D | R IY1 D
#   lead     L EH1 D | L IY1 D
#   record   R AH0 K AO1 R D | R EH1 K ER0 D | R IH0 K AO1 R D
#   present  P R EH1 Z AH0 N T | P R IY0 Z EH1 N T | P ER0 Z EH1 N T
#   the      DH AH0 | DH AH1 | DH IY0
#   day      D EY1
#   gato     G AA0 T AO0, in the Spanish lexicon
SELECTED = [
    ("read", "EN", ["R", "EH1", "D"]),
    ("read", "EN:1", ["R", "EH1", "D"]),
    ("read", "EN:2", ["R", "IY1", "D"]),
    ("lead", "EN:1", ["L", "EH1", "D"]),
    ("lead", "EN:2", ["L", "IY1", "D"]),
    ("record", "EN", ["R", "AH0", "K", "AO1", "R", "D"]),
    ("record", "EN:2", ["R", "EH1", "K", "ER0", "D"]),
    ("record", "EN:3", ["R", "IH0", "K", "AO1", "R", "D"]),
    ("present", "EN:3", ["P", "ER0", "Z", "EH1", "N", "T"]),
    ("the", "EN:3", ["DH", "IY0"]),
    ("day", "EN:1", ["D", "EY1"]),
    ("gato", "ES:1", ["G", "AA0", "T", "AO0"]),
]

# word, a code one past the last pronunciation, how many the lexicon lists.
ONE_PAST_THE_LAST = [
    ("read", "EN:3", 2),
    ("record", "EN:4", 3),
    ("day", "EN:2", 1),
    ("gato", "ES:2", 1),
]

MALFORMED = ["EN:0", "EN:01", "EN:-1", "EN:", "EN:x", "EN:1.0", "EN:1:2", ":2", "--:2"]

SIDES = ["encode_input", "encode_target"]

# "i read every day" with "read" as R IY1 D, token for token. "every" is EH1 V ER0 IY0
# and "i" is AY1, each the first listed.
I_READ_EVERY_DAY = ["[EN]", "[BOS]", "AY1", "[SPC]", "R", "IY1", "D", "[SPC]"] + [
    "EH1",
    "V",
    "ER0",
    "IY0",
    "[SPC]",
    "D",
    "EY1",
    "[EOS]",
]
# The one position of that layout where R EH1 D and R IY1 D differ.
READ_VOWEL = 5


@pytest.fixture(scope="module")
def tok():
    return BridgeTokenizer()


def phon_names(tok, ids):
    names = list(tok.phoneme_tokenizer.phoneme_table.row_index)
    return [names[int(i)] for i in ids]


def char_names(tok, ids):
    return [tok.char_tokenizer.idx_2_char[int(i)] for i in ids]


def tensors(encoding) -> dict[str, torch.Tensor]:
    """Every tensor of a ``Tokens`` or a ``Target``, by name."""
    out = {"ids": encoding.ids, "pad_mask": encoding.pad_mask}
    if hasattr(encoding, "labels"):
        out["labels"] = encoding.labels
    return out


def assert_bitwise_equal(a, b):
    x, y = tensors(a), tensors(b)
    assert x.keys() == y.keys()
    for name in x:
        assert x[name].dtype == y[name].dtype, name
        assert torch.equal(x[name], y[name]), name


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(("word", "code", "phonemes"), SELECTED)
def test_a_number_selects_that_pronunciation_of_a_one_word_row(tok, side, word, code, phonemes):
    encoding = getattr(tok, side)([word], [code])
    assert tok.phoneme_tokenizer.decode(encoding.phon.ids.tolist()) == [phonemes]


@pytest.mark.parametrize(
    ("word", "numbered"), [("read", "EN:2"), ("lead", "EN:2"), ("record", "EN:2"), ("the", "EN:3")]
)
def test_a_number_past_one_changes_the_ids(tok, word, numbered):
    """A decode that mapped both pronunciations to one string would hide a tokenizer that
    ignores the number, so the ids themselves are compared."""
    bare = tok.encode_input([word], ["EN"]).phon.ids
    chosen = tok.encode_input([word], [numbered]).phon.ids
    assert not torch.equal(bare, chosen)
    bare_target = tok.encode_target([word], ["EN"]).phon
    chosen_target = tok.encode_target([word], [numbered]).phon
    assert not torch.equal(bare_target.ids, chosen_target.ids)
    assert not torch.equal(bare_target.labels, chosen_target.labels)


@pytest.mark.parametrize(
    "codes",
    [
        "EN EN:2 EN EN",
        ["EN", "EN:2", "EN", "EN"],
        ("EN", "EN:2", "EN", "EN"),
        "en en:2 en en",
        "EN:1 EN:2 EN:1 EN:1",
    ],
    ids=["string", "list", "tuple", "lower case", "every word numbered"],
)
def test_every_form_of_per_word_codes_takes_a_number(tok, codes):
    """Oracle: the hand-written layout. A language token appears once, at the start, so
    ``EN`` then ``EN:2`` is not a change of language."""
    texts = ["i read every day"]
    source = tok.encode_input(texts, [codes]).phon
    target = tok.encode_target(texts, [codes]).phon
    assert phon_names(tok, source.ids[0]) == I_READ_EVERY_DAY
    assert phon_names(tok, target.ids[0]) == I_READ_EVERY_DAY[:-1]
    assert phon_names(tok, target.labels[0]) == I_READ_EVERY_DAY[1:]
    assert not source.pad_mask.any()
    assert not target.pad_mask.any()


def test_a_batch_holds_three_pronunciations_of_one_spelling(tok):
    """The second pronunciation of "record" is one phoneme shorter, so its row is padded."""
    texts, codes = ["record", "record", "record"], ["EN", "EN:2", "EN:3"]
    expected = [
        ["R", "AH0", "K", "AO1", "R", "D"],
        ["R", "EH1", "K", "ER0", "D"],
        ["R", "IH0", "K", "AO1", "R", "D"],
    ]
    source = tok.encode_input(texts, codes).phon
    target = tok.encode_target(texts, codes).phon
    assert tok.phoneme_tokenizer.decode(source.ids.tolist()) == expected
    assert tok.phoneme_tokenizer.decode(target.ids.tolist()) == expected
    assert tok.phoneme_tokenizer.decode(target.labels.tolist()) == expected
    # [LANG] [BOS], six phonemes, [EOS]: nine wide, and only the short row is padded.
    assert source.ids.shape == (3, 9)
    assert source.pad_mask.sum(dim=1).tolist() == [0, 1, 0]
    assert phon_names(tok, source.ids[1])[-2:] == ["[EOS]", "[PAD]"]


def test_orthography_is_bitwise_the_same_with_and_without_a_number(tok):
    """Differential. Rows of one word, of several, and of two languages."""
    texts = ["i read every day", "record", "the word is gato", "lead the record"]
    numbered = ["EN EN:2 EN EN", "EN:3", "EN:3 EN EN:2 ES", ["EN:2", "EN:2", "EN:3"]]
    bare = ["EN EN EN EN", "EN", "EN EN EN ES", ["EN", "EN", "EN"]]
    assert_bitwise_equal(tok.encode_input(texts, numbered).orth, tok.encode_input(texts, bare).orth)
    assert_bitwise_equal(
        tok.encode_target(texts, numbered).orth, tok.encode_target(texts, bare).orth
    )


def test_phonology_differs_only_inside_the_numbered_word(tok):
    """Differential. R EH1 D and R IY1 D are the same length, so every other position of
    the row must hold the id it held without the number."""
    texts = ["i read every day"]
    bare_input = tok.encode_input(texts, ["EN"]).phon
    numbered_input = tok.encode_input(texts, ["EN EN:2 EN EN"]).phon
    bare_target = tok.encode_target(texts, ["EN"]).phon
    numbered_target = tok.encode_target(texts, ["EN EN:2 EN EN"]).phon

    def moved(a, b):
        assert a.shape == b.shape
        return (a != b).nonzero().tolist()

    assert moved(bare_input.ids, numbered_input.ids) == [[0, READ_VOWEL]]
    assert moved(bare_target.ids, numbered_target.ids) == [[0, READ_VOWEL]]
    # Labels sit one position on from the ids.
    assert moved(bare_target.labels, numbered_target.labels) == [[0, READ_VOWEL - 1]]
    assert torch.equal(bare_input.pad_mask, numbered_input.pad_mask)
    assert torch.equal(bare_target.pad_mask, numbered_target.pad_mask)
    assert phon_names(tok, bare_input.ids[0])[READ_VOWEL] == "EH1"
    assert phon_names(tok, numbered_input.ids[0])[READ_VOWEL] == "IY1"


@pytest.mark.parametrize(
    ("texts", "numbered", "bare"),
    [
        (["read"], ["EN:1"], ["EN"]),
        (["i read every day"], ["EN:1 EN:1 EN:1 EN:1"], ["EN"]),
        (["i read every day"], [["EN", "EN:1", "EN", "EN"]], [["EN", "EN", "EN", "EN"]]),
        (["the word is gato"], ["EN EN:1 EN ES:1"], ["EN EN EN ES"]),
        (["gato", "read"], ["ES:1", "en:1"], ["ES", "EN"]),
    ],
)
@pytest.mark.parametrize("side", SIDES)
def test_number_one_is_the_bare_code_in_both_modalities(tok, side, texts, numbered, bare):
    with_one = getattr(tok, side)(texts, numbered)
    without = getattr(tok, side)(texts, bare)
    assert_bitwise_equal(with_one.orth, without.orth)
    assert_bitwise_equal(with_one.phon, without.phon)


@pytest.mark.parametrize("side", SIDES)
def test_case_of_a_numbered_code_is_normalised(tok, side):
    texts = ["i read every day", "record"]
    lower = getattr(tok, side)(texts, ["en en:2 en en", "en:3"])
    upper = getattr(tok, side)(texts, ["EN EN:2 EN EN", "EN:3"])
    assert_bitwise_equal(lower.orth, upper.orth)
    assert_bitwise_equal(lower.phon, upper.phon)


def test_a_mixed_language_row_keeps_exactly_its_language_tokens(tok):
    """Oracle: hand-written layouts of both modalities. "the" is DH IY0 as its third
    pronunciation and "is" is IH0 Z as its second. The only switch is before "gato"."""
    texts, codes = ["the word is gato"], ["EN:3 EN:1 EN:2 ES"]
    orth = ["EN", "[BOS]", *"the word is ", "ES", *"gato", "[EOS]"]
    phon = [
        "[EN]",
        "[BOS]",
        "DH",
        "IY0",
        "[SPC]",
        "W",
        "ER1",
        "D",
        "[SPC]",
        "IH0",
        "Z",
        "[SPC]",
    ] + ["[ES]", "G", "AA0", "T", "AO0", "[EOS]"]
    source = tok.encode_input(texts, codes)
    target = tok.encode_target(texts, codes)
    assert char_names(tok, source.orth.ids[0]) == orth
    assert char_names(tok, target.orth.ids[0]) == orth[:-1]
    assert char_names(tok, target.orth.labels[0]) == orth[1:]
    assert phon_names(tok, source.phon.ids[0]) == phon
    assert phon_names(tok, target.phon.ids[0]) == phon[:-1]
    assert phon_names(tok, target.phon.labels[0]) == phon[1:]
    language_ids = torch.tensor(tok.orth_language_ids, device=source.orth.ids.device)
    assert int(torch.isin(source.orth.ids, language_ids).sum()) == 2


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize(("word", "code", "listed"), ONE_PAST_THE_LAST)
def test_a_number_past_the_last_pronunciation_raises(tok, side, word, code, listed):
    """The boundary: ``SELECTED`` holds the last valid number of each of these words."""
    names_word_and_count = rf"(?is)(?=.*{word})(?=.*\b{listed}\b)"
    with pytest.raises(ValueError, match=names_word_and_count):
        getattr(tok, side)([word], [code])


@pytest.mark.parametrize("side", SIDES)
def test_a_number_out_of_range_raises_inside_a_longer_row(tok, side):
    """5 is past the two pronunciations of "read", and no other digit 2 is in the call,
    so the 2 in the message can only be the count."""
    with pytest.raises(ValueError, match=r"(?is)(?=.*read)(?=.*\b2\b)"):
        getattr(tok, side)(["i read every day"], ["EN EN:5 EN EN"])


@pytest.mark.parametrize(
    ("texts", "codes"),
    [
        (["zzxqv"], ["EN:2"]),
        (["zzxqv"], ["EN:1"]),
        (["i zzxqv"], ["EN EN:2"]),
        # "read" is in the English lexicon and not in the Spanish one.
        (["read"], ["ES:2"]),
        (["read"], ["ES"]),
    ],
)
def test_a_word_its_lexicon_lacks_has_no_phonology_numbered_or_not(tok, texts, codes):
    source = tok.encode_input(texts, codes)
    assert source.phon is None
    assert tok.decode(source.orth.ids.tolist())["orthographic"] == texts
    assert tok.encode_target(texts, codes) is None


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("code", MALFORMED)
@pytest.mark.parametrize(
    ("text", "form"),
    [
        ("read", "{}"),
        ("i read every", "EN {} EN"),
        ("i read every", ["EN", "{}", "EN"]),
        ("i read every", ("EN", "{}", "EN")),
    ],
    ids=["one word", "string", "list", "tuple"],
)
def test_a_malformed_number_raises(tok, side, code, text, form):
    """``--:2`` beside ``EN`` is wrong twice, as a number on ``--`` and as ``--`` beside a
    language, so only the type is asserted for it there."""
    codes = form.format(code) if isinstance(form, str) else type(form)(c.format(code) for c in form)
    wrong_twice = code == "--:2" and text != "read"
    match = None if wrong_twice else "(?i)" + re.escape(code)
    with pytest.raises(ValueError, match=match):
        getattr(tok, side)([text], [codes])


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("text", ["i read", "i read every day", "read  read"])
def test_one_numbered_code_for_a_row_of_several_words_raises(tok, side, text):
    with pytest.raises(ValueError, match="EN:2"):
        getattr(tok, side)([text], ["EN:2"])


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("codes", ["EN:2", ["EN:2"], ("EN:2",)], ids=["string", "list", "tuple"])
def test_one_numbered_code_for_a_row_of_one_word_selects(tok, side, codes):
    encoding = getattr(tok, side)(["read"], [codes])
    assert tok.phoneme_tokenizer.decode(encoding.phon.ids.tolist()) == [["R", "IY1", "D"]]


@pytest.mark.parametrize("start", ["orth_start", "phon_start"])
@pytest.mark.parametrize("code", ["EN:2", "ES:1", "EN:1"])
def test_a_generation_start_takes_no_number(tok, start, code):
    """A start is a row with no words, so a number has no word to belong to."""
    with pytest.raises(ValueError, match=code):
        getattr(tok, start)([code])


@pytest.mark.parametrize("side", SIDES)
def test_a_numbered_code_for_a_row_with_no_words_raises(tok, side):
    with pytest.raises(ValueError, match="EN:2"):
        getattr(tok, side)([""], ["EN:2"])


def test_decoding_returns_bare_codes(tok):
    texts = ["i read every day", "the word is gato", "record"]
    codes = ["EN EN:2 EN EN", "EN:3 EN EN:2 ES", "EN:3"]
    expected = [
        ("i read every day", ["EN", "EN", "EN", "EN"]),
        ("the word is gato", ["EN", "EN", "EN", "ES"]),
        ("record", ["EN"]),
    ]
    assert tok.decode_with_languages(tok.encode_input(texts, codes).orth.ids.tolist()) == expected
    assert tok.decode_with_languages(tok.encode_target(texts, codes).orth.ids.tolist()) == expected


@pytest.mark.parametrize("languages", [None, [None], ["--"], ["EN"], ["en"]])
@pytest.mark.parametrize("side", SIDES)
def test_a_call_with_no_number_reads_the_first_pronunciation(tok, side, languages):
    """``--`` reads the English lexicon, so every one of these is R EH1 D."""
    encoding = getattr(tok, side)(["read"], languages)
    assert tok.phoneme_tokenizer.decode(encoding.phon.ids.tolist()) == [["R", "EH1", "D"]]
