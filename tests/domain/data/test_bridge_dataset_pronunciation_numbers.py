"""A dataset's ``language`` and ``target_language`` cells may carry pronunciation numbers.

``EN:2`` is the second pronunciation the English lexicon lists for that word. The input
and the target of a row each carry their own numbers.

Oracle: analytic. Every expected phoneme is typed out here, read by hand from
``bridge/core/pronunciation_lexicons/en.json`` on 2026-11-28:

    read     R EH1 D | R IY1 D
    lead     L EH1 D | L IY1 D
    record   R AH0 K AO1 R D | R EH1 K ER0 D | R IH0 K AO1 R D
    the      DH AH0 | DH AH1 | DH IY0
    every    EH1 V ER0 IY0 first, i AY1, day D EY1
"""

import pickle

import pytest

# (word_raw, language, target_raw, target_language)
ROWS = [
    ("i read every day", "EN EN:2 EN EN", "read", "EN"),
    ("read", "EN", "the lead", "EN EN:2"),
    ("record", "EN:3", "record", "EN:2"),
    ("read", "en:2", "lead", "en:2"),
]

STORED = [
    (("EN", "EN:2", "EN", "EN"), ("EN",)),
    (("EN",), ("EN", "EN:2")),
    (("EN:3",), ("EN:2",)),
    (("EN:2",), ("EN:2",)),
]

# The phonemes of each row's input and of its target, [SPC] between words.
PHONEMES = [
    (
        ["AY1", "[SPC]", "R", "IY1", "D", "[SPC]", "EH1", "V", "ER0", "IY0", "[SPC]", "D", "EY1"],
        ["R", "EH1", "D"],
    ),
    (["R", "EH1", "D"], ["DH", "AH0", "[SPC]", "L", "IY1", "D"]),
    (["R", "IH0", "K", "AO1", "R", "D"], ["R", "EH1", "K", "ER0", "D"]),
    (["R", "IY1", "D"], ["L", "IY1", "D"]),
]

MALFORMED = ["EN:0", "EN:01", "EN:-1", "EN:", "EN:x", "EN:1.0", "EN:1:2", ":2", "--:2"]

# "target_language" holds the word "language", so the input's column is matched only
# where "target_" does not precede it.
NAMES_COLUMN = {"language": r"(?<!target_)language", "target_language": "target_language"}


def write_csv(path, rows, header="word_raw,language,target_raw,target_language"):
    width = header.count(",") + 1
    lines = [",".join(row[:width]) for row in rows]
    path.write_text(header + "\n" + "".join(line + "\n" for line in lines))
    return str(path)


def decode(dataset, ids):
    return dataset.tokenizer.phoneme_tokenizer.decode(ids.tolist())


@pytest.fixture
def dataset(tmp_path, load):
    return load(write_csv(tmp_path / "rows.csv", ROWS))


def test_an_example_stores_its_codes_with_their_numbers(dataset):
    assert type(dataset.examples[0])._fields == (
        "input",
        "input_languages",
        "target",
        "target_languages",
    )
    assert [(e.input_languages, e.target_languages) for e in dataset.examples] == STORED
    assert [(e.input, e.target) for e in dataset.examples] == [(r[0], r[2]) for r in ROWS]


@pytest.mark.parametrize("row", range(len(ROWS)))
def test_each_side_of_a_row_reads_its_own_pronunciation(dataset, row):
    batch = dataset[row]
    expected_input, expected_target = PHONEMES[row]
    assert decode(dataset, batch.input.phon.ids) == [expected_input]
    assert decode(dataset, batch.target.phon.ids) == [expected_target]
    assert decode(dataset, batch.target.phon.labels) == [expected_target]


def test_a_slice_reads_every_row_with_its_own_numbers(dataset):
    batch = dataset[0 : len(ROWS)]
    assert decode(dataset, batch.input.phon.ids) == [i for i, _ in PHONEMES]
    assert decode(dataset, batch.target.phon.ids) == [t for _, t in PHONEMES]
    assert decode(dataset, batch.target.phon.labels) == [t for _, t in PHONEMES]


def test_orthography_of_a_numbered_row_is_its_text(dataset):
    """Decoding leaves language tokens out, so a number that leaked into orthography as
    characters would show here."""
    batch = dataset[0 : len(ROWS)]
    decoded = dataset.tokenizer.decode(batch.input.orth.ids.tolist())["orthographic"]
    assert decoded == [row[0] for row in ROWS]
    languages = dataset.tokenizer.decode_with_languages(batch.input.orth.ids.tolist())
    assert languages[0] == ("i read every day", ["EN", "EN", "EN", "EN"])
    assert languages[2] == ("record", ["EN"])


def test_a_pkl_file_holds_numbered_codes_as_a_list_or_a_tuple(tmp_path, load):
    columns = {
        "word_raw": ["i read every day", "record"],
        "language": [["EN", "EN:2", "EN", "EN"], ("EN:3",)],
        "target_raw": ["the lead", "read"],
        "target_language": [("EN:3", "EN:2"), ["EN:2"]],
    }
    path = tmp_path / "rows.pkl"
    with open(path, "wb") as f:
        pickle.dump(columns, f)
    dataset = load(str(path))
    assert [(e.input_languages, e.target_languages) for e in dataset.examples] == [
        (("EN", "EN:2", "EN", "EN"), ("EN:3", "EN:2")),
        (("EN:3",), ("EN:2",)),
    ]
    batch = dataset[0:2]
    assert decode(dataset, batch.input.phon.ids) == [PHONEMES[0][0], PHONEMES[2][0]]
    assert decode(dataset, batch.target.phon.ids) == [
        ["DH", "IY0", "[SPC]", "L", "IY1", "D"],
        ["R", "IY1", "D"],
    ]


@pytest.mark.parametrize(
    ("word", "cell"),
    [("read", "EN:2"), ("read", "EN:1"), ("i read", "EN EN:2")],
    ids=["one numbered code", "number one", "per word"],
)
def test_a_numbered_language_with_no_target_language_column_raises(tmp_path, load, word, cell):
    """A number belongs to a word of the input, so it cannot be handed to the target.
    Row 0 is the control: the same file loads when no cell carries a number."""
    header = "word_raw,language,target_raw"
    control = write_csv(
        tmp_path / "bare.csv", [("lead", "EN", "lead"), (word, "EN", "lead")], header
    )
    assert len(load(control)) == 2
    path = write_csv(tmp_path / "rows.csv", [("lead", "EN", "lead"), (word, cell, "lead")], header)
    with pytest.raises(ValueError, match=r"(?i)row 1\b"):
        load(path)


@pytest.mark.parametrize("column", ["language", "target_language"])
@pytest.mark.parametrize("cell", MALFORMED)
def test_a_malformed_number_raises_at_load_naming_row_and_column(tmp_path, load, column, cell):
    bad = ("read", cell, "lead", "EN") if column == "language" else ("read", "EN", "lead", cell)
    path = write_csv(tmp_path / "rows.csv", [("lead", "EN:2", "read", "EN:2"), bad])
    with pytest.raises(ValueError, match=rf"(?is)(?=.*row 1\b)(?=.*{NAMES_COLUMN[column]})"):
        load(path)


@pytest.mark.parametrize("column", ["language", "target_language"])
def test_one_numbered_code_for_several_words_raises_at_load(tmp_path, load, column):
    bad = (
        ("i read", "EN:2", "lead", "EN")
        if column == "language"
        else ("read", "EN", "the lead", "EN:2")
    )
    path = write_csv(tmp_path / "rows.csv", [("lead", "EN:2", "read", "EN:2"), bad])
    with pytest.raises(ValueError, match=rf"(?is)(?=.*row 1\b)(?=.*{NAMES_COLUMN[column]})"):
        load(path)


@pytest.mark.parametrize(
    ("bad", "word", "listed"),
    [
        (("read", "EN:3", "lead", "EN"), "read", 2),
        (("lead", "EN", "record", "EN:4"), "record", 3),
        (("gato", "ES:2", "gato", "ES"), "gato", 1),
    ],
    ids=["input", "target", "spanish input"],
)
def test_a_number_past_the_last_pronunciation_raises_at_the_read(tmp_path, load, bad, word, listed):
    """The load does not look a word up, so it accepts the row. Row 0 holds the last
    valid number of "read" and of "record" and reads."""
    path = write_csv(tmp_path / "rows.csv", [("read", "EN:2", "record", "EN:3"), bad])
    dataset = load(path)
    assert len(dataset) == 2
    assert decode(dataset, dataset[0].input.phon.ids) == [["R", "IY1", "D"]]
    assert decode(dataset, dataset[0].target.phon.ids) == [["R", "IH0", "K", "AO1", "R", "D"]]
    names_word_and_count = rf"(?is)(?=.*{word})(?=.*\b{listed}\b)"
    with pytest.raises(ValueError, match=names_word_and_count):
        dataset[1]
    with pytest.raises(ValueError, match=names_word_and_count):
        dataset[0:2]


def test_a_shuffle_keeps_each_row_with_its_numbers(dataset):
    """Invariant: whatever order the rows land in, each stored example reads as the
    phonemes written beside it above."""
    by_example = dict(zip(dataset.examples, PHONEMES, strict=True))
    dataset.shuffle(len(ROWS), seed=3)
    for position, example in enumerate(dataset.examples):
        batch = dataset[position]
        expected_input, expected_target = by_example[example]
        assert decode(dataset, batch.input.phon.ids) == [expected_input]
        assert decode(dataset, batch.target.phon.ids) == [expected_target]
