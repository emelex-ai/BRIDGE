# 0021. A language code may carry a pronunciation number

Status: Accepted
Date: 2026-11-28
Amends [0015](0015-language-belongs-to-each-word.md) and
[0016](0016-a-training-example-is-an-input-and-a-target.md)

## Context

Phonology looks each word up in its own language's lexicon (the file that maps each
spelling of one language to its phonemes), by the word's position in the row (record
0015). A lexicon can list several pronunciations for one spelling. Phonology always took
the first.

So a homograph, one spelling with more than one pronunciation, had one pronunciation
whatever its sentence. "i read it yesterday" and "i read every day" both gave `R EH1 D`.
A model trained on phrases was taught the wrong sound for one of them, and no dataset
could say otherwise.

Think of a dictionary that prints three numbered senses under a headword, and a reader
who is only ever allowed the first.

This is not a rare case in English. 9242 of the 123472 keys of the English lexicon list
more than one pronunciation. For 8980 of those, the pronunciations differ in more than
their stress digits. No Spanish key lists more than one. "Measured" gives the command.

## Decision

**A per-word language code may carry a pronunciation number: `EN:2`.** It asks for the
second pronunciation the English lexicon lists for that word.

```
i read every day        EN EN:2 EN EN
[EN] [BOS] AY1 [SPC] R IY1 D [SPC] EH1 V ER0 IY0 [SPC] D EY1 [EOS]
```

| point | rule |
|---|---|
| The count | From 1, in the order the lexicon lists a word's pronunciations. A bare code means 1 |
| Where it is accepted | Wherever a code for one word is: a string of codes, a list or a tuple, and the dataset's `language` and `target_language` cells |
| The form | A code, a colon and a positive whole number in plain digits. `EN:0`, `EN:-1`, `EN:`, `EN:x`, `EN:1.0`, `EN:1:2`, `EN:01` and `:2` each raise `ValueError` |
| `--` | `--:2` raises `ValueError`. `--` is the code of a row whose language was never given, and it names no lexicon |
| One code for a whole row | May carry a number only when the row has exactly one word, since a number belongs to one word. So `orth_start` and `phon_start`, which build the start of a generated row and have no word, refuse a numbered code |
| The language | The number is no part of it. `EN` then `EN:2` is no change of language, and no language token is written there in either modality |
| Orthography | Does not read the number at all |
| A number too high | `ValueError` from `PhonemeTokenizer` (words to phoneme row ids), naming the word, the language, the number and how many the lexicon lists |
| A word its lexicon lacks | No phonology, numbered or not, as record 0015 has it |
| `Example` | A dataset row stores each code with its number, so a shuffle cannot part them |
| No `target_language` column | A row whose `language` cell carries any number raises `ValueError` at load, naming the row |
| A number too high, in a dataset | Found when the row is read, not at load, since the load looks no word up. That `ValueError` names the word, not the row |

`split_number` in `bridge/domain/tokenizer/languages.py` parts a code from its number.
`read_rows`, the one function both tokenizers read a row through, hands each of them the
bare codes and the numbers apart. `CharacterTokenizer` (characters to ids) drops the
numbers.

**Nothing chooses the number.** Which pronunciation a word has in its sentence is the
dataset author's to supply.

## Alternatives rejected

**Two more dataset columns,** one of numbers for each side. Every row and every tokenizer
call would carry two more fields, almost always empty. The numbers would also be a second
list to keep in step with the words, beside the codes. Language was already a tag on each
word, by position, on both sides of a row, and read through one function. The number
rides on it.

**A marker inside the word,** such as `read#2` in `word_raw`. The word is what
orthography spells, so the marker would reach the characters unless every reader of the
string stripped it. A code is never spelt.

**Inheriting a numbered `language` as the target's.** With no `target_language` column, a
row whose `language` is one code gives its target that code (record 0016). A number is
about a word of the input and says nothing about the target. Handed on in silence it
would pick a pronunciation for a target nobody numbered, and a repetition row would look
right while a translation row was mispronounced. The load raises and asks for the column.

**Choosing the number in the library,** by part of speech. Tagging settles "read" and
"record". It does not settle "bass", whose two pronunciations are both nouns. The library
would also need a tagger, and it ships no such dependency (record 0010).

## Consequences

**A row with no number encodes as it did.** A bare code means 1, which is the first
pronunciation, the one phonology always took.

**The model does not change.** The number is in no token of either modality. No
vocabulary entry, phoneme table row, parameter or checkpoint is touched, and
`decode_with_languages` returns bare codes.

**A numbered row is tied to its lexicon file.** The number counts in the file's order. A
lexicon edit that reorders or drops a word's pronunciations changes what every numbered
row means, and nothing raises unless the number now runs past the end.

**The first pronunciation is not the commonest.** It is only the first listed. A dataset
with no numbers trains whichever one the file happens to open with.

**Only English takes a number above 1 today,** since no Spanish key lists a second
pronunciation.

**An out-of-range number in a dataset is reported late and by word.** The load checks a
number's form and not its range. The message at the read names the word, the language,
the number and the count, and not the row of the file.

## Measured

2026-11-28, on the tree of record 0020 with this change, CPU, torch 2.12.0+cu130.

**Lexicon counts.** `json.load` of each file under
`bridge/core/pronunciation_lexicons/`, counting the keys whose list holds more than one
pronunciation, and of those the keys whose pronunciations are not all equal once every
digit is stripped from every phoneme.

| lexicon | keys | list more than one | differ in more than stress digits |
|---|---|---|---|
| `en.json` | 123472 | 9242 | 8980 |
| `es.json` | 7095 | 0 | 0 |

Of the 9242, 8416 list two, 611 three, 212 four, 2 five and 1 seven.
`tests/test_documentation.py` recounts the keys and the keys with more than one, which
the map and the README quote, on every run. Nothing recounts the 8980 or the split by
how many are listed.

**The example rows.** The two rows the map lays out and the four results the README
shows are what the tokenizer returns. `tests/test_documentation.py` encodes the map's
rows and runs the README's block.

**The suite.** `1387 passed, 7 skipped` on each of three runs, in 18.37 to 19.66 s by
pytest's own count. Command: `BRIDGE_DEVICE=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python
-m pytest -q -p no:cacheprovider`, load average 4.8 to 6.0.

**Against the tree before the change.** Measured 2026-11-28 on CPU, one thread, torch
2.12.0+cu130, the base the tree of record 0020 and the change uncommitted on it.
The scripts and their outputs are in `.claude/worktrees/pronunciation-numbers-probes/`,
which git does not track.

| what | reading | script |
|---|---|---|
| rows with no number, encoded as an input and as a target on both trees: every key of both lexicons tagged, every English key untagged, 7500 phrases at seed 20261128 | 261539 of 261539 rows bitwise equal, 25667182 elements; the trees agree on the 1494 rows with no phonology | `m1_dump.py`, `m1_compare.py` |
| the same comparator with one id moved by one | 261538 of 261539, naming the row | the same |
| every number of every English key with more than one pronunciation, against the n-th list of `en.json` read by the script | 19522 of 19530 pairs equal | `m23.py` |
| the number one past the last, on each of those keys | 9242 of 9242 raise `ValueError`, on each side | the same |
| orthography of each pair against the bare code | 19523 of 19523 bitwise equal, 1034456 elements | the same |
| 13 defects planted one at a time in copies of the tree, against the two new test files and the two older language test files | 13 of 13 fail at least 2 tests; the unplanted copy passes | `m4_plants.py` |
| `encode_input` on 2000 rows with no number, the two trees run alternately in 10 processes each, 50 timed calls a tree | 43.78 ms before and 47.64 ms after by the median, 40.79 and 44.88 by the minimum; slower in 10 of 10 rounds | `m6_driver.py`, output `m6_after_trim.txt` |

The 8 unequal pairs are two facts about `en.json`, not about the number. Seven belong to
the key `""`, which lists seven pronunciations and is a row of no words, so a numbered
code on it raises. The eighth is the second pronunciation of `JUANITA`, which holds `UW`
with no stress digit. No row of the phoneme table has that name, so it encodes as
`[UNK]`.

The planted defects: the index off by one, the number ignored, the range check
deleted, the number left on the code three ways, `0` accepted, the refusal of `--:2`
deleted, the refusal of `:2` deleted, the one-word rule deleted, the dataset's
`target_language` rule deleted, and everything after the colon ignored two ways.

**A missing word hides a number too high that comes after it.** A row is read word by
word and stops at the first word its lexicon lacks. `["zzqxv read"]` with `"EN EN:9"`
gives no phonology and raises nothing, and `["read zzqxv"]` with `"EN:9 EN"` raises. The
same holds across the rows of one call.
