# 0022. Punctuation is written and not spoken

Status: Accepted
Date: 2026-11-28
Amends [0015](0015-language-belongs-to-each-word.md)

## Context

A word is a run of non-whitespace (record 0015), and phonology looked each word up in
its lexicon exactly as written. So `round,` was looked up with its comma, was not found,
and the whole row had no pronunciation. "round white rolls" encoded and "round, white,
rolls" did not. A dataset refuses a row with no pronunciation, so no punctuated sentence
could train.

Stripping every mark is not the fix. The English lexicon holds marks in its keys: 6498
apostrophes, 525 hyphens and 58 periods inside a key, 802 keys ending in an apostrophe,
47 ending in a period and 20 starting with an apostrophe. `goin'` is `G OW1 AH0 N` and
`goin` is `G OY1 N`. `'cause` is not `cause`. The Spanish lexicon holds none.

## Decision

**Phonology speaks a row's words and not its punctuation, and the lexicon decides which
marks belong to a word.** Orthography is unchanged and keeps every character.

| a word | is spoken as |
|---|---|
| held by the lexicon as written | that entry |
| held once marks are taken off its ends | the longest such spelling the lexicon holds; of two equally long, the one keeping more at the end |
| not held whole, with hyphens or dashes inside | its parts, each looked up by these same rules, with a gap between them |
| marks alone | nothing: no phoneme and no gap |
| anything else | no pronunciation |

The marks are the constant `SILENT_MARKS` in
`bridge/domain/tokenizer/phoneme_tokenizer.py`. A mark inside a word is never removed.
The typographic apostrophe is looked up as `'`.

A pronunciation number (record 0021) past 1 needs a word spoken as one entry, and raises
`ValueError` otherwise. A language token is written before the next spoken word whose
language differs from the last one written.

## Rejected

- **Strip all punctuation before lookup.** It turns `goin'` into `goin` and `mr.` into
  `mr`, and loses the 849 keys that end in a mark.
- **Clean the text in the dataset.** Orthography should keep what a reader sees, and the
  two modalities read one string.
- **Expand numerals and symbols** (`3` as "three", `&` as "and"). That is a second
  lexicon with rules of its own, per language. A row holding one still has no
  pronunciation, which is what it had.
- **Build possessives and contractions by rule** (`puppy's` from `puppy`). The lexicon
  lacks some: of 20 tried, `bunny's`, `kitty's`, `puppy's`, `giraffe's`, `dinosaur's`,
  `monkey's` and `mommy'll` are missing. A rule would be English morphology inside the
  tokenizer. The custom lexicon can add them.

## Consequences

- A dotted key wins at the end of a sentence. `a.` is the letter, so "i saw a." ends in
  `EY1`. Of the keys with a mark at an end whose bare spelling is also a key, 165 have a
  first pronunciation that differs from the bare word's, most of them possessives that
  differ in one unstressed vowel.
- The curved apostrophe and quotation marks, the two dashes and the ellipsis character
  are silent in phonology and `[UNK]` in orthography, which has no entry for them.
- Phonology and orthography can count a row's words differently. `well-known` is one
  written word and two spoken ones. Language codes and pronunciation numbers go by
  written words.

## Measured

2026-11-28, CPU, one thread, torch 2.12.0+cu130, on the tree of record 0021 with this change. Scripts and
outputs are in `.claude/worktrees/pronunciation-numbers-probes/`, which git does not
track.

| what | reading | script |
|---|---|---|
| rows that encoded before, on the tree of record 0020 and on this one: every key of both lexicons tagged, every English key untagged, 7500 phrases | 261539 of 261539 rows bitwise equal, 25667182 elements | `m1_dump.py`, `m1_compare.py`, output `m1_compare_punct.txt` |
| `encode_input` on 2000 rows with no mark and no number, the two trees run alternately, 50 timed calls each | 44.81 ms before and 50.51 ms after by the median, 41.52 and 47.02 by the minimum; slower in 9 of 10 rounds. Record 0021's change is part of that | `m6_driver.py`, output `m6_punct.txt` |
| defects planted one at a time in a copy of the tree, against `test_punctuation_in_phonology.py` | 8 of 8 fail at least 1 test; the unplanted copy passes, and so does a copy without the whole-key shortcut, which changes no behaviour | `plant_punctuation_defects.py` |
| the suite | `1429 passed, 7 skipped` on each of three runs, in 17.43 to 18.89 s by pytest's count | `python -m pytest -q -p no:cacheprovider` |
