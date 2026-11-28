# BRIDGE architecture

The current state of the system. This document is living: rewrite it when the structure
changes, and do not narrate the change here. Decisions and their evidence belong in
`docs/decisions/`.

## What the model does

A word has two representations. **Orthography** is its characters. **Phonology** is its
phonemes, where each phoneme is defined by a set of binary phonetic features rather than being
an atom. The model encodes either modality into a shared global representation and decodes
back out to either, which gives five pathways:

| pathway | reads | writes |
|---|---|---|
| `o2p` | orthography | phonology |
| `p2o` | phonology | orthography |
| `o2o` | orthography | orthography |
| `p2p` | phonology | phonology |
| `op2op` | both, cross-attended | both |

Which modalities a pathway reads and writes is declared once, in `PATHWAY_IO`
(`bridge/domain/datamodels/pathways.py`), and every other question, which decoder loop runs, which
loss terms exist, which tensors a training forward needs, which inputs the boundary
validates, is a query against it rather than its own list. All five train and all five
generate. See `docs/decisions/0011`.

`ModelConfig` (`bridge/domain/datamodels/model_config.py`) accepts only sizes for which
that holds. The five layer counts, `d_model`, `nhead` and `d_embedding` are each at least
one. `nhead` divides `d_model` into heads of two or more dimensions. A mistake in a size
fails when the config is built, and the error names the field. See `docs/decisions/0014`
and `docs/decisions/0017`.

| size | default | what it sets |
|---|---|---|
| `d_model` | 64 | the width of every token vector |
| `nhead` | 2 | attention heads; each gets `d_model / nhead` dimensions |
| `d_embedding` | 2 | rows of the global memory, which is all a decoder reads of the input |
| `num_orth_enc_layers`, `num_phon_enc_layers` | 2 | layers of each encoder |
| `num_mixing_enc_layers` | 2 | layers of the mixer, the stack that writes the global memory |
| `num_orth_dec_layers`, `num_phon_dec_layers` | 2 | layers of each decoder |

A head needs two dimensions because position is a rotation of pairs of them. A head of
one has no pair, so the encoders would read "cat" and "act" as one word. The smallest
size, `d_model=2` with `nhead=1`, validates and still cannot read order.

The scientific premise is that phonemes sharing phonetic features share embedding mass. A
phoneme's embedding is the mean of its active feature embeddings, never a free parameter of
its own. See `docs/decisions/0002-phoneme-row-ids-replace-ragged-feature-lists.md`.

## An example is an input and a target

A training example is two strings. The model reads the **input** and is taught to write
the **target**. They are different things by design. They may be equal: repetition is a
dataset whose two columns match, and no code treats that case differently.

Think of a flashcard. The front is what you read, and the back is what you must say.

Five types in `bridge/domain/datamodels/encodings.py` hold the tensors of an example. Each
is named for its side, and each tensor has exactly one reader.

| type | holds | read by |
|---|---|---|
| `Tokens` | `ids`, `pad_mask` | an encoder |
| `Target` | `ids`, `pad_mask`, `labels` | a decoder is fed `ids` and `pad_mask`; the loss and the metrics score against `labels` |
| `BridgeInput` | `orth` and `phon`, each a `Tokens` or `None` | the encoders |
| `BridgeTarget` | `orth` and `phon`, each a `Target` | the decoders, the loss and the metrics |
| `BridgeBatch` | `input`, a `BridgeInput`, and `target`, a `BridgeTarget` | `TrainingPipeline.forward` |

`orth` and `phon` are the names `PATHWAY_IO` gives the two modalities.

```
input.orth.ids        (batch, seq) int64      the orthography encoder
input.orth.pad_mask   (batch, seq) bool       the orthography encoder, True where padding
input.phon.ids        (batch, seq) int64      the phonology encoder
input.phon.pad_mask   (batch, seq) bool       the phonology encoder
target.orth.ids       (batch, seq) int64      the orthography decoder
target.orth.pad_mask  (batch, seq) bool       the orthography decoder
target.orth.labels    (batch, seq) int64      the loss and the metrics
target.phon.ids       (batch, seq) int64      the phonology decoder
target.phon.pad_mask  (batch, seq) bool       the phonology decoder
target.phon.labels    (batch, seq) int64      the loss and the metrics
```

A pathway reads the input tensors of each modality it reads and the target tensors of each
modality it writes, and no others. `o2p` reads `input.orth` and `target.phon`.
`tests/application/training/test_input_target_wiring.py` pins this for every tensor and
every pathway: it rolls one tensor along the batch, and the loss must move exactly when
the pathway reads that tensor.

**Both modalities have the same shape.** Orthography and phonology are both
`(batch, sequence)` integer ids with a matching boolean pad mask, and so are their labels.
An orthographic label is a character id. A phonological label is a phoneme row id.

**Labels sit one position on from the ids.** `labels[:, i]` is what the decoder must emit
after reading `ids[:, :i + 1]`.

```
input.orth.ids       [EN] [BOS] c a t [EOS]
target.orth.ids      [EN] [BOS] c a t
target.orth.labels   [BOS] c a t [EOS]
```

So `[BOS]` predicts the first character, and the last character predicts `[EOS]`.
Phonology has the same layout, phonemes in place of characters. The tokenizer builds the labels
beside the ids, and the loss and the metrics read them as they are, with no shift of their
own. See `docs/decisions/0004` and `docs/decisions/0016`.

**Each type checks itself when it is built.**

- `Tokens`: `ids` and `pad_mask` are two-dimensional, with one shape and one device.
- `Target`: the same, and `labels` are int64 and hold one row per decoder position.
- `BridgeInput`: it carries at least one modality, each a `Tokens` passed by name,
  agreeing on batch size and device.
- `BridgeTarget`: it carries both modalities, each a `Target` passed by name, agreeing on
  batch size and device.
- `BridgeBatch`: `input` is a `BridgeInput` and `target` is a `BridgeTarget`, agreeing on
  batch size and device.

An input passed where a target belongs therefore fails where it is assembled.
`BridgeBatch(input, input)` raises `TypeError`, and so does `Model.generate` handed a
`BridgeTarget`.

**A modality the input does not carry is `None`.** A nonword has no pronunciation, so
`encode_input` returns it with `phon=None`. Phonemes given without a spelling are
`BridgeInput(phon=...)`. A pathway asked to read a missing modality raises `ValueError`
naming the pathway and the modality, in training and in generation:
`pathway 'p2o' reads phon, which this input does not carry`. A target always carries both
modalities, so `encode_target` returns `None` when a word has no pronunciation.

**`BridgeTokenizer` encodes each side with its own call.**

| call | returns |
|---|---|
| `encode_input(texts, languages)` | a `BridgeInput` |
| `encode_target(texts, languages)` | a `BridgeTarget`, or `None` |
| `orth_start(languages)` | the `(batch, 2)` `[LANG, BOS]` rows that start orthographic generation |
| `phon_start(languages)` | the same for phonological generation, in phoneme row ids |

`texts` is a list of strings, one per row, and a bare string raises `TypeError`.

## Every word has a language

Each word of a string carries a language code: `EN`, `ES`, or `--` for a row whose
language was never given. `languages` is a list or tuple with one entry per row. An entry
is one code for the whole row (`"ES"`), one code per word (`"EN EN ES"`, or a list or
tuple of codes), or `None` for `--`. A tokenizer call with no `languages` gives `--` on
every row. One string for all the rows raises `ValueError`.

`bridge/domain/tokenizer/languages.py` owns the rules, and both tokenizers and the dataset
read a row through it. A word is a run of non-whitespace. One code covers every word;
otherwise the code count must equal the word count. An unsupported code, a wrong count, or
`--` beside a real code raises `ValueError`. An unsupported code gives the same message
from every entry point, and so does a wrong count.

Both modalities lay a row out the same way. It opens with the first word's language
token, and a language token appears again only where the language changes, directly
before that word's first character or phoneme.

```
the word is gato        EN EN EN ES
[EN] [BOS] t h e _ w o r d _ i s _ [ES] g a t o [EOS]
[EN] [BOS] DH AH0 [SPC] W ER1 D [SPC] IH1 Z [SPC] [ES] G AA0 T AO0 [EOS]
```

Phonology also looks each word up in its own language's lexicon, by its position in the
row. A word missing from that lexicon has no pronunciation, whichever other lexicon holds
it. `--` reads the English lexicon.

The language tokens are ordinary entries in the orthographic vocabulary, and rows of the
phoneme table: `[--]`, `[EN]` and `[ES]`. A mid-row switch sits in a target's ids and in
its labels, so it is a label the decoder is trained to emit. `decode_with_languages` reads
an orthographic row back as its text and each word's language.

The token matters when the input does not settle the output's language. A spelling read
aloud in its own language needs nothing more: the input already opens with that
language. Read as English and said in Spanish, it does, and the start of the output is
what names Spanish. See `docs/decisions/0020`.

Orthographic accuracy is reported as two pairs. `letter_wise_accuracy` and
`word_wise_accuracy` count every scored token, switches included, which are the positions
the loss trains. The `_without_switches` pair leaves out the positions whose label is a
language token, so it measures spelling alone. `VocabSpec.orth_language_ids` names the
language tokens and is required, so both pairs are always reported. Phonology reports the
same two pairs, and reads its language tokens from the phoneme table. See
`docs/decisions/0015`.

**A word's code may carry a pronunciation number.** A lexicon (the file that maps each
spelling of one language to its phonemes) can list several pronunciations for one
spelling. `EN:2` asks for the second one the English lexicon lists for that word.

Think of a dictionary entry with numbered senses. The headword is spelt one way, and the
number says which sense is meant.

```
i read it yesterday     EN EN EN EN
[EN] [BOS] AY1 [SPC] R EH1 D [SPC] IH1 T [SPC] Y EH1 S T ER0 D EY2 [EOS]

i read every day        EN EN:2 EN EN
[EN] [BOS] AY1 [SPC] R IY1 D [SPC] EH1 V ER0 IY0 [SPC] D EY1 [EOS]
```

| point | rule |
|---|---|
| The count | From 1, in the order the lexicon lists a word's pronunciations. A bare code means 1 |
| Where it is accepted | Wherever a code for one word is: a string of codes, a list or a tuple, and both language cells of a dataset row |
| The form | A code, a colon and a positive whole number in plain digits. `EN:0`, `EN:-1`, `EN:`, `EN:x`, `EN:1.0`, `EN:1:2`, `EN:01` and `:2` each raise `ValueError` |
| `--` | Takes no number, since it names no lexicon. `--:2` raises `ValueError` |
| One code for a whole row | May carry a number only when the row has exactly one word. A number belongs to one word |
| The language | The number is no part of it. `EN` then `EN:2` is no change of language, and neither modality writes a language token there |
| Orthography | Does not read the number. A row's characters are the same ids with it and without it |
| A number too high | `ValueError` from `PhonemeTokenizer` (words to phoneme row ids), naming the word, the language, the number and how many the lexicon lists |
| A word its lexicon lacks | No pronunciation, as without a number |
| Reading a row back | `decode_with_languages` returns bare codes. The number is in no token |

`orth_start` and `phon_start` build the start of a generated row, which has no words. So
each refuses a numbered code.

Nothing chooses the number. Which pronunciation a word has in its sentence is for whoever
writes the dataset to supply. The first one listed is only the first, not the commonest.

9242 of the 123472 English keys list more than one pronunciation, and none of the 7095
Spanish keys does. Counted 2026-11-28. So a number above 1 is only ever valid on an
English word. `tests/domain/tokenizer/test_pronunciation_numbers.py` pins the rules
against phonemes written out by hand. See `docs/decisions/0021`.

## Punctuation is written, not spoken

Orthography keeps every character of a row. Phonology speaks only its words.
`PhonemeTokenizer._spoken_as` (`bridge/domain/tokenizer/phoneme_tokenizer.py`) says what
one written word is spoken as, and one principle covers it: **the lexicon decides which
marks belong to a word.**

Think of reading aloud. You see the comma and the quotation marks, and you say neither.
You do say the apostrophe's word: "don't" is not "don" and "t".

```
"good morning," said mr. brown-bear!
G UH1 D [SPC] M AO1 R N IH0 NG [SPC] S EH1 D [SPC] M IH1 S T ER0 [SPC] B R AW1 N [SPC] B EH1 R
```

| a word | is spoken as | example |
|---|---|---|
| held by the lexicon as written | that entry | `mr.`, `goin'`, `ice-cream`, `don't` |
| held once marks are taken off its ends | the longest such spelling the lexicon holds | `goin',` is `goin'`; `(read)` is `read` |
| not held whole, with hyphens or dashes inside | its parts, each a word of its own | `well-known` is `well` then `known` |
| marks alone | nothing, not even a gap between words | `-`, `...`, a dash between two words |
| anything else | no pronunciation, as for any word its lexicon lacks | `zzqxv,`, `3`, `&`, `50%` |

The marks are `SILENT_MARKS`: `. , ; : ! ? ¿ ¡ ' " ( ) [ ] { }`, the hyphen, the two
dashes, the ellipsis character, and the curved and angled quotation marks. A mark inside
a word is never taken out. A symbol that stands for a word is not a mark: `&`, `%` and a
digit each have a sound, which only the lexicon could supply.

The typographic apostrophe (U+2019) is looked up as `'`, so `don’t` is `don't`.

Three consequences follow from the one principle.

- **A dotted lexicon key wins at the end of a sentence.** The English lexicon holds 47
  keys that end in a period. `a.` is the letter, so "i saw a." ends in `EY1`. Four more
  sound unlike the bare word: `calif.`, `in.`, `oct.` and `rep.`. Write the period
  apart from the word to keep it out.
- **A pronunciation number needs one entry.** A number past 1 on a word spoken as parts,
  or as nothing, raises `ValueError`.
- **A language change waits for a spoken word.** The language token is written before
  the next word that is spoken, and the row still opens in its first word's language.

A word of marks alone is still a word of its row, so it takes a language code like any
other. Phonology does not expand numerals or symbols, and it builds no form the lexicon
lacks: `puppy's` has no pronunciation though `puppy` does.

Five typographic marks are silent in phonology and unknown to orthography: the curved
apostrophe and quotation marks, the two dashes and the ellipsis character encode as
`[UNK]` there, as any character outside the vocabulary does.

`tests/domain/tokenizer/test_punctuation_in_phonology.py` pins the rules. Its oracle for
a spoken row is the same row written without its marks. See `docs/decisions/0022`.

## The orthographic vocabulary

`CharacterTokenizer` (`bridge/domain/tokenizer/character_tokenizer.py`) holds 125 entries
in a fixed order.

| ids | entries |
|---|---|
| 0 to 5 | the special tokens `[BOS]`, `[EOS]`, `[PAD]`, `[UNK]`, `[CLS]`, `[SEP]` |
| 6 to 8 | the language tokens `--`, `EN`, `ES` |
| 9 to 108 | Python's `string.printable`: the 100 digits, letters, punctuation marks and whitespace characters of ASCII |
| 109 to 124 | `SPANISH_CHARACTERS`: `á é í ó ú ü ñ`, `Á É Í Ó Ú Ü Ñ`, `¿` and `¡` |

An id is a row of the orthographic embedding and of the output head, so it is part of
every checkpoint. The list is written out in the code and never read from a lexicon file.
It grows only at its end.

Think of numbered seats. A new guest takes the next free seat, and nobody already sitting
moves.

Every spelling in both shipped lexicons is made of these characters, so every word
decodes to itself: 123472 English keys and 7095 Spanish keys, counted 2026-11-27.
`tests/domain/tokenizer/test_lexicon_spellings.py` pins that for every word of every
lexicon file. The seven lower-case Spanish letters are the ones the Spanish lexicon uses.
The capitals, `¿` and `¡` are in no lexicon word, and are there because a writer of
Spanish types them.

**A row is composed before it is read.** An accented letter can arrive as one code point
(`é`, U+00E9) or as a base letter and a combining mark (`e`, then U+0301). `read_rows` in
`bridge/domain/tokenizer/languages.py` composes every row to Unicode NFC, and both
tokenizers read a row through it. The two forms give the same ids and the same
pronunciation, and a row decodes to the composed form. A composed letter is one character,
so it is one token.

Composing never moves a word boundary, so the dataset's count of a cell's words at load,
taken on the cell as written, is the tokenizers' count. Measured 2026-11-27 over every
code point of Unicode 15.0: no code point changes between whitespace and non-whitespace
under NFC.

**Case is kept in orthography and ignored in a lexicon lookup.** `Qué` and `qué` are
different ids, and each decodes as written. Phonology looks a word up by its lower-case
composed spelling, so both have one pronunciation. A lexicon key is filed the same way,
whichever case and form its file holds it in.

**Any other character is `[UNK]`.** `ç`, `à` and `«` are three. Decoding leaves `[UNK]`
out, so `garçon` decodes as `garon`. No shipped lexicon word holds one.

## A dataset row is an input and a target

`BridgeDataset` (`bridge/domain/data/bridge_dataset.py`) reads a csv or a pkl file with
four columns.

| column | holds | when the column is missing |
|---|---|---|
| `word_raw` | the input string | the load raises `KeyError` |
| `language` | the input's languages: one code, or one code per word. A word's code may carry a pronunciation number, `EN EN:2 EN EN` | every word is English |
| `target_raw` | the target string | the load raises `KeyError`, and the message names the fix |
| `target_language` | the target's languages, in the same form | a row whose `language` is one bare code gives its target that code |

`target_raw` is required so that a misspelt column cannot train repetition in silence. For
repetition, copy `word_raw` into `target_raw`. A per-word `language` says nothing about
the target's words, so a row with one and no `target_language` raises `ValueError` at
load, naming the row. So does a row whose `language` carries a pronunciation number, even
on one code for one word. The number is about a word of the input. Handed on in silence,
it would pick a pronunciation for a target nobody numbered. A misspelt `language` or
`target_language` header is not noticed: the column counts as missing, and the last
column of the table applies.

Every language cell, on both sides, is checked when the file loads. A blank cell, `--`, an
unsupported code, a wrong count or a pronunciation number in the wrong form raises
`ValueError`, naming the row and the column. A
blank `word_raw` or `target_raw` cell raises the same way, and that is what a row missing
its last field holds. A local csv whose rows hold one more field than its header also
raises at load. That is what a comma between two codes does, and pandas would otherwise
read each row's first field as an index and load the codes as the words. A csv read from a
`gs://` path, through the storage client the caller passes, is not checked this way: there
the codes load as the words.

`dataset.examples` is one list holding one `Example` per row: `input`, `input_languages`,
`target` and `target_languages`. Each code is stored with its pronunciation number, as
`EN:2`. `shuffle` moves whole examples, so an input keeps its target and both keep their
languages and numbers.

`dataset[i]` takes an `int` or a `slice` and returns a `BridgeBatch`. Rows are read by
position only, since one spelling can sit under two languages and one input beside two
targets. Nothing is encoded at load and nothing is kept between reads. Pronunciations are
therefore not checked at load: a word with none, in the input or in the target, raises
`RuntimeError` when its row is read, wherever the row sits, naming the row and the side.
The dataset refuses such a row whichever pathway is training. A pronunciation number
past those its word has is found at the same moment, since the load looks no word up. It
raises the tokenizer's `ValueError`, which names the word and not the row. A slice that selects no
rows raises `IndexError`. A nonword input reaches a model through
`BridgeTokenizer.encode_input`, not through a dataset.

The two kinds of message number rows differently. A load names a row of the file. A read
names a position in `dataset.examples`. They differ after a shuffle, and after a row whose
`word_raw` or `target_raw` is not a string, which the load leaves out with a warning.

## Two integer id spaces

Both are `torch.long`. Only naming separates them, and confusing them yields silently wrong
output rather than an error.

- **Row space**, 0 to 100, indexes rows of the phoneme table: *which phoneme*. Every
  phonological id outside the table is one: the `ids` and `labels` of `BridgeInput.phon`
  and `BridgeTarget.phon`, `GenerationOutput.phon_tokens`, the three `VocabSpec.phon_*_row`
  ids, and what `Model.embed_phon_tokens` and `PhonemeTokenizer.decode` take.
- **Feature space**, 0 to 38, indexes phonetic feature columns: *which feature*. It is the
  columns of the table and the rows of the model's `phonology_embedding`, and nothing a
  caller is handed.

`PhonemeTable.features_of(row)` gives a row's features, and `PhonemeTable.row_of(phoneme)`
a phoneme's row.

## The phoneme table

`bridge/core/phonreps.py` owns the feature scheme and is the single source of truth. It builds
a `PhonemeTable` from `bridge/core/phonreps.csv`: a `(101, 39)` multi-hot matrix of 101 rows
by 31 phonetic features plus 5 special-token columns (`[BOS]`, `[EOS]`, `[UNK]`, `[SPC]`,
`[PAD]`) and 3 language-token columns (`[--]`, `[EN]`, `[ES]`). Loading is cached per
device for the process lifetime.

Of the 101 rows, 93 are phonemes read from the csv, 5 are the special tokens and 3 are the
language tokens. No two rows share a feature vector.

| rows | hold |
|---|---|
| 0 to 85 | the first 86 rows of the csv: the ARPAbet phonemes, and `_`, which has no feature |
| 86 to 90 | `[BOS]`, `[EOS]`, `[UNK]`, `[SPC]`, `[PAD]` |
| 91 to 97 | the next seven rows of the csv: seven phonemes of Spanish |
| 98 to 100 | `[--]`, `[EN]`, `[ES]` |

The special tokens and the language tokens sit inside the table, each block at the row
that was next when it was added, so that no row id ever moves. A phoneme appended to the
csv takes the next id after the last. `PhonemeTable.phonetic_features` is the 93 phonemes
without the special and language tokens, in csv order, so its row 86 is table row 91.

**Seven rows are Spanish.** The Spanish lexicon writes each with a symbol ARPAbet lacks.
Each row is built from an existing row and uses only the 31 features.

| symbol | row | sound | as in | features | nearest row, and the change |
|---|---|---|---|---|---|
| `X` | 91 | [x], voiceless velar fricative | "mejor", "gente" | velar, fricative | `K`, a stop made a fricative |
| `_BB_` | 92 | [β], voiced bilabial fricative | "sabe", "favor" | labial, fricative, voice | `B`, a stop made a fricative |
| `_GG_` | 93 | [ɣ], voiced velar fricative | "algo", "amigo" | velar, fricative, voice | `G`, a stop made a fricative |
| `_JJ_` | 94 | [ʎ], palatal lateral | "calle", "ella" | palatal, liquid, voice | `L`, moved from alveolar to palatal |
| `_LL_` | 95 | [ʝ], voiced palatal fricative | "yo", "ayuda" | palatal, fricative, glide, voice | `Y`, a glide made a fricative as well |
| `_NN_` | 96 | [ɲ], palatal nasal | "niño", "año" | palatal, nasal, voice | `N`, moved from alveolar to palatal |
| `_RR_` | 97 | [r], alveolar trill | "perro", "razón" | alveolar, liquid, rhotic, tap, voice | `L`, made rhotic and a tap |

Two of the names mislead. `_JJ_` is the sound spelt "ll" and `_LL_` is the sound spelt
"y". All 307 words that hold `_JJ_` are spelt with "ll", and none of the 98 that hold
`_LL_` is. `_LL_` keeps `glide` because the plain row, palatal, fricative and voice, is
already `ZH`. `_RR_` carries `tap` beside `rhotic` because a trill is a run of taps, and
that keeps it two features from `L` and two from `DX`, the tap of "pero". The other sounds
of Spanish use rows English already had: that tap, and the [ð] of "nada", which is `DH`.

**Rows are coded to stay apart.** The decoder chooses a phoneme through its features, so
two rows one feature apart are told apart by one feature's score alone. Phoneticians disagree about how several of these sounds should be written
as features. Where they do, the table takes the coding that leaves the rows farther
apart. The rows below were set that way or corrected, and `docs/decisions/0018` gives the
reason for each.

| row | features | the choice |
|---|---|---|
| `AE1` | voice, front, near-open, primary | front alone, not front and back; `AE0` and `AE2` the same |
| `W` | labial, glide, voice | voiced |
| `WH` | labial, glide | voiceless; no word of either lexicon uses it |
| `NG` | velar, nasal, voice | velar alone, so it is two features from `N`, as `M` is |
| `CH` | palatal, stop, fricative, affricate | a stop released as a fricative; `affricate` keeps it two features from `SH` |
| `JH` | palatal, stop, fricative, affricate, voice | `CH`, voiced |

Stress set aside, 21 pairs of rows still differ in one feature. Ten are voicing pairs,
such as `B` and `P`. `tests/core/test_phoneme_table.py` lists all 21, so an edit that
puts two rows side by side, or parts two, fails by name.

| feature | pairs one feature apart |
|---|---|
| voice | `B`/`P`, `CH`/`JH`, `D`/`T`, `DH`/`TH`, `F`/`V`, `G`/`K`, `S`/`Z`, `SH`/`ZH`, `W`/`WH`, `X`/`_GG_` |
| tense | `IH`/`IY`, `UH`/`UW` |
| labial | `F`/`TH`, `DH`/`V` |
| post_y | `AO`/`OY` |
| dental | `V`/`_BB_` |
| fricative | `Y`/`_LL_` |
| glide | `ZH`/`_LL_` |
| nasal, tap, round | `DX`/`NX`, `N`/`NX`, `IX`/`UW`; no word of either lexicon uses `NX` or `IX` |

A symbol with no row encodes as `[UNK]`, row 88, and raises nothing. No word of either
shipped lexicon does: `tests/domain/tokenizer/test_lexicon_coverage.py` encodes all of
them.

`PhonemeTable.fingerprint` is a digest of the table, recorded into `VocabSpec` and checked when
a checkpoint loads, so a `phonreps.csv` edit that silently relabels every id is detectable.

## The phonological decoder chooses a kind, then a phoneme

Two small readers sit on the phonological decoder's state, the vector `h` it writes at
each position. The first says what kind of token comes next. The second says which
phoneme, and it decides through the 31 phonetic features.

Think of a typist. They decide "letter or punctuation" first, and only then which letter.

```
k = V h + c          one score for each kind                   linear_phonology_kind
q = softmax(k)       P(kind)

s = W h + b          31 feature scores                         linear_phonology_features
z = M s              93 phoneme scores, M fixed
p = softmax(z)       P(which phoneme, given the kind is phoneme)

P(phoneme r) = q[phoneme] * p[r]
P(special j) = q[j]
```

`M` is `PhonemeTable.phonetic_features`, the `(93, 31)` table of zeros and ones. It is not
learned. A phoneme's score is the sum of the scores of the features it has: `B` is labial
plus stop plus voice. So raising one feature's score raises every phoneme that has it. The
input side works the same way, where a phoneme's embedding is the mean of its features'
embeddings.

| point | rule |
|---|---|
| The kinds | "A phoneme", and each other token a label can hold: `[EOS]`, `[UNK]`, `[SPC]`, `[BOS]`, `[EN]` and `[ES]`, which are `PREDICTED_SPECIAL_TOKENS` |
| What the model returns | The log-probability of every row of the table, `(batch, 101, seq)`. `[--]` and `[PAD]` are never labels, so their probability is zero |
| The loss | The negative log-probability of the label's row, averaged over the scored positions. A position labelled `[PAD]` is not scored |
| A special or language token's position | It trains the kind reader alone. The feature scores get exactly zero gradient from it |
| The choice | The most probable kind, and if that is a phoneme, the most probable phoneme. `Model.choose_phon_rows` makes it, for the metrics and for generation |

Both readers run at every position. A form has two boxes, "what kind?" and "which sound?",
and both are filled in. The second is read only when the first says "phoneme".

The phoneme reader is 31 separate yes or no questions, one for each feature, asked on the
condition that the answer is a real phoneme. It can write no vector that is not a row.
What it cannot do is hold "K or S" without giving some probability to `T` and `X`, which
are the place of one with the manner of the other. See `docs/decisions/0019`.

Six metrics score the chosen rows against the labels.

| metric | meaning |
|---|---|
| `phon_kind_accuracy` | the share of scored positions whose kind is right |
| `phon_phoneme_wise_accuracy` | the share of scored positions whose row is right |
| `phon_word_accuracy` | the share of batch rows with every scored position right |
| `phon_phoneme_wise_accuracy_without_switches`, `phon_word_accuracy_without_switches` | the two above, leaving out the positions whose label is a language token |
| `phon_feature_accuracy` | over positions whose label is a phoneme, the share of the 31 features the chosen row has right. Beside the row above, it says whether errors land near or far |

## Position and length

A token embeds to the same vector wherever it sits. Position enters the model in one
place, `rotate` in `bridge/domain/model/layers.py`. Inside self-attention it turns every
query and every key by an angle proportional to its position, before the dot product.
This is rotary position embedding. The score between two tokens then depends on how far
apart they are, and not on which slots they fill.

Think of the two hands of a clock. Move both on by an hour and the angle between them is
what it was.

| attention | position |
|---|---|
| self-attention of the two encoders | rotated |
| self-attention of the two decoders | rotated |
| a decoder's cross-attention to the global memory | none: the memory's rows have no order |
| the mixer | none: it is torch's stock `nn.TransformerEncoder` |
| the two cross-attentions between modalities on `op2op` | none: torch's stock `nn.MultiheadAttention` |

The encoders and the decoders are built from the blocks in `layers.py`. Torch's stock
layers give no access between the query and key projections and the dot product, which
is where the rotation sits. The blocks keep the parameter names and shapes of torch's
stacks. With the rotation switched off they compute what the stock stacks compute on the
same weights, and `tests/domain/model/test_rotary_layers.py` pins that.

**The model holds no maximum length.** No table is indexed by position. A sequence of any
length trains, evaluates and generates, and no length is checked anywhere.
`tests/domain/model/test_any_length.py` runs rows past 60 tokens on every pathway.

Three things still bound length, and none of them is a check.

- **What the model trained on.** A model reads an input somewhat longer than any it
  trained on. Trained on phrases of up to 19 tokens, a model that hears a phrase and
  spells its last word scores 0.848 [0.450, 1.000] at 23 to 30 tokens, over six seeds.
  It does not repeat a longer phrase: exact match is 0.000 to 0.003 past the trained
  lengths. Training data must cover the lengths in use.
- **The global memory.** A decoder reads `d_embedding` rows, however long the input is.
  With the default of 2, a model trained on phrases of up to 47 tokens repeats none of
  those of 33 to 47. With 8 rows it repeats 0.620 of them, and with 32 rows 0.895. A run
  on phrases sets `d_embedding`.
- **The cap at generation.** Nothing in the model says when to stop, so `generate` takes
  `max_new_tokens` from its caller. "How a batch flows" says how it counts.

Measured 2026-11-24 on CPU, on small closed vocabularies. `docs/decisions/0017` carries
the numbers and names the scripts.

## Layout

```
bridge/core/phonreps.py               the feature scheme and PhonemeTable
bridge/core/pronunciation_lexicons/   per-language word to phoneme dictionaries
bridge/domain/datamodels/             VocabSpec, ModelConfig, GenerationOutput, TrainingEvent
bridge/domain/datamodels/encodings.py Tokens, Target, BridgeInput, BridgeTarget, BridgeBatch
bridge/domain/datamodels/pathways.py  PATHWAY_IO: what each pathway reads and writes
bridge/domain/tokenizer/              CharacterTokenizer, PhonemeTokenizer, BridgeTokenizer
bridge/domain/tokenizer/languages.py  what a word is, which language each word is in, and
                                      the composed form a row is read in
bridge/domain/model/layers.py         rotate, and the encoder and decoder blocks whose
                                      self-attention reads position through it
bridge/domain/model/model.py          token embeddings, the mixer, the five pathways,
                                      generation loops
bridge/domain/data/bridge_dataset.py  dataset of input and target rows, languages checked at load
bridge/application/training/          TrainingPipeline, loss, metrics, checkpoints
bridge/utils/device_manager.py        the process device, selected by BRIDGE_DEVICE
tests/fixtures/phon_baseline.pt       golden master, immutable
tests/fixtures/bench_phon.py          phonological hot-path benchmarks
tests/application/training/test_input_target_wiring.py
                                      asserts which tensors of a batch each pathway reads
tests/domain/model/test_rotary_layers.py
                                      the blocks against torch's stock stacks, and the rotation
tests/domain/model/test_any_length.py position, padding and generation on the whole model
tests/domain/model/test_max_new_tokens.py
                                      the cap on what generation writes
tests/domain/model/test_phonology_readers.py
                                      the kind reader and the phoneme reader against
                                      analytic oracles
tests/domain/tokenizer/test_lexicon_coverage.py
                                      no word of a shipped lexicon encodes to [UNK]
tests/domain/tokenizer/test_lexicon_spellings.py
                                      every lexicon spelling survives encode then decode
tests/domain/tokenizer/test_pronunciation_numbers.py
tests/domain/tokenizer/test_punctuation_in_phonology.py
                                      which marks of a row phonology speaks
                                      a numbered code selects that pronunciation, against
                                      phonemes written out by hand
tests/domain/data/test_bridge_dataset_pronunciation_numbers.py
                                      numbered codes in a dataset's language cells
tests/test_documentation.py           asserts this document against the live system
tests/test_diagram.py                 asserts BRIDGE-Models.drawio against the live model
tests/fixtures/sync_diagram_table.py  rewrites the figure's feature table from phonreps.csv
docs/decisions/                       architecture decision records
```

`BRIDGE-Models.drawio`, at the repo root, draws the data flow of each pathway, one page per
pathway, and is served on the model's website. Each page fades the blocks its pathway does
not run. `tests/test_diagram.py` hooks every submodule, records which ones each pathway's
training forward fires, and fails when a page draws a block opaque that its pathway does not
run, or the reverse. The figure draws the input and the target as separate boxes of words.
The test also fails when an encoder is not drawn reading an input box, or a decoder is not
drawn fed from a target box.

The library performs no I/O of its own: no metrics sink, no cloud client, no logger. It
reads the dataset path it is given and writes the checkpoint path it is given, and
everything else reaches the caller through the `TrainingEvent` stream. See
`docs/decisions/0010`.

## How a batch flows

Training, `o2p` as the example:

```
a file row: input string, target string, one language code per word of each
  -> BridgeDataset[slice]             -> BridgeBatch
       BridgeTokenizer.encode_input     -> batch.input, a BridgeInput
       BridgeTokenizer.encode_target    -> batch.target, a BridgeTarget
  -> TrainingPipeline.forward(batch)  -> Model.forward(task="o2p", ...)
       encoder tensors                  <- batch.input.orth
       decoder tensors                  <- batch.target.phon
  -> Model.embed_o                    -> global memory (batch, d_embedding, d_model)
       orthography_encoder              token embeddings in; self-attention rotated by position
       transformer_mixer                the global rows and the encoding in; no position
  -> Model._decode_phon               -> logits["phon"] (batch, 101, seq), the log-probability
                                         of every table row
       phonology_decoder                causal self-attention rotated by position;
                                        cross-attention to the global memory, no position
       the kind and phoneme readers     one distribution over the rows of the table
  -> TrainingPipeline.compute_loss(logits, batch.target)
                                      -> nll_loss against batch.target.phon.labels,
                                         ignore_index=phon_pad_row
```

`TrainingPipeline.forward` picks the tensors by a query against `PATHWAY_IO`: the ids and
mask of each modality the pathway reads, from `batch.input`, and of each modality it
writes, from `batch.target`. `Model.forward` takes those tensors, not a batch. The decoder
reads the global memory, whose size does not depend on the input's length, so an input and
its target need not be the same length.

`compute_loss(logits, target)` and `compute_metrics(logits, target)` score the logits
against `target.orth.labels` and `target.phon.labels`. `single_step` and `evaluate` take a
dataset and a slice, and do all of the above.

Embedding the phonological side is a table lookup, not a loop: `phon_feature_matrix @
phonology_embedding.weight` gives every phoneme's embedding in one small matmul, and
`F.embedding` indexes it. The matrix is a non-persistent buffer, so it stays out of
`state_dict`.

Generation is
`Model.generate(inputs, pathway, *, max_new_tokens, orth_start=None, phon_start=None, deterministic=False)`.
It reads a `BridgeInput` and nothing else: there is no target, and nothing about the
output is taken from the input in silence. It replaces the decoder call with one loop,
which both modalities run. The loop writes one token per step and decodes the whole
prefix to do it, so a token keeps the position it will have in the finished sequence. A
written token is fed back through the embedding training uses.

Both modalities come back in one form. `orth_tokens` and `phon_tokens` are
`(batch, sequence)` ids, character ids and phoneme row ids. `orth_probs` and `phon_probs`
hold one distribution per position, over the characters and over the rows of the table,
as ragged per-item lists because sequences finish at different lengths. All four include
the start.

`max_new_tokens` is the most tokens to write after the start of each sequence. It is
keyword-only and required, with no default: the model holds no length to fall back on.
The start is `[LANG, BOS]` in both modalities, and it is not counted.

| point | rule |
|---|---|
| The value | A positive `int`. `0`, `2.0`, `True` and a numpy integer each raise `ValueError` naming the value and its type |
| Stopping | A sequence stops at `[EOS]` or at the cap, whichever comes first |
| A finished row | It holds `[EOS]`, and padding after it (`docs/decisions/0009`) |
| A cut row | It reached the cap and holds no `[EOS]`. That is how a caller sees it was cut |
| `op2op` | The one cap applies to each modality written |
| Sizing, orthography | `n` characters, spaces included, take `n + 1` tokens, and one more for each change of language |
| Sizing, phonology | One token for each phoneme, one for each gap between words, one for `[EOS]`, and one more for each change of language |
| Cost | The batch is dense, so one row that never ends runs every row to the cap |

A row is finished when it holds its modality's `[EOS]` id, in either modality. A cut row
can decode to the same string as a finished shorter one, so test the ids, not the text.
See `docs/decisions/0017`.

A pathway that writes orthography requires `orth_start`, the `(batch, 2)` `[LANG, BOS]`
rows built by `BridgeTokenizer.orth_start(["ES", ...])`, one code per row. Omitting it
raises `ValueError`. It names the language of the first word written, and any later
change of language is the decoder's to emit. These are the two positions training feeds
the orthographic decoder first. `generate` checks the shape, dtype, device and id range of
`orth_start`, not which ids it holds. A pathway that writes no orthography does not read
it. See `docs/decisions/0008` and `docs/decisions/0016`.

A pathway that writes phonology requires `phon_start` in the same way, built by
`BridgeTokenizer.phon_start(["ES", ...])`. `op2op` takes both. See `docs/decisions/0020`.

## Who drives training

The library owns the step; the caller owns the loop, and now in fact rather than only in
principle. `TrainingPipeline.single_step` runs one optimizer step over one slice and
`train_steps(dataset, slices, epoch)` yields a `TrainingEvent` after each of them. It takes
the partition rather than building one: which slices a run uses, how many epochs it does,
whether to shuffle between them, and what to record are the caller's. See
`docs/decisions/0013`.

`TrainingEvent` and `TrainingPhase` remain the shared vocabulary for a run. The library
emits `train` events; a caller's loop emits `validation`, `test` and `epoch` ones. The
metrics of a `train` event carry the losses, and under `input` and `target` the strings of
the rows the step covered, each a JSON list.

`save_checkpoint(path, epoch)` takes a destination rather than a run name and a cadence, so
where a run's weights land is the caller's decision. See
`docs/decisions/0006-the-caller-owns-the-training-loop.md`.

**A checkpoint loads only into a model with the same tensors.** `load_model(path)`, and a
pipeline built with `TrainingConfig.checkpoint_path`, compare the file with the model
before copying anything: every tensor name, and every shape. On any difference they
raise `RuntimeError` naming the file, how many tensors differ and the first of each
kind, and the model, the optimizer and `start_epoch` are left as they were. Nothing loads
with keys missing.

A checkpoint written by a model with position tables is refused this way, which covers
one saved at commit `a3cb285`, the last commit with the tables. There is no migration:
those weights were trained to read position from the tables, and would mean nothing
here. A checkpoint whose `d_embedding` or `d_model` differs from the model's is refused
by its shapes. See `docs/decisions/0017`.

So is a checkpoint saved with another orthographic vocabulary, by the shape of its three
orthographic tensors, and one saved before the two readers, by name: it holds
`linear_phonology_decoder` where the model has `linear_phonology_kind` and
`linear_phonology_features`. A checkpoint saved at `109b0a0`, with 125 orthographic entries and the
earlier output layer, is refused naming 2 of its 167 tensors and 4 of the model's 169,
and no tensor, optimizer entry or `start_epoch` changes. Measured 2026-11-27 on CPU. No
migration is provided.

## Dependencies

PyTorch for the model, pydantic v2 for configs and validation, pandas for the feature CSV,
and numpy. `uv` for environment and task running, pytest, mypy and ruff for checks.
Nothing else is installed: the library performs no I/O of its own, so it ships no cloud or
experiment-tracking client. See `docs/decisions/0010`.

## Known defects

None is listed. A defect is tracked as a GitHub issue, and one of the severity this section
is for is named here by its number.

## Decision index

| record | decision |
|---|---|
| [0001](decisions/0001-record-architecture-decisions.md) | Record architecture decisions as numbered immutable files |
| [0002](decisions/0002-phoneme-row-ids-replace-ragged-feature-lists.md) | Phonology uses `(batch, seq)` row ids, matching orthography, instead of ragged feature lists |
| [0003](decisions/0003-equivalence-by-differential-against-a-noise-floor.md) | Behavioural equivalence is proven by differential against a pristine baseline, judged against a measured noise floor |
| [0004](decisions/0004-orthographic-teacher-forcing-alignment.md) | The orthographic loss and metrics score each decoder position against the next token, so `[BOS]` predicts the first character |
| [0005](decisions/0005-phonological-metrics-take-the-pad-id.md) | Phonological metrics take `phon_pad_id` as a required argument; every metric reported before this is void. 0019 replaces those metrics, and the padding row is read from the table |
| [0006](decisions/0006-the-caller-owns-the-training-loop.md) | The caller owns the training loop and decides when to checkpoint; the library owns the step |
| [0007](decisions/0007-model-device-is-derived-not-stored.md) | `Model.device` is derived from a parameter, so `.to()` is authoritative and the model cannot misreport where it is |
| [0008](decisions/0008-generation-seeds-the-training-prefix.md) | Orthographic generation is seeded with `[LANG, BOS]`, the prefix training uses, keeping the language token usable |
| [0009](decisions/0009-a-finished-sequence-emits-padding.md) | A finished sequence emits padding, so generation output ends cleanly; only the accepted sequence is masked |
| [0010](decisions/0010-the-library-ships-no-io.md) | The library computes and the caller does the I/O; `bridge/infra/` is gone and no cloud SDK is installed |
| [0011](decisions/0011-one-table-says-what-each-pathway-reads-and-writes.md) | `PATHWAY_IO` is the single definition of what each pathway reads and writes; validation is uniform across pathways |
| [0012](decisions/0012-the-pipeline-follows-the-model.md) | `TrainingPipeline.device` reads `model.device`; the pipeline never moves the model |
| [0013](decisions/0013-the-caller-owns-the-loop-in-fact.md) | The library keeps the step and loses the loop; split, batching, shuffling, epochs and progress bars are the caller's |
| [0014](decisions/0014-a-config-that-validates-runs-every-pathway.md) | Every size in `ModelConfig` is at least one and `nhead` divides `d_model`, so a config that validates builds a model that runs every pathway. 0017 adds that each head has two dimensions or more |
| [0015](decisions/0015-language-belongs-to-each-word.md) | Language belongs to each word of a row, by position; phonology reads each word in its own lexicon and orthography marks each change |
| [0016](decisions/0016-a-training-example-is-an-input-and-a-target.md) | A training example is an input and a target, held in five types named for their side; `target_raw` is required, and the caller names the language orthographic generation starts in |
| [0017](decisions/0017-positions-are-computed-for-any-length.md) | Position is a rotation inside the self-attention of the encoders and decoders, computed for any length; generation takes a required `max_new_tokens`; `d_embedding` defaults to 2; checkpoints from a model with position tables are refused |
| [0018](decisions/0018-spanish-has-its-letters-and-phonemes-and-rows-stay-apart.md) | Sixteen Spanish characters and seven Spanish phonemes take ids after every existing one; where a phoneme's coding is debated the table takes the one that leaves rows farther apart; checkpoints saved before this are refused |
| [0019](decisions/0019-the-phonological-decoder-chooses-a-kind-then-a-phoneme.md) | The phonological decoder chooses a kind of token, then a phoneme through the 31 phonetic features; labels and generated tokens are phoneme row ids; one generation loop serves both modalities; checkpoints saved before this are refused |
| [0020](decisions/0020-phonology-carries-a-language-token.md) | A phonological row opens with the language token of its first word and holds one again where the language changes, as an orthographic row does; `phon_start` names the language phonological generation starts in |
| [0021](decisions/0021-a-language-code-may-carry-a-pronunciation-number.md) | A word's language code may carry a pronunciation number, `EN:2`, counted from 1 in the lexicon's order; the number is no part of the language and orthography does not read it; nothing chooses it for the caller |
| [0022](decisions/0022-punctuation-is-written-and-not-spoken.md) | Phonology speaks a row's words and not its punctuation; the lexicon decides which marks belong to a word, the longest spelling it holds winning; a hyphenated word it lacks is spoken as its parts; numerals and symbols are not expanded |
