# 0020. Phonology carries a language token

Status: Accepted
Date: 2026-11-27
Amends [0008](0008-generation-seeds-the-training-prefix.md),
[0015](0015-language-belongs-to-each-word.md),
[0016](0016-a-training-example-is-an-input-and-a-target.md) and
[0019](0019-the-phonological-decoder-chooses-a-kind-then-a-phoneme.md). Closes issue #239.
The design is section 3 of `docs/specs/phonology-kind-and-phoneme-readers.md`.

## Context

An orthographic row opens with the language token of its first word and holds one again
where the language changes (record 0015). A phonological row held none. So a pathway that
writes orthography could be told which language to write in, through `orth_start`, and a
pathway that writes phonology could not.

For reading a word aloud in its own language that costs nothing. The orthographic input
already opens with the word's language, and the decoder reads it through the global
memory. The limit is an output language the input does not settle.

1084 spellings are in both shipped lexicons, and 1065 of them have different phonemes in
the two: "no" is `N OW1` in English and `N AO1` in Spanish. Take such a spelling, read it
as English, and ask for its Spanish pronunciation. Nothing the decoder was given names
Spanish.

Think of a bilingual reader handed the word "no" with no hint of which language the
answer is wanted in. They can only guess one.

Measured at `9c90a55`, the commit before this change: PENDING_CONTROL

## Decision

**A phonological row is laid out as an orthographic row is.** It opens with the language
token of its first word and then `[BOS]`. A language token appears again only where the
language changes, directly before that word's first phoneme, so after the `[SPC]`.

```
the word is gato        EN EN EN ES
[EN] [BOS] t h e _ w o r d _ i s _ [ES] g a t o [EOS]
[EN] [BOS] DH AH0 [SPC] W ER1 D [SPC] IH1 Z [SPC] [ES] G AA0 T AO0 [EOS]

input.phon.ids       [EN] [BOS] K AE1 T [EOS]
target.phon.ids      [EN] [BOS] K AE1 T
target.phon.labels   [BOS] K AE1 T [EOS]
```

| point | decision |
|---|---|
| The tokens | `[--]`, `[EN]` and `[ES]`, one for each language code and `[--]` for a row whose language was never given. They are rows 98 to 100 of the phoneme table and feature columns 36 to 38, each with an embedding row of its own, as the special tokens have |
| Row ids | No existing id moves, and `phonreps.csv` is not edited. The tokens hold fixed rows, so a phoneme appended to the csv later takes row 101 and moves none. `row_names` in `bridge/core/phonreps.py` is that layout |
| The kinds | `[BOS]`, `[EN]` and `[ES]` join the kinds the decoder chooses between, so a change of language is a label it is trained to emit, as in orthography. `[--]` only ever opens a row and is never a label |
| Both sides | The phonological encoder reads the token too: an input's ids open with it |
| Generation | `Model.generate` takes `phon_start`, the `(batch, 2)` `[LANG, BOS]` rows that `BridgeTokenizer.phon_start(languages)` builds. A pathway that writes phonology requires it, as one that writes orthography requires `orth_start`. `op2op` takes both. One check, `_validate_start`, serves both |
| Sizing `max_new_tokens` | One token for each phoneme, one for each gap between words, one for `[EOS]`, and one more for each change of language |
| Accuracy | Two pairs, as for orthography: every scored token, and a `_without_switches` pair that leaves out the positions whose label is a language token |
| `decode` | Leaves the language tokens out, with `[BOS]`, `[EOS]` and `[PAD]` |
| `VocabSpec` | Nothing is added. The phoneme table names its language tokens, and nothing in the model needs them named again |

`phon_start` names the language of the first word only. A later change of language is the
decoder's to emit.

## What was measured

Scripts and outputs are under `phonology-language-token/` in the evidence folder that
`docs/specs/input-target-pairs.md` names. The code measured is `PENDING_COMMIT`, against
`9c90a55`, torch 2.12.0+cu130.

**The model can be told.** PENDING_EXPERIMENT

| what | reading | script |
|---|---|---|
PENDING_TABLE

## Consequences

**Every phonological sequence is one token longer,** and one more for each change of
language. A caller that sized `max_new_tokens` for phonology need not change it: the cap
counts tokens written after the start, and the start now holds the token.

**Every caller of `generate` on `o2p`, `p2p` or `op2op` must pass `phon_start`.** Omitting
it raises `ValueError` naming the argument and the call that builds it.

**Every checkpoint saved before this change is refused,** by shape: `phonology_embedding`
has 39 rows where it had 36, and the kind reader 7 outputs where it had 4. There is no
migration.

**The table fingerprint is `819ebaa7f2a239ce`.** It was `7ec53c751f53eb0a`.

**The golden master was not touched.** Its phonological sequences have no language token.
Each phonological tensor is read from its second position, where it lines up with the
recording, and the first position is asserted to be what it must: `[--]` in the ids,
never padding, and `[BOS]` in the labels. PENDING_GOLDEN

**The seeds of two test files were measured again.** A seed's draws depend on the shape of
every parameter drawn before them, and `phonology_embedding` grew. PENDING_SEEDS

**The pathways that write orthography alone are no longer bitwise what they were** at a
given seed, for the same reason. Their code did not change.

**Issue #239 is closed.**

## Limits

- **One task.** The experiment is `o2p` on single spellings that both lexicons hold. No
  mixed row, no phrase and no other pathway was scored.
- **A switch inside a row.** That the decoder emits a language token where the language
  changes was checked for layout and for training, not scored on a trained model.
- **`[--]`.** A row whose language was never given opens with `[--]` and reads the English
  lexicon. Whether a model treats `[--]` as English is not measured.
- **CUDA numerics.** The experiment ran on the GPU, each tree against itself across
  seeds. No float of one device was compared with a float of another.
