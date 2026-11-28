# 0019. The phonological decoder chooses a kind, then a phoneme

Status: Accepted
Date: 2026-11-27
Amends [0002](0002-phoneme-row-ids-replace-ragged-feature-lists.md),
[0005](0005-phonological-metrics-take-the-pad-id.md),
[0009](0009-a-finished-sequence-emits-padding.md),
[0017](0017-positions-are-computed-for-any-length.md) and
[0018](0018-spanish-has-its-letters-and-phonemes-and-rows-stay-apart.md). Closes issue
#233. The design and the research behind it are in
`docs/specs/phonology-kind-and-phoneme-readers.md`.

## Context

The phonological decoder answered 35 yes or no questions at each position, one for each
feature column: the 31 phonetic features and `[BOS]`, `[EOS]`, `[UNK]` and `[SPC]`. Each
was scored alone and thresholded alone, and whatever vector came out was embedded and fed
back to the decoder.

Think of 35 voters who read the same briefing and cannot talk to each other. When the
briefing is clear they agree. When it is torn between two sounds, each voter splits alone,
and the ballot can describe no sound at all.

| consequence | measured at `412c543` |
|---|---|
| The decoder wrote vectors that are no phoneme | 0.121 [0.117, 0.138] of positions on held-out words after 3000 steps of `o2p`, five seeds |
| Generation fed those vectors back | read from the code: the decoder was trained on table rows only |
| The features are far from independent | a phoneme carries 5.25 bits, and its 31 features counted one at a time carry 12.53 |
| Special tokens trained the feature detectors | 130566 of the 958450 scored positions in the two lexicons are `[EOS]`. At each, all 31 phonetic classifiers were trained toward off |
| A finished row was loosely defined | a row counted as finished when the `[EOS]` column was on "alone or beside other features" |

Speech research points the same way. Speech motor cortex codes coordinated movements of
several articulators, planning neurons code whole phonemes before speech starts, and in
slips of the tongue whole sounds move while errors still favour similar sounds. The
features are how sounds resemble each other. What is selected is the whole sound. The
spec gives the sources. That evidence is about speaking, and its mapping onto an output
layer is an analogy, not a derivation.

## Decision

**Two readers of the decoder's state replace the 35 classifiers.** The first says what
kind of token comes next. The second says which phoneme, and it decides through the 31
phonetic features.

```
h                    decoder state at one position
k = V h + c          one score for each kind                   linear_phonology_kind
q = softmax(k)       P(kind)

s = W h + b          31 feature scores                         linear_phonology_features
z = M s              93 phoneme scores, M fixed
p = softmax(z)       P(which phoneme, given the kind is phoneme)

P(phoneme r) = q[phoneme] * p[r]
P(special j) = q[j]
```

`M` is `PhonemeTable.phonetic_features`, the `(93, 31)` table of zeros and ones. It is not
learned. A phoneme's score is the sum of the scores of the features it has. That is the
earlier head asked one more question: given that the answer is a real phoneme, which one?

| point | decision |
|---|---|
| The kinds | "A phoneme", and each special token a label can hold: `[EOS]`, `[UNK]` and `[SPC]`. `[BOS]` and `[PAD]` are never labels |
| What the model returns | One distribution over the rows of the phoneme table, as log-probabilities, `(batch, 98, seq)`. A row that is never a label has probability zero |
| The loss | The negative log-probability of the label's row, averaged over the scored positions |
| A special token's position | It trains the kind reader alone. The feature scores get exactly zero gradient from it |
| The choice | The most probable kind, and if that is a phoneme, the most probable phoneme. The single most probable row would end a word whenever no one phoneme outweighs `[EOS]`, however sure the decoder is that a phoneme comes next |
| Labels and generated tokens | Phoneme row ids, `(batch, seq)`, in both. Feature ids stay inside the table |
| `VocabSpec` | `phon_pad_row`, `phon_bos_row` and `phon_eos_row` replace the three `_id` fields, which held feature columns. The same name with a new meaning would have passed in silence |
| `BridgeTarget` | Built by keyword. Its two modalities now have labels of one shape, so the name is all that tells them apart |
| Generation | One loop serves both modalities. A written token is fed back through `embed_phon_tokens`, the lookup training uses |
| `GenerationOutput` | `phon_tokens` is `(batch, sequence)` row ids and `phon_probs` one distribution over the table's rows per position, both with the start, as the orthographic fields are. `phon_vecs` is gone |
| Metrics | `phon_kind_accuracy` is new. `phon_phoneme_wise_accuracy`, `phon_word_accuracy` and `phon_feature_accuracy` are kept, on the chosen row. The cosine, euclidean and three closest-phoneme metrics are gone: they scored a free vector against the table, and the head now chooses a row |
| The probability check | Its tolerance is 64 epsilons of the dtype, where it was a fixed 1e-5. A softmax row lands within 7 epsilons of one in every float dtype measured |

**Not adopted.** A learned bias for each phoneme, which is 93 numbers outside the
features. A mixture of two or three phoneme readers. Tying the feature scorer to the input
feature embeddings. A free 93-way layer. The first three stay open until a trained model
shows the need. The last gives up the premise that phonemes sharing features share mass.

## What the phoneme reader can represent

Measured by choosing the 31 scores by hand, with nothing trained (CPU, float64).

| case | the 35 classifiers | the phoneme reader | two phoneme readers mixed |
|---|---|---|---|
| Certain of one phoneme | | all 93 reachable, each at 0.9987 or more | |
| Torn `K` or `S` (letter c) | 0.125 on the two. Thresholding gives no sound | 0.500, with 0.250 each on `T` and `X` | 1.000 |
| Torn `G`/`JH`, `AE1`/`EY1`, `IY1`/`EH1`, `N`/`NG` | 0.125, 0.062, 0.250, 0.500 | 1.000 | 0.999 or more |
| Torn `B` or `S` | 0.062 | 0.309 | 1.000 |

`M` has rank 31. The one limit that shows: the reader cannot hold "K or S" without giving
some probability to their crosses. `T` is the place of `S` with the manner of `K`. Like
paint, it cannot hold red and blue without some purple. The capacity of the model lives
in the decoder, and more layers in front of the scores would not lift this limit.

## What was measured

Scripts and outputs are under `kind-and-phoneme-readers/` in the evidence folder that
`docs/specs/input-target-pairs.md` names, and under `issue-239/` for the prototype. The
code measured is `9fe6f58`, against `412c543`, torch 2.12.0+cu130.

**It reads more held-out words than the 35 classifiers.** `o2p`, 8000 English lexicon
words to train on and 2000 held out, default model, batch 128, AdamW at 1e-3, on an RTX
5080. Each tree is trained by its own pipeline's loss and written out by its own
`generate`. The score is the share of words written right from the start to `[EOS]`,
generating freely. The 35 classifiers are scored by the nearest table row, the kinder of
their two scorings. Median and range over seeds.

| steps, seeds | head | held-out words | trained words |
|---|---|---|---|
| 3000, five | the 35 classifiers, `412c543` | 0.303 [0.286, 0.305] | 0.343 [0.326, 0.346] |
| 3000, five | the two readers, `9fe6f58` | 0.409 [0.395, 0.416] | 0.493 [0.476, 0.505] |
| 12000, three | the 35 classifiers, `412c543` | 0.431 [0.427, 0.445] | 0.639 [0.628, 0.645] |
| 12000, three | the two readers, `9fe6f58` | 0.466 [0.466, 0.472] | 0.828 [0.812, 0.836] |

The two readers read more held-out words on every seed: by 0.092 to 0.125 at 3000 steps,
and by 0.027 to 0.039 at 12000. The gap narrows as training goes on. Every row they wrote
reached `[EOS]` at 12000 steps, and 0.999 or more at 3000, where 0.973 of the
classifiers' rows did. The classifiers wrote a vector that is no phoneme at 0.121 of
held-out positions after 3000 steps and 0.057 after 12000. Scored exactly, they read
0.255 and 0.404 of held-out words.

The figures for `412c543` are, to the digit, the ones the prototype gave for the same
head on the same data, which checks the script (`shipped_comparison.py`,
`summarize_shipped.py`). The last three runs of `9fe6f58` were made with this change's
documents uncommitted and no code changed.

The prototype ran two controls on the same data, with the heads hooked onto one model.
With the rows of `M` dealt to the wrong phonemes, which keeps the capacity and removes
the phonetics, it read 0.010 to 0.071 fewer held-out words on 5 of 5 seeds. With a free
93-way layer in place of the phoneme reader it read 0.01 more at 3000 steps, fewer on 2
of 5 seeds, and the same at 12000. So the phonetics earns its place, and the constraint
to 31 scores costs little on new words.

| what | reading | script |
|---|---|---|
| `softmax(M s)` against the 35-classifier model renormalised over the 93 rows, 1000 random `s` | equal to 9.4e-16, float64 | `issue-239/head_comparison.py` |
| The pathways that write orthography alone, against `412c543` at one seed: build, 12 optimizer steps, logits, a generation | 165 of 165 shared tensors and every loss, logit, generated id and probability bitwise equal, on `o2o` and `p2o`. The control at another seed differs | `orth_side.py`, `orth_compare.py` |
| One generation of 29 steps, no row ending, three interleaved rounds | CPU, one thread: 80 ms both at batch 32; 493 ms against 509 at batch 256. RTX 5080: 51 ms against 50 at batch 32; 60 ms against 72 at batch 256 | `time_generate.py` |
| A half-precision and a bfloat16 model, five pathways | all generate, on CPU and the GPU. At `412c543` the three that write orthography raise | `half_precision.py` |
| The largest distance of a softmax row's sum from one | 7 epsilons, over float16, bfloat16, float32 and float64, CPU and GPU | `distribution_tolerance.py` |
| A checkpoint saved at `109b0a0`, with the earlier output layer | refused naming 2 of its 167 tensors and 4 of the model's 169. No tensor, optimizer entry or `start_epoch` changes | `spanish-patching/letters/05_checkpoint_load.py`, output here |
| Default model | 169 parameter tensors and 625568 scalars, where it had 167 and 627843 | the suite's documentation test |
| Noise floor | 1.955e-07 loss and 1.130e-05 L2, one thread against 6. 1.955e-07 and 1.618e-05 against 4. A rerun is bitwise equal. A plant of 1e-3 reads 7.055e-05 and 3.024e-04 | `noise_floor.sh`, running record 0017's script unmodified |
| Planted defects | 17 of 17 caught; the unplanted copy passes | `plant_defects.py` |
| Changes to a copy of the golden master | 11 of 11 fail the node that reads them. The fixture's sha256 is unchanged, `6fcb20933ec3f3a4` | `mutate_recording.py` |
| On the RTX 5080 | a built model sits on `cuda:0`. Five pathways step, evaluate and generate, on short rows and on rows past 70 tokens. Seed-5 parameters equal the CPU build's, 169 of 169 | `cuda_behaviour.py` |

## Consequences

**Every checkpoint saved before this change is refused,** by name: it holds
`linear_phonology_decoder` where the model has `linear_phonology_kind` and
`linear_phonology_features`. There is no migration.

**The model can write no sound outside the table.** A nonword is still a sequence of legal
phonemes, so reading nonwords is unaffected.

**What a caller must change.**

| was | is |
|---|---|
| `target.phon.labels`, `(batch, seq, 35)` feature vectors | `(batch, seq)` row ids |
| `GenerationOutput.phon_tokens`, ragged feature sets; `phon_probs`, one probability per feature; `phon_vecs` | `(batch, sequence)` row ids; one distribution over the table's rows; no `phon_vecs` |
| `VocabSpec.phon_pad_id`, `phon_bos_id`, `phon_eos_id`, and the same on `BridgeTokenizer` | `phon_pad_row`, `phon_bos_row`, `phon_eos_row` |
| `BridgeTarget(orth, phon)` | `BridgeTarget(orth=..., phon=...)` |
| `PhonemeTokenizer.decode`, feature indices to multi-hot vectors | row ids to phoneme names |
| `phoneme_vector_to_phoneme`, `phoneme_vectors_to_word`, `Model.phono_sample`, `Model.embed_phon_vectors` | gone. A written token is a row, so nothing maps a vector back to one |
| `phon_cosine_similarity`, `phon_euclidean_distance`, `closest_phoneme_*_accuracy` | gone. `phon_kind_accuracy` is new |
| a phonological row finished when the `[EOS]` feature was on | when it holds `phon_eos_row` |

**The golden master was not touched.** Nine of its 24 test nodes read it differently: the
vocabulary, the targets, the input without phonology, three logits and three generations.
Each reads what the recording still says. The recorded lengths of the three generations
are no longer asserted, since every recorded row ended on its first step, a fact about
those weights.

**Two committed fixtures are removed.** `phon_true.pt` and `phon_pred.pt` held feature
vectors for the metrics that are gone. The metric tests count rows written out by hand.

**Two test files had their margins measured again.** `test_generation_stops_at_eos.py`
keeps seed 75: it is still the widest of the seven that qualify by that file's rule, with
8.0e-04 on a phonological choice. `test_any_length.py` moves from seed 17 to 11, the
widest of forty by its rule, at 5.8e-04. At seed 17 its orthographic margin was 2.6e-05,
a tenth of the figure the file quoted, which predates the 125-entry vocabulary.

**The figure's table shows a label as the head sees it.** Its `[EOS]` column holds no
feature, and a line under it says a phoneme is chosen through its features and `[EOS]` as
a kind of token.

**Issue #233 is closed.** Its last case was a half-precision model that could not
generate orthography.

## Limits

- **Pathways.** The comparison is `o2p` only. `p2p` and `op2op` also write phonology, and
  were run for correctness, not scored.
- **Data.** Single English words. Spanish, mixed rows, phrases and `[SPC]` were not
  scored.
- **Training.** Up to 12000 steps on 8000 words, `d_model` 64. At 12000 steps the models
  have memorised most of the training words and read under half of new ones.
- **The leak.** That the reader cannot hold "K or S" cleanly was shown with hand-set
  scores. No trained model was read for it.
- **Errors.** No trained model was read for whether its errors land on near neighbours.
- **Rows no word uses.** How often a trained reader chooses `_`, whose score is always 0,
  or one of the 15 other unused rows, is not measured.
- **Phonology still has no language token.** Section 3 of the spec is the next change.
- **CUDA numerics.** The comparison ran on the GPU, each tree against itself across
  seeds. The noise floor is CPU only, and no float of one device was compared with a
  float of another.
