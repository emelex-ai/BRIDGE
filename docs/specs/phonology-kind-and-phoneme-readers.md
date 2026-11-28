# Spec: the phonological decoder chooses a kind, then a phoneme

Status: decided 2026-11-27, when Nathan asked for the spec to be implemented as it recommends. Section 2 (PR 1, the two readers) is described as shipped by decision record 0019, `docs/decisions/0019-the-phonological-decoder-chooses-a-kind-then-a-phoneme.md`, which carries the numbers measured on the shipped code. The numbers here are the prototype's and the research's. Every number was measured at commit `412c543`, torch 2.12.0+cu130, float32, on the device each paragraph names. Scripts and outputs are listed under Evidence.

## The answer

Today the phonological decoder answers 35 yes or no questions at each position, one for each feature column, each on its own. This spec replaces them with two small readers of the same decoder state. The first says what kind of token comes next: a phoneme, the end of the row, a gap between words, or a language. The second says which phoneme, and it decides through the same 31 phonetic features.

Think of a typist. They decide "letter or punctuation" first, and only then which letter.

It ships as two pull requests.

| PR | change | previous behaviour |
|---|---|---|
| 1 | The two readers replace the 35 classifiers. Phonological labels and generated output become phoneme row ids | Not preserved. Every phonological output changes and checkpoints stop loading |
| 2 | Phonology carries a language token, as orthography does. Closes issue #239 | Not preserved. Every phonological sequence gains a token, and checkpoints stop loading again |

**What does not change.** A phoneme's embedding is still the mean of its features' embeddings, which is the model's scientific premise. `phonreps.csv`, both encoders, the mixer, both decoder stacks, orthography, `PATHWAY_IO` and position are untouched.

**Words this spec uses.**

| word | meaning |
|---|---|
| decoder state | the vector the phonological decoder writes at one position, `d_model` numbers. Written `h` below |
| kind | what sort of token a position holds: a phoneme, or one particular special token |
| kind reader | a linear layer from the decoder state to one score for each kind |
| feature score | one number for each of the 31 phonetic features, saying how strongly the state wants that feature on |
| phoneme reader | the feature scores, followed by one choice among the phonemes of the table |
| row space, feature space | the two id spaces of `docs/architecture.md`: which phoneme, and which feature column |

## 1. What the current head does

**What exists.** `linear_phonology_decoder` ([model.py:190](../../bridge/domain/model/model.py#L190)) maps the decoder state to 70 numbers: an off class and an on class for each of 35 feature columns. The columns are the 31 phonetic features and `[BOS]`, `[EOS]`, `[UNK]` and `[SPC]`. `compute_loss` scores each column alone. At generation, `phono_sample` ([model.py:438](../../bridge/domain/model/model.py#L438)) thresholds each column alone. `embed_phon_vectors` ([model.py:234](../../bridge/domain/model/model.py#L234)) then embeds whatever vector came out and feeds it back to the decoder.

Think of 35 voters who read the same briefing and cannot talk to each other. When the briefing is clear they agree. When it is torn between two sounds, each voter splits alone, and the ballot can describe no sound at all.

**What that causes.**

| consequence | measured |
|---|---|
| The head writes vectors that are no phoneme | See the `no row` column in section 2. In the committed fixture `phon_pred.pt`, 42 of 317 predicted vectors are no row of the table |
| Generation feeds those vectors back | Read from the code, not measured: the decoder is trained on table rows only, and at generation it reads the mean of whichever features were switched on |
| The features are far from independent | A phoneme carries 5.25 bits. Its 31 features counted one at a time carry 12.53. A model that knew only how often each feature is on would put 4.2% of its probability on real phonemes |
| Special tokens train the feature detectors | 130566 of the 958450 scored positions in the two lexicons are `[EOS]`, 13.6%. At each one, all 31 phonetic classifiers are trained toward off |
| A finished row is loosely defined | A row counts as finished when the `[EOS]` column is on "alone or beside other features" (`docs/architecture.md`) |

The third and fourth rows were measured on CPU over the first pronunciation of every word in both lexicons.

**What speech research says.** The question was whether the brain settles articulatory features one at a time.

| finding | source |
|---|---|
| Sites in speech motor cortex code coordinated movements of several articulators, not single features | [Chartier et al. 2018](https://pubmed.ncbi.nlm.nih.gov/29779940/), [Bouchard et al. 2013](https://pubmed.ncbi.nlm.nih.gov/23426266/) |
| Planning neurons code whole phonemes and syllables before speech starts | [Khanna et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC10866697) |
| In slips of the tongue whole sounds move. Features rarely move alone, but errors favour similar sounds | [Shattuck-Hufnagel and Klatt 1979](https://scilit.com/publications/d57bd7b4bfb10f0e579f2ab81bac7dfe) |
| The choice is graded: a wrong sound carries a trace of the intended one | [Goldrick and Blumstein 2006](https://faculty.wcas.northwestern.edu/matt-goldrick/publications/pdfs/goldrickBlumsteinPrePrint.pdf) |
| The syllable frame and the sounds that fill it are controlled separately | [MacNeilage 1998](https://static.cambridge.org/content/id/urn:cambridge.org:id:article:S0140525X98001265/resource/name/S0140525X9800126Xa.pdf) |
| Listening cortex is tuned to phonetic features | [Mesgarani et al. 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4350233) |

So the features are real, as the dimensions along which sounds resemble each other. What gets selected is the whole sound. That is the shape this spec gives the head. The evidence is about speaking and the mapping onto an output layer is an analogy, not a derivation.

## 2. The two readers (PR 1)

**The change.**

```
h                    decoder state at one position                  exists
k = V h + c          one score for each kind, V learned             new
q = softmax(k)       P(kind)

s = W h + b          31 feature scores, W learned                   replaces the 70 outputs
z = M s              93 phoneme scores, M fixed                     new, no weights
p = softmax(z)       P(which phoneme, given the kind is phoneme)

P(phoneme r) = q[phoneme] * p[r]
P(special j) = q[j]
```

Together that is one distribution over the rows of the phoneme table, and it is what the model returns. A row that is never a label has probability zero.

`M` is `PhonemeTable.phonetic_features`, the `(93, 31)` table of zeros and ones. It is not learned. A phoneme's score is the sum of the scores of the features it has: `B` is labial plus stop plus voice. The input side already works this way, where a phoneme's embedding is built from its features' embeddings through the same table.

This is today's head asked one more question: given that the answer is a real phoneme, which one? For 1000 random score vectors, `softmax(M s)` equals the independent model renormalised over the 93 rows to within 9.4e-16 (CPU, float64).

**Both readers always run.** Nothing is switched off. Think of a form with two boxes, "what kind?" and "which sound?". Both are filled in at every position. The second box is read only when the first says "phoneme".

**The kinds.** A kind is "phoneme" or one special token a label can hold. In PR 1 those are `[EOS]`, `[SPC]` (the gap between words) and `[UNK]` (a symbol with no row, which no shipped word holds). `[BOS]` and `[PAD]` are never labels.

**The loss.** At each scored position it is the negative log probability of the target token:

```
loss = -log q[true kind]  -  (1 if the true kind is phoneme, else 0) * log p[true phoneme]
```

It is averaged over the scored positions and reported as `phon_loss`, as today. A padded position is skipped the way it is today, by `ignore_index`.

**Why special tokens stop training the features.** At an `[EOS]` position the second term is multiplied by zero, so `W` and `b` receive exactly zero gradient from it. A test pins that. The kind term still trains the decoder at every position, which is wanted: knowing a word is ending helps choose its last sound.

The input side needs no change. A special token's embedding is already its own row of `phonology_embedding` and reaches no feature's row. Measured on CPU: embedding `[EOS]` sends gradient to embedding row 32 alone, and embedding `K` to rows 4 and 6, its two features.

**What the phoneme reader can represent.** Measured by choosing `s` by hand, with nothing trained (CPU, float64).

| case | the 35 classifiers | phoneme reader | two phoneme readers mixed |
|---|---|---|---|
| Certain of one phoneme | | all 93 reachable, each at 0.9987 or more | |
| Torn `K` or `S` (letter c) | 0.125 on the two. Thresholding gives no sound | 0.500, with 0.250 each on `T` and `X` | 1.000 |
| Torn `G`/`JH`, `AE1`/`EY1`, `IY1`/`EH1`, `N`/`NG` | 0.125, 0.062, 0.250, 0.500 | 1.000 | 0.999 or more |
| Torn `B` or `S` | 0.062 | 0.309 | 1.000 |

`M` has rank 31, so the 93 scores move in 31 independent directions. The one limit that shows: the reader cannot hold "K or S" without giving some probability to their crosses. `T` is the place of `S` with the manner of `K`. Like paint, it cannot hold red and blue without some purple. The limit has a name, the softmax bottleneck ([Yang et al. 2018](https://arxiv.org/pdf/1711.03953)), and a known remedy in the last column, which this spec does not adopt (decision 7).

The capacity of the model lives in the decoder. More layers in front of `s` would not lift the limit, because the limit is 31 numbers per position and not the linearity.

**Measured: it reads better than the 35 classifiers.** A paired comparison on `o2p`, reading a spelling aloud.

- **Data.** 8000 English lexicon words to train on and 2000 held out, one fixed split. Single words of 3 to 10 letters.
- **Model.** The default model, `d_model` 64, batch 128, AdamW at 1e-3, on an RTX 5080.
- **Pairing.** Every head sits on the same model built from the same seed, so the encoders, mixer and decoders start bitwise equal, and every head sees the same batches. The new heads read the decoder state through a hook. No repo code is changed.
- **Score.** The share of words written right from the start to `[EOS]`, generating freely. The 35 classifiers are scored by the nearest table row, the scoring in use, which is the kinder of their two scorings.

Two of the four heads are controls, not candidates. One deals the rows of `M` to the wrong phonemes, which keeps the capacity and removes the phonetics. The other replaces the phoneme reader with a free 93-way layer that has no features in it.

After 3000 steps, five seeds, median and range:

| head | held-out words | trained words | positions that are no phoneme |
|---|---|---|---|
| the 35 classifiers, as shipped | 0.303 [0.286, 0.305] | 0.343 [0.326, 0.346] | 0.121 [0.117, 0.138] |
| **kind reader and phoneme reader** | **0.399 [0.394, 0.409]** | 0.487 [0.485, 0.504] | none can be written |
| control: rows of `M` dealt to the wrong phonemes | 0.349 [0.339, 0.384] | 0.428 [0.414, 0.461] | |
| control: a free 93-way layer | 0.408 [0.400, 0.421] | 0.530 [0.514, 0.541] | |

After 12000 steps, three seeds:

| head | held-out words | trained words | positions that are no phoneme |
|---|---|---|---|
| the 35 classifiers, as shipped | 0.431 [0.427, 0.445] | 0.639 [0.628, 0.645] | 0.057 [0.056, 0.058] |
| **kind reader and phoneme reader** | **0.477 [0.467, 0.478]** | 0.825 [0.805, 0.832] | none can be written |
| control: a free 93-way layer | 0.476 [0.475, 0.480] | 0.865 [0.857, 0.880] | |

- **The two readers beat the shipped head on every seed.** By 0.091 to 0.122 at 3000 steps, and by 0.022 to 0.052 at 12000. The gap narrows as training goes on.
- **The phonetics matters.** With the rows dealt to the wrong phonemes the head reads 0.010 to 0.071 fewer held-out words, on 5 of 5 seeds. So the gain is not only from making one choice instead of 35.
- **The constraint costs little on new words.** The free layer is 0.01 ahead at 3000 steps, behind on 2 of 5 seeds, and level at 12000. It memorises more of the trained words, with three times the weights in that layer.
- **The kind reader works.** It is right at 0.994 of held-out positions after 3000 steps, and every generated row reached `[EOS]`. Under the shipped head 0.973 did.
- **Scored exactly, the shipped head reads 0.255** at 3000 steps and 0.404 at 12000.

The script named its falsifier before the run: the two readers fail if they read fewer held-out words than the shipped head on four seeds of five. They read more on five of five.

Three limits. The models are early: at 12000 steps they have memorised 64% to 83% of 8000 training words and read under half of new ones. The comparison used three kinds, without `[UNK]`. And the generation loop written for the new heads was checked against the teacher-forced states, to 2.1e-07 of their scale, not against a shipped loop.

**Labels become row ids.** `target.phon.labels` is `(batch, seq, 35)` today, one class per feature column, in feature space. It becomes `(batch, seq)` int64 phoneme row ids, with the `[PAD]` row where a position is not scored. The tokenizer already builds these ids and turns them into feature vectors as its last step ([phoneme_tokenizer.py:207](../../bridge/domain/tokenizer/phoneme_tokenizer.py#L207)). The kind of a position is read off its row id.

Three things follow.

- **Feature space leaves the boundary.** The loss, the metrics and generation all speak row space. `PhonemeTable.features_of(row)` stays as the way to see a row's features. The hazard of the two id spaces shrinks to that one call.
- **`VocabSpec` names rows.** `phon_pad_id`, `phon_bos_id` and `phon_eos_id` are feature columns today. They are replaced by `phon_pad_row`, `phon_bos_row` and `phon_eos_row`, so a column id cannot be passed where a row id is meant (decision 3).
- **`BridgeTarget` is built by keyword.** It tells its two modalities apart by the rank of their labels ([encodings.py:187](../../bridge/domain/datamodels/encodings.py#L187)). With both ranks equal that check goes, and the name is all that says which is which, as in `BridgeInput`.

**Generation.**

| field of `GenerationOutput` | today | proposed |
|---|---|---|
| `phon_tokens` | ragged lists of active feature columns | `(batch, sequence)` row ids, the start included, as `orth_tokens` is |
| `phon_probs` | one independent probability per feature, per step | one distribution over the rows of the table, per step, the start included, as `orth_probs` is. The probability of a kind is a sum over its rows |
| `phon_vecs` | the thresholded feature vector | gone. A chosen row has its features in the table |

- **Each step chooses the kind, then the phoneme.** With `deterministic=True` it takes the largest of each. Otherwise it draws a row from the one distribution, which is the same as drawing a kind and then a phoneme (decision 4).
- **One loop serves both modalities.** The orthographic loop already keeps dense ids, pads a finished row and stops at `[EOS]`. Phonology now has the same shape, so the two loops become one.
- **The chosen row is embedded by `embed_phon_tokens`,** the lookup training uses. `phono_sample` and `embed_phon_vectors` go, and with them the gap between what training feeds the decoder and what generation feeds it.
- **A finished row holds the `[EOS]` row once,** and the `[PAD]` row after it. A cut row holds no `[EOS]`. Both are exact tests on ids.
- **The probability check must scale with the dtype.** `phon_probs` becomes a distribution and would meet the float32 tolerance that stops a half-precision model generating orthography (issue #233). PR 1 scales that tolerance to the dtype for both modalities, which closes the issue's last case.

**Metrics.**

| metric | meaning | today |
|---|---|---|
| `phon_kind_accuracy` | share of scored positions whose kind is right | new |
| `phon_phoneme_wise_accuracy` | share of scored positions whose token is right | kept |
| `phon_word_accuracy` | share of rows with every scored position right | kept |
| `phon_feature_accuracy` | share of the 31 features right, read from the chosen row, over positions whose label is a phoneme | kept. Beside the row above, it says whether errors land near or far |

`phon_cosine_similarity`, `phon_euclidean_distance` and the three `closest_phoneme_*` metrics go. They scored a free vector against the table. The head now chooses a row, so the nearest row is the prediction itself.

**The featureless row.** `_` has no feature, so its score is always 0, and no word of either lexicon uses it. It stays a candidate in PR 1, as it was in the comparison above (decision 5).

**What it costs.**

- **Every checkpoint is refused,** by the shape check of record 0017. There is no migration.
- **The parameter count moves.** The 70-output layer holds 4550 scalars. The feature scorer holds 2015 and a four-kind reader 260. By arithmetic on the shipped shapes, a default model goes from 627843 scalars in 167 tensors to 625568 in 169.
- **The model cannot write a sound outside the table.** A nonword is still a sequence of legal phonemes, so reading nonwords is unaffected.
- **The noise floor is measured again,** since the model changes.

## 3. A language token for phonology (PR 2)

**What exists.** Orthography opens with a language token and writes one again where the language changes. Phonology carries none. For reading a word aloud in its own language that costs nothing: the orthographic input already opens with the language of its first word, and the decoder reads it through the global memory. The limit is an output language the input does not settle. 1084 spellings are in both shipped lexicons, and 1065 of them have different phonemes in the two: "no" is `N OW1` in English and `N AO1` in Spanish. Asked to read the English spelling and say the Spanish word, the decoder has nothing that names Spanish. Counted on CPU, first pronunciations, case folded.

**The change.** Phonology takes the layout orthography has.

```
input.phon.ids       [EN] [BOS] K AE1 T [EOS]
target.phon.ids      [EN] [BOS] K AE1 T
target.phon.labels   [BOS] K AE1 T [EOS]

a mixed row          [EN] [BOS] ... IH1 Z [SPC] [ES] G AA0 T AO0 [EOS]
```

- **Three special tokens join the table:** `[--]`, `[EN]` and `[ES]`, at rows 98 to 100, after every existing row. Each gets its own embedding row, as the other special tokens have. No existing id moves, and `phonreps.csv` is not edited. The rule that `[PAD]` is the last special column ([phonreps.py:35](../../bridge/core/phonreps.py#L35)) exists because labels drop that column. After PR 1 no label is a feature vector, so the rule goes.
- **The kinds gain `[BOS]`, `[EN]` and `[ES]`.** A switch of language is then a label the decoder is trained to emit, as in orthography. `[--]` only ever opens a row, so it is never a label.
- **`generate` takes `phon_start`,** the `(batch, 2)` `[LANG, BOS]` rows that `BridgeTokenizer.phon_start(languages)` builds. It is required when the pathway writes phonology, as `orth_start` is for orthography. `op2op` takes both (decision 10).
- **Sizing `max_new_tokens`.** One token for each phoneme, one for each gap between words, one for `[EOS]`, and one more for each change of language.
- **Accuracy comes as two pairs,** as it does for orthography: every scored token, and a `_without_switches` pair that leaves language tokens out. The table names the language tokens, so nothing is added to `VocabSpec`.
- **The table fingerprint moves,** since the table grows.

By arithmetic on the shipped shapes, a default model then holds 625955 scalars in 169 tensors.

**Not measured.** Nothing here shows that a model uses the token. The acceptance run in section 5 asks exactly that.

## 4. Tests, fixtures, docs, figure

**Tests that change.** Counted by pattern over `tests/` at `412c543`. The counts overlap.

| what a test touches | files | lines |
|---|---|---|
| `phon_tokens`, `phon_probs`, `phon_vecs` | 13 | 88 |
| `phon_pad_id`, `phon_bos_id`, `phon_eos_id` | 13 | 55 |
| `phono_sample`, `embed_phon_vectors`, `phoneme_vector_to_phoneme`, `phoneme_vectors_to_word` | 7 | 42 |
| the metrics that go, and `nearest_phoneme` | 3 | 31 |
| `phon.labels` | 13 | 23 |

**Tests to add, each with its oracle.**

| test | oracle |
|---|---|
| The phoneme reader equals the independent model renormalised over rows | analytic |
| The feature scorer gets zero gradient from a position whose label is a special token | invariant |
| The probabilities of every token at a position sum to one | invariant |
| Every phoneme can be made the most probable | analytic: `s` set to plus on its features and minus elsewhere |
| A kind label is the kind of its row, for every row | the table |
| Generation writes only table rows, feeds back the embedding training would, and a finished row holds one `[EOS]` | invariant, with ids compared exactly |
| `tests/application/training/test_input_target_wiring.py` still passes with the new label tensor | the test's own roll of one tensor |

Each is shown to fail on a planted defect before it is trusted.

**Golden master.** `tests/fixtures/phon_baseline.pt` is not touched. It records phonological targets as `(9, 10, 35)` feature vectors and logits as `(batch, 2, seq, 35)`. The targets node reads the recording through `features_of`, so it still compares exactly. The logits nodes of the pathways that write phonology, and the three generations that write phonology, lose the recorded shape and keep what else still holds. The count of changed nodes is measured in the PR, by the same mutation method record 0017 used.

**Figure.** `BRIDGE-Models.drawio` draws one "Phonology (features)" box in the target area, holding a grid of zeros and ones for the labels of "cat". The box keeps its grid, as the two readers see a label: the `[EOS]` column holds no feature, and a line under the grid says a phoneme is chosen through its features and `[EOS]` as a kind of token. The figure draws no output layer for either modality, so no block is added. `tests/test_diagram.py` checks the grid and the line against the live labels, and `tests/fixtures/sync_diagram_table.py` rewrites them.

**Documents.** `docs/architecture.md` (the tensor listing, the id-space section, the flow block, generation), `README.md`, `.claude/rules/measurement.md` (parameter counts, the id-space table, the noise floor) and `.claude/rules/maintenance.md`. One decision record for each PR. Record 0005, on the pad id the phonological metrics take, and record 0009, on what a finished sequence emits, are amended by the first.

## 5. Acceptance, per PR

Each PR is done when the suite, `mypy` and `ruff` pass, the documents above are true, and:

- **PR 1.** The comparison of section 2 is run again on the shipped code, against the commit before it, with the same words, seeds and steps. The seven new tests pass, each with its planted defect caught. All five pathways train one step, evaluate and generate on CPU and on the GPU.
- **PR 2.** A model is trained on `o2p` over the spellings both lexicons hold. Each spelling is read as English and taught twice, once to say the English pronunciation and once the Spanish, so the input does not settle the output language. It is then asked for each spelling under each start. The run reports how often it writes the pronunciation of the language named. A model at the PR 1 commit has no start to be given and writes one answer for each input, so it can be right on at most half of them. Every single-language row encodes to the ids it had, with the language token and nothing else added, compared exactly.

## 6. Decisions

Decided 2026-11-27: Nathan asked for the spec to be implemented, and each recommendation stands as the decision.

| # | question | decision |
|---|---|---|
| 1 | Replace the 35 classifiers with the two readers? | Yes |
| 2 | Phonological labels as row ids, `(batch, seq)`? | Yes. A row-choice loss needs a row |
| 3 | Rename the three `VocabSpec` phonological ids to `_row` names? | Yes. The same name with a new meaning would pass silently |
| 4 | Deterministic generation: the largest kind and then the largest phoneme, or the single most probable token? | Kind first. An uncertain phoneme should not end a word |
| 5 | Keep `_`, the featureless row, among the candidates? | Keep in PR 1. Revisit with the 15 other rows no word uses |
| 6 | Add a learned bias for each phoneme? | No. It is 93 numbers outside the features |
| 7 | Mix two or three phoneme readers, to hold "K or S" cleanly? | Not now. Add it only if a trained model shows the leak on real words |
| 8 | Tie the feature scorer to the input feature embeddings? | Not now. Unmeasured |
| 9 | Drop the cosine, euclidean and closest-phoneme metrics and the two vector-to-phoneme helpers? | Yes. Keep feature accuracy, read from the chosen row |
| 10 | A `phon_start` beside `orth_start`, or one `languages` argument for both? | `phon_start`. It mirrors what exists |
| 11 | No migration for checkpoints? | None. Every checkpoint from before record 0018 is already refused |
| 12 | Two PRs or one? | Two. The readers can be compared with today's head on equal data. The token cannot |

## 7. Not measured

- Any pathway but `o2p`. `p2p` and `op2op` also write phonology.
- Spanish, mixed rows, phrases and `[SPC]`. The comparison used single English words.
- More than 12000 steps, `d_model` other than 64, a training set other than 8000 words.
- The leak of section 2 in a trained model. It was shown by hand-set scores only.
- How often a trained phoneme reader chooses `_` or another row no word uses.
- Whether errors under the phoneme reader land on near neighbours. `phon_feature_accuracy` reports it, and no trained model has been read for it.
- Whether a model uses the phonological language token.
- CUDA numerics. The comparison ran on the GPU, and no CUDA float was compared with a CPU float.
- Half-precision models under the new probability check.
- The count of golden master nodes that change.

## Evidence

Scripts and their outputs are kept outside the repo in the author's evidence folder, `evidence/issue-239/`. Paths below are relative to it.

| claim | script and output |
|---|---|
| redundancy of the features, share of `[EOS]` positions, fixture vectors that are no row | `feature_dependence.py`, `feature_dependence.out` |
| what the phoneme reader can represent | `row_choice_capacity.py`, `row_choice_capacity.out` |
| input-side gradients, parameter counts, spellings in both lexicons | `spec_facts.py`, `spec_facts.out` |
| the comparison of four heads | `head_comparison.py`, `summarize.py`, `summary.3000steps.out`, `summary.12000steps.out`, and the `.json` of every run beside them |
| the pairs of rows one feature apart | `docs/decisions/0018` |
