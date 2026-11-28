# Measurement constants for this repo

The global rules in `~/.claude/rules/measurement.md` say what counts as evidence. This file
says what the terms mean here, so the baseline, the oracle and the noise floor do not have to
be rediscovered every session.

## The oracle

`tests/fixtures/phon_baseline.pt` is a golden master: a behavioural fingerprint of the
phonological path recorded before the issue #221 refactor. `tests/domain/test_phon_baseline_equivalence.py`
asserts what the recording still says of a freshly built model. The table below says how
much that is.

**It is immutable.** Regenerating it to make a test pass destroys the only thing it is for. It
was verified genuine by rebuilding it from a pristine worktree at `5d7e8d9` and diffing:
byte-identical, zero differences. Regenerate only by running
`tests/fixtures/capture_phon_baseline.py` on a pre-refactor commit.

**Part of it is now superseded, and the file was still not touched.** Issue #228 deliberately
changed how the orthographic decoder is seeded at generation, so the recorded `orth_tokens`
and `orth_probs` describe behaviour that was wrong. The handling is the pattern to copy when
this happens again: measure the change, bound it, reduce the superseded assertions to what
still holds, and pin the new behaviour somewhere else against analytic oracles rather than
against a re-recording. Measured 2026-09-14, `global_encoding` unchanged on all five
pathways and every phonological value unchanged including `op2op`'s, which generates both
modalities from one encoding; only the three orthographic pathways moved, at identical
shapes. See `docs/decisions/0008`.

**A second value is superseded the same way.** The fixture records `placeholder_phon`, the
stand-in phonology an orthography-only encoding carried. An input with no phonology carries
`None`, so there is no tensor to compare. The test asserts what the stand-in was for: an
input carrying orthography alone generates what the fixture records for `o2p`. Measured
2026-11-23 against `7386f8e`, generation from such an input is bitwise equal to generation
from the stand-in on `o2p` and `o2o`, 729 of 729 values. See `docs/decisions/0016`.

**Every value that passes through the model's weights is superseded too, and the file
was still not touched.** Position is a rotation inside self-attention, and the model
holds no position table (`docs/decisions/0017`). The recording was made by a model with
two tables of 30 rows. Without them a seed's draws fall differently across the parameters
that remain, so no recorded embedding, logit, encoding or generated token can be produced
again. Measured 2026-11-24 against `a3cb285`: with that commit's tables zeroed and the
rotation switched off, the same weights give bitwise equal logits on all five pathways,
551424 elements, so position is all that moved.

**One vocabulary value is superseded as well, and the file was still not touched.** The
fixture records `orth_vocab_size` 109. The tokenizer's vocabulary is those 109 entries
followed by 16 characters of Spanish (issue #237), so its size is 125. The vocabulary node
reads the recorded 109 exactly, as the size before the characters `SPANISH_CHARACTERS`
names, and every other recorded value as it did. Measured 2026-11-27 against `3d28ee9`,
on CPU: none of the 109 entries moved, and every row that decoded to its own text there
encodes to the same ids, masks and labels, 263264 of 263264 rows and 46390938 elements,
over both lexicons, each tagged with its language and untagged, and 4818 mixed phrases.
Each recorded vocabulary value changed by one, up and down, fails the node 16 times of
20 on both trees. The four that pass change `orth_spc_id` and `phon_spc_id`, which
`VocabSpec` does not carry. The other 23 nodes are untouched and pass: the model they
rebuild is built at the recorded size, which every id of the fixture's words is under.
The ids of the 16 characters are pinned by hand in
`tests/domain/tokenizer/test_character_tokenizer.py`. Scripts:
`spanish-patching/letters/03_ids_compare.py` and `10_baseline_vocab_mutations.py`.

What the 24 test nodes still assert. The table was measured 2026-11-24 by mutating a copy
of the recording 255 ways and running the nodes of both trees on each. Its vocabulary,
recoded and phonological output rows were measured again on 2026-11-27, as above and
below:

| nodes | how they read the recording |
|---|---|
| 4 tokenizer: the orthographic ids and masks | exactly, as at `a3cb285` |
| 2 tokenizer: the phonological masks | exactly, from the second position |
| 2 tokenizer: the phonological feature sets of each side | exactly from the second position, with three recorded feature sets rewritten by hand; the first position is `[--]` and is not padding |
| 1 tokenizer: the targets | the same, on the features of the row ids the labels now hold, read from the table; the first label is `[BOS]` |
| 1 vocabulary | exactly; `orth_vocab_size` as the size before the 16 Spanish characters, `phon_vocab_size` as the size before the 3 language tokens, and each recorded phonological id as the one feature column of the row the spec holds |
| 1 gradient of the phonological embedding | the recording is checked to be the feature count over its own sets, and the model's gradient is compared with that count over the rewritten sets, both at the tolerance it has always had |
| 1 gradient of the position table | exactly: the recording is the count of rows per slot, and no parameter is left for it to reach |
| 1 input without phonology | exactly on the recorded stand-in; its generation is compared with an input carrying both modalities |
| 3 generations that write phonology | that the recorded tokens, probabilities and vectors say one thing; then which fields are filled, that each sequence opens with `[--]` and then the recorded `[BOS]`, the id range and the dtype |
| 3 logits that hold phonology | which outputs are filled, the recorded batch size and dtype, the recorded sequence length and one position more, and that each position is a distribution over the table's rows |
| 2 embeddings, 1 logits and 2 generations that write orthography alone | form only: which outputs are filled, shape, dtype, finiteness, id range |

That is 4 nodes reading the recording as they did and 20 changed. None is deleted and
none is emptied: each still fails on some change to the recording. What the model
computes is pinned against reference and analytic oracles in
`tests/domain/model/test_rotary_layers.py`, `tests/domain/model/test_any_length.py` and
`tests/domain/model/test_max_new_tokens.py`, not against a re-recording.

**The phoneme table has seven more rows than the recording saw, and those rows moved no
node.** The table then held 98 rows, with seven Spanish phonemes at rows 91 to 97. At
`d2da1cf`, the commit that added them, all 24 nodes passed with the test file and the
fixture untouched. Three things made that so. The recording holds
phonology as feature sets, not row ids. Its nine words are English. Every row those
words use kept its id and its features. Measured 2026-11-27 on CPU against `3d28ee9`,
one thread, torch 2.12.0+cu130:

| what | reading | script |
|---|---|---|
| every lexicon word that encoded without `[UNK]` at `3d28ee9`, encoded on both trees | 127925 of 127925 words bitwise equal, 1066293 ids | `spanish-patching/phonemes/compare_encodings.py` |
| a model at seed 0, `d_model=32`: parameters, 24 steps on each of five pathways, a generation on each | 1013 of 1013 float tensors and 635 of 635 integer tensors bitwise equal | `spanish-patching/phonemes/compare_model_differential.py` |
| the 24 nodes with `K`, a row the recorded words use, given `voice` in a copy | 4 fail | `spanish-patching/phonemes/plant_defects.py` |
| the 24 nodes with the special tokens moved to rows 93 to 97 in a copy | 0 fail: the recording cannot see a row id | the same |

Both comparators were checked on a planted difference first: one id moved by one, and one
float moved by one unit in the last place.

**The phonological output is superseded too, and the file was still not touched.** The
recording was made by a decoder that answered 35 yes or no questions at each position.
The decoder now chooses a row of the phoneme table (`docs/decisions/0019`), so labels and
generated tokens are row ids and the model returns the log-probability of every row. Nine
nodes changed: the vocabulary, the targets, the input without phonology, three logits and
three generations. Each reads what the recording still says, as the table above gives.
The recorded lengths of the three generations are no longer asserted: every recorded
phonological row ended on its first step, which was a fact about those weights. Measured
2026-11-27 on CPU at `9fe6f58`, one thread, torch 2.12.0+cu130:

| what | reading | script |
|---|---|---|
| 11 changes to a copy of the recording: the three recorded ids, a target bit, the shape, length and dtype of the logits, a bit of `phon_vecs`, a row's opening token, the dtype of `phon_probs`, and the stand-in | 11 of 11 fail the node that reads them; the copy unchanged passes all 24 | `kind-and-phoneme-readers/mutate_recording.py` |
| the fixture's sha256, before and after | `6fcb20933ec3f3a4` both times | the same |
| the pathways that write orthography alone, against `412c543` at one seed: parameters at build, 12 optimizer steps, logits, a generation | 165 of 165 shared tensors, 12 of 12 losses and every logit, generated id and probability bitwise equal on `o2o` and `p2o`. At another seed 86 of 165 are equal | `kind-and-phoneme-readers/orth_side.py`, `orth_compare.py` |

That last row holds because the two readers are the last modules built, so no other
parameter's draws from the seed depend on their shapes.

**The recording has no language token, and the file was still not touched.** A
phonological row opens with a language token and then `[BOS]` (`docs/decisions/0020`), and
the table has three more rows and columns for the tokens. The fixture's words carry no
language, so the token is `[--]`. Each phonological tensor is read from its second
position, where it lines up with the recording, and the first position is asserted to be
what it must: `[--]` in the ids, never padding, and `[BOS]` in the labels. The recorded
`phon_vocab_size` of 36 is read exactly, as the count of feature columns before the three
language tokens. A generated row is asserted to open with `[--]` and then the recorded
`[BOS]`. LANGUAGE_TOKEN_MEASURED

**Three recorded phonemes are coded differently, and the file was still not touched.**
`docs/decisions/0018` recodes eight rows of the table. The fixture's nine words use three
of them: `AE1` in "at", twice, `NG` in "long" and `W` in "world". The recording holds
each as the feature set of the table it was made on. `RECODED` in the test file writes
the three sets out by hand, old to new. Four nodes read the recording through it: the
feature sets of each side, the targets, and the gradient of the phonological embedding.
Every other recorded position is read exactly as before. Measured 2026-11-27 on CPU at
`c58886f`, one thread, torch 2.12.0+cu130:

| what | reading | script |
|---|---|---|
| the four nodes with the row edits taken out of the csv | 4 fail | the suite, with `phonreps.csv` as at `8fd40d5` |
| recorded positions holding a rewritten set | 4 a side: two `AE1`, one `NG`, one `W` | asserted by the nodes |
| the recorded gradient against the feature count over the recorded sets | largest difference 2.8e-07, on values up to 41 | asserted by the node |
| 13 plants in copies of the tree: 7 in the csv, 4 in a copy of the recording, 2 in `RECODED` | 13 of 13 caught; the unplanted copy passes | `spanish-patching/merged/plant_row_edit_defects.py` |
| phoneme ids of every lexicon word, before the row edits and after | 130566 of 130566 words bitwise equal, 1089016 ids | `spanish-patching/phonemes/compare_encodings.py`, output in `merged/` |

The fixture names its tensors as the code did when it was recorded: `enc_input_ids`,
`dec_input_ids`, `targets`. The test maps each to the tensor that holds it. The encoder's
are the ids and mask of the input (`BridgeInput`, what the encoders read). The decoder's
are the ids and mask of the target (`BridgeTarget`, what the decoders are fed and scored
against). The recorded targets are the target's `labels`. The fixture's words are encoded
once as an input and once as a target, which is repetition, the task it recorded.

## The baseline for a differential

A pristine `git worktree` at the commit before the change. The working venv resolves the
worktree's code ahead of the editable install when invoked as
`cd <worktree> && PYTHONPATH=$PWD <repo>/.venv/bin/python <script>`, so no second environment
is needed.

## The noise floor

Established by perturbing something semantically irrelevant, not assumed. The same
training loop is run twice on one tree, at two BLAS thread counts. Each figure belongs to
one model, so the table names it.

| model | comparison | max relative loss deviation | relative L2 parameter distance |
|---|---|---|---|
| this model: the two phonological readers of record 0019, 169 parameter tensors | one thread against 6 | 1.955e-07 | 1.130e-05 |
| this model | one thread against 4 | 1.955e-07 | 1.618e-05 |
| this model | rerun at one thread | 0.0 | 0.0 |
| `412c543`: an orthographic vocabulary of 125, the table of record 0018, 167 tensors | one thread against 6 | 1.262e-07 | 4.817e-06 |
| `412c543` | one thread against 4 | 1.891e-07 | 5.519e-06 |
| `412c543` | rerun at one thread | 0.0 | 0.0 |
| `109b0a0`: an orthographic vocabulary of 125, the table of `3d28ee9` | one thread against 6 | 2.309e-07 | 5.049e-06 |
| `109b0a0` | one thread against 4 | 1.260e-07 | 4.826e-06 |
| `109b0a0` | rerun at one thread | 0.0 | 0.0 |
| `3d28ee9`: an orthographic vocabulary of 109, rotary position, 167 tensors | one thread against 6 | 1.850e-07 | 6.223e-06 |
| `3d28ee9` | one thread against 4 | 1.480e-07 | 7.279e-06 |
| `3d28ee9` | rerun at one thread | 0.0 | 0.0 |
| `a3cb285`: position tables, 169 tensors | one thread against 6 | 1.327e-07 | 5.856e-06 |
| `a3cb285` | one thread against 4 | 1.327e-07 | 6.769e-06 |
| `a3cb285` | rerun at one thread | 0.0 | 0.0 |
| the tree of 2026-08-30: position tables | another BLAS thread count | 2.229e-07 | 9.559e-06 |
| the tree of 2026-08-30 | rerun | 0.0 | 0.0 |

So a change to this model whose loss trajectory stays within roughly **2.0e-07** relative
is inside the floor. The first fifteen rows share one protocol: 12 steps of `single_step`,
`d_model=32`, `nhead=2`, the default `d_embedding` (2 from `3d28ee9` on, 1 at `a3cb285`),
seed 0, batch 8, over the `o2p`, `p2p`, `p2o` and `op2op` pathways, torch 2.12.0+cu130,
on CPU, on a machine whose default is 6 threads. Record 0017 names the script. The first
nine were measured 2026-11-27 with that script unmodified
(`kind-and-phoneme-readers/noise_floor.sh`, `spanish-patching/merged/noise_floor.sh` and
`spanish-patching/letters/13_noise_floor.sh` run it). The six below them were measured
2026-11-24, and the three of `3d28ee9` came out digit for digit the same when run again
in the session of 2026-11-27. The last two rows were measured 2026-08-30 on CPU: 12 Adam
steps, `d_model=32`, batch 8, the same four pathways.

The instrument was checked on this model. `global_embedding` scaled by 1 + 1e-3 reads
7.055e-05 and 3.024e-04, with 0 of 12 losses bitwise equal on every pathway. Scaled by
1 + 1e-6 it reads 2.248e-07 and 1.612e-05, which is at the floor: a change that small
cannot be told from a thread count.

Re-measure rather than reuse these figures if the shapes, the optimizer or the device
change. Reruns of an unchanged tree are bit-exact, 169 of 169 tensors, so any nonzero
difference between two runs of the same code indicates a real nondeterminism, not noise.

A default model has 169 parameter tensors and 625955 scalars, at `d_embedding` 2 and an
orthographic vocabulary of 125.

## Splitting exact from approximate

Compare integer ids, boolean masks, generated token sequences and canonicalised phoneme
feature sets **bitwise**. Only float tensors get a tolerance, normalised by tensor scale
rather than per element. A mixed pass/fail over the whole structure hides which kind failed.

## Measured on 2026-09-16, during the simplification pass

Four numbers worth not rediscovering, all CPU, torch 2.12.0+cu130, commit `7979d5e`:

| what | reading |
|---|---|
| `gc.collect()` with the lexicon loaded | 155 ms median (768k tracked objects) |
| the same after `gc.freeze()` | 0.0 ms |
| the old per-ten-step `gc.collect()` | 17% of every epoch, freeing nothing (flat RSS control) |
| undetached loss tensors in `TrainingEvent` | +581 MB steady state, +527 MB/epoch if kept |

`TrainingPipeline` used to call `model.to(device_manager.device)` in `__init__`, which
silently moved a model the caller had placed: 169/169 parameters back on CPU after an
explicit `.to("cuda")`. The model of that commit had 169 parameter tensors. See
`docs/decisions/0012`.

The phonological metric helpers were verified equivalent across the dedup by differential
against the committed implementation, paired inputs, 6 seeds x 8 metrics, max relative
deviation 0.000e+00. The differential was validated by planting two defects and confirming
both were caught.

## What has not been measured

**Numerical** equivalence work is still CPU only, as of 2026-08-30. CUDA differs in reduction
order and kernel selection, so the noise floor above does not transfer to the RTX 5080 until
re-measured there, and any claim of GPU equivalence is currently unsupported. Every number
in `docs/decisions/0015`, the per-word language record, is CPU only too, as of 2026-11-22.
So is every number in `docs/decisions/0016`, the input and target record, as of 2026-11-23.
So is every number in `docs/decisions/0017`, the position record, as of 2026-11-24. So
is every number of the Spanish letters change, issue #237, as of 2026-11-27. So is the
noise floor of this model. The comparison of the two readers with the 35 classifiers, in
`docs/decisions/0019`, ran on the RTX 5080 only, each tree against itself across seeds,
and no float of one device was compared with a float of another.

CUDA *behaviour* has been measured, on an RTX 5080 with torch 2.12.0+cu130: device
resolution and comparison, that a constructed model is entirely on one device, and that all
five pathways generate on a GPU with no explicit `.to()`. That is placement and control flow,
not numerics, and the two should not be conflated.

The same was measured again on this model, with rotary position, on 2026-11-24, RTX 5080,
torch 2.12.0+cu130. A model built on the process device sits on `cuda:0`. All five
pathways generate with no explicit `.to()`. One optimizer step and one `evaluate` give a
finite loss on each. A batch holding a 102-token row steps, evaluates and generates.
Record 0017 names the script. No CUDA float was compared with a CPU float.

And again on this model, with 125 orthographic entries, on 2026-11-27, RTX 5080, torch
2.12.0+cu130. The 1344 accented Spanish lexicon words encode on `cuda:0` to the ids the
vocabulary list gives, 1344 of 1344 rows, none holding `[UNK]`, and their decomposed
spellings to the same ids in both modalities. A model built on the process device sits
on `cuda:0`. All five pathways generate from a batch of eight of those words with no
explicit `.to()`, and one optimizer step on that batch gives a finite loss on each.
Script: `spanish-patching/letters/14_cuda_behaviour.py`. No CUDA float was compared with
a CPU float.

And again on this model, with the two phonological readers, on 2026-11-27 at `9fe6f58`,
RTX 5080, torch 2.12.0+cu130. A model built on the process device sits on `cuda:0`, its
169 parameters and 3 buffers. On each of the five pathways one optimizer step and one
`evaluate` are finite and a generation comes back on `cuda:0`, with no explicit `.to()`,
on a batch of short rows and on one whose rows are past 70 tokens. A half-precision and
a bfloat16 model generate on all five pathways, on CPU and on the GPU, where at
`412c543` the three that write orthography raised. Scripts:
`kind-and-phoneme-readers/cuda_behaviour.py` and `half_precision.py`. No CUDA float was
compared with a CPU float.

Since #229, initialisation no longer depends on the device: weights are drawn on the default
device and then moved, so a seed gives bitwise identical parameters on CPU and CUDA, measured
169/169 at seed 5 on 2026-11-27, on this model. Two seeds on one device share only the
tensors that start at 0 or 1, the biases and norm weights: 86 of 165 at `412c543`. A
CPU-recorded fingerprint is therefore a valid starting point for a CUDA run, which it was
not before.

`device_manager` no longer defaults to CPU unconditionally. It reads `BRIDGE_DEVICE`, so a
measurement script inherits whatever the shell exports. Record the device the run actually
used rather than assuming CPU. `tests/conftest.py` pops the variable so the suite is
unaffected, but probes are not covered by that.

## Two integer id spaces

Both are `torch.long` and nothing but naming separates them. Confusing them produces silently
wrong output rather than an error. Since record 0019 every id outside the table is a row id.

| space | range | what it indexes | where it appears |
|---|---|---|---|
| row | 0 to 100 | phoneme table rows (93 phonemes, 5 specials and 3 language tokens) | the phonological `ids` and `labels` of `BridgeInput.phon` and `BridgeTarget.phon`, `GenerationOutput.phon_tokens`, `VocabSpec.phon_*_row`, `Model.embed_phon_tokens`, `PhonemeTokenizer.decode` |
| feature | 0 to 38 | phonetic feature columns (31 base, 5 specials and 3 language tokens) | `PhonemeTable.features_of`, and the rows of the model's `phonology_embedding`. Nothing a caller is handed |

Current table fingerprint: `819ebaa7f2a239ce`. A checkpoint recording a different one was
trained against a different `phonreps.csv` and its phoneme ids may not mean the same things.

## Running things

```
uv run pytest -q
uv run mypy bridge
uv run ruff check . && uv run ruff format --check .
```

The suite runs in about fifteen and a half seconds. The pronunciation lexicon parse is
memoised process-wide, and a change that takes the suite well past that figure has
probably reintroduced per-instance parsing, which cost 45 seconds before the memo
(measured 2026-08-30). Currently 1091 passed and 7 skipped, in 15.40 to 15.62 s by
pytest's own count and 18.27 to 18.66 s of wall clock, which includes interpreter start.
Measured 2026-11-27 on the code of `9fe6f58`: three runs of `pytest -q -p no:cacheprovider`
with `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`, load average 2.7 to 3.6. That is no
slower than the 1097 tests of `412c543`, which took 15.37 to 15.79 s earlier the same
day. Run alternately in this session they took 23 to 45 s: one of them asks GitHub which
issues are open, and the answer was slow. Two of the tests read every word of both
lexicons, one through each tokenizer, and each takes about 1.7 s alone. Script:
`spanish-patching/letters/12_suite_timing.sh`, output in `kind-and-phoneme-readers/`.
Six of the 7 skips are six cases of one test, each a pathway that does read the modality
the case leaves out. The seventh is the test that asks GitHub, which skips while no issue
is listed under Known defects. No test is skipped for want of a GPU on a machine that has
one. With the thread variables unset, all 1091 were run and passed, so no tolerance in
them is tuned to one thread. The suite took 12.9 s before the pipeline
stopped running `gc.collect()` every ten steps.

With the phonological language token of `docs/decisions/0020`, the pronunciation numbers
of `docs/decisions/0021` and the punctuation rules of `docs/decisions/0022` the suite
gives `1429 passed, 7 skipped` in 17.43 to 18.89 s by pytest's count: three runs of the
same command on 2026-11-28 with `BRIDGE_DEVICE=cpu` and the two thread variables at 1,
load average 4.0 to 5.2. Not run
with the thread variables unset.

`mypy` is clean over `bridge/`. CI enforces it rather than advising, as of 2026-09-16.

## Probes

Investigation scripts belong in the session scratchpad and are expected to be thrown away.
Promote one into the repo only when it will be re-run against a future change, and when you
do, it belongs beside the harness it resembles rather than in a new directory:
`tests/fixtures/capture_phon_baseline.py` and `tests/fixtures/bench_phon.py` are the two
that earned it. Named `capture_`/`bench_` rather than `test_`, so pytest does not collect
them. `tests/fixtures/sync_diagram_table.py` is a third, re-run whenever `phonreps.csv`
changes. It was verified on 2026-11-08 on files in its own format and on files re-saved by draw.io:

- It is a byte-identical no-op on a current file.
- It restores a corrupted table, with no duplicate cells left behind.
- It reshapes the table correctly under a simulated change to the targets.
