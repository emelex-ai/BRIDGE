"""The phonological metrics, each against rows written out by hand.

Every oracle here is analytic: the chosen rows and the labels are small enough to count.
"""

import math

import pytest
import torch

from bridge.application.training.phon_metrics import calculate_phon_metrics
from tests.vocab import PHONEME_TABLE

ROW = PHONEME_TABLE.row_index
FEATURES = PHONEME_TABLE.base_dim


def rows(*names: str) -> list[int]:
    return [ROW[name] for name in names]


def score(predicted: list[list[int]], labels: list[list[int]]) -> dict[str, float]:
    return calculate_phon_metrics(torch.tensor(predicted), torch.tensor(labels), PHONEME_TABLE)


LABELS = [rows("K", "AE1", "T", "[EOS]"), rows("AE1", "T", "[EOS]", "[PAD]")]


def test_a_prediction_equal_to_the_labels_scores_one_everywhere():
    assert score(LABELS, LABELS) == {
        "phon_kind_accuracy": 1.0,
        "phon_phoneme_wise_accuracy": 1.0,
        "phon_word_accuracy": 1.0,
        "phon_phoneme_wise_accuracy_without_switches": 1.0,
        "phon_word_accuracy_without_switches": 1.0,
        "phon_feature_accuracy": 1.0,
    }


def test_each_metric_counts_what_it_says():
    """Seven positions are scored, and five of them hold a phoneme.

    Row 0 writes ``D`` for ``T``: a wrong row of the right kind, one feature away, since the
    two differ in ``voice`` alone. Row 1 writes ``[EOS]`` for ``T``: a wrong row of the wrong
    kind, and ``T`` has two features on where a special token has none.
    """
    predicted = [rows("K", "AE1", "D", "[EOS]"), rows("AE1", "[EOS]", "[EOS]", "K")]
    metrics = score(predicted, LABELS)

    assert math.isclose(metrics["phon_phoneme_wise_accuracy"], 5 / 7, rel_tol=1e-6)
    assert math.isclose(metrics["phon_kind_accuracy"], 6 / 7, rel_tol=1e-6)
    assert metrics["phon_word_accuracy"] == 0.0
    # No label here is a language token, so leaving those out leaves nothing out.
    for metric in ("phon_phoneme_wise_accuracy", "phon_word_accuracy"):
        assert metrics[f"{metric}_without_switches"] == metrics[metric]
    assert math.isclose(
        metrics["phon_feature_accuracy"], (5 * FEATURES - 3) / (5 * FEATURES), rel_tol=1e-6
    )


def test_the_premises_of_the_count_above_hold_in_the_table():
    """``T`` and ``D`` differ in one feature, ``T`` has two on, and ``[EOS]`` has none."""
    features = PHONEME_TABLE.multihot[:, :FEATURES]
    assert int((features[ROW["T"]] != features[ROW["D"]]).sum()) == 1
    assert int(features[ROW["T"]].sum()) == 2
    assert int(features[ROW["[EOS]"]].sum()) == 0


# The labels of two targets as the tokenizer lays them out, one position on from the ids.
# Row 0 changes language once, at its second word, so one of its labels is a language
# token. Ten positions are scored, and nine of them are not a switch.
SWITCH_LABELS = [
    rows("[BOS]", "K", "[SPC]", "[ES]", "T", "[EOS]"),
    rows("[BOS]", "AE1", "T", "[EOS]", "[PAD]", "[PAD]"),
]


def test_a_missed_switch_is_wrong_with_switches_and_absent_without():
    """Row 0 writes ``[EN]`` where the label is ``[ES]`` and is right everywhere else.

    Counted by hand: 9 of 10 scored positions are right, and all 9 that are not a switch.
    Row 0 is a wrong word with its switch and a right one without. The two language
    tokens are two kinds, so the kind is wrong at that one position too.
    """
    predicted = [rows("[BOS]", "K", "[SPC]", "[EN]", "T", "[EOS]"), SWITCH_LABELS[1]]
    metrics = score(predicted, SWITCH_LABELS)

    assert math.isclose(metrics["phon_phoneme_wise_accuracy"], 9 / 10, rel_tol=1e-6)
    assert metrics["phon_phoneme_wise_accuracy_without_switches"] == 1.0
    assert metrics["phon_word_accuracy"] == 0.5
    assert metrics["phon_word_accuracy_without_switches"] == 1.0
    assert math.isclose(metrics["phon_kind_accuracy"], 9 / 10, rel_tol=1e-6)
    assert metrics["phon_feature_accuracy"] == 1.0, "no phoneme position was wrong"


def test_a_wrong_phoneme_is_wrong_with_and_without_switches():
    """The control for the test above: leaving switches out leaves everything else in.
    Row 0 has its switch right and writes ``D`` for ``T``.

    Counted by hand: 9 of 10 scored positions are right, and 8 of the 9 that are not a
    switch, so the two figures differ by their denominators alone. Row 0 is a wrong word
    either way.
    """
    predicted = [rows("[BOS]", "K", "[SPC]", "[ES]", "D", "[EOS]"), SWITCH_LABELS[1]]
    metrics = score(predicted, SWITCH_LABELS)

    assert math.isclose(metrics["phon_phoneme_wise_accuracy"], 9 / 10, rel_tol=1e-6)
    assert math.isclose(metrics["phon_phoneme_wise_accuracy_without_switches"], 8 / 9, rel_tol=1e-6)
    assert metrics["phon_word_accuracy"] == 0.5
    assert metrics["phon_word_accuracy_without_switches"] == 0.5


def test_a_switch_is_left_out_by_its_label_not_by_what_was_written():
    """A language token written where the label is a phoneme is a wrong phoneme, and it
    counts in both pairs. Row 1 writes ``[ES]`` for ``AE1``.

    Counted by hand: 9 of 10 right, and 8 of 9 without the one position whose label is a
    switch. Row 1 is a wrong word either way, and row 0 a right one.
    """
    predicted = [SWITCH_LABELS[0], rows("[BOS]", "[ES]", "T", "[EOS]", "[PAD]", "[PAD]")]
    metrics = score(predicted, SWITCH_LABELS)

    assert math.isclose(metrics["phon_phoneme_wise_accuracy"], 9 / 10, rel_tol=1e-6)
    assert math.isclose(metrics["phon_phoneme_wise_accuracy_without_switches"], 8 / 9, rel_tol=1e-6)
    assert metrics["phon_word_accuracy"] == 0.5
    assert metrics["phon_word_accuracy_without_switches"] == 0.5


@pytest.mark.parametrize("written", ["K", "[EOS]", "[SPC]", "[PAD]", "[BOS]", "[ES]", "[--]"])
def test_a_padded_position_is_not_scored(written):
    """Whatever is written where the label is ``[PAD]`` moves no metric."""
    predicted = [LABELS[0], [*LABELS[1][:3], ROW[written]]]
    assert score(predicted, LABELS) == score(LABELS, LABELS)


def test_a_word_is_right_only_when_every_scored_position_is():
    predicted = [LABELS[0], rows("AE1", "D", "[EOS]", "[PAD]")]
    assert score(predicted, LABELS)["phon_word_accuracy"] == 0.5


def test_two_special_tokens_are_two_kinds_and_two_phonemes_are_one():
    labels = [rows("K", "[SPC]", "T", "[EOS]")]
    wrong_phoneme = score([rows("G", "[SPC]", "D", "[EOS]")], labels)
    wrong_special = score([rows("K", "[EOS]", "T", "[EOS]")], labels)

    assert wrong_phoneme["phon_kind_accuracy"] == 1.0
    assert wrong_phoneme["phon_phoneme_wise_accuracy"] == 0.5
    assert wrong_special["phon_kind_accuracy"] == 0.75
    assert wrong_special["phon_feature_accuracy"] == 1.0, "no phoneme position was wrong"


def test_feature_accuracy_is_taken_over_phoneme_labels_alone():
    """A special token written for a special token has no feature to get wrong or right,
    so it is left out and cannot dilute the figure."""
    labels = [rows("T", "[EOS]")]
    assert math.isclose(
        score([rows("D", "[SPC]")], labels)["phon_feature_accuracy"],
        (FEATURES - 1) / FEATURES,
        rel_tol=1e-6,
    )
