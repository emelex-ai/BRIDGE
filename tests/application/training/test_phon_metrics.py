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
    assert math.isclose(
        metrics["phon_feature_accuracy"], (5 * FEATURES - 3) / (5 * FEATURES), rel_tol=1e-6
    )


def test_the_premises_of_the_count_above_hold_in_the_table():
    """``T`` and ``D`` differ in one feature, ``T`` has two on, and ``[EOS]`` has none."""
    features = PHONEME_TABLE.multihot[:, :FEATURES]
    assert int((features[ROW["T"]] != features[ROW["D"]]).sum()) == 1
    assert int(features[ROW["T"]].sum()) == 2
    assert int(features[ROW["[EOS]"]].sum()) == 0


@pytest.mark.parametrize("written", ["K", "[EOS]", "[SPC]", "[PAD]", "[BOS]"])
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
