"""Scoring for the phonological predictions: the rows the decoder chose against the labels."""

import torch

from bridge.core.phonreps import PhonemeTable


def calculate_phon_metrics(
    predicted: torch.Tensor, labels: torch.Tensor, table: PhonemeTable
) -> dict[str, float]:
    """Score the rows the decoder chose, ``(batch, seq)``, against the target's ``labels``.

    Both hold phoneme row ids. A position whose label is the ``[PAD]`` row is not scored.
    ``table`` must be on the device the two tensors are on.

    Returns:
        phon_kind_accuracy: the share of scored positions whose kind is right, a kind
            being "a phoneme" or one particular special token.
        phon_phoneme_wise_accuracy: the share of scored positions whose row is right.
        phon_word_accuracy: the share of batch rows with every scored position right.
        phon_feature_accuracy: over positions whose label is a phoneme, the share of
            phonetic features the chosen row has right. A special token has no feature
            on. Beside the row accuracy, it says whether the errors land near or far.
    """
    scored = labels != table.row_index["[PAD]"]
    right = predicted == labels

    phonemes = len(table.phonemes)
    # Every phoneme shares one kind; each predicted special token keeps its own slot.
    kind = table.output_slot.clamp(min=phonemes - 1)
    features = table.multihot[:, : table.base_dim]
    labelled_phoneme = scored & (table.output_slot[labels] < phonemes)

    return {
        "phon_kind_accuracy": (kind[predicted] == kind[labels])[scored].float().mean().item(),
        "phon_phoneme_wise_accuracy": right[scored].float().mean().item(),
        "phon_word_accuracy": (right | ~scored).all(dim=1).float().mean().item(),
        "phon_feature_accuracy": (features[predicted] == features[labels])[labelled_phoneme]
        .float()
        .mean()
        .item(),
    }
