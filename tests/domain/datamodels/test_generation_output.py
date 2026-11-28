"""Pins the validation rules of ``GenerationOutput``.

Both modalities have one form: probabilities as ``[row][step]`` lists of distributions,
and tokens as a ``(batch, sequence)`` tensor of ids. Every rule is checked on each.
"""

import pytest
import torch

from bridge.domain.datamodels import GenerationOutput
from bridge.domain.datamodels.generate_models import check_is_distribution, validate_probabilities

BATCH = 2
GLOBAL = torch.randn(BATCH, 1, 8)
MODALITIES = ["orth", "phon"]


def nested(*values):
    """One step per batch item, each a 1-D tensor."""
    return [[torch.tensor(values, dtype=torch.float)] for _ in range(BATCH)]


def simplex():
    return [[torch.softmax(torch.randn(5), dim=0)] for _ in range(BATCH)]


def tokens():
    return torch.zeros((BATCH, 3), dtype=torch.long)


def build(**kwargs):
    return GenerationOutput(global_encoding=GLOBAL, **kwargs)


def fields(modality, **over):
    """A valid pair of fields for one modality, with any of them replaced."""
    kwargs = {f"{modality}_probs": simplex(), f"{modality}_tokens": tokens()}
    kwargs.update({f"{modality}_{name}": value for name, value in over.items()})
    return kwargs


@pytest.mark.parametrize("modality", MODALITIES)
def test_one_modality_alone_is_valid(modality):
    build(**fields(modality))


def test_both_modalities_is_valid():
    build(**fields("orth"), **fields("phon"))


@pytest.mark.parametrize("modality", MODALITIES)
def test_probabilities_must_sum_to_one(modality):
    with pytest.raises(ValueError, match=f"{modality}_probs probabilities must sum to 1"):
        build(**fields(modality, probs=nested(0.5, 0.5, 0.5)))


@pytest.mark.parametrize("modality", MODALITIES)
def test_probabilities_must_stay_within_unit_range(modality):
    """A row can sum to one and still hold a value no probability takes."""
    with pytest.raises(ValueError, match="probabilities must be between 0 and 1"):
        build(**fields(modality, probs=nested(1.5, -0.5)))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_a_softmax_is_a_distribution_in_every_float_dtype(dtype):
    """Oracle: a softmax row sums to one up to the rounding of its dtype. A tolerance
    fixed at float32's refuses every half-precision row (issue #233)."""
    generator = torch.Generator().manual_seed(0)
    logits = (torch.randn(2000, 125, generator=generator, dtype=torch.float64) * 5).to(dtype)
    check_is_distribution(torch.softmax(logits, dim=-1), "probs")


def test_the_tolerance_is_the_dtypes_and_no_looser():
    """Rows that sum to 1.001: inside half precision's rounding, far outside float32's."""
    off = torch.tensor([[0.5, 0.501]])
    check_is_distribution(off.to(torch.float16), "probs")
    with pytest.raises(ValueError, match="must sum to 1"):
        check_is_distribution(off.to(torch.float32), "probs")
    with pytest.raises(ValueError, match="must sum to 1"):
        check_is_distribution(torch.tensor([[0.5, 0.6]], dtype=torch.float16), "probs")


@pytest.mark.parametrize("modality", MODALITIES)
def test_probabilities_must_be_a_list_of_lists(modality):
    """Only reachable by calling the validator directly: pydantic coerces a bare
    ``list[Tensor]`` into ``list[list[Tensor]]`` (a 1-D tensor is iterable) before the
    model validator runs, so through ``GenerationOutput`` the rank check fires instead.
    """
    with pytest.raises(ValueError, match="must be a list of lists of tensors"):
        validate_probabilities([torch.tensor([0.5])], f"{modality}_probs")


def test_absent_probabilities_are_valid():
    assert validate_probabilities(None, "orth_probs") is None


@pytest.mark.parametrize("modality", MODALITIES)
def test_a_structural_error_names_the_field_and_position(modality):
    probs = [[torch.zeros(2, 2)] for _ in range(BATCH)]
    with pytest.raises(ValueError, match=rf"{modality}_probs\[0\]\[0\] must be 1-dimensional"):
        build(**fields(modality, probs=probs))


def test_a_numeric_error_names_the_field():
    """Numeric checks run once over every row at once, so they name the field only.

    Per-tensor checking costs thousands of device syncs per ``generate()``; the position
    is worth less than that.
    """
    with pytest.raises(ValueError, match="orth_probs probabilities must sum to 1"):
        build(**fields("orth", probs=nested(0.1, 0.1)))


def test_at_least_one_modality_required():
    with pytest.raises(ValueError, match="At least one modality"):
        build()


@pytest.mark.parametrize("modality", MODALITIES)
@pytest.mark.parametrize("missing", ["probs", "tokens"])
def test_probabilities_and_tokens_must_appear_together(modality, missing):
    other = "phon" if modality == "orth" else "orth"
    with pytest.raises(ValueError, match="must either both be present or both be None"):
        build(**fields(modality, **{missing: None}), **fields(other))


@pytest.mark.parametrize("modality", MODALITIES)
def test_probabilities_batch_size_must_match_global_encoding(modality):
    one_row = [[torch.softmax(torch.randn(5), dim=0)]]
    with pytest.raises(ValueError, match=f"{modality}_probs batch size mismatch"):
        build(**fields(modality, probs=one_row))


@pytest.mark.parametrize("modality", MODALITIES)
def test_tokens_batch_size_must_match_global_encoding(modality):
    with pytest.raises(ValueError, match=f"{modality}_tokens batch size mismatch"):
        build(**fields(modality, tokens=torch.zeros((1, 3), dtype=torch.long)))


def test_global_encoding_must_be_three_dimensional():
    with pytest.raises(ValueError, match="global_encoding must be 3-dimensional"):
        GenerationOutput(global_encoding=torch.randn(BATCH, 8), **fields("orth"))


@pytest.mark.parametrize("modality", MODALITIES)
def test_tokens_must_be_integral(modality):
    with pytest.raises(ValueError, match=f"{modality}_tokens must have dtype torch.long"):
        build(**fields(modality, tokens=torch.zeros((BATCH, 3))))


@pytest.mark.parametrize("modality", MODALITIES)
def test_tokens_reject_negative_indices(modality):
    with pytest.raises(ValueError, match=f"{modality}_tokens cannot contain negative indices"):
        build(**fields(modality, tokens=torch.full((BATCH, 3), -1, dtype=torch.long)))


@pytest.mark.parametrize("modality", MODALITIES)
def test_tokens_must_be_two_dimensional(modality):
    with pytest.raises(ValueError, match=f"{modality}_tokens must be 2-dimensional"):
        build(**fields(modality, tokens=torch.zeros(BATCH, dtype=torch.long)))


def test_rows_of_unequal_length_are_a_validation_error():
    """Batching the numeric check must not let a shape mismatch escape as RuntimeError.

    The check runs once over every row stacked together rather than per tensor.
    ``torch.stack`` raises a bare ``RuntimeError`` on ragged input, which would bypass
    pydantic entirely, so the width is agreed in the structural walk instead.
    """
    with pytest.raises(ValueError, match="has length 3, expected 2"):
        validate_probabilities(
            [[torch.tensor([1.0, 0.0]), torch.tensor([0.5, 0.25, 0.25])]], "orth_probs"
        )


def test_rows_on_different_devices_are_a_validation_error():
    """Same reason: ``torch.stack`` would raise past the validator."""
    meta = torch.tensor([1.0, 0.0], device="meta")
    with pytest.raises(ValueError, match="is on device"):
        validate_probabilities([[torch.tensor([1.0, 0.0]), meta]], "orth_probs")
