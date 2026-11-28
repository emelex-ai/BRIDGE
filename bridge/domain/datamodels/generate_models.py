from typing import Annotated

import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator


def validate_global_encoding(v: torch.Tensor) -> torch.Tensor:
    if not isinstance(v, torch.Tensor):
        raise ValueError("global_encoding must be a torch.Tensor")
    if v.dim() != 3:
        raise ValueError("global_encoding must be 3-dimensional (batch × embedding × model)")
    if v.size(1) <= 0:
        raise ValueError("embedding dimension must be positive")
    if v.size(2) <= 0:
        raise ValueError("model dimension must be positive")
    return v


def validate_probabilities(
    v: list[list[torch.Tensor]] | None, name: str
) -> list[list[torch.Tensor]] | None:
    """Validate a ``list[list[Tensor]]`` holding one distribution per row, per step.

    The structural walk is plain Python and costs nothing. The numeric check runs **once**
    over every distribution stacked together rather than per tensor: at batch x steps the
    per-tensor form is thousands of whole-tensor reductions, each a device sync, and it
    dominated ``generate()`` on CUDA. The trade is that a numeric failure names the field
    rather than the offending ``[batch][step]``.
    """
    if v is None:
        return None

    if not isinstance(v, list) or not all(isinstance(x, list) for x in v):
        raise ValueError(f"{name} must be a list of lists of tensors")

    stackable: tuple[int, torch.device] | None = None
    for batch_idx, sequence in enumerate(v):
        for step_idx, tensor in enumerate(sequence):
            label = f"{name}[{batch_idx}][{step_idx}]"
            if not isinstance(tensor, torch.Tensor):
                raise ValueError(f"{label} must be a tensor")
            if tensor.dim() != 1:
                raise ValueError(f"{label} must be 1-dimensional")
            # Width and device are tensor metadata, so agreeing on them here is free, and
            # it keeps a mismatch inside pydantic. The stack below would otherwise raise a
            # bare RuntimeError straight past the validator.
            if stackable is None:
                stackable = (tensor.shape[0], tensor.device)
            elif tensor.shape[0] != stackable[0]:
                raise ValueError(f"{label} has length {tensor.shape[0]}, expected {stackable[0]}")
            elif tensor.device != stackable[1]:
                raise ValueError(f"{label} is on device {tensor.device}, expected {stackable[1]}")

    if stackable is not None:
        check_is_distribution(torch.stack([tensor for sequence in v for tensor in sequence]), name)

    return v


def check_is_distribution(rows: torch.Tensor, name: str) -> None:
    sums = rows.sum(-1)
    # Scaled to the dtype: a fixed float32 tolerance refuses every half-precision model.
    # A softmax row sums to within 7 epsilons of 1 in float16, bfloat16, float32 and
    # float64, on CPU and CUDA (docs/decisions/0019).
    atol = 64 * torch.finfo(rows.dtype).eps
    if not torch.allclose(sums, torch.ones_like(sums), rtol=0, atol=atol):
        raise ValueError(f"{name} probabilities must sum to 1")
    if torch.any(rows < 0) or torch.any(rows > 1):
        raise ValueError(f"{name} probabilities must be between 0 and 1")


def validate_tokens(v: torch.Tensor | None, name: str) -> torch.Tensor | None:
    if v is None:
        return None

    if not isinstance(v, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor")
    if v.dim() != 2:
        raise ValueError(f"{name} must be 2-dimensional (batch × sequence)")
    if v.dtype not in [torch.long, torch.int]:
        raise ValueError(f"{name} must have dtype torch.long or torch.int")
    if torch.any(v < 0):
        raise ValueError(f"{name} cannot contain negative indices")

    return v


class GenerationOutput(BaseModel):
    """What ``Model.generate`` returns, on every pathway.

    The fields of a modality the pathway does not write are ``None``. The nested lists
    are indexed ``[row][step]`` and are ragged: rows finish at different lengths. Both
    modalities have the same form, and both include the start the decoder was given.

    Attributes:
        global_encoding: ``(batch, d_embedding, d_model)``, the global memory the
            decoders read.
        orth_probs: one distribution over the orthographic vocabulary per step.
        orth_tokens: ``(batch, sequence)`` character ids.
        phon_probs: one distribution over the rows of the phoneme table per step.
        phon_tokens: ``(batch, sequence)`` phoneme row ids.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    global_encoding: Annotated[torch.Tensor, Field(validate_default=True)]
    orth_probs: list[list[torch.Tensor]] | None = None
    orth_tokens: torch.Tensor | None = None
    phon_probs: list[list[torch.Tensor]] | None = None
    phon_tokens: torch.Tensor | None = None

    @model_validator(mode="after")
    def validate_structure(self) -> "GenerationOutput":
        validate_global_encoding(self.global_encoding)
        batch_size = self.global_encoding.size(0)
        devices = {self.global_encoding.device}

        for modality, probs, tokens in (
            ("orth", self.orth_probs, self.orth_tokens),
            ("phon", self.phon_probs, self.phon_tokens),
        ):
            validate_tokens(tokens, f"{modality}_tokens")
            validate_probabilities(probs, f"{modality}_probs")
            if (probs is None) != (tokens is None):
                raise ValueError(
                    f"{modality}_probs and {modality}_tokens must either both be present or "
                    "both be None"
                )
            if probs is None or tokens is None:
                continue
            if len(probs) != batch_size:
                raise ValueError(f"{modality}_probs batch size mismatch")
            if tokens.size(0) != batch_size:
                raise ValueError(f"{modality}_tokens batch size mismatch")
            devices.add(tokens.device)
            devices.update(step.device for row in probs for step in row)

        if self.orth_tokens is None and self.phon_tokens is None:
            raise ValueError("At least one modality (orthographic or phonological) must be present")
        if len(devices) > 1:
            raise ValueError("All tensors must be on the same device")

        return self
