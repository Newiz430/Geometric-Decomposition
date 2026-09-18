from __future__ import annotations

from typing import Optional, Sequence

import torch


def normalize_difference_vectors(
    vectors: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    if vectors.numel() == 0:
        return vectors
    norms = torch.linalg.vector_norm(vectors, dim=-1, keepdim=True)
    return vectors / norms.clamp_min(eps)


def parse_normalized_layer_weights(
    raw_weights: Optional[Sequence[float] | str],
    num_layers: int,
) -> Optional[torch.Tensor]:
    if raw_weights is None:
        return None
    if isinstance(raw_weights, str):
        cleaned = raw_weights.strip()
        if not cleaned:
            return None
        if cleaned.startswith("[") and cleaned.endswith("]"):
            cleaned = cleaned[1:-1]
        weights = [float(part.strip()) for part in cleaned.split(",") if part.strip()]
    else:
        weights = [float(weight) for weight in raw_weights]

    if len(weights) != num_layers:
        raise ValueError(
            f"Expected {num_layers} layer weights, but received {len(weights)}."
        )
    weights_tensor = torch.tensor(weights, dtype=torch.float32)
    if ((weights_tensor < 0.0) | (weights_tensor > 1.0)).any():
        raise ValueError("Layer weights must be between 0 and 1.")
    weight_sum = weights_tensor.sum()
    if weight_sum.item() <= 0.0:
        raise ValueError("Layer weights must sum to a positive value.")
    return weights_tensor / weight_sum


def aggregate_layerwise_losses(
    layer_losses: Sequence[torch.Tensor],
    *,
    mode: str,
    layer_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if not layer_losses:
        raise ValueError("layer_losses must not be empty.")
    stacked = torch.stack(list(layer_losses))
    mode = mode.lower()
    if mode == "last":
        return stacked[-1]
    if mode == "all":
        return stacked.mean()
    if mode == "weighted":
        if layer_weights is None:
            raise ValueError("layer_weights are required when mode='weighted'.")
        weights = layer_weights.to(device=stacked.device, dtype=stacked.dtype)
        if weights.numel() != stacked.numel():
            raise ValueError(
                "Layer weight count must match the number of layer losses."
            )
        return (stacked * weights).sum()
    raise ValueError(f"Unsupported layer aggregation mode: {mode}")


def compute_chain_difference_loss(
    student_chain: torch.Tensor,
    teacher_chain: torch.Tensor,
    *,
    valid_mask: torch.Tensor,
    loss_fct,
    order: int,
    scheme: str = "forward",
    eps: float = 1e-6,
    student_endpoint: Optional[torch.Tensor] = None,
    teacher_endpoint: Optional[torch.Tensor] = None,
    include_endpoint: bool = True,
) -> tuple[torch.Tensor, int]:
    if order < 1:
        raise ValueError("order must be positive.")
    if student_chain.shape != teacher_chain.shape:
        raise ValueError("student_chain and teacher_chain must have the same shape.")
    if valid_mask.shape != student_chain.shape[:2]:
        raise ValueError("valid_mask must match the first two chain dimensions.")

    student_differences = []
    teacher_differences = []
    valid_count = 0

    for batch_idx in range(student_chain.size(0)):
        student_sample = student_chain[batch_idx][valid_mask[batch_idx]]
        teacher_sample = teacher_chain[batch_idx][valid_mask[batch_idx]]
        if include_endpoint:
            if student_endpoint is None or teacher_endpoint is None:
                raise ValueError(
                    "Endpoints are required when include_endpoint=True."
                )
            student_sample = torch.cat(
                [student_sample, student_endpoint[batch_idx].unsqueeze(0)],
                dim=0,
            )
            teacher_sample = torch.cat(
                [teacher_sample, teacher_endpoint[batch_idx].unsqueeze(0)],
                dim=0,
            )

        student_diff = _compute_difference(
            student_sample,
            order=order,
            scheme=scheme,
        )
        teacher_diff = _compute_difference(
            teacher_sample,
            order=order,
            scheme=scheme,
        )
        if student_diff.size(0) == 0:
            continue

        student_differences.append(
            normalize_difference_vectors(student_diff, eps=eps)
        )
        teacher_differences.append(
            normalize_difference_vectors(teacher_diff, eps=eps).detach()
        )
        valid_count += int(student_diff.size(0))

    if valid_count == 0:
        return student_chain.new_zeros(()), 0

    student_diff_tensor = torch.cat(student_differences, dim=0)
    teacher_diff_tensor = torch.cat(teacher_differences, dim=0)
    return loss_fct(student_diff_tensor, teacher_diff_tensor), valid_count


def _forward_difference(chain: torch.Tensor, order: int) -> torch.Tensor:
    difference = chain
    for _ in range(order):
        if difference.size(0) < 2:
            return difference.new_empty((0, difference.size(-1)))
        difference = difference[1:] - difference[:-1]
    return difference


def _central_difference(chain: torch.Tensor, order: int) -> torch.Tensor:
    if order == 1:
        if chain.size(0) < 3:
            return chain.new_empty((0, chain.size(-1)))
        return (chain[2:] - chain[:-2]) / 2.0
    if order == 2:
        if chain.size(0) < 3:
            return chain.new_empty((0, chain.size(-1)))
        return chain[2:] - (2.0 * chain[1:-1]) + chain[:-2]
    raise ValueError("Central difference currently supports only orders 1 and 2.")


def _compute_difference(
    chain: torch.Tensor,
    *,
    order: int,
    scheme: str,
) -> torch.Tensor:
    scheme = scheme.lower()
    if scheme == "forward":
        return _forward_difference(chain, order=order)
    if scheme == "central":
        return _central_difference(chain, order=order)
    raise ValueError(f"Unsupported KD chain difference scheme: {scheme}")
