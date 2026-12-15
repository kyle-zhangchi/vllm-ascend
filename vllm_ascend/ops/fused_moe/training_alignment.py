# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026. All rights reserved.
"""Opt-in Qwen3 MoE/Megatron MXFP8 forward arithmetic.

This does not promise bitwise whole-model equivalence: attention, TP reductions,
and expert-output summation can still differ between the two engines.
"""

import torch


def permute_router_probs(probs: torch.Tensor, src_to_dst: torch.Tensor) -> torch.Tensor:
    """Match InitRoutingV2's default row_idx_type=0, full expert range.

    src_to_dst maps flattened [token, topk-slot] indices to dispatched rows.
    No expert filtering/drop/padding is supported on this path.
    """
    flat = probs.float().reshape(-1)
    if src_to_dst.numel() != flat.numel():
        raise ValueError("Training alignment requires a complete token-expert permutation.")
    return torch.empty_like(flat).scatter_(0, src_to_dst.long(), flat).unsqueeze(-1)


def weight_fc2_input(activation: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
    """MindSpeed weighted_swiglu's multiplication and BF16 rounding boundary."""
    if activation.dtype != torch.bfloat16 or probs.dtype != torch.float32:
        raise ValueError("Training alignment requires BF16 SwiGLU output and FP32 routing probabilities.")
    if probs.shape != (activation.shape[0], 1):
        raise ValueError("Routing probabilities must match the dispatched activation rows.")
    # The live MindSpeed expert rounds the routing probability before the multiply.
    return activation * probs.to(activation.dtype)


def select_training_experts(logits: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Qwen3 bridge's pre_softmax=False path, matching old-logprob no-grad forward."""
    values, indices = torch.topk(logits.float(), k=top_k, dim=-1, sorted=False)
    return torch.softmax(values, dim=-1, dtype=torch.float32), indices.to(torch.int32)
