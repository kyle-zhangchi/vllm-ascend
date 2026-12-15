# SPDX-License-Identifier: Apache-2.0
"""CPU tests for Qwen3 MoE routing arithmetic used by rollout."""

import pytest
import torch

from vllm_ascend.ops.fused_moe.training_alignment import (
    permute_router_probs,
    select_training_experts,
    weight_fc2_input,
)


def test_probability_permutation_uses_token_major_inverse_mapping():
    # Expert ids [[2, 0], [1, 2], [0, 1]] -> grouped slots [1, 4, 2, 5, 0, 3].
    probs = torch.tensor([[0.11, 0.89], [0.22, 0.78], [0.33, 0.67]])
    src_to_dst = torch.tensor([4, 0, 2, 5, 1, 3], dtype=torch.int32)
    actual = permute_router_probs(probs, src_to_dst)
    torch.testing.assert_close(actual[:, 0], probs.flatten()[[1, 4, 2, 5, 0, 3]], rtol=0, atol=0)


def test_rejects_incomplete_permutation():
    with pytest.raises(ValueError, match="complete"):
        permute_router_probs(torch.ones(3, 2), torch.arange(4))


def test_empty_probability_permutation():
    assert permute_router_probs(torch.empty(0, 8), torch.empty(0, dtype=torch.int32)).shape == (0, 1)


def test_fc2_weighting_preserves_fp32_probs_until_final_cast():
    x = torch.tensor([[1.25, -2.75], [0.3125, 4.5]], dtype=torch.bfloat16)
    p = torch.tensor([[0.1337], [0.8765]], dtype=torch.float32)
    torch.testing.assert_close(weight_fc2_input(x, p), (x.float() * p).bfloat16(), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_rejects_wrong_activation_precision(dtype):
    with pytest.raises(ValueError, match="BF16"):
        weight_fc2_input(torch.ones(2, 4, dtype=dtype), torch.ones(2, 1))


def test_router_selects_logits_before_softmax():
    logits = torch.tensor([[10.0, -2.0, 8.0, 9.0], [-3.0, 7.0, 8.0, -2.0]])
    p, ids = select_training_experts(logits, 2)
    selected = logits.gather(1, ids.long())
    torch.testing.assert_close(p, selected.softmax(-1), rtol=0, atol=0)
    torch.testing.assert_close(ids.sort(-1).values, torch.tensor([[0, 3], [1, 2]], dtype=torch.int32))
