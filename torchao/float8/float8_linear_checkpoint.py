# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""
Simple wrapper for FP8 operations that works with activation checkpointing.

This module provides a simple approach to reduce memory usage when combining
FP8 training with activation checkpointing by using a more aggressive
checkpointing policy.
"""

import torch
from torch.utils.checkpoint import checkpoint
from torchao.float8.float8_linear import matmul_with_hp_or_float8_args
from torchao.float8.config import Float8LinearConfig
from torchao.float8.inference import LinearMMConfig


def fp8_linear_with_checkpointing(
    input_hp: torch.Tensor,
    weight_hp_t: torch.Tensor,
    linear_mm_config: LinearMMConfig,
    config: Float8LinearConfig,
):
    """
    FP8 linear operation with optional internal checkpointing.
    
    When activation_checkpointing_enabled is True in the config, this function
    applies checkpointing to the FP8 linear operation itself, which can help
    reduce memory usage by recomputing the FP8 conversions during backward pass.
    
    Args:
        input_hp: High-precision input tensor
        weight_hp_t: High-precision weight tensor (transposed)
        linear_mm_config: Linear matrix multiplication configuration
        config: FP8 linear configuration
    
    Returns:
        Output tensor from FP8 linear operation
    """
    if config.activation_checkpointing_enabled:
        # Apply checkpointing to the FP8 operation itself
        # This will recompute the FP8 conversions during backward pass
        def fp8_forward():
            return matmul_with_hp_or_float8_args.apply(
                input_hp, weight_hp_t, linear_mm_config, config
            )
        
        return checkpoint(fp8_forward, use_reentrant=False)
    else:
        # Normal case - no checkpointing
        return matmul_with_hp_or_float8_args.apply(
            input_hp, weight_hp_t, linear_mm_config, config
        )