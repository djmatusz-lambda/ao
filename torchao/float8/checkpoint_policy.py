# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""
Enhanced checkpointing policy for FP8 training that properly handles
the interaction between activation checkpointing and FP8 operations.
"""

import functools
import torch
from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts


def create_fp8_checkpoint_policy():
    """
    Creates a checkpointing policy that saves operations needed for FP8 training.
    
    This policy saves:
    1. torch.ops.aten.max.default - needed for FP8 scaling computation
    2. FP8 conversion operations - needed to recompute high-precision tensors
    
    Returns:
        A context function that can be used with torch.utils.checkpoint.checkpoint
    """
    
    # Operations that must be saved for FP8 + checkpointing to work correctly
    ops_to_save = [
        torch.ops.aten.max.default,  # Used in tensor_to_amax for scaling
        # Add more operations here as needed for FP8 conversion
    ]
    
    def policy_fn(ctx, op, *args, **kwargs):
        if op in ops_to_save:
            return CheckpointPolicy.MUST_SAVE
        else:
            return CheckpointPolicy.PREFER_RECOMPUTE
    
    return functools.partial(create_selective_checkpoint_contexts, policy_fn)


def create_fp8_checkpoint_policy_with_linear():
    """
    Creates a checkpointing policy that saves operations needed for FP8 training,
    including linear operations that may contain FP8 conversions.
    
    This is a more aggressive policy that saves linear operations to ensure
    FP8 conversions are properly handled.
    
    Returns:
        A context function that can be used with torch.utils.checkpoint.checkpoint
    """
    
    # Operations that must be saved for FP8 + checkpointing to work correctly
    ops_to_save = [
        torch.ops.aten.max.default,  # Used in tensor_to_amax for scaling
        torch.ops.aten.mm.default,   # Matrix multiplication operations
        torch.ops.aten.addmm.default,  # Linear layer operations
        # Add the FP8 autograd function if it has a specific op
    ]
    
    def policy_fn(ctx, op, *args, **kwargs):
        if op in ops_to_save:
            return CheckpointPolicy.MUST_SAVE
        else:
            return CheckpointPolicy.PREFER_RECOMPUTE
    
    return functools.partial(create_selective_checkpoint_contexts, policy_fn)


# Backward compatibility - use the same name as the original
context_fn = create_fp8_checkpoint_policy()
context_fn_with_linear = create_fp8_checkpoint_policy_with_linear()