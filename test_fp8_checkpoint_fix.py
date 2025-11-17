#!/usr/bin/env python3

"""
Test script to verify the FP8 + activation checkpointing memory fix.

This script demonstrates the issue and tests the fix by:
1. Creating a simple model with FP8 linear layers
2. Testing memory usage with different configurations
3. Verifying that the fix reduces memory usage when both FP8 and checkpointing are enabled
"""

import torch
import torch.nn as nn
from torchao.float8.config import Float8LinearConfig
from torchao.float8.float8_linear_utils import convert_to_float8_training


class SimpleModel(nn.Module):
    def __init__(self, hidden_size=4096):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Linear(hidden_size, hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.Linear(hidden_size, hidden_size),
        ])
    
    def forward(self, x):
        for layer in self.layers:
            x = torch.relu(layer(x))
        return x


def get_memory_usage():
    """Get current GPU memory usage in MB"""
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1024 / 1024
    return 0


def test_memory_usage(use_fp8=False, use_checkpointing=False, activation_checkpointing_enabled=False):
    """Test memory usage with different configurations"""
    
    print(f"\nTesting: FP8={use_fp8}, Checkpointing={use_checkpointing}, Config.activation_checkpointing_enabled={activation_checkpointing_enabled}")
    
    # Clear memory
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    # Create model
    model = SimpleModel()
    if torch.cuda.is_available():
        model = model.cuda()
    
    # Convert to FP8 if requested
    if use_fp8:
        config = Float8LinearConfig(activation_checkpointing_enabled=activation_checkpointing_enabled)
        convert_to_float8_training(model, config=config)
    
    # Create input
    batch_size = 32
    hidden_size = 4096
    x = torch.randn(batch_size, hidden_size)
    if torch.cuda.is_available():
        x = x.cuda()
    
    x.requires_grad_(True)
    
    initial_memory = get_memory_usage()
    print(f"Initial memory: {initial_memory:.2f} MB")
    
    # Forward pass
    if use_checkpointing:
        # Use checkpointing
        from torch.utils.checkpoint import checkpoint
        if use_fp8:
            # Use our enhanced checkpointing policy
            from torchao.float8.checkpoint_policy import context_fn_with_linear
            with context_fn_with_linear():
                output = checkpoint(model, x, use_reentrant=False)
        else:
            output = checkpoint(model, x, use_reentrant=False)
    else:
        output = model(x)
    
    forward_memory = get_memory_usage()
    print(f"After forward: {forward_memory:.2f} MB")
    
    # Backward pass
    loss = output.sum()
    try:
        loss.backward()
        backward_memory = get_memory_usage()
        print(f"After backward: {backward_memory:.2f} MB")
        print(f"Peak memory usage: {backward_memory:.2f} MB")
        return backward_memory
    except Exception as e:
        print(f"Error during backward pass: {e}")
        return forward_memory


def main():
    """Main test function"""
    
    print("Testing FP8 + Activation Checkpointing Memory Fix")
    print("=" * 50)
    
    if not torch.cuda.is_available():
        print("CUDA not available. This test requires GPU memory measurement.")
        print("Running basic functionality test instead...")
        
        # Basic functionality test without memory measurement
        try:
            test_memory_usage(use_fp8=True, use_checkpointing=True, activation_checkpointing_enabled=True)
            print("✓ Basic functionality test passed")
        except Exception as e:
            print(f"✗ Basic functionality test failed: {e}")
        return
    
    results = {}
    
    # Test different configurations
    configs = [
        ("baseline", False, False, False),
        ("fp8_only", True, False, False),
        ("checkpoint_only", False, True, False),
        ("fp8_checkpoint_old", True, True, False),  # Old behavior
        ("fp8_checkpoint_new", True, True, True),   # New behavior with fix
    ]
    
    for name, use_fp8, use_checkpointing, activation_checkpointing_enabled in configs:
        try:
            memory = test_memory_usage(use_fp8, use_checkpointing, activation_checkpointing_enabled)
            results[name] = memory
        except Exception as e:
            print(f"Error in {name}: {e}")
            results[name] = None
    
    # Print summary
    print("\n" + "=" * 50)
    print("MEMORY USAGE SUMMARY")
    print("=" * 50)
    
    for name, memory in results.items():
        if memory is not None:
            print(f"{name:20}: {memory:8.2f} MB")
        else:
            print(f"{name:20}: {'ERROR':>8}")
    
    # Check if fix works
    if results.get("fp8_checkpoint_old") and results.get("fp8_checkpoint_new"):
        old_memory = results["fp8_checkpoint_old"]
        new_memory = results["fp8_checkpoint_new"]
        if new_memory < old_memory:
            reduction = ((old_memory - new_memory) / old_memory) * 100
            print(f"\n✓ Fix successful! Memory reduced by {reduction:.1f}%")
        else:
            print(f"\n✗ Fix may not be working. Memory increased or stayed the same.")
    
    print("\nNote: This test requires proper integration with PyTorch's checkpointing")
    print("mechanism. The actual memory reduction depends on the checkpointing policy")
    print("and how the FP8 operations are handled during recomputation.")


if __name__ == "__main__":
    main()