#!/usr/bin/env python3

"""
Example showing how to use the FP8 + activation checkpointing fix.

This example demonstrates the proper way to combine FP8 training with
activation checkpointing to achieve memory reduction.
"""

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

# Import the FP8 utilities and the enhanced checkpointing policy
from torchao.float8.config import Float8LinearConfig
from torchao.float8.float8_linear_utils import convert_to_float8_training
from torchao.float8.checkpoint_policy import context_fn_with_linear


class LlamaLikeModel(nn.Module):
    """A simplified model similar to LLaMA architecture for demonstration"""
    
    def __init__(self, hidden_size=4096, num_layers=4):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                'attention': nn.Linear(hidden_size, hidden_size),
                'mlp': nn.Sequential(
                    nn.Linear(hidden_size, hidden_size * 4),
                    nn.ReLU(),
                    nn.Linear(hidden_size * 4, hidden_size),
                )
            })
            for _ in range(num_layers)
        ])
    
    def forward(self, x):
        for layer in self.layers:
            # Attention
            attn_out = layer['attention'](x)
            x = x + attn_out
            
            # MLP
            mlp_out = layer['mlp'](x)
            x = x + mlp_out
        
        return x


def train_with_fp8_and_checkpointing():
    """Example training function using FP8 + checkpointing"""
    
    print("Setting up FP8 training with activation checkpointing...")
    
    # Create model
    model = LlamaLikeModel(hidden_size=2048, num_layers=8)
    if torch.cuda.is_available():
        model = model.cuda()
    
    # Configure FP8 with checkpointing enabled
    fp8_config = Float8LinearConfig(
        activation_checkpointing_enabled=True,  # This is the key setting!
        # You can also configure other FP8 settings here
    )
    
    # Convert model to FP8
    convert_to_float8_training(model, config=fp8_config)
    print("✓ Model converted to FP8 training")
    
    # Create optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    
    # Training loop
    for step in range(5):  # Just a few steps for demonstration
        print(f"\nStep {step + 1}/5")
        
        # Create batch
        batch_size = 16
        seq_len = 512
        hidden_size = 2048
        
        x = torch.randn(batch_size, seq_len, hidden_size)
        if torch.cuda.is_available():
            x = x.cuda()
        
        x.requires_grad_(True)
        
        # Clear gradients
        optimizer.zero_grad()
        
        # Forward pass with checkpointing and enhanced policy
        print("  Forward pass with FP8 + checkpointing...")
        with context_fn_with_linear():  # Use enhanced checkpointing policy
            output = checkpoint(model, x, use_reentrant=False)
        
        # Compute loss
        loss = output.mean()
        print(f"  Loss: {loss.item():.4f}")
        
        # Backward pass
        print("  Backward pass...")
        loss.backward()
        
        # Update parameters
        optimizer.step()
        
        # Report memory usage if CUDA is available
        if torch.cuda.is_available():
            memory_mb = torch.cuda.memory_allocated() / 1024 / 1024
            print(f"  GPU Memory: {memory_mb:.1f} MB")
    
    print("\n✓ Training completed successfully!")


def compare_memory_usage():
    """Compare memory usage between different configurations"""
    
    if not torch.cuda.is_available():
        print("CUDA not available - skipping memory comparison")
        return
    
    print("Comparing memory usage across different configurations...")
    
    configs = [
        ("Baseline (no FP8, no checkpointing)", False, False, False),
        ("FP8 only", True, False, False),
        ("Checkpointing only", False, True, False),
        ("FP8 + Checkpointing (old behavior)", True, True, False),
        ("FP8 + Checkpointing (with fix)", True, True, True),
    ]
    
    results = {}
    
    for name, use_fp8, use_checkpoint, activation_checkpointing_enabled in configs:
        print(f"\nTesting: {name}")
        
        # Clear memory
        torch.cuda.empty_cache()
        
        # Create model
        model = LlamaLikeModel(hidden_size=1024, num_layers=4)
        model = model.cuda()
        
        # Configure FP8 if needed
        if use_fp8:
            fp8_config = Float8LinearConfig(
                activation_checkpointing_enabled=activation_checkpointing_enabled
            )
            convert_to_float8_training(model, config=fp8_config)
        
        # Create input
        x = torch.randn(8, 256, 1024).cuda()
        x.requires_grad_(True)
        
        # Forward pass
        if use_checkpoint:
            with context_fn_with_linear():
                output = checkpoint(model, x, use_reentrant=False)
        else:
            output = model(x)
        
        # Backward pass
        loss = output.mean()
        loss.backward()
        
        # Record memory usage
        memory_mb = torch.cuda.memory_allocated() / 1024 / 1024
        results[name] = memory_mb
        print(f"  Memory usage: {memory_mb:.1f} MB")
    
    # Print summary
    print("\n" + "="*60)
    print("MEMORY USAGE SUMMARY")
    print("="*60)
    
    baseline = results.get("Baseline (no FP8, no checkpointing)", 0)
    
    for name, memory in results.items():
        if baseline > 0:
            reduction = ((baseline - memory) / baseline) * 100
            print(f"{name:35}: {memory:6.1f} MB ({reduction:+5.1f}%)")
        else:
            print(f"{name:35}: {memory:6.1f} MB")
    
    # Check if fix is working
    old_behavior = results.get("FP8 + Checkpointing (old behavior)")
    new_behavior = results.get("FP8 + Checkpointing (with fix)")
    
    if old_behavior and new_behavior:
        if new_behavior < old_behavior:
            improvement = ((old_behavior - new_behavior) / old_behavior) * 100
            print(f"\n✓ Fix is working! Memory reduced by {improvement:.1f}%")
        else:
            print(f"\n⚠ Fix may not be fully effective. Check implementation.")


def main():
    """Main function"""
    
    print("FP8 + Activation Checkpointing Example")
    print("="*50)
    
    try:
        # Run the training example
        train_with_fp8_and_checkpointing()
        
        print("\n" + "="*50)
        
        # Compare memory usage
        compare_memory_usage()
        
    except Exception as e:
        print(f"Error: {e}")
        print("\nThis example requires:")
        print("1. PyTorch with CUDA support")
        print("2. TorchAO with FP8 support")
        print("3. The FP8 + checkpointing fix to be properly installed")


if __name__ == "__main__":
    main()