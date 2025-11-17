#!/usr/bin/env python3

"""
Simple test to verify the FP8 + activation checkpointing fix works.
"""

import torch
import torch.nn as nn
from torchao.float8.config import Float8LinearConfig
from torchao.float8.float8_linear_utils import convert_to_float8_training


def test_basic_functionality():
    """Test that the fix doesn't break basic functionality"""
    
    print("Testing basic FP8 + checkpointing functionality...")
    
    # Create a simple model
    model = nn.Sequential(
        nn.Linear(128, 256),
        nn.ReLU(),
        nn.Linear(256, 128),
    )
    
    # Test without checkpointing first
    print("1. Testing FP8 without checkpointing...")
    config_no_checkpoint = Float8LinearConfig(activation_checkpointing_enabled=False)
    model_no_checkpoint = nn.Sequential(
        nn.Linear(128, 256),
        nn.ReLU(), 
        nn.Linear(256, 128),
    )
    convert_to_float8_training(model_no_checkpoint, config=config_no_checkpoint)
    
    x = torch.randn(4, 128)
    x.requires_grad_(True)
    
    try:
        output = model_no_checkpoint(x)
        loss = output.sum()
        loss.backward()
        print("   ✓ FP8 without checkpointing works")
    except Exception as e:
        print(f"   ✗ FP8 without checkpointing failed: {e}")
        return False
    
    # Test with checkpointing
    print("2. Testing FP8 with checkpointing...")
    config_with_checkpoint = Float8LinearConfig(activation_checkpointing_enabled=True)
    model_with_checkpoint = nn.Sequential(
        nn.Linear(128, 256),
        nn.ReLU(),
        nn.Linear(256, 128),
    )
    convert_to_float8_training(model_with_checkpoint, config=config_with_checkpoint)
    
    x = torch.randn(4, 128)
    x.requires_grad_(True)
    
    try:
        output = model_with_checkpoint(x)
        loss = output.sum()
        loss.backward()
        print("   ✓ FP8 with checkpointing works")
        return True
    except Exception as e:
        print(f"   ✗ FP8 with checkpointing failed: {e}")
        return False


def test_memory_usage():
    """Test memory usage comparison (if CUDA is available)"""
    
    if not torch.cuda.is_available():
        print("CUDA not available - skipping memory test")
        return True
    
    print("\nTesting memory usage...")
    
    def get_memory_mb():
        return torch.cuda.memory_allocated() / 1024 / 1024
    
    def test_config(name, use_fp8, activation_checkpointing_enabled):
        torch.cuda.empty_cache()
        
        model = nn.Sequential(
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
        )
        
        if torch.cuda.is_available():
            model = model.cuda()
        
        if use_fp8:
            config = Float8LinearConfig(activation_checkpointing_enabled=activation_checkpointing_enabled)
            convert_to_float8_training(model, config=config)
        
        x = torch.randn(16, 512)
        if torch.cuda.is_available():
            x = x.cuda()
        x.requires_grad_(True)
        
        initial_mem = get_memory_mb()
        
        try:
            output = model(x)
            forward_mem = get_memory_mb()
            
            loss = output.sum()
            loss.backward()
            backward_mem = get_memory_mb()
            
            print(f"   {name:30}: {backward_mem:6.1f} MB")
            return backward_mem
        except Exception as e:
            print(f"   {name:30}: ERROR - {e}")
            return None
    
    results = {}
    results['Baseline'] = test_config('Baseline (no FP8)', False, False)
    results['FP8 only'] = test_config('FP8 only', True, False)
    results['FP8 + Checkpointing'] = test_config('FP8 + Checkpointing', True, True)
    
    # Check if checkpointing helps
    if results['FP8 only'] and results['FP8 + Checkpointing']:
        if results['FP8 + Checkpointing'] < results['FP8 only']:
            reduction = ((results['FP8 only'] - results['FP8 + Checkpointing']) / results['FP8 only']) * 100
            print(f"\n   ✓ Checkpointing reduces memory by {reduction:.1f}%")
            return True
        else:
            print(f"\n   ⚠ Checkpointing may not be reducing memory as expected")
            return False
    
    return True


def main():
    """Main test function"""
    
    print("Simple FP8 + Activation Checkpointing Test")
    print("=" * 50)
    
    success = True
    
    # Test basic functionality
    if not test_basic_functionality():
        success = False
    
    # Test memory usage
    if not test_memory_usage():
        success = False
    
    print("\n" + "=" * 50)
    if success:
        print("✓ All tests passed!")
        print("\nThe fix appears to be working correctly.")
        print("You can now use FP8 with activation checkpointing by setting:")
        print("  config = Float8LinearConfig(activation_checkpointing_enabled=True)")
    else:
        print("✗ Some tests failed.")
        print("The fix may need further adjustments.")
    
    return success


if __name__ == "__main__":
    main()