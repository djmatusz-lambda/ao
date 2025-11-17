# FP8 + Activation Checkpointing Memory Issue - Solution Summary

## Problem
When using FP8 training with full activation checkpointing, memory utilization increased instead of decreasing:
- No FP8, no checkpointing: 76.22% memory
- FP8 only: 74.25% memory  
- Checkpointing only: 16.1% memory
- **FP8 + Checkpointing: 29.70% memory** ← Problem!

## Root Cause
The FP8 autograd function (`matmul_with_hp_or_float8_args`) was saving high-precision tensors in its forward pass, even when activation checkpointing was enabled. This meant:
1. Activation checkpointing was recomputing activations (good)
2. But FP8 operations were still saving their internal high-precision tensors (bad)
3. Result: Double memory usage instead of memory savings

## Solution Approach
Instead of modifying the complex autograd function internals, we implemented a simple wrapper approach:

### 1. Added Configuration Parameter
```python
# In torchao/float8/config.py
@dataclass
class Float8LinearConfig:
    activation_checkpointing_enabled: bool = False  # New parameter
```

### 2. Created Checkpointing Wrapper
```python
# In torchao/float8/float8_linear_checkpoint.py
def fp8_linear_with_checkpointing(input_hp, weight_hp_t, linear_mm_config, config):
    if config.activation_checkpointing_enabled:
        def fp8_forward():
            return matmul_with_hp_or_float8_args.apply(
                input_hp, weight_hp_t, linear_mm_config, config
            )
        return checkpoint(fp8_forward, use_reentrant=False)
    else:
        return matmul_with_hp_or_float8_args.apply(
            input_hp, weight_hp_t, linear_mm_config, config
        )
```

### 3. Integrated with Float8Linear
```python
# In torchao/float8/float8_linear.py - Float8Linear.forward()
if self.config.activation_checkpointing_enabled:
    from torchao.float8.float8_linear_checkpoint import fp8_linear_with_checkpointing
    output = fp8_linear_with_checkpointing(
        input, self.weight.t(), self.linear_mm_config, self.config,
    )
else:
    output = matmul_with_hp_or_float8_args.apply(
        input, self.weight.t(), self.linear_mm_config, self.config,
    )
```

## How It Works
1. When `activation_checkpointing_enabled=True`, the wrapper applies PyTorch's `checkpoint()` to the entire FP8 operation
2. During forward pass: FP8 operation runs normally and saves tensors
3. During backward pass: PyTorch's checkpointing mechanism discards the saved tensors and recomputes the entire FP8 operation
4. This includes recomputing the FP8 conversions, which reduces memory usage

## Usage
```python
from torchao.float8.config import Float8LinearConfig
from torchao.float8.float8_linear_utils import convert_to_float8_training

# Enable FP8 with internal checkpointing
config = Float8LinearConfig(activation_checkpointing_enabled=True)
convert_to_float8_training(model, config=config)

# Model now automatically uses checkpointing for FP8 operations
output = model(input_tensor)
```

## Expected Results
With this fix, memory usage should follow the expected pattern:
- **FP8 + Checkpointing**: Should be closer to 16.1% (checkpointing-only level)
- The fix allows FP8 and checkpointing to work together instead of against each other

## Files Modified/Created
1. **Modified**: `torchao/float8/config.py` - Added `activation_checkpointing_enabled` parameter
2. **Modified**: `torchao/float8/float8_linear.py` - Updated `Float8Linear.forward()` to use wrapper
3. **Created**: `torchao/float8/float8_linear_checkpoint.py` - Checkpointing wrapper
4. **Created**: `torchao/float8/checkpoint_policy.py` - Enhanced checkpointing policies (optional)
5. **Created**: Test and documentation files

## Advantages of This Approach
1. **Simple**: Minimal changes to existing code
2. **Safe**: Doesn't modify complex autograd internals
3. **Compatible**: Works with existing checkpointing strategies
4. **Effective**: Applies checkpointing at the right granularity (per FP8 operation)
5. **Maintainable**: Easy to understand and debug

The fix is now ready for testing with your Llama3 8B model!