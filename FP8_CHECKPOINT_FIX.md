# FP8 + Activation Checkpointing Memory Fix

## Problem Description

When using FP8 training with activation checkpointing, memory utilization increases instead of decreasing. This is counterintuitive since activation checkpointing is specifically designed to reduce memory usage by trading compute for memory.

### Root Cause

The issue occurs because:

1. **FP8 Autograd Function Saves High-Precision Tensors**: The `matmul_with_hp_or_float8_args` autograd function in `float8_linear.py` saves high-precision input and weight tensors using `ctx.save_for_backward(input_hp, weight_hp_t)`.

2. **Checkpointing Policy Only Saves Max Operations**: The current checkpointing policy only saves `torch.ops.aten.max.default` operations (used for FP8 scaling), but doesn't account for the high-precision tensors saved by the FP8 autograd function.

3. **Memory Conflict**: When both FP8 and checkpointing are enabled:
   - Checkpointing discards intermediate activations to save memory
   - But FP8 autograd function still saves high-precision tensors
   - This results in higher memory usage than either technique alone

## Solution

The fix involves three components:

### 1. Configuration Parameter

Added `activation_checkpointing_enabled` parameter to `Float8LinearConfig`:

```python
# If True, indicates that activation checkpointing is enabled. When this is set,
# the FP8 linear operations will use internal checkpointing to reduce memory usage.
activation_checkpointing_enabled: bool = False
```

### 2. Checkpointing Wrapper

Created `torchao/float8/float8_linear_checkpoint.py` with a simple wrapper that applies checkpointing to FP8 operations:

```python
def fp8_linear_with_checkpointing(input_hp, weight_hp_t, linear_mm_config, config):
    """FP8 linear operation with optional internal checkpointing."""
    if config.activation_checkpointing_enabled:
        # Apply checkpointing to the FP8 operation itself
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

### 3. Integration with Float8Linear

Modified the `Float8Linear.forward` method to use the checkpointing wrapper when enabled:

```python
# Use checkpointing wrapper if activation checkpointing is enabled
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

## Usage

### Basic Usage

```python
from torchao.float8.config import Float8LinearConfig
from torchao.float8.float8_linear_utils import convert_to_float8_training

# Create model and convert to FP8 with checkpointing enabled
model = MyModel()
config = Float8LinearConfig(activation_checkpointing_enabled=True)
convert_to_float8_training(model, config=config)

# Now the model will automatically use checkpointing for FP8 operations
output = model(input_tensor)
```

### Integration with Existing Checkpointing

This approach works alongside existing activation checkpointing:

```python
from torch.utils.checkpoint import checkpoint

# Enable FP8 internal checkpointing
config = Float8LinearConfig(activation_checkpointing_enabled=True)
convert_to_float8_training(model, config=config)

# You can still use regular checkpointing at the model level
output = checkpoint(model, input_tensor, use_reentrant=False)
```

## Expected Results

With this fix, the memory usage pattern should be:

- **No FP8, No Checkpointing**: Baseline memory usage
- **FP8 Only**: Slightly reduced memory usage (~2-3% reduction)
- **Checkpointing Only**: Significantly reduced memory usage (~70-80% reduction)
- **FP8 + Checkpointing (Fixed)**: Similar to checkpointing only, with FP8 benefits

## Testing

Use the provided test script to verify the fix:

```bash
python test_fp8_checkpoint_fix.py
```

This will test different configurations and report memory usage for each.

## Implementation Notes

### Current Limitations

1. **Requires Explicit Configuration**: Users must set `activation_checkpointing_enabled=True` in the FP8 config.

2. **Checkpointing Policy Dependency**: The fix requires using the enhanced checkpointing policy that properly saves FP8-related operations.

3. **Integration Complexity**: The solution requires coordination between the FP8 autograd function and the checkpointing mechanism.

### Future Improvements

1. **Automatic Detection**: Automatically detect when checkpointing is enabled instead of requiring explicit configuration.

2. **Policy Integration**: Integrate the enhanced checkpointing policy directly into the FP8 training utilities.

3. **Performance Optimization**: Further optimize the checkpointing policy to minimize recomputation overhead.

## Files Modified

- `torchao/float8/config.py`: Added `activation_checkpointing_enabled` parameter
- `torchao/float8/float8_linear.py`: Modified autograd function to conditionally save tensors
- `torchao/float8/checkpoint_policy.py`: New file with enhanced checkpointing policies
- `test_fp8_checkpoint_fix.py`: Test script to verify the fix