# (beta) torch_npu.utils.FlopsCounter

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2 -->

## Function

Counts floating-point operations (FLOPs) for Cube-class operators such as MM, BMM, AllgatherMM, ReduceScatterMM, and FA, and records the operation counts with and without recomputation separately. This class uses the singleton pattern.

## Definition File

`torch_npu/utils/flops_count.py`

## Prototype

```python
torch_npu.utils.FlopsCounter()
```

## Parameters

The constructor has no parameters. The following states are maintained by member functions.

- Switch flag (`isEnabled_`, `bool`): Initial value is `False`.
- Pause flag (`isPaused_`, `bool`): Initial value is `False`.
- FLOPs including recomputation (`traversedCount`, `int64_t`): By default, FLOPs including recomputation are not counted, and the value is `0`. FLOPs including recomputation are generally used to calculate hardware FLOPs utilization (HFU).
- FLOPs excluding recomputation (`recordedCount`, `int64_t`): By default, FLOPs excluding recomputation are not counted, and the value is `0`. FLOPs excluding recomputation are generally used to calculate model FLOPs utilization (MFU).

The state of the parameters when first created (initialized), or after modifying the parameters through member functions, is as shown in [Figure 1](#fig1515653134316).

**Figure 1** Parameter Status<a name="fig1515653134316"></a>
![Parameter status diagram: After initialization, both the switch flag and the pause flag are False, and the FLOPs counts with and without recomputation are both 0](../../figures/parameter_states.png "Parameter states")

## Member Functions

- **`torch_npu.utils.FlopsCounter.start()`**

    Starts FLOPs tracking by setting `isEnabled_` to `True`. Counts FLOPs with and without recomputation.

- **`torch_npu.utils.FlopsCounter.stop()`**

    Stops FLOPs tracking by setting `isEnabled_` and `isPaused_` to `False`. FLOPs with recomputation (`traversedCount`) and FLOPs without recomputation (`recordedCount`) are not counted and are reset to `0`.

- **`torch_npu.utils.FlopsCounter.pause()`**

    Pauses tracking of FLOPs without recomputation by setting `isPaused_` to `True`. FLOPs without recomputation (`recordedCount`) are not counted.

- **`torch_npu.utils.FlopsCounter.resume()`**

    Resumes tracking of FLOPs without recomputation by setting `isPaused_` to `False`. FLOPs without recomputation (`recordedCount`) are counted when `isPaused_` is `False` and `isEnabled_` is `True`.

- **`torch_npu.utils.FlopsCounter.get_flops()`**

    Obtains the tracking results as a list containing FLOPs without recomputation (`recordedCount`) and FLOPs with recomputation (`traversedCount`). For example, in `[100, 200]`, `100` represents FLOPs without recomputation and `200` represents FLOPs with recomputation.

## Example

```python
import torch
import torch_npu

def matmul():
    x = torch.randn(3, 4).npu()
    y = torch.randn(4, 3).npu()
    torch.matmul(x,y)

FlopsCounter = torch_npu.utils.FlopsCounter()

# 1. Start statistics after enabling statistics
FlopsCounter.start()
matmul() # operator computation
print(f"FlopsCounter.start():{FlopsCounter.get_flops()}") # Print the statistical results, including Flops with and without redundant calculations accumulated

# 2. Pause Flops statistics after excluding recomputation
FlopsCounter.pause()
matmul() # Here considered a recomputation operation
print(f"FlopsCounter.pause():{FlopsCounter.get_flops()}") # Only accumulates Flops from recomputation

# 3. After restoring Flops, perform statistics excluding recomputation
FlopsCounter.resume()
matmul()
print(f"FlopsCounter.resume():{FlopsCounter.get_flops()}") # Both redundant-computation-included Flops and redundant-computation-excluded Flops are accumulated

# 4. Turn off Flops statistics
FlopsCounter.stop()
matmul()
print(f"FlopsCounter.stop():{FlopsCounter.get_flops()}") # Reset Flops including redundant computation and Flops excluding redundant computation to zero, and neither accumulates
```
