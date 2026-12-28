# (beta) torch_npu.contrib.function.roll

## Supported Products

<!-- npu="A3" id1 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2 -->
<!-- npu="310p" id3 -->
- <term>Atlas inference products</term>: Supported
<!-- end id3 -->
<!-- npu="910" id4 -->
- <term>Atlas training products</term>: Supported
<!-- end id4 -->

## Function

Replaces the native `roll` operation in Swin Transformer with an NPU affinity implementation.

## Prototype

```python
torch_npu.contrib.function.roll(x, shifts, dims)
```

## Parameters

- **x** (`Tensor`): Required. 4D input tensor with shape `(N, H, W, C)`.
- **`shifts`** (`Tuple` of `ints`): Required. Two integers representing the circular shifts on the 1st and 2nd dimensions, respectively. Negative values roll in the opposite direction, and shifts exceeding the dimension size are taken modulo the dimension size.
- **`dims`** (`Tuple` of `ints`): Required. Pass `(1, 2)`. The current implementation is fixed to roll on the 1st and 2nd dimensions.

## Return Values

`Tensor`

The result after rolling.

## Constraints

`x` is a 4-dimensional tensor arranged as `(N, H, W, C)`. Both `shifts` and `dims` have a length of 2.

## Example

```python
# Move elements along the dimensions specified in the example. Elements moved out from the end return to the beginning of the corresponding dimension.
import torch, torch_npu
from torch_npu.contrib.function import roll
input1 = torch.randn(32, 56, 56, 16).npu()
shift_size = 3
shifted_x_npu = roll(input1, shifts=(-shift_size, -shift_size), dims=(1, 2))
print(shifted_x_npu.shape)
```

The following is an example output:

```text
torch.Size([32, 56, 56, 16])
```
