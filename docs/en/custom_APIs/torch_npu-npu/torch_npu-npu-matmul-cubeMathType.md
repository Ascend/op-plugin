# torch_npu.npu.matmul.cube_math_type

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id3 -->
<!-- npu="310p" id4 -->
- <term>Atlas inference products</term>: Supported
<!-- end id4 -->
<!-- npu="910" id5 -->
- <term>Atlas training products</term>: Supported
<!-- end id5 -->

## Function

Sets or query the Cube computation type of matmul class operators.

Setting different `CubeMathType` enumeration values switches the Cube computation type of matmul-class operators.

## Prototype

```python
torch_npu.npu.matmul.cube_math_type = CubeMathType
```

`CubeMathType` is an enumeration class, which can be imported and used to query and set through `torch_npu.npu.CubeMathType` or `from torch_npu.npu import CubeMathType`.

## Parameters

**CubeMathType**: Set the Cube calculation type, with the following optional values

| Enumeration Value                     | Value  | Description                              |
| --------------------------- | ---- | ---------------------------------- |
| CubeMathType.KEEP_DTYPE     | 0    | Retains the original data type without precision conversion.  |
| CubeMathType.ALLOW_FP32_DOWN_PRECISION | 1    | Allows `torch.float32` precision reduction.                    |
| CubeMathType.USE_FP16       | 2    | Enables `torch.float16` computation mode.                  |
| CubeMathType.USE_HF32       | 3    | Enables HF32 computation mode.                  |
| CubeMathType.USE_FP32_ADD | 4 | High-precision mode using FP32 addition |

Operators `aclnnAddmv`, `aclnnAddbmm`, `aclnnInplaceAddbmm`, `aclnnBatchMatMul`, `aclnnBatchMatMulWeightNz`, `aclnnGemm`, `aclnnAddmmWeightNz`, `aclnnMv`, `aclnnTransposeBatchMatMul`, and `aclnnTransposeBatchMatMulWeightNz` do not currently support `CubeMathType=4` and will fall back to `CubeMathType=0`.

## Return Values

Returns `None` when not set, and returns the `CubeMathType` enum type when set.

## Example

```python
# Read the current matrix multiplication computation mode, set the enum value, and print its integer representation.
import torch
import torch_npu
from torch_npu.npu import CubeMathType
print(torch_npu.npu.matmul.cube_math_type)
torch_npu.npu.matmul.cube_math_type = CubeMathType.USE_HF32
print(int(torch_npu.npu.matmul.cube_math_type))
torch_npu.npu.matmul.cube_math_type = CubeMathType.KEEP_DTYPE
print(int(torch_npu.npu.matmul.cube_math_type))
```

The following is an example output:

```text
None
3
0
```
