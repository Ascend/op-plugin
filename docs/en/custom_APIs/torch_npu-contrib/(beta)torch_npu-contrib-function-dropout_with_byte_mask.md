# (beta) torch_npu.contrib.function.dropout_with_byte_mask

> [!NOTICE]
> This API is planned for deprecation. The underlying operator kernel implementation is no longer maintained, and performance, accuracy, and other indicators cannot be guaranteed. This API is not recommended.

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

Applies an NPU-compatible `dropout_with_byte_mask` operation. This function is supported exclusively on NPU devices. It generates a stateless random `torch.uint8` mask and performs dropout based on that mask.

## Prototype

```python
torch_npu.contrib.function.dropout_with_byte_mask(input1, p=0.5, training=True, inplace=False)
```

## Parameters

- **`input1`** (`Tensor`): Required. Input tensor.
- **`p`** (`float`): Optional. Dropout probability, with a value range of [0,1], the default value is `0.5`.
- **`training`** (`bool`): Optional. Specifies whether to enable dropout. Enabled when set to `True`, disabled when set to `False`. Default value: `True`.
- **`inplace`** (`bool`): Optional. The default value is `False`. Only False is supported; passing `True` will raise a `ValueError`.

## Constraints

Performance improvement only in 32-core device scenarios.

## Usage Example

The example inputs are placed into the NPU and use `2` (`ACL_FORMAT_ND`) to specify the ND data layout. In training mode, `p=0.2` indicates that each element has a 20% chance of being set to zero.

```python
import torch, torch_npu
from torch_npu.contrib.function import npu_functional as F
input = torch.randn(4,4).npu()
input = torch_npu.npu_format_cast(input, 2)
output = F.dropout_with_byte_mask(input, p=0.2, training=True)
print(output)
```

The output maintains a `(4, 4)` shape. The elements actually set to zero are determined by a random mask.
