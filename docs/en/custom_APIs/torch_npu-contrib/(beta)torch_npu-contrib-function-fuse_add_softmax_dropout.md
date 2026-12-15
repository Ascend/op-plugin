# (beta) torch_npu.contrib.function.fuse_add_softmax_dropout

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

First multiplies the original attention scores by `1 / sqrt(attn_head_size)`, then adds the mask, computes softmax along the last dimension, and applies dropout.

For score tensors with shape `(N, C, H, W)`, the API uses fused operators when `H` is 128, 256, 384, or 512 and `N * C` is a multiple of 32. The fused path uses `p` during training and sets the dropout probability to 0 during inference. Other shapes use a step-wise computation path, with the dropout behavior determined by the passed `dropout` module.

## Prototype

```python
torch_npu.contrib.function.fuse_add_softmax_dropout(training, dropout, attn_mask, attn_scores, attn_head_size, p=0.5, dim=-1) -> Tensor
```

## Parameters

- **`training`** (`bool`): Required. Specifies whether to enable dropout in the fusion path.
- **`dropout`** (`nn.Module`): Required. Dropout layer used by the step-by-step computation path. Configure its probability and training or inference mode as needed.
- **`attn_mask`** (`Tensor`): Required. Mask added to the attention scores. You are advised to use the same shape, data type, and NPU device as `attn_scores`.
- **`attn_scores`** (`Tensor`): Required. Raw attention scores with shape `(N, C, H, W)`.
- **`attn_head_size`** (`float`): Required. Dimension of each attention head. The value must be positive and is used to calculate the scaling factor.
- **`p`** (`float`): Optional. Element dropout probability for the fusion path during training. The value is in the range `[0, 1]`. Default value: `0.5`.
- **`dim`** (`int`): Optional. Default value is `-1`. The current implementation always computes softmax along the last dimension.

## Return Values

`Tensor`

Returns the calculation result.

## Example

The example uses an attention mask and scores with shape `(96, 12, 30, 30)`. For this shape, the computation follows a step-by-step path in which the module passed in drops elements with a probability of 0.1.

```python
import torch
import torch_npu
from torch_npu.contrib.module import DropoutWithByteMask
from torch_npu.contrib.function import fuse_add_softmax_dropout
training = True
dropout = DropoutWithByteMask(0.1)
attn_mask = torch.rand(96, 12, 30, 30).half().npu()
attn_scores = torch.rand(96, 12, 30, 30).half().npu()
attn_head_size = 64
axis = -1
output = fuse_add_softmax_dropout(training, dropout, attn_mask, attn_scores, attn_head_size, p=0.1, dim=axis)
print(output.shape)
```

The sample output is as follows.

```text
torch.Size([96, 12, 30, 30])
```
