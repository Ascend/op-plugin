# (beta) torch_npu.npu_max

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

Calculates the maximum value along the dimension specified by `dim`, with semantics similar to `torch.max`. The implementation is optimized for NPU devices.

## Prototype

```python
torch_npu.npu_max(self, dim, keepdim=False) -> (Tensor, Tensor)
```

## Parameters

- **`self`** (`Tensor`): Required. The input tensor.
- **`dim`** (`int`): Required. Computes the maximum along this dimension. For an input with dimension `n` and `n > 0`, `dim` ranges from `[-n, n - 1]`, and negative indices count backward from the last dimension.
- **`keepdim`** (`bool`): Optional. Specifies whether to retain the dimension of the output tensor. Default value: `False`.

## Return Values

- **`values`** (`Tensor`): The maximum values in the input tensor.
- **`indices`** (`Tensor`): The indices of the maximum values in the input tensor.

## Example

```python
>>> # Compute the maximum value and the index of the maximum along axis 2 of the input.
>>> import torch
>>> import torch_npu
>>> input = torch.randn(2, 2, 2, 2, dtype = torch.float32).npu()
>>> print(input)
tensor([[[[-1.8135,  0.2078],
          [-0.6678,  0.7846]],

        [[ 0.6458, -0.0923],
          [-0.2124, -1.9112]]],

        [[[-0.5800, -0.4979], 
         [ 0.2580,  1.1335]],

          [[ 0.6669,  0.1876],
          [ 0.1160, -0.1061]]]], device='npu:0')
>>> values, indices = torch_npu.npu_max(input, 2)
>>> print(values)
tensor([[[-0.6678,  0.7846],
        [ 0.6458, -0.0923]],

        [[ 0.2580,  1.1335],
        [ 0.6669,  0.1876]]], device='npu:0')
>>> print(indices)
tensor([[[1, 1],
        [0, 0]],

        [[1, 1],
        [0, 0]]], device='npu:0', dtype=torch.int32)
```
