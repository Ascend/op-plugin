# (beta) torch_npu.npu_pad

> [!NOTICE]  
> This API is planned for deprecation. The underlying operator implementation is no longer maintained, and performance, accuracy, and other indicators cannot be guaranteed. You are advised to use torch.nn.functional.pad.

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

Fills the tensor.

## Prototype

```python
torch_npu.npu_pad(input, paddings) -> Tensor
```

## Parameters

- **`input`** (`Tensor`): input tensor.
- **`paddings`** (`List[int]`): A list of integers, giving the amount of padding on the front and back of each dimension starting from the 0th dimension in order. For example, for a 2D input, the list order is `[top, bottom, left, right]`.

## Example

Pad the input of shape (1, 4) with one row or column of zeros on each side to get a tensor of shape (3, 6).

```python
import torch
import torch_npu
input = torch.tensor([[20, 20, 10, 10]], dtype=torch.float16).to("npu")
paddings = [1, 1, 1, 1]
output = torch_npu.npu_pad(input, paddings)
print(output)
```

Output of one run:

```text
tensor([[ 0.,  0.,  0.,  0.,  0.,  0.],
        [ 0., 20., 20., 10., 10.,  0.],
        [ 0.,  0.,  0.,  0.,  0.,  0.]], device='npu:0', dtype=torch.float16)
```
