# (beta) torch_npu.npu_one_hot

> [!NOTICE]  
> This API has been deprecated. The underlying operator kernel implementation is no longer maintained, and performance, accuracy, and other indicators cannot be guaranteed. This API is not recommended.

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

Returns a one-hot tensor, where each element value v in the `input` is used as a class index: the output is filled with `on_value` at index v along the one_hot dimension (with depth `depth`), and `off_value` elsewhere. The input should be an integer index tensor, with elements recommended to be in the range $[0, depth)$. Elements that are out of range will have their corresponding output entirely filled with `off_value`.

## Prototype

```python
torch_npu.npu_one_hot(input, num_classes=-1, depth=1, on_value=1, off_value=0) -> Tensor
```

## Parameters

- **`input`** (`Tensor`): Required. Class index tensor; passing an integer type is recommended. The API converts it to `torch.int32` first. When the converted index is within `[0, depth)`, the corresponding position is filled with `on_value` and all other positions with `off_value`. When the index is out of range, the entire corresponding encoding is filled with `off_value`. A dimension of length `depth` is appended to the end of the output shape.
- **`num_classes`** (`int`): Encoding axis parameter, default value is `-1`, which means appending a dimension at the end of the input. You are advised to keep the default value when using the products listed on this page. The length of the encoding dimension is specified by `depth`.
- **`depth`** (`int`): the length of the one_hot encoding, the default value is `1`. If a different length is needed, please directly pass in the number of categories.
- **`on_value`** (`Scalar`): The value to fill at the position when the index i of the output one_hot dimension equals the value at the corresponding position of the input. The default value is `1`.
- **`off_value`** (`Scalar`): The value to fill at the position when the index i of the output one_hot dimension does not equal the corresponding value in the input, the default value is `0`.

## Example

Construct 4 integer category indices. `depth=5` adds a one-hot dimension of length 5 at the end.

```python
import torch
import torch_npu

indices = torch.tensor([4, 3, 2, 1], dtype=torch.int32, device="npu")
output = torch_npu.npu_one_hot(indices, depth=5)
print(output.shape)
```

Output:

```text
torch.Size([4, 5])
```
