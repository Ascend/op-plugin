# (beta) torch\_npu.npu\_sign\_bits\_unpack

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

- Description: Unpacks `torch.uint8` input from least significant bit to most significant bit, decoding each byte into 8 floating-point numbers, where 0 decodes to -1.0 and 1 decodes to 1.0. The output type is specified by `dtype` and supports `torch.float16` and `torch.float32`.

- Equivalent computation logic:

     `sign_unpack` can be used as an equivalent replacement for `torch_npu.npu_sign_bits_unpack`. The computational logic of the two is the same.

     ```python
    import torch
    import numpy as np

    def sign_unpack(in_data, size, dtype):
        unpack_data = np.unpackbits(in_data, bitorder="little")
        unpack_data = unpack_data.astype(dtype)
        unpack_data = (unpack_data - 0.5) * 2.0
        return unpack_data.reshape(size, unpack_data.shape[0] // size)
    ```

## Prototype

```python
torch_npu.npu_sign_bits_unpack(x, size, dtype) -> Tensor
```

## Parameters

- **`x`** (`Tensor`): Required. 1D `torch.uint8` tensor.
- **`size`** (`int`): Required. Specifies the length of the first dimension of the output. `size` is a positive integer and must divide the number of unpacked elements `8 * input.numel()`. For example, for an input with 2 elements, `size=4` may be passed, and the output shape is `(4, 4)`.
- **`dtype`** (`torch.dtype`): Required. When the value is `torch.float16`, the output type is set to `torch.float16`. When the value is `torch.float32`, the output type is set to `torch.float32`.

## Return Values

`Tensor`

The tensor after unpacking.

## Constraints

The unpacked output size of `x` in `torch.uint8` should be divisible by `size`. The unpacked output size of `x` in `torch.uint8` is (size of x) \* 8.

## Example

The example expands the sign bit in a uint8 tensor, then rearranges the output according to the size and converts it to the selected floating-point type.

```python
>>> import torch, torch_npu
>>> a = torch.tensor([159, 15], dtype=torch.uint8).npu()
>>> b = torch_npu.npu_sign_bits_unpack(a, 2, torch.float32)
>>> print(b)
tensor([[ 1.,  1.,  1.,  1.,  1., -1., -1.,  1.],
        [ 1.,  1.,  1.,  1., -1., -1., -1., -1.]], device='npu:0')
>>> c = torch_npu.npu_sign_bits_unpack(a, 1, torch.float32)
>>> print(c)
tensor([[ 1.,  1.,  1.,  1.,  1., -1., -1.,  1.,  1.,  1.,  1.,  1., -1., -1., -1., -1.]], device='npu:0')
```
