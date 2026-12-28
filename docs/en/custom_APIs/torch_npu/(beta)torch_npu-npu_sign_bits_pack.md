# (beta) torch_npu.npu_sign_bits_pack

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

- Description: Packs a one-dimensional `torch.float16` or `torch.float32` tensor into `torch.uint8` based on the sign bit. Every 8 floating-point numbers are packed into 1 byte, with negative numbers encoded as 0 and zero or positive numbers encoded as 1, written in order from the least significant bit to the most significant bit.

- Equivalent computation logic: Map the sign of the input value to a binary bit, and pack every 8 bits into a uint8 element.

     You can use `sign_pack` as an equivalent replacement for `torch_npu.npu_sign_bits_pack`, as the calculation logic of both is the same.

     ```python
    import torch
    import numpy as np

    def sign_pack(in_data, size):
        sign_data = np.sign(in_data)
        sign_data = sign_data + 1
        bool_data = np.bool_(sign_data)
        pack_bit = np.packbits(bool_data, bitorder="little")
        return pack_bit.reshape(size, pack_bit.shape[0] // size)
    ```

## Prototype

```python
torch_npu.npu_sign_bits_pack(self, size) -> Tensor
```

## Parameters

- **`self`** (`Tensor`): Required. A one-dimensional tensor, supporting `torch.float16` and `torch.float32`.
- **`size`** (`int`): Required. A positive integer that specifies the length of the first dimension of the output tensor, must meet the divisibility requirements mentioned in the constraints.

## Return Values

`Tensor`

Packed `torch.uint8` tensor of shape `[size, L // size]`, where `L = (self.numel() + 7) // 8` is the number of bytes after packing.

## Constraints

`size` must be able to divide the length of the packed output (that is, the length of the packed output can be evenly divided by `size`). Let the number of packed bytes be `L = (self.numel() + 7) // 8`. `size` must divide `L`. When the last group has fewer than 8 elements, the remaining high bits of the last byte are padded with 0.

## Example

```python
>>> import torch, torch_npu
>>> a = torch.tensor([5,4,3,2,0,-1,-2, 4,3,2,1,0,-1,-2],dtype=torch.float32).npu()
>>> b = torch_npu.npu_sign_bits_pack(a, 2)
>>> print(b)
tensor([[159],
        [ 15]], device='npu:0', dtype=torch.uint8)
>>> c = torch_npu.npu_sign_bits_pack(a, 1)
>>> print(c)
tensor([[159, 15]], device='npu:0', dtype=torch.uint8)
```
