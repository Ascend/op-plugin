# torch_npu.matmul_checksum

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2 -->
<!-- npu="910" id3 -->
- <term>Atlas training products</term>: Supported
<!-- end id3 -->

## Function

Provides an AI Core hardware fault detection API based on the native `torch.matmul` and tensor.matmul APIs. Internally, it performs a matrix computation result verification process, compares the verification error with the verification threshold of real-time computations, and determines whether the verification error exceeds the threshold. If it does, an AI Core error is considered to have occurred.

## Prototype

```python
torch_npu.matmul_checksum(a, b, c) -> Tensor
```

## Parameters

- **`a`** (`Tensor`): Required. The left `input` of the original matrix multiplication. In 2D matrix multiplication, the shape is `(M, K)`.
- **`b`** (`Tensor`): Required. The right input of the original matrix multiplication. In 2D matrix multiplication, the shape is `(K, N)`.
- **`c`** (`Tensor`): Required. The result to be verified, which has been calculated previously using `a` and `b`. If an anomaly is found in the pure PyTorch verification path, `c` may be recalculated and written. In two-dimensional matrix multiplication, its shape is `(M, N)`.

`a`, `b`, and `c` are all NPU tensors, and the data type can be `torch.bfloat16` or `torch.float32`.

## Return Values

`Tensor`

Returns a `torch.bool` scalar on the NPU. When the result is True, it indicates the presence of an AI Core hardware failure.

## Constraints

- This API only supports scenarios where the device is NPU.
- When the CANN version is 9.2.0 or later and the input parameters `a`, `b`, and `c` are 2D tensors, the `torch.bfloat16` and `torch.float32` data types are supported. In other scenarios, only `torch.bfloat16` is supported.

## Example

   ```python
   # Construct matrix1 and matrix2 that can be multiplied, and call the API to obtain the matrix multiplication verification result.
   import torch
   import torch_npu
   matrix1 = torch.randn(2000, 2000, device='npu', dtype=torch.bfloat16)
   matrix2 = torch.randn(2000, 2000, device='npu', dtype=torch.bfloat16)
   product = torch.matmul(matrix1, matrix2)
   checksum = torch_npu.matmul_checksum(matrix1, matrix2, product)
   print(checksum)
   ```

   The output example is as follows:

   ```text
   tensor(False, device='npu:0')
   ```
