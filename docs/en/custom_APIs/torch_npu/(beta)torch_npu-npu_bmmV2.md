# (beta) torch_npu.npu_bmmV2

> [!NOTICE]  
> This API has been deprecated. Internally, it reshapes the input tensor using `torch.view`/`torch.Tensor.expand` (1D expansion, batch dimension broadcasting), then calls operations equivalent to `torch.bmm` (BatchMatMul), and finally uses `torch.view` to the target shape. You can use `torch.bmm` and the `Tensor.view()` API as a replacement.

## Supported Products

<!-- npu="A3" id1 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2 -->
<!-- npu="910" id3 -->
- <term>Atlas training products</term>: Supported
<!-- end id3 -->
<!-- npu="310p" id4 -->
- <term>Atlas inference products</term>: Supported
<!-- end id4 -->

## Function

Calculates the matrix product of `self` and `mat2`, supporting FakeTensor mode.

## Prototype

```python
torch_npu.npu_bmmV2(self, mat2, output_sizes) -> Tensor
```

## Parameters

- **`self`** (`Tensor`): Required. Dimension at least 1. One-dimensional input is calculated using row vectors `(1, K)`. The inner product dimensions of matrix multiplication must be equal, and batch dimensions are aligned according to broadcast rules. The data type can be `torch.float16`, `torch.float32`, or `torch.int32`. Format supports $[ND, NHWC, FRACTAL\_NZ]$.
- **`mat2`** (`Tensor`): Required. Has at least 1 dimension. One-dimensional input is treated as a column vector `(K, 1)` for computation. Supported data types are `torch.float16`, `torch.float32`, `torch.int32`. Supported formats include $[ND, NHWC, FRACTAL\_NZ]$.
- **`output_sizes`** (`List[int]`): Required. When an empty list `[]` is passed, the output is inferred from the input shapes. A non-empty shape can also be passed. For example, pass `[10, 3, 5]` for inputs of `(10, 3, 4)` and `(10, 4, 5)`. A non-empty shape must be compatible with the matrix multiplication result inferred by the API from the inputs.

## Example

Example 1:

```python
>>> # Compute batched matrix multiplication of two 3D tensors. The output matrix shape for each batch is (3, 5).
>>> mat1 = torch.randn(10, 3, 4).npu()
>>> mat2 = torch.randn(10, 4, 5).npu()
>>> res = torch_npu.npu_bmmV2(mat1, mat2, [])
>>> print(res.shape)
torch.Size([10, 3, 5])
```

Example 2:

```python
# FakeTensor Mode
>>> from torch._subclasses.fake_tensor import FakeTensorMode
>>> with FakeTensorMode():
...     mat1 = torch.randn(10, 3, 4).npu()
...     mat2 = torch.randn(10, 4, 5).npu()
...     result = torch_npu.npu_bmmV2(mat1, mat2, [])
...
>>> print(result)
FakeTensor(..., device='npu:0', size=(10, 3, 5))
```
