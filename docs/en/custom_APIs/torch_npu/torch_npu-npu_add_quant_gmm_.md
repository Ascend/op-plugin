# torch_npu.npu_add_quant_gmm_

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->

## Function

- **API function**:

  In micro-batch training scenarios, micro-batch gradient accumulation requires a large number of fusion scenarios in which GroupedMatmul operations are followed by InplaceAdd operations. This operator (QuantGroupedMatmulInplaceAdd) fuses these operators to improve network performance.

- **Formulas**:

  The formulas for different quantization scenarios are as follows. For more information about quantization technology, see [Quantization Introduction](https://gitcode.com/cann/ops-math/blob/9.2.0/docs/en/context/quant_mode_introduction.md) in the 'CANN Operator Library'.

  - T-T/T-C quantization scenario:

    $$
    \mathit{self} = \mathit{self} + \mathit{x1} \times \mathit{x2} * \mathit{x2\_scale} * \mathit{x1\_scale}
    $$

  - MX quantization scenario:

    $$
    \begin{aligned}
    \mathit{self}[m,n] = {} &\mathit{self}[m,n] + \\
    &\sum_{j=0}^{k\_loops-1}\left(\left(\sum_{k=0}^{gsk-1}(\mathit{x1\_slice}_i \times \mathit{x2\_slice}_i)\right) \times \left(\mathit{x1\_scale}_i[m,j] \times \mathit{x2\_scale}_i[j,n]\right)\right)
    \end{aligned}
    $$

    Here, gsk is the MX quantization block size on the K axis, which is 32. K<sub>i</sub> is the K size of each group. x1\_slice<sub>i</sub> is the gsk-length vector in row m of x1<sub>i</sub>, and x2\_slice<sub>i</sub> is the gsk-length vector in column n of x2<sub>i</sub>. The K axis starts from j\*gsk. The value range of j is [0, k\_loops), and k\_loops=ceil(K<sub>i</sub>/gsk). The last slice may be shorter than gsk.

## Prototype

```python
torch_npu.npu_add_quant_gmm_(self, x1, x2, x2_scale, group_list, *, x1_scale=None, group_list_type=0, group_sizes=None, x1_dtype=None, x2_dtype=None, x1_scale_dtype=None, x2_scale_dtype=None)
```

## Parameters

> Variables used in the shape description:
>
> - g: Number of groups. The value range is 1 to 1024.
> - M: Size of the second-to-last dimension of the output matrix. The value range is 1 to 2147483647.
> - N: Size of the last dimension of the output matrix. The value range is 1 to 2147483647.
> - K: Size of the reduce axis of the matrix multiplication. The value range is 1 to 2147483647.
> Note: When M, N, or K is the innermost axis of the input matrix, the value must be less than 2097152.

- **`self`** (`Tensor`): **Required**. Matrix to be accumulated. The data type can be `torch.float32`. The tensor can be 3D with shape `(g, M, N)`. The data layout can be ND.
- **`x1`**(`Tensor`): **Required**. Left matrix in matrix multiplication. The data type can be `torch.float8_e5m2`, `torch.float8_e4m3fn`, `torch_npu.hifloat8`, or `torch.float4_e2m1fn_x2`. Tensor's support is 2D. When passed to this API, the shape is \(M, K\). The example first creates a tensor for the \(K, M\) layout, then performs transpose. When `torch_npu.hifloat8` is used, `x1_dtype` must be set to the corresponding type. At this point, 'x1''s `dtype` is no longer active, but 'x1'''s `dtype` must still be guaranteed to be an 8-bit data type to ensure the correct shape. When the data type is `torch.float4_e2m1fn_x2`, M must be even, and K\*M≠2. The data layout can be $ND$.
- **`x2`**(`Tensor`): **Required**. Right matrix in matrix multiplication. The data type can be `torch.float8_e5m2`, `torch.float8_e4m3fn`, `torch_npu.hifloat8`, or `torch.float4_e2m1fn_x2`. Tensors support 2-dimensional. The shape is \(K, N\). When `torch_npu.hifloat8` is used, `x2_dtype` must be set to the corresponding type. At this point, the `dtype` of `x2` itself is no longer active, but it must still be ensured that 'x2'' is an 8-bit data type to ensure the shape is correct. When the data type is `torch.float4_e2m1fn_x2`, N must be even, and K\*N≠2. The data layout can be $ND$.
- **`x2_scale`** (`Tensor`): **Required**. Scaling factor of the right matrix in matrix multiplication. The data type can be `torch.float8_e8m0fnu` or `torch.float32`, and the shape supports 1-3 dimensions. When `torch.float8_e8m0fnu` is used, `x2_scale_dtype` must be set to the corresponding type. In this case, the `dtype` of `x2_scale` itself no longer applies, but it is still required that the `dtype` of `x2_scale` is an 8-bit data type to ensure the shape is correct. The data layout can be $ND$.
- **`group_list`**(`Tensor`): **Required**. Matmul size distribution in the input and output grouping axis directions. The data type can be `torch.int64`, 1-dimensional tensor, shape is \(g, \), and the data layout can be $ND$. When `group_list_type` is 0, `group_list` must be a non-negative, monotonic, non-decreasing sequence, and the last value must not exceed the first dimension of the input tensor. When `group_list_type` is 1, `group_list` must be a non-negative sequence, and the sum of values must not exceed the first dimension of the input tensor. The value in `group_list` constrains the valid portion of the output data; unspecified portions in `group_list` will not participate in updates.
- **`*`**: Position delimiter used to distinguish positional arguments from keyword arguments. Variables before it are positional arguments and must be passed in order. Variables after it are optional keyword arguments that can be passed in any order using key-value pairs. If not specified, their default values are used.
- **`x1_scale`** (`Tensor`): **Optional**. Scaling factor of the left matrix in matrix multiplication. The data type can be `torch.float8_e8m0fnu` or `torch.float32`. The shape can be 1D, 2D, or 3D. When `torch.float8_e8m0fnu` is used, `x1_scale_dtype` must be set to the corresponding type. In this case, the `dtype` of `x1_scale` itself will no longer take effect, but it is still necessary to ensure that the `dtype` of `x1_scale` is an 8-bit data type to ensure the shape is correct. The data layout can be $ND$.
- **`group_list_type`** (`int`): **Optional**. Expression form of `group_list`. The data type can be `int32`.

  - 0: Default value. The values in `group_list` are the cumulative sum (cumsum) of the group axis sizes.
  - 1: The values in `group_list` are the size of each group on the group axis.

- **`group_sizes`** (`List[int]`): **Optional**. A list of size 3, representing the number of elements sharing a scaling factor along the three axes in the order of `M`, `N`, and `K`. The default value is `None`. The current version only supports the default value None, and other values are not supported. The data type can be `torch.int32`.
- **`x1_dtype`** (`int`): **Optional**. Used to explicitly specify the data type of `x1` when `x1` cannot be represented by a native torch data type.

  - None: Default value. The actual data type of the input `x1` is the same as the `dtype` of the input `x1`.
  - Assign a real data type to the input `x1`. Currently only `torch_npu.hifloat8` and `torch.float4_e2m1fn_x2` are supported.

- **`x2_dtype`** (`int`): **Optional**. Used to explicitly specify the data type of `x2` when `x2` cannot be represented by a native torch data type.

  - None: Default value. The actual data type of the input `x2` is the same as the `dtype` of the input `x2`.
  - Assign a real data type to the input `x2`. Currently only `torch_npu.hifloat8` and `torch.float4_e2m1fn_x2` are supported.

- **`x1_scale_dtype`** (`int`): **Optional**. Used to explicitly specify the data type of `x1_scale` when `x1_scale` cannot be represented by a native torch data type.

  - None: Default value. The actual data type of the input `x1_scale` is the same as the `dtype` of the input `x1_scale`.
  - The actual data type of the input `x1_scale`. Currently, only `torch.float8_e8m0fnu` is supported.

- **`x2_scale_dtype`** (`int`): **Optional**. Used to explicitly specify the data type of `x2_scale` when `x2_scale` cannot be represented by a native torch data type.

  - None: Default value. The actual data type of the input `x2_scale` is the same as the `dtype` of the input `x2_scale`.
  - The actual data type of the input `x2_scale`. Currently, only `torch.float8_e8m0fnu` is supported.

## Return Values

**`self`** (`Tensor`): The final result matrix obtained by adding the matrix to be accumulated after the GroupedMatmul computation, with the data type, shape, and data format all consistent with the input `self`.

## Constraints

- This API can be used in training scenarios.
- This API supports single-operator mode and TorchAir graph mode.
- The first dimension of `group_list` supports a maximum of 1024 groups.
- Data type constraints

  | Scenario | x1 | x2 | x2_scale | x1_scale | self |
  | --- | --- | --- | --- | --- | --- |
  | T-T/T-C quantization | `torch_npu.hifloat8` | `torch_npu.hifloat8` | `torch.float32` | `torch.float32` | `torch.float32` |
  | MXFP8 quantization | `torch.float8_e4m3fn`/`torch.float8_e5m2` | `torch.float8_e4m3fn`/`torch.float8_e5m2` | `torch.float8_e8m0fnu` | `torch.float8_e8m0fnu` | `torch.float32` |
  | MXFP4 quantization | `torch.float4_e2m1fn_x2` | `torch.float4_e2m1fn_x2` | `torch.float8_e8m0fnu` | `torch.float8_e8m0fnu` | `torch.float32` |

- Shape constraints

  | Scenario | x2_scale | x1_scale |
  | --- | --- | --- |
  | T-T/T-C quantization | pertensor scenario: 2D or 1D tensor with shape `(g, 1)` or `(g,)`; perchannel scenario: 2D tensor with shape `(g, N)` | 2D or 1D tensor with shape `(g, 1)` or `(g,)` |
  | MX quantization | 3D tensor with shape `((K / 64) + g, N, 2)` | 3D tensor with shape `(M, (K / 64) + g, 2)` |

- Non-contiguous tensors are not supported for the in-place addition target `self`.

## Example

- Single-operator call
  - T-C quantization scenario

    ```python
    # Use the quantization scale of the T-C scenario to dequantize the grouped matrix multiplication results, then accumulate them into the target y.
    import torch
    import torch_npu
    M = 576
    K = 512
    N = 7168
    g = 4
    y = torch.randint(-1, 1, (g, M, N), dtype=torch.float32).npu()
    x1 = torch.randint(-1, 1, (K, M), dtype=torch.int8).npu().transpose(0,1)
    x2 = torch.randint(-1, 1, (K, N), dtype=torch.int8).npu()
    x2_scale = torch.randint(-1, 1, (g, N), dtype=torch.float32).npu()
    x1_scale = torch.randint(-1, 1, (g,), dtype=torch.float32).npu()
    group_list = torch.Tensor([8, 181, 415, 512]).to(torch.int64).npu()
    y = torch_npu.npu_add_quant_gmm_(y, x1, x2, x2_scale, group_list, x1_scale = x1_scale, group_list_type=0, x1_dtype=torch_npu.hifloat8, x2_dtype=torch_npu.hifloat8)
    print(y.cpu())
    ```

  - MX Quantization (MXFP8)

    ```python
    # For MX scenarios, scales are passed in by group, and the result of the matrix multiplication is accumulated in place into the existing y.
    import torch
    import torch_npu
    M = 576
    K = 512
    N = 7168
    g = 4
    y = torch.randint(-1, 1, (g, M, N), dtype=torch.float32).npu()
    x1 = torch.randint(-1, 1, (K, M), dtype=torch.int8).to(torch.float8_e4m3fn).npu().transpose(0,1)
    x2 = torch.randint(-1, 1, (K, N), dtype=torch.int8).to(torch.float8_e4m3fn).npu()
    x2_scale = torch.randint(-1, 1, (int(K/64 + g), N, 2), dtype=torch.int8).npu()
    x1_scale = torch.randint(-1, 1, (int(K/64 + g), M, 2), dtype=torch.int8).npu().transpose(0,1)
    group_list = torch.Tensor([8, 181, 415, 512]).to(torch.int64).npu()
    y = torch_npu.npu_add_quant_gmm_(y, x1, x2, x2_scale, group_list, x1_scale = x1_scale, group_list_type=0, x1_scale_dtype=torch_npu.float8_e8m0fnu, x2_scale_dtype=torch_npu.float8_e8m0fnu)
    print(y.cpu())
    ```

  - MX Quantization (MXFP4)

    ```python
    # Use MXFP4 inputs and their group scales to compute the matrix multiplication, and accumulate the result into y in place.
    import torch
    import torch_npu

    DEV = "npu"
    M = 576
    N = 7168
    K = 512
    G = 4
    R = (K + 63) // 64 + G

    group_list = torch.tensor([8, 181, 415, 512], dtype=torch.int64).to(DEV)
    y = torch.ones((G, M, N), dtype=torch.float32).to(DEV)
    x1 = torch.full((K, M // 2), 0x22, dtype=torch.uint8).view(torch.float4_e2m1fn_x2).to(DEV).transpose(0, 1)
    x2 = torch.full((K, N // 2), 0x22, dtype=torch.uint8).view(torch.float4_e2m1fn_x2).to(DEV)
    x1_scale = torch.full((R, M, 2), 127, dtype=torch.uint8).to(DEV).transpose(0, 1)
    x2_scale = torch.full((R, N, 2), 127, dtype=torch.uint8).to(DEV)
    y = torch_npu.npu_add_quant_gmm_(
        y, x1, x2, x2_scale, group_list,
        x1_scale=x1_scale,
        group_list_type=0,
        x1_scale_dtype=torch_npu.float8_e8m0fnu,
        x2_scale_dtype=torch_npu.float8_e8m0fnu,
    )
    print(y.shape, y.dtype)
    ```

- Graph mode call
  - T-C quantization scenario

    ```python
    # Use the quantization scale of the T-C scenario to dequantize the grouped matrix multiplication results, then accumulate them into the target y.
    import torch
    import torch.nn as nn
    import torch_npu
    import torchair as tng
    from torchair.configs.compiler_config import CompilerConfig
    import os

    config = CompilerConfig()
    npu_backend = tng.get_npu_backend(compiler_config=config)
    #os.environ["ENABLE_ACLNN"] = "true"
    M = 576
    K = 512
    N = 7168
    g = 4
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
        def forward(self, y, x1, x2, x2_scale, group_list, x1_scale, group_list_type, x1_dtype, x2_dtype):
            return torch_npu.npu_add_quant_gmm_(y, x1.transpose(0,1), x2, x2_scale, group_list, x1_scale = x1_scale, group_list_type=group_list_type, x1_dtype=x1_dtype, x2_dtype=x2_dtype)

    def main():
        y = torch.randint(-1, 1, (g, M, N), dtype=torch.float32).npu()
        x1 = torch.randint(-1, 1, (K, M), dtype=torch.int8).npu()
        x2 = torch.randint(-1, 1, (K, N), dtype=torch.int8).npu()
        x2_scale = torch.randint(-1, 1, (g, N), dtype=torch.float32).npu()
        x1_scale = torch.randint(-1, 1, (g,), dtype=torch.float32).npu()
        group_list = torch.Tensor([8, 181, 415, 512]).to(torch.int64).npu()
        group_list_type = 0
        model = Model().npu()
        model = torch.compile(model, backend=npu_backend)
        y = model(y, x1, x2, x2_scale, group_list, x1_scale, group_list_type, torch_npu.hifloat8, torch_npu.hifloat8)
        print(y.cpu())

    if __name__ == '__main__':
        main()
    ```

  - MX quantization

    ```python
    # For MX scenarios, scales are passed in by group, and the result of the matrix multiplication is accumulated in place into the existing y.
    import torch
    import torch.nn as nn
    import torch_npu
    import torchair as tng
    from torchair.configs.compiler_config import CompilerConfig
    import os

    config = CompilerConfig()
    npu_backend = tng.get_npu_backend(compiler_config=config)
    #os.environ["ENABLE_ACLNN"] = "true"
    M = 576
    K = 512
    N = 7168
    g = 4
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
        def forward(self, y, x1, x2, x2_scale, group_list, x1_scale, group_list_type, x1_scale_dtype, x2_scale_dtype):
            return torch_npu.npu_add_quant_gmm_(y, x1.transpose(0,1), x2, x2_scale, group_list, x1_scale = x1_scale.transpose(0, 1), group_list_type=group_list_type, x1_scale_dtype=x1_scale_dtype, x2_scale_dtype=x2_scale_dtype)

    def main():
        y = torch.randint(-1, 1, (g, M, N), dtype=torch.float32).npu()
        x1 = torch.randint(-1, 1, (K, M), dtype=torch.int8).to(torch.float8_e4m3fn).npu()
        x2 = torch.randint(-1, 1, (K, N), dtype=torch.int8).to(torch.float8_e4m3fn).npu()
        x2_scale = torch.randint(-1, 1, (int(K/64 + g), N, 2), dtype=torch.int8).npu()
        x1_scale = torch.randint(-1, 1, (int(K/64 + g), M, 2), dtype=torch.int8).npu()
        group_list = torch.Tensor([8, 181, 415, 512]).to(torch.int64).npu()
        group_list_type = 0
        model = Model().npu()
        model = torch.compile(model, backend=npu_backend)
        y = model(y, x1, x2, x2_scale, group_list, x1_scale, group_list_type, torch_npu.float8_e8m0fnu, torch_npu.float8_e8m0fnu)
        print(y.cpu())

    if __name__ == '__main__':
        main()
    ```
