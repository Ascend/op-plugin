# torch_npu.npu_add_quant_matmul_

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->

## Function

- Description:

    In micro-batch training scenarios, micro-batch gradient accumulation involves a large number of scenarios in which QuantBatchMatmul operations are followed by InplaceAdd operations. This operator (QuantBatchMatmulInplaceAdd) fuses the preceding operations to improve network performance.

- Formulas:

    The MX quantization scenario formula is as follows. For more information about quantization technology, refer to the [Introduction to Quantization](https://gitcode.com/cann/ops-math/blob/9.2.0/docs/en/context/quant_mode_introduction.md) in the "CANN Operator Library".

    $$
    Y_{\mathrm{out}}[m,n]=Y_{\mathrm{in}}[m,n]+\sum_{j=0}^{L-1}\left(\sum_{t=0}^{g_j-1}X_1[m,jg_K+t]X_2[jg_K+t,n]\right)S_1[m,j]S_2[j,n]
    $$

    Here, $X_1$ and $X_2$ represent the matrices after applying transpose attributes, with shapes $(M,K)$ and $(K,N)$, respectively.$Y_{\mathrm{in}}$ is the `self` before the call, $Y_{\mathrm{out}}$ is the `self` updated in place, both have shapes $(M,N)$.$S_1$ and $S_2$ are the scaling factors for the corresponding groups in `x1_scale` and `x2_scale`, respectively.$g_K=32$, $L=\lceil K/g_K \rceil$, $g_j = \min(g_K, K-jg_K)$, supporting tail groups (last group) with lengths less than $g_K$.

    The formula for the T-T quantization scenario is as follows.

    $$
    Y_{\mathrm{out}}[m,n]=Y_{\mathrm{in}}[m,n]+\left(\sum_{k=0}^{K-1}X_1[m,k]X_2[k,n]\right)s_1s_2
    $$

    Among them, $s_1$ and $s_2$ correspond to `x1_scale` and `x2_scale`, respectively, both having the shape $(1,)$. 

## Prototype

```python
torch_npu.npu_add_quant_matmul_(self, x1, x2, x2_scale, *, x1_scale=None, group_sizes=None, x1_dtype=None, x2_dtype=None, x1_scale_dtype=None, x2_scale_dtype=None) -> torch.Tensor
```

`*` is a syntax separator: the parameters following it (`x1_scale`, `group_sizes`, and `x1_dtype`) only support keyword (key-value pair) arguments. The parameters before it (`self`, `x1`, `x2`, `x2_scale`) are positional arguments, but can also be passed by name.

## Parameters

- **`self`** (`Tensor`): Required. Matrix to be added, $Y_{\mathrm{in}}$ in the calculation formula. It must be passed with a contiguous layout; a non-contiguous tensor causes a parameter validation error. The data layout can be ND. The data type can be `torch.float32`. The shape is `(M, N)`.
- **`x1`** (`Tensor`): Required. Left matrix in matrix multiplication, corresponding to a logical matrix with shape `(M, K)`. Pass the result of `transpose(0, 1)` on a contiguous tensor with shape `(K, M)`. After it is passed, `x1.shape` is `(M, K)`, as shown in the [usage example](#example). In MXFP4 quantization scenarios, the packed tensor has shape `(K, M/2)`. After `transpose(0, 1)`, `x1.shape` is `(M/2, K)`, and the logical matrix shape remains `(M, K)`. The data layout can be ND. The data type can be `torch.float8_e5m2`, `torch.float8_e4m3fn`, `torch_npu.hifloat8`, or `torch_npu.float4_e2m1fn_x2`. The shape is `(M, K)`, or `(M/2, K)` in MXFP4 quantization scenarios.
- **`x2`** (`Tensor`): Required. Right matrix in matrix multiplication. `x2.shape` must be `(K, N)`, corresponding to a logical matrix of shape `(K, N)`. Inputs with transposed first two dimensions are not supported. In MXFP4 quantization scenarios, the packed tensor has shape `(K, N/2)`. The data layout can be ND. The data type can be `torch.float8_e5m2`, `torch.float8_e4m3fn`, `torch_npu.hifloat8`, or `torch_npu.float4_e2m1fn_x2`. The shape is `(K, N)`, or `(K, N/2)` in MXFP4 quantization scenarios.
- **`x2_scale`** (`Tensor`): Required. Scaling factor of the right matrix. In MX quantization scenarios, the data type is `torch.float8_e8m0fnu`. When a tensor whose native dtype is `torch.float8_e8m0fnu` is passed, `x2_scale_dtype` can retain its default value `None`. When `torch.uint8` or `torch.int8` is used to carry the E8M0 encoding, set the optional parameter `x2_scale_dtype` to `torch_npu.float8_e8m0fnu`. In this case, the dtype of `x2_scale` itself no longer takes effect, but it must still be an 8-bit data type to ensure the correct shape. In T-T quantization scenarios, the data type is `torch.float32`. The data layout can be ND. The data type can be `torch.float8_e8m0fnu` or `torch.float32`. In MX quantization scenarios, the shape is `(ceil(K/64), N, 2)`; in T-T quantization scenarios, the shape is `(1,)`.
- **`x1_scale`** (`Tensor`): Optional. Scaling factor of the left matrix. The default value is `None`. Both currently supported MX and T-T quantization scenarios require this parameter and do not allow `None`. In MX quantization scenarios, the data type is `torch.float8_e8m0fnu`. When a tensor whose native dtype is `torch.float8_e8m0fnu` is passed, `x1_scale_dtype` can retain its default value `None`. When `torch.uint8` or `torch.int8` is used to carry the E8M0 encoding, set the optional parameter `x1_scale_dtype` to `torch_npu.float8_e8m0fnu`. In this case, the dtype of `x1_scale` itself no longer takes effect, but it must still be an 8-bit data type to ensure the correct shape. In T-T quantization scenarios, the data type is `torch.float32`. The data layout can be ND. The data type can be `torch.float8_e8m0fnu` or `torch.float32`. In MX quantization scenarios, the shape is `(ceil(K/64), M, 2)` or `(M, ceil(K/64), 2)` (a transposed view of the first two dimensions); in T-T quantization scenarios, the shape is `(1,)`.
- **`group_sizes`** (`List[int]`): Optional. Quantization grouping in the m, n, and k dimensions. The default value is `None`. When it is not `None`, only a 1D list of three integers is supported, such as `[group_m, group_n, group_k]`. The first two values can be `0`, which indicates that the API re-infers them from the input shapes of `x1`, `x2`, `x1_scale`, and `x2_scale`. If `group_m=0`, the m-direction quantization group is inferred as `group_m=m/scale_m`, where `m` matches the m dimension of `x1`, and `scale_m` matches the m dimension of `x1_scale`. The data type is `int`.
  - MX quantization scenario: The inferred grouping must be `[1, 1, 32]`. In eager mode, when K is an integer multiple of 64, `None` can be passed and the grouping is inferred from the shape. For example, K=64 yields `[1, 1, 32]`. When K is not an integer multiple of 64, for example K=96 yields 24, explicitly pass `group_sizes=[1, 1, 32]`.
  - T-T quantization scenario: Pass `None` or `group_sizes=[0, 0, 0]`.
- **`x1_dtype`** (`torch.dtype` or `int`): Optional. Explicitly specifies the actual data type of `x1`. If a value is passed, the dtype of `x1` is ignored and the data in `x1` is treated as the specified type for computation. If no value is passed, the dtype of `x1` is used. When a value is passed, `x1` itself must still have an 8-bit data type to ensure the correct shape. The default value is `None`. The data type can be `torch.float8_e4m3fn`, `torch.float8_e5m2`, `torch_npu.hifloat8`, or `torch_npu.float4_e2m1fn_x2`.
- **`x2_dtype`** (`torch.dtype` or `int`): Optional. Explicitly specifies the actual data type of `x2`, with the same usage as `x1_dtype`. The default value is `None`. The data type can be `torch.float8_e4m3fn`, `torch.float8_e5m2`, `torch_npu.hifloat8`, or `torch_npu.float4_e2m1fn_x2`.
- **`x1_scale_dtype`** (`int`): Optional. Explicitly specifies the logical data type of `x1_scale`. `None`, the default value, indicates that the actual data type of the input is the same as the dtype of `x1_scale`. In MX quantization scenarios, currently only `torch_npu.float8_e8m0fnu` is supported. The `x1_scale` tensor itself can have dtype `torch.float8_e8m0fnu`, or `torch.uint8`/`torch.int8` can be used to carry the E8M0 encoding. In T-T quantization scenarios, both scales can be passed directly as native `torch.float32` tensors, and this parameter does not need to be provided. The data type can be `torch_npu.float8_e8m0fnu` in MX quantization scenarios.
- **`x2_scale_dtype`** (`int`): Optional. Explicitly specifies the logical data type of `x2_scale`. The default value is `None`, and the remaining usage is the same as `x1_scale_dtype`. The data type can be `torch_npu.float8_e8m0fnu` in MX quantization scenarios.

> [!NOTE]
>
> - PyTorch 2.7 and earlier versions: Use 8-bit tensors to store packed FP4 data, and specify the logical data types as `torch_npu.float4_e2m1fn_x2` through `x1_dtype` and `x2_dtype`.
> - PyTorch version 2.8 and above: In single-operator (eager) mode, you can still use the native data type `torch.float4_e2m1fn_x2` to construct input tensors, in which case `x1_dtype` and `x2_dtype` can use the default value `None`; in graph mode, you must explicitly pass `torch_npu.float4_e2m1fn_x2`.

## Return Values

**`self`** (`Tensor`): Final result matrix obtained by adding the matrix to be accumulated after the QuantBatchMatmul calculation. It is updated in place and returned. Its data type, shape, and data format are the same as those of input `self`.

## Constraints

- This API can be used in training scenarios.
- This API supports single-operator mode and TorchAir graph mode.
- Data type constraints

    | Scenario | x1 | x2 | x2_scale | x1_scale | self |
    | --- | --- | --- | --- | --- | --- |
    | MXFP8 Quantization | `torch.float8_e4m3fn`/`torch.float8_e5m2` | `torch.float8_e4m3fn`/`torch.float8_e5m2` | `torch.float8_e8m0fnu` | `torch.float8_e8m0fnu` | `torch.float32` |
    | MXFP4 Quantization | `torch.float4_e2m1fn_x2` | `torch.float4_e2m1fn_x2` | `torch.float8_e8m0fnu` | `torch.float8_e8m0fnu` | `torch.float32` |
    | T-T Quantization | `torch_npu.hifloat8` (specified via `x1_dtype`) | `torch_npu.hifloat8` (specified via `x2_dtype`) | `torch.float32` | `torch.float32` | `torch.float32` |

- Shape constraints

    | Scene | x1 (Stored Shape / Argument Shape) | x2 (Argument Shape) | x2_scale | x1_scale | self |
    | --- | --- | --- | --- | --- | --- |
    | MX Quantization | (K, M)/(M, K) | (K, N) | (ceil(K/64), N, 2) | (ceil(K/64), M, 2) or (M, ceil(K/64), 2) (transposed view of the first two dimensions) | (M, N) |
    | T-T Quantization | (K, M)/(M, K) | (K, N) | (1, ) | (1, ) | (M, N) |

    In the table above, x1 is the 'contiguous storage shape before transpose/actual argument shape passed to the API,' corresponding to a logical matrix shape of (M, K); in the MXFP4 quantization scenario, the storage shape of x1 is (K, M/2), and the actual argument shape is (M/2, K), while the actual argument shape of x2 is (K, N/2), and the logical matrix shape remains unchanged.

- M and N must be non-negative integers, and K must be a positive integer (even if the output is an empty tensor when K=0, it will still be rejected).
- `x1` must be passed in after performing `transpose(0, 1)` on a tensor with shape (K, M) (underlying layout is (K, M), that is, pass in the transposed view). Directly passing in a contiguous tensor is not supported; in graph mode, `transpose(0, 1)` should be written inside the graph, as shown in the [usage example](#example).
- In MX quantization scenarios, `x1_scale` must be arranged as (ceil(K/64), M, 2), supporting either a contiguous tensor of shape (ceil(K/64), M, 2) or a view where its first two dimensions are transposed (as shown in the usage example). `x2_scale` must be arranged as (ceil(K/64), N, 2). In single-operator (eager) mode, it supports a contiguous tensor of shape (ceil(K/64), N, 2) or a view with its first two dimensions transposed. In TorchAir graph mode, transpose fusion only removes the transpose nodes before `x1` and `x1_scale`, keeping the transpose nodes before `x2_scale`. The final axis order of `x2_scale` passed to the operator in the graph must conform to (ceil(K/64), N, 2) (R=ceil(K/64). For example, if the data before transposition is arranged as (N, R, 2), executing `transpose(0, 1)` in the graph satisfies the requirement). If the final axis order does not meet this requirement, a shape verification error will occur, or the scaling factors corresponding to the group and channel axes may be swapped, leading to incorrect computation results.
- MXFP4 Quantization Constraint:
  - In the MXFP4 quantization scenario, each byte stores two FP4 encodings. After `x1` and `x2` are packed, their original storage shapes change to (K, M/2) and (K, N/2).
  - The lower 4 bits of each byte correspond to the even-indexed elements of the last axis in the original storage, and the upper 4 bits correspond to the odd-indexed elements. M and N must be even.
  - When M, N, and K are all greater than 0, it is necessary to simultaneously satisfy M × K > 2 and N × K > 2.

## Deterministic Computing

- Deterministic statement: Deterministic computation is supported by default.

## Example

- Single-operator call
  - MXFP8 Quantization Single Operator Mode Invocation

    ```python
    # MX quantization example applies two scales to the matrix multiplication input and accumulates the result into y.
    import math
    import torch
    import torch_npu
    M = 576
    N = 7168
    K = 512
    y = torch.randint(-1, 1, (M, N), dtype=torch.float32).npu()
    x1 = torch.randint(-1, 1, (K, M), dtype=torch.int8).to(torch.float8_e4m3fn).npu().transpose(0,1)
    x2 = torch.randint(-1, 1, (K, N), dtype=torch.int8).to(torch.float8_e4m3fn).npu()
    x2_scale = torch.randint(-1, 1, (math.ceil(K/64), N, 2), dtype=torch.int8).npu()
    x1_scale = torch.randint(-1, 1, (math.ceil(K/64), M, 2), dtype=torch.int8).npu().transpose(0,1)
    y = torch_npu.npu_add_quant_matmul_(y, x1, x2, x2_scale,x1_scale = x1_scale, x1_scale_dtype=torch_npu.float8_e8m0fnu, x2_scale_dtype=torch_npu.float8_e8m0fnu, group_sizes = [1,1,32])
    ```

  - MXFP4 Quantization Single Operator Mode Invocation

    This example uses the native data type `torch.float4_e2m1fn_x2`, which requires PyTorch version 2.8 or above, and the corresponding torch_npu version that supports this data type installed.

    ```python
    # Each byte holds two FP4 values. Dequantize the matrix multiplication inputs using E8M0 scales and accumulate the result into y.
    import torch
    import torch_npu

    M = 576
    N = 7168
    K = 512
    R = (K + 63) // 64
    y = torch.ones((M, N), dtype=torch.float32).npu()
    x1 = torch.full((K, M // 2), 0x22, dtype=torch.uint8)
    x1 = x1.view(torch.float4_e2m1fn_x2).npu().transpose(0, 1)
    x2 = torch.full((K, N // 2), 0x22, dtype=torch.uint8)
    x2 = x2.view(torch.float4_e2m1fn_x2).npu()
    x1_scale = torch.full((R, M, 2), 127, dtype=torch.uint8).npu()
    x2_scale = torch.full((R, N, 2), 127, dtype=torch.uint8).npu()
    y = torch_npu.npu_add_quant_matmul_(
        y, x1, x2, x2_scale,
        x1_scale=x1_scale,
        group_sizes=[1, 1, 32],
        x1_dtype=torch.float4_e2m1fn_x2,
        x2_dtype=torch.float4_e2m1fn_x2,
        x1_scale_dtype=torch_npu.float8_e8m0fnu,
        x2_scale_dtype=torch_npu.float8_e8m0fnu,
    )
    torch.testing.assert_close(y, torch.full_like(y, K + 1), rtol=0, atol=0)
    print(y.cpu())
    ```

  - Single-operator call for T-T quantization

    ```python
    # T-T quantization example uses quantization scales provided per tensor to perform in-place accumulation of the matrix multiplication result.
    import math
    import torch
    import torch_npu
    M = 16
    N = 16
    K = 16
    y = torch.randint(-1, 1, (M, N), dtype=torch.float32).npu()
    x1 = torch.randint(0, 1, (K, M), dtype=torch.uint8).npu().transpose(0,1)
    x2 = torch.randint(0, 1, (K, N), dtype=torch.uint8).npu()
    x2_scale = torch.randint(-1, 1, (1,), dtype=torch.float32).npu()
    x1_scale = torch.randint(-1, 1, (1,), dtype=torch.float32).npu()
    y = torch_npu.npu_add_quant_matmul_(y, x1, x2, x2_scale,x1_scale = x1_scale,x1_dtype =  torch_npu.hifloat8, x2_dtype = torch_npu.hifloat8, x1_scale_dtype=None, x2_scale_dtype=None, group_sizes = [0,0,0])
    ```

- Graph mode call
  - MXFP8 Quantization Map Mode Call

    ```python
    # MX quantization example applies two scales to the matrix multiplication input and accumulates the result into y.
    import math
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
    N = 7168
    K = 512
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
        def forward(self, y, x1, x2, x2_scale, x1_scale, x1_scale_dtype, x2_scale_dtype):
            return torch_npu.npu_add_quant_matmul_(y, x1.transpose(0,1), x2, x2_scale, x1_scale = x1_scale.transpose(0, 1), x1_scale_dtype=x1_scale_dtype, x2_scale_dtype=x2_scale_dtype)
    def main():
        y = torch.randint(-1, 1, (M, N), dtype=torch.float32).npu()
        x1 = torch.randint(-1, 1, (K, M), dtype=torch.int8).to(torch.float8_e4m3fn).npu()
        x2 = torch.randint(-1, 1, (K, N), dtype=torch.int8).to(torch.float8_e4m3fn).npu()
        x2_scale = torch.randint(-1, 1, (math.ceil(K/64),N, 2), dtype=torch.int8).npu()
        x1_scale = torch.randint(-1, 1, (math.ceil(K/64),M, 2), dtype=torch.int8).npu()
        model = Model().npu()
        model = torch.compile(model, backend=npu_backend)
        y = model(y, x1, x2, x2_scale, x1_scale, torch_npu.float8_e8m0fnu, torch_npu.float8_e8m0fnu)
        print(y.cpu())

    if __name__ == '__main__':
        main()
    ```

  - Graph mode call for T-T quantization

    ```python
    # T-T quantization example uses quantization scales provided per tensor to perform in-place accumulation of the matrix multiplication result.
    import math
    import torch
    import torch.nn as nn
    import torch_npu
    import torchair as tng
    from torchair.configs.compiler_config import CompilerConfig
    import os
    config = CompilerConfig()
    npu_backend = tng.get_npu_backend(compiler_config=config)
    #os.environ["ENABLE_ACLNN"] = "true"
    M = 16
    N = 16
    K = 16
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
        def forward(self, y, x1, x2, x2_scale, x1_scale, x1_scale_dtype, x2_scale_dtype):
            return torch_npu.npu_add_quant_matmul_(y, x1.transpose(0,1), x2, x2_scale, x1_dtype =  torch_npu.hifloat8, x2_dtype = torch_npu.hifloat8, x1_scale = x1_scale, x1_scale_dtype=None, x2_scale_dtype=None)
    def main():
        y = torch.randint(-1, 1, (M, N), dtype=torch.float32).npu()
        x1 = torch.randint(0, 1, (K, M), dtype=torch.uint8).npu()
        x2 = torch.randint(0, 1, (K, N), dtype=torch.uint8).npu()
        x2_scale = torch.randint(-1, 1, (1,), dtype=torch.float32).npu()
        x1_scale = torch.randint(-1, 1, (1,), dtype=torch.float32).npu()
        model = Model().npu()
        model = torch.compile(model, backend=npu_backend)
        y = model(y, x1, x2, x2_scale, x1_scale, None, None)
        print(y.cpu())

    if __name__ == '__main__':
        main()
    ```
