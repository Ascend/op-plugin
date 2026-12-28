# torch_npu.npu_ffn

## Supported Products

<!-- npu="A3" id1 -->
- <term>Atlas A3 products</term>: Supported
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 products</term>: Supported
<!-- end id2 -->

## Function

- Description: The FFN operator provides computational functions for MoEFFN and FFN. It is FFN when there is no expert grouping (`expert_tokens` is empty), and MoEFFN when there is expert grouping (`expert_tokens` is not empty).
- Formulas:

     $\text{activation}$ is the activation function used. $W_1$ and $W_2$ correspond to `weight1` and `weight2` of the input parameters, respectively. $b_1$ and $b_2$ correspond to `bias1` and `bias2` of the input parameters, respectively.

    - Non-quantization scenarios:
        $$
        y=activation(x * W_1 + b_1) * W_2 + b_2
        $$

    - Quantization scenarios:
        $$
        y=((activation((x * W_1 + b_1) * deq\_scale1) * scale + offset) * W_2 + b_2) * deq\_scale2
        $$

    - Fake-quantization scenarios:
        $$
        y=activation(x * ((W_1 + antiquant\_offset1) * antiquant\_scale1) + b_1) * ((W_2 + antiquant\_offset2) * antiquant\_scale2) + b_2
        $$

> [!NOTE]  
> When the activation layer is `geglu`, `SwiGLU`, or `reglu`, performance optimization needs to meet certain threshold requirements. Specifically, in the entire network's FFN structure, only when the sub-operator's Vector takes 30 microseconds or more and accounts for over 10% of the total can FFN fusion operators be attempted. Alternatively, if the sub-operator's performance is unknown, one can try enabling FFN, and if performance deteriorates, FFN should not be enabled.

## Prototype

```python
torch_npu.npu_ffn(x, weight1, weight2, activation, *, expert_tokens=None, expert_tokens_index=None, bias1=None, bias2=None, scale=None, offset=None, deq_scale1=None, deq_scale2=None, antiquant_scale1=None, antiquant_scale2=None, antiquant_offset1=None, antiquant_offset2=None, inner_precise=None, output_dtype=None) -> Tensor
```

## Parameters

- **`x`** (`Tensor`): Required. Input tensor, $x$ in the formulas. The data type can be `torch.float16`, `torch.bfloat16`, or `torch.int8`. The data layout can be ND. The input tensor must have at least two dimensions $[M, K1]$ and at most eight dimensions.

- **`weight1`** (`Tensor`): Required. Expert weight data, $W_1$ in the formulas. The data type can be `torch.float16`, `torch.bfloat16`, or `torch.int8`. The data layout can be ND. The input shapes with and without experts are `[E, K1, N1]` and `[K1, N1]`, respectively.

- **`weight2`** (`Tensor`): Required. Expert weight data, $W_2$ in the formulas. The data type can be `torch.float16`, `torch.bfloat16`, or `torch.int8`. The data layout can be ND. The input shapes with and without experts are `[E, K2, N2]` and `[K2, N2]`, respectively.

    > [!NOTE]  
    > $M$ indicates the number of tokens, corresponding to $B$ (`Batch`, batch size of the input sample) and $S$ (`Seq-Length`, sequence length of the input sample) in the Transformer. $K1$ indicates the number of input channels of the first MatMul, corresponding to $H$ (`Head-Size`, size of the hidden layer) in the Transformer. $N1$ indicates the number of output channels of the first MatMul. $K2$ indicates the number of input channels of the second MatMul. $N2$ indicates the number of output channels of the second MatMul, corresponding to $H$ in the Transformer. $E$ indicates the number of experts in expert scenarios.

- **`activation`** (`str`): Required. The activation function used. Currently, only `fastgelu`, `gelu`, `relu`, `silu`, `geglu`, `swiglu`, and `reglu` are supported.
- **`*`**: Position delimiter used to distinguish positional arguments from keyword arguments. Variables before it are positional arguments and must be passed in order. Variables after it are optional keyword arguments that can be passed in any order using key-value pairs. If not specified, their default values are used.
- **`expert_tokens`** (`list`): Optional. Number of tokens for each expert. The data type can be `torch.int32`. The data layout can be ND. If this parameter is not empty, its maximum supported length is 256.
- **`expert_tokens_index`** (`list`): Optional. Token indices calculated by each expert. The data type can be `torch.int32`. The data layout can be ND. If this parameter is not empty, its maximum supported length is 256.

- **`bias1`** (`Tensor`): Optional. Weight data correction value, $b_1$ in the formulas. The data type can be `torch.float16`, `torch.float32`, or `torch.int32`. The data layout can be ND. The input shapes with and without experts are `[E, N1]` and `[N1]`, respectively.
- **`bias2`** (`Tensor`): Optional. Weight data correction value, $b_2$ in the formulas. The data type can be `torch.float16`, `torch.float32`, or `torch.int32`. The data layout can be ND. The input shapes with and without experts are `[E, N2]` and `[N2]`, respectively.

- **`scale`** (`Tensor`): Optional. Quantization parameter, quantization scaling factor. The data type can be `torch.float32`. The data layout can be ND. In `pertensor` mode, the input is a 1D vector with shapes of `[E]` and `[1]` with and without experts, respectively. In `perchannel` mode, the input is a 2D vector or a 1D vector with shapes of `[E, N1]` and `[N1]` with and without experts, respectively.
- **`offset`** (`Tensor`): Optional. Quantization parameter, quantization offset. The data type can be `torch.float32`. The data layout can be ND. It is a 1D vector with shape `[E]` or `[1]` with and without experts, respectively.
- **`deq_scale1`** (`Tensor`): Optional. Quantization parameter, the dequantization scaling factor for the first group of matmul, the data type can be `torch.uint64`, `torch.int64`, `torch.float32`, or `torch.bfloat16`, the data layout is is $ND$, input shape is $[E, N1]$ with experts and $[N1]$ without experts.
- **`deq_scale2`** (`Tensor`): Optional. Quantization parameter, the dequantization scaling factor for the second matmul, the data type can be `torch.uint64`, `torch.int64`, `torch.float32`, or `torch.bfloat16`, the data layout is is $ND$, with input shapes being $[E, N2]$/$[N2]$ depending on whether experts are present or not.
- **`antiquant_scale1`** (`Tensor`): Optional. Fake-quantization parameter, scaling factor of the first MatMul group. The data type can be `torch.float16` or `torch.bfloat16`. The data layout can be ND. In `perchannel` mode, the input shapes with and without experts are `[E, N1]` and `[N1]`, respectively.
- **`antiquant_scale2`** (`Tensor`): Optional. Fake-quantization parameter, scaling factor of the second MatMul group. The data type can be `torch.float16` or `torch.bfloat16`. The data layout can be ND. In `perchannel` mode, the input shapes with and without experts are `[E, N2]` and `[N2]`, respectively.
- **`antiquant_offset1`** (`Tensor`): Optional. Fake-quantization parameter, offset of the first MatMul group. The data type can be `torch.float16` or `torch.bfloat16`. The data layout can be ND. In `perchannel` mode, the input shapes with and without experts are `[E, N1]` and `[N1]`, respectively.
- **`antiquant_offset2`** (`Tensor`): Optional. Fake-quantization parameter, offset of the second MatMul group. The data type can be `torch.float16` or `torch.bfloat16`. The data layout can be ND. In `perchannel` mode, the input shapes with and without experts are `[E, N2]` and `[N2]`, respectively.

- **`inner_precise`** (`int`): Optional. Choice between high accuracy and high performance. The data type can be `int64`. This parameter takes effect only for `torch.float16`. `torch.bfloat16` and `torch.int8` do not distinguish between high-precision and high-performance modes.

    - When `inner_precise` is set to `0`, high-precision mode is enabled, and the operator uses the `torch.float32` data type internally for computation.
    - When `inner_precise` is set to `1`, high performance mode is enabled.

  In `torch.bfloat16` non-quantization scenarios, `inner_precise` can only be set to `0`. In `torch.float16` non-quantization scenarios, it can be set to `0` or `1`. In quantization or fake-quantization scenarios, `inner_precise` can be set `0` or `1`, but the setting does not take effect.

- **`output_dtype`** (`ScalarType`): Optional. Data type of the output tensor. This parameter takes effect only in quantization scenarios. The data type can be `torch.float16` or `torch.bfloat16`. The default value is `None`, indicating that the data type of the output tensor is `torch.float16`.

## Return Values

`Tensor`

Output tensor, $y$ in the formula. The data type can be `torch.float16` or `torch.bfloat16`. The data layout can be ND. The number of output dimensions must be identical to that of `x`.

## Constraints

- This API can be used in inference scenarios.
- This API supports graph mode.
- If there are experts, the total number of experts must match $M$ of `x`.
- When the activation layer is `geglu`, `SwiGLU`, or `reglu`, only the `torch.float16` high-performance scenario (the data types of all mandatory `Tensor` parameters are `torch.float16`) is supported without expert grouping. Here, $N1=2*K2$.
- When the activation layer is `gelu`, `fastgelu`, `relu`, or `silu`, it supports `torch.float16` high-precision and high-performance scenarios with or without expert grouping, `torch.bfloat16` scenarios, quantization scenarios, and fake-quantization scenarios, with $N1=K2$.
- In all scenarios, the following conditions must be met: $K1 = N2$; $K1 < 65536$; $K2 < 65536$. The $M$ dimension must be less than the maximum value of `torch.int32` after 32-byte alignment. In addition, the relationship between $N1$ and $K2$ depends on the activation function type: $N1=2*K2$ is required for `geglu/swiglu/reglu`, and $N1=K2$ is required for `gelu/fastgelu/relu/silu`.
- Quantization parameters and fake-quantization parameters cannot be passed in non-quantization scenarios. Fake-quantization parameters cannot be passed in quantization scenarios. Quantization parameters cannot be passed in fake-quantization scenarios.
- Quantized scene parameter types: `x` is `torch.int8`, `weight1` and `weight2` are `torch.int8`, `bias1` and `bias2` are `torch.int32`, `scale` is `torch.float32`, `offset` is `torch.float32`. The types of the remaining parameters vary in two situations depending on `y`:
    - When `y` is `torch.float16`, `deq_scale1` and `deq_scale2` support `torch.uint64`, `torch.int64`, and `torch.float32`.
    - When `y` is `torch.bfloat16`, `deq_scale1` and `deq_scale2` support `torch.bfloat16`.
    - The data types of `deq_scale1` and `deq_scale2` must be the same.

- In quantization scenarios, the `scale` parameter in per-channel mode supports the following types: `x` is `torch.int8`, `weight1` and `weight2` are `torch.int8`, `bias1` and `bias2` are `torch.int32`, `scale` is `torch.float32`, and `offset` is `torch.float32`. The types of other parameters are divided into two cases depending on `y`.
    - When `y` is `torch.float16`, `deq_scale1` and `deq_scale2` support `torch.uint64` and `torch.int64`.
    - When `y` is `torch.bfloat16`, `deq_scale1` and `deq_scale2` support `torch.bfloat16`.
    - The data types of `deq_scale1` and `deq_scale2` must be the same.

- Fake-quantization scenarios support two parameter configurations:
    - `y` is `torch.float16`, `x` is `torch.float16`, `bias` is `torch.float16`, `antiquant_scale` is `torch.float16`, `antiquant_offset` is `torch.float16`, and `weight` can be `torch.int8`.
    - `y` is `torch.bfloat16`, `x` is `torch.bfloat16`, `bias` is `torch.float32`, `antiquant_scale` is `torch.bfloat16`, `antiquant_offset` is `torch.bfloat16`, and `weight` can be `torch.int8`.

## Example

- Single-operator call

    ```python
    # Construct the input for the FFN and the two-way weights, then check the output shape by printing the result after a single operator call.
    import torch
    import torch_npu

    x = torch.randn((1, 1280), device='npu', dtype=torch.float16)
    weight1 = torch.randn(1280, 10240, device='npu', dtype=torch.float16)
    weight2 = torch.randn(10240, 1280, device='npu', dtype=torch.float16)
    activation = "fastgelu"
    npu_out = torch_npu.npu_ffn(x, weight1, weight2, activation, inner_precise=1)

    print(npu_out)

    print(npu_out.shape)
    ```

    The output example is as follows:

    ```text
    tensor([[ 1474.0000,  2000.0000,  1683.0000,  ...,  1938.0000, -1353.0000,
            207.8750]], device='npu:0', dtype=torch.float16)
    torch.Size([1, 1280])
    ```

- Graph mode call

    ```python
    # Use TorchAir to compile the FFN computation using two sets of weights, and display the output tensors and shapes.
    import torch
    import torch_npu
    import torchair as tng
    from torchair.ge_concrete_graph import ge_apis as ge
    from torchair.configs.compiler_config import CompilerConfig
    import logging
    from torchair.core.utils import logger
    logger.setLevel(logging.DEBUG)
    import os

    os.environ["ENABLE_ACLNN"] = "true"
    config = CompilerConfig()
    config.debug.graph_dump.type = "pbtxt"
    npu_backend = tng.get_npu_backend(compiler_config=config)

    class MyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
        def forward(self, x, weight1, weight2, activation, expert):
            return torch_npu.npu_ffn(x, weight1, weight2, activation,  expert_tokens=expert, inner_precise=1)

    model = MyModel().npu()
    x = torch.randn((1954, 2560), device='npu', dtype=torch.float16)
    weight1 = torch.randn((16, 2560, 5120), device='npu', dtype=torch.float16)
    weight2 = torch.randn((16, 5120, 2560), device='npu', dtype=torch.float16)
    activation = "fastgelu"
    expert = [227, 62, 78, 126, 178, 27, 122, 1, 19, 182, 166, 118, 66, 217, 122, 243]
    model = torch.compile(model, backend=npu_backend, dynamic=True)

    npu_out = model(x, weight1, weight2, activation, expert)
    print(npu_out.shape)
    print(npu_out)
    ```

    The output example is as follows:

    ```text
    torch.Size([1954, 2560])
    tensor([[  736.5000,  2558.0000,  3806.0000,  ..., -4180.0000,  -707.5000,
            1692.0000],
            [  113.0000,  1471.0000,  2492.0000,  ...,   404.5000, -1629.0000,
            -881.0000],
            [-3046.0000,  -401.0000,  3780.0000,  ...,  -518.5000,  -151.1250,
            3962.0000],
            ...,
            [ 2694.0000, -4648.0000,   -23.4844,  ..., -2624.0000, -2112.0000,
            -1070.0000],
            [ -438.0000, -3500.0000,  -941.0000,  ..., -2626.0000, -3878.0000,
            -2076.0000],
            [-2194.0000, -1583.0000, -1336.0000,  ...,  3906.0000,  -222.7500,
            -58.9688]], device='npu:0', dtype=torch.float16)
    ```
