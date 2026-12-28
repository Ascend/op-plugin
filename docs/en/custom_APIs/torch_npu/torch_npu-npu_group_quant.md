# torch_npu.npu_group_quant

## Supported Products

<!-- npu="A3" id1 -->
- <term>Atlas A3 products</term>: Supported
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 products</term>: Supported
<!-- end id2 -->

## Function

- Performs group-wise quantization on the input tensor.
- Calculation formula: Let `g(i)` be the group of the `i`th row. `group_index[g]` gives the cumulative ending row number of group `g` (excluding that row). The first group starts from row 0, and the other groups start from the ending row number of the previous group. $offsetOptional$ corresponds to the optional parameter `offset`, which is 0 if not passed.
    $$
    y_{i,j}=round(x_{i,j} \cdot scale_{g(i),j}+offsetOptional)
    $$

## Prototype

```python
torch_npu.npu_group_quant(x, scale, group_index, *, offset=None, dst_dtype=None) -> Tensor
```

## Parameters

- **`x`** (`Tensor`): Required. Source data tensor to be quantized, $x$ in the formula. The data type can be `torch.float32`, `torch.float16`, or `torch.bfloat16`. Empty tensors are supported. Non-contiguous tensors are supported. The data layout can be ND. This parameter must be a 2D tensor. If `dst_dtype` is `torch.quint4x2`, the size of the last dimension of `x` must be divisible by `8`.
- **`scale`** (`Tensor`): Required. The scaling factor in quantization, $scale$ in the formula. The data type can be `torch.float32`, `torch.float16`, or `torch.bfloat16`. Supports empty tensors and non-contiguous tensors. The data layout can be $ND$. Shape is two-dimensional. For non-empty input `x`, the 0th dimension of `scale` must be greater than 0. The 1st dimension of `scale` is equal to the 1st dimension of `x`.
- **`group_index`** (`Tensor`): Required. The group number value in group quantization. The data type can be `torch.int32` or `torch.int64`. When `x` is empty, an empty tensor can be passed. Non-contiguous tensors are supported, and the data layout is $ND$. `group_index` is a 1-dimensional tensor, and the 0th dimension of `group_index` is equal to the 0th dimension of `scale`.
- **`*`**: Position delimiter used to distinguish positional arguments from keyword arguments. Variables before it are positional arguments and must be passed in order. Variables after it are optional keyword arguments that can be passed in any order using key-value pairs. If not specified, their default values are used.
- **`offset`** (`Tensor`): Optional. The offset value in quantization, $offsetOptional$ in the formula. The data type can be `torch.float32`, `torch.float16`, or `torch.bfloat16`, and the data type should be consistent with that of `scale`. Using the default value `None` indicates that no offset is applied. Non-contiguous tensors are supported. The data layout can be $ND$. The shape is 1-dimensional and contains only 1 element.
- **`dst_dtype`** (`ScalarType`): Optional. Valid values are `torch.int8` or `torch.quint4x2`. The default value is `torch.int8`.

## Return Values

`Tensor`

Computation result of `npu_group_quant`, $y$ in the formula. If `dst_dtype` is `torch.int8`, the output shape is identical to that of `x`. If `dst_dtype` is `torch.quint4x2`, the output data type is `torch.int32`. The size of the 0th dimension is identical to that of the 0th dimension of `x`, and the size of the last dimension is 1/8 of that of the last dimension of `x`. Empty tensors are supported. Non-contiguous tensors are supported.

## Constraints

- The input `group_index` must be a non-decreasing sequence. Its minimum value must be greater than or equal to `0`, and its maximum value must be identical to the size of the 0th dimension of `x`.
- This API supports graph mode.

## Example

- Single-operator call

    ```python
    # Partition input rows by group_index and perform quantization using each group's scale and offset.
    import torch
    import torch_npu

    x = torch.randn(6, 4).to(torch.float16).npu()
    print(x)

    scale = torch.randn(4, 4).to(torch.float32).npu()
    print(scale)

    group_index = torch.tensor([1, 4, 6, 6], dtype=torch.int32).npu()
    print(group_index)

    offset = torch.randn(1).to(torch.float32).npu()
    print(offset)

    y = torch_npu.npu_group_quant(x, scale, group_index, offset=offset, dst_dtype=torch.int8)
    print(y)
    ```

    The output example is as follows:

    ```text
    tensor([[ 1.0029, -1.2373,  1.0107, -0.2681],
            [ 0.5791,  0.1101,  1.0059, -0.9658],
            [-1.7637,  1.7588, -1.3193,  0.3989],
            [ 1.3262,  0.4854,  1.9551,  0.9697],
            [-0.8770, -1.8828,  2.1777, -0.0050],
            [ 0.4722,  0.5605,  0.8267, -0.9810]], device='npu:0',
        dtype=torch.float16)
    tensor([[-0.2710, -0.9381,  0.2850, -1.1230],
            [ 0.5217, -0.7233, -0.1730, -0.1245],
            [-1.5433, -0.9129, -2.2095,  1.7371],
            [-0.8253,  0.3973,  0.1430,  0.3885]], device='npu:0')
    tensor([1, 4, 6, 6], device='npu:0', dtype=torch.int32)
    tensor([-1.1658], device='npu:0')
    tensor([[-1,  0, -1, -1],
            [-1, -1, -1, -1],
            [-2, -2, -1, -1],
            [ 0, -2, -2, -1],
            [ 0,  1, -6, -1],
            [-2, -2, -3, -3]], device='npu:0', dtype=torch.int8)
    ```

- Graph mode call

    ```python
    # Wrap group quantization into a model, compile it with TorchAir, and check the quantized output.
    import torch
    import torch_npu
    import torchair as tng
    from torchair.ge_concrete_graph import ge_apis as ge
    from torchair.configs.compiler_config import CompilerConfig

    dst_dtype = torch.int8

    x = torch.randn(6, 4).to(torch.float16).npu()
    scale = torch.randn(4, 4).to(torch.float32).npu()
    group_index = torch.tensor([1, 4, 6, 6], dtype=torch.int32).npu()
    offset = torch.randn(1).to(torch.float32).npu()

    class Network(torch.nn.Module):
        def __init__(self):
            super(Network, self).__init__()

        def forward(self, x, scale, group_index, offset, dst_type):
            return torch_npu.npu_group_quant(x, scale, group_index, offset=offset, dst_dtype=dst_type)

    model = Network()
    config = CompilerConfig()
    npu_backend = tng.get_npu_backend(compiler_config=config)
    config.debug.graph_dump.type = 'pbtxt'
    model = torch.compile(model, fullgraph=True, backend=npu_backend, dynamic=True)

    output_data = model(x, scale, group_index, offset=offset, dst_type=dst_dtype)
    print(output_data)
    ```

    The output example is as follows:

    ```text
    tensor([[ 2,  0,  0,  1],
            [-1,  1,  1,  0],
            [-1, -1,  0,  0],
            [ 2,  1,  1,  0],
            [ 1, -1,  0,  1],
            [ 0,  0, -1, -1]], device='npu:0', dtype=torch.int8)
    ```
