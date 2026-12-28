# torch_npu.scatter_update

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term>: Supported
<!-- end id3 -->
<!-- npu="910" id4 -->
- <term>Atlas training products</term>: Supported
<!-- end id4 -->

## Function

Updates the values in tensor `data` with the values in tensor `updates` according to the specified `axis` and `indices`, and saves the result to the output tensor. The data in `data` itself is not changed.

## Prototype

```python
torch_npu.scatter_update(data, indices, updates, axis) -> Tensor
```

## Parameters

- **`data`** (`Tensor`): Required. Original data before the update. `data` only supports 2-8 dimensions, and the number of dimensions must match `updates`; supports non-contiguous tensors. The data layout can be $ND$; empty tensors are not supported.

    <!-- npu="910b" id5 -->
    - Atlas A2 products: The data type can be `torch.int8`, `torch.float16`, `torch.float32`, `torch.bfloat16`, or `torch.int32`.
    <!-- end id5 -->
    <!-- npu="A3" id6 -->
    - Atlas A3 training products: The data type can be `torch.int8`, `torch.float16`, `torch.float32`, `torch.bfloat16`, or `torch.int32`.
    <!-- end id6 -->
    <!-- npu="910" id7 -->
    - Atlas training products: The data type can be `torch.int8`, `torch.float16`, `torch.float32`, or `torch.int32`.
    <!-- end id7 -->
    <!-- npu="950" id8 -->
    - Ascend 950PR&950DT products: The data type can be `torch.int8`, `torch.uint8`, `torch.float16`, `torch.float32`, `torch.bfloat16`, or `torch.int32`.
    <!-- end id8 -->

- **`indices`** (`Tensor`): Required. Indices tensor. The data type can be `torch.int32` or `torch.int64`. The tensor can be a 0D scalar, 1D, or 2D. Non-contiguous tensors are supported. The data layout can be ND. Empty tensors are not supported. Only non-negative and in-range indices are supported.
- **`updates`** (`Tensor`): Required. Data used for the update. Except for dimension 0 and the `axis` dimension, each dimension size must match the corresponding size of `data`. Non-contiguous tensors are supported. The data layout can be ND. Empty tensors are not supported.

    <!-- npu="910b" id9 -->
    - Atlas A2 products: The data type can be `torch.int8`, `torch.float16`, `torch.float32`, `torch.bfloat16`, or `torch.int32`.
    <!-- end id9 -->
    <!-- npu="A3" id10 -->
    - Atlas A3 training products: The data type can be `torch.int8`, `torch.float16`, `torch.float32`, `torch.bfloat16`, or `torch.int32`.
    <!-- end id10 -->
    <!-- npu="910" id11 -->
    - Atlas training products: The data type can be `torch.int8`, `torch.float16`, `torch.float32`, or `torch.int32`.
    <!-- end id11 -->
    <!-- npu="950" id12 -->
    - Ascend 950PR&950DT products: The data type can be `torch.int8`, `torch.uint8`, `torch.float16`, `torch.float32`, `torch.bfloat16`, or `torch.int32`.
    <!-- end id12 -->

- **`axis`** (`int`): Required. Represents the axis used to specify the scatter dimension. The data type is `int64`. The value must satisfy `-data_rank < axis < data_rank`, and `axis` cannot be 0. `data_rank` is the number of dimensions of `data`.

## Return Values

`Tensor`

Computation output. The output must have 2 to 8 dimensions and match the dimension sizes of `data`. Non-contiguous tensors are supported. The data layout can be ND. Empty tensors are not supported.

<!-- npu="910b" id13 -->
- Atlas A2 products: The data type can be `torch.int8`, `torch.float16`, `torch.float32`, `torch.bfloat16`, or `torch.int32`.
<!-- end id13 -->
<!-- npu="A3" id14 -->
- Atlas A3 training products: The data type can be `torch.int8`, `torch.float16`, `torch.float32`, `torch.bfloat16`, or `torch.int32`.
<!-- end id14 -->
<!-- npu="910" id15 -->
- Atlas training products: The data type can be `torch.int8`, `torch.float16`, `torch.float32`, or `torch.int32`.
<!-- end id15 -->
<!-- npu="950" id16 -->
- Ascend 950PR&950DT products: The data type can be `torch.int8`, `torch.uint8`, `torch.float16`, `torch.float32`, `torch.bfloat16`, or `torch.int32`.
<!-- end id16 -->

## Constraints

- This API supports single-operator mode and TorchAir graph mode.
- `data` and `updates` must have the same rank.
- Out-of-range indices are not supported. The user must ensure that the indices are valid. The framework does not perform bounds checking.
- When the operation is update and `indices` contains duplicates, the result at the duplicate positions is not guaranteed.
- The 0th axis of the `updates` shape must be the same as the 0th axis of the `indices` shape.
- When `indices` is 0D, the 0th axis of the `updates` shape is 1.
- The 0th axis of the `updates` shape must be less than or equal to the 0th axis of the `data` shape.
- Except for the `axis` axis and the 0th axis, the shapes of `updates` and `data` must be the same on all other axes.
- When the `indices` shape is 2D, the 1st axis of the shape must be 2.

## Example

- Single-operator call

    ```python
    # 'indices' specifies the positions to write to, and 'updates' are the replacement values; scatter_update returns the updated result.
    import torch
    import torch_npu
    import numpy as np
    data = torch.tensor([[[[1,1,1,1,1,1,1,1],[2,2,2,2,2,2,2,2]]]], dtype = torch.float32).npu()
    indices = torch.tensor([1], dtype=torch.int64).npu()
    updates = torch.tensor([[[[3,3,3,3,3,3,3,3]]]], dtype = torch.float32).npu()
    out = torch_npu.scatter_update(data, indices, updates, axis = -2)
    ```

<!-- npu="950" id17 -->
- Graph mode call: Only Ascend 950PR&950DT products are supported.

    ```python
    import os
    import torch_npu
    # Compile the scatter_update call with TorchAir and return the tensor after writing to the specified positions.
    import torchair as tng
    from torchair.configs.compiler_config import CompilerConfig
    import torch.nn as nn
    import torch
    import numpy as np
    torch_npu.npu.set_compile_mode(jit_compile = True)

    os.environ["ENABLE_ACLNN"] = "false"
    class Network(nn.Module):
        def __init__(self):
            super(Network, self).__init__()

        def forward(self, var, indices, update, axis):
            res = torch_npu.scatter_update(var, indices, update, axis)
            return res

    npu_mode = Network()
    config = CompilerConfig()
    npu_backend = tng.get_npu_backend(compiler_config = config)
    npu_mode = torch.compile(npu_mode, fullgraph = True, backend = npu_backend, dynamic=False)

    dtype = np.float32
    data_shape = [37, 58]
    indices_shape = [31]
    updates_shape = [31, 22]
    axis = 1

    data_x = np.random.uniform(0, 1, data_shape).astype(dtype)
    data_indices = np.random.randint(0, 10, size=indices_shape, dtype=np.int32)
    data_update = np.random.uniform(0, 1, updates_shape).astype(dtype)

    tensor_x = torch.from_numpy(data_x).to(torch.float32)
    tensor_indices = torch.from_numpy(data_indices).to(torch.int32)
    tensor_update = torch.from_numpy(data_update).to(torch.float32)

    # Pass the parameters
    print(npu_mode(tensor_x.npu(), tensor_indices.npu(), tensor_update.npu(), axis))
    ```
<!-- end id17 -->
