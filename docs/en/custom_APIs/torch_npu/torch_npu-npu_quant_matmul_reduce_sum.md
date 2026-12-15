# torch_npu.npu_quant_matmul_reduce_sum

## Supported Products

<!-- npu="A3" id1 -->
- <term>Atlas A3 products</term>: Supported
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 products</term>: Supported
<!-- end id2 -->

## Function

- Performs quantized grouped matrix multiplication, sums up the matrix multiplication results of all groups, and outputs the result.

- Formulas:

$$
out = \sum_{i=0}^{batch - 1}(x1_i @ x2_i) * x1Scale_i * x2Scale
$$

## Prototype

```python
torch_npu.npu_quant_matmul_reduce_sum(x1, x2, *, x1_scale=None, x2_scale=None) -> Tensor
```

## Parameters

- **`x1`** (`Tensor`): Required. Left matrix of the batched matrix multiplication. The data type can be `torch.int8`, the data layout can be ND, and this parameter must be 3D with shape `(batch, m, k)`.

- **`x2`** (`Tensor`): Required. The data type can be `torch.int8`. The data layout must be NZ. This parameter must be 3D with shape `(batch, k, n)`. If the input data is in ND layout, `x2` in ND layout can be converted to NZ using `x2 = torch_npu.npu_format_cast(x2.contiguous(), 29)`, where `29` is the enumeration value for the NZ layout.

- **`x1_scale`** (`Tensor`): Required keyword argument. Corresponds to $x1Scale$ in the formula. The data type can be `torch.float32`, the data layout can be ND, and this parameter must be 2D with shape `(batch, m)`. During computation, `x1_scale` is broadcast to `(batch, m, n)`.

- **`x2_scale`** (`Tensor`): Required keyword argument. Corresponds to $x2Scale$ in the formula. The data type can be `torch.bfloat16`, the data layout can be ND, and this parameter must be 1D with shape `(n,)`. During computation, `x2_scale` is broadcast to `(batch, m, n)`.

## Return Values

`Tensor`

Computation result, corresponding to $out$ in the formula. The output data type is `torch.bfloat16`, the data layout can be ND, and the output tensor must be 2D with shape `(m, n)`.

## Constraints

- This API can be used in inference scenarios.
- This API supports static graph mode.
- The input parameters `x1`, `x2`, `x1_scale`, and `x2_scale` must not be empty tensors.
- The following table describes the supported input and output data type combinations.

  | x1   | x2   | x1_scale | x2_scale  | out      |
  |------|------|---------|----------|----------|
  | `torch.int8` | `torch.int8` | `torch.float32` | `torch.bfloat16` | `torch.bfloat16` |

## Example

- Single-operator call

  ```python
  # Select and quantize the scaling tensor matching the input, and fuse matrix multiplication and reduction into a single operator call.
  import torch
  import torch_npu

  torch_npu.npu.config.allow_internal_format = True

  b,m,k,n = (2,3,4,5)
  x1 = torch.ones((b, m, k), dtype=torch.int8).npu()
  x2_nd = torch.ones((b, k, n), dtype=torch.int8).npu()
  x2 = torch_npu.npu_format_cast(x2_nd.contiguous(), 29)
  x1_scale = torch.ones((b, m), dtype=torch.float32).npu()
  x2_scale = torch.ones((n,), dtype=torch.bfloat16).npu()
  y = torch_npu.npu_quant_matmul_reduce_sum(x1, x2, x1_scale=x1_scale, x2_scale=x2_scale)
  ```

- Graph mode call

  The graph mode example sets `ENABLE_ACLNN` to `"false"` and compiles the model by using the configured NPU backend.

  ```python
  import torch
  import torch_npu
  import os
  import torchair as tng
  from torchair.configs.compiler_config import CompilerConfig
  import logging
  from torchair.core.utils import logger

  logger.setLevel(logging.DEBUG)

  os.environ["ENABLE_ACLNN"] = "false"
  config = CompilerConfig()
  npu_backend = tng.get_npu_backend(compiler_config=config)

  class MyModel(torch.nn.Module):
      def __init__(self):
          super().__init__()

      def forward(self, x1, x2, scale, pertoken_scale):
          return torch_npu.npu_quant_matmul_reduce_sum(x1, x2, x1_scale=pertoken_scale, x2_scale=scale)

  cpu_model = MyModel()
  model = cpu_model.npu()
  model = torch.compile(model, backend=npu_backend, dynamic=False)

  b,m,k,n = (2,3,4,5)
  x1 = torch.ones((b, m, k), dtype=torch.int8).npu()
  x2_nd = torch.ones((b, k, n), dtype=torch.int8).npu()
  x2 = torch_npu.npu_format_cast(x2_nd.contiguous(), 29)
  pertoken_scale = torch.ones((b, m), dtype=torch.float32).npu()
  scale = torch.ones((n,), dtype=torch.bfloat16).npu()
  npu_out = model(x1, x2, scale, pertoken_scale)
  print(npu_out)
  ```
