# (beta) torch_npu.npu_rms_norm

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term>: Supported
<!-- end id3 -->
<!-- npu="310p" id4 -->
- <term>Atlas inference products</term>: Supported
<!-- end id4 -->
<!-- npu="910" id5 -->
- <term>Atlas training products</term>: Supported
<!-- end id5 -->

## Function

- Description: The RMSNorm operator is a normalization operation commonly used in foundation models. Compared to the LayerNorm operator, it removes the part that subtracts the mean.
- Formulas:

  $$
  \operatorname{RMSNorm}(x_i)=\frac{x_i}{\operatorname{RMS}(\mathbf{x})} g_i
  $$

  $$
  \operatorname{RMS}(\mathbf{x})=\sqrt{\frac{1}{n} \sum_{i=1}^n x_i^2+eps}
  $$

## Prototype

```python
torch_npu.npu_rms_norm(self, gamma, epsilon=1e-06) -> (Tensor, Tensor) 
```

## Parameters

- **`self`** (`Tensor`): Required. Input for normalization computation, corresponding to $x$ in the calculation formula. Supported data types are `torch.float16`, `torch.bfloat16`, `torch.float32`, supported shapes range from 2-8 dimensions, and the data layout can be $ND$. Non-contiguous tensors and empty tensors are supported.
- **`gamma`** (`Tensor`): Required. Scaling factor (weight) used for normalization calculations, $g$ in the formula. Supported data types are `torch.float16`, `torch.bfloat16`, `torch.float32`. Supported shapes are 1 to 8 dimensions, and supported data layouts are $ND$. The shape must meet gamma_shape = self_shape[n:], with n < self_shape.dims(), usually the last dimension of `self`. Non-contiguous tensors and empty tensors are supported.
- **`epsilon`** (`float`): Optional. Used to prevent division by zero and corresponds to `eps` in the calculation formula. Must be non-negative. The default value is `1e-6`.

## Return Values

- **`yOut`**(`Tensor`): Final output after normalization, corresponding to the final output of the calculation formula $RMSNorm(x)$. The data type and shape match the input `self`. Supports non-contiguous tensor, empty tensor.
- **`rstdOut`** (`Tensor`): The reciprocal of the root mean square, $1/RMS(x)$ in the formula, used for backpropagation. The data type is `torch.float32`. Its dimensions are the same as `self`, with the lengths of the last `gamma.ndim` dimensions being 1, and the lengths of the other dimensions the same as `self`.

## Constraints

- This API supports calling in single operator mode.

<!-- npu="950" id6 -->
- Ascend 950PR&950DT products: This API also supports TorchAir image mode calls.
<!-- end id6 -->
<!-- npu="310p" id7 -->
- Atlas inference products: The size of the last dimension of the `self` and `gamma` inputs must be greater than or equal to 32 bytes.
<!-- end id7 -->
- Boundary value scenarios:

  <!-- npu="310p" id8 -->
  - Atlas inference products: Inf and NaN are not supported in the input.
  <!-- end id8 -->
  <!-- npu="950,A3,910b" id9 -->
  - Atlas A3 products, Atlas A2 products, Ascend 950PR&950DT products: When the input is Inf, the output is Inf. When the input is NaN, the output is NaN.
  <!-- end id9 -->

- Explanation of supported data types and corresponding relationships for each product

  <!-- npu="950,A3,910b" id10 -->
  - Atlas A3 products, Atlas A2 products, Ascend 950PR&950DT products

    | `self` Data Type | `gamma` Data Type | `yOut` Data Type | `rstdOut` Data Type |
    | -------- | -------- | -------- | -------- |
    | `torch.float16` | `torch.float32` | `torch.float16` | `torch.float32` |
    | `torch.bfloat16` | `torch.float32` | `torch.bfloat16` | `torch.float32` |
    | `torch.float16` | `torch.float16` | `torch.float16` | `torch.float32` |
    | `torch.bfloat16` | `torch.bfloat16` | `torch.bfloat16` | `torch.float32` |
    | `torch.float32` | `torch.float32`  | `torch.float32` | `torch.float32` |
  <!-- end id10 -->
  <!-- npu="910,310p" id11 -->
  - Atlas inference products, Atlas Training products

    | `self` Data Type | `gamma` Data Type | `yOut` Data Type | `rstdOut` Data Type |
    | -------- | -------- | -------- | -------- |
    | `torch.float16` | `torch.float16` | `torch.float16` | `torch.float32` |
    | `torch.float32` | `torch.float32` | `torch.float32` | `torch.float32` |
  <!-- end id11 -->

## Example

Example normalizes along the last dimension of the input. The length of `gamma` is the same as the last dimension of the input. The operator returns the scaled result and the intermediate statistics used for normalization.

- Single-operator call

    ```python
    import torch
    import torch_npu

    x = torch.randn((24, 1, 128), dtype=torch.bfloat16).npu()
    w = torch.randn((128), dtype=torch.bfloat16).npu()
    y, rstd = torch_npu.npu_rms_norm(x, w, epsilon=1e-5)
    ```

<!-- npu="950" id12 -->
- Graph mode invocation: This example only supports Ascend 950PR&950DT products.

    ```python
    import torch
    import torch_npu
    import torchair


    class NetModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
        def forward(self, x, gamma, eps):
            return torch_npu.npu_rms_norm(x, gamma, epsilon=eps)
    # generate inputs
    x = torch.randn((32,128), dtype=torch.float32).npu()
    gamma = torch.randn((128), dtype=torch.float32).npu()
    model = NetModel()
    config = torchair.CompilerConfig()
    npu_backend = torchair.get_npu_backend(compiler_config=config)
    model = torch.compile(model, backend=npu_backend, dynamic=True)
    y, rstd = model(x, gamma, 1e-5)
    ```

<!-- end id12 -->
