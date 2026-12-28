# (beta) torch\_npu.npu\_swiglu

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2 -->

## Function

- Description: Swish-gated linear unit activation function, implements the swiglu computation of the tensor `input`.

- Formulas:

     In the formula, $x$ is the tensor of the input parameter `input`. $dim$ is the dimension to split, and the default value is `-1`. $A$ and $B$ are the tensors obtained by splitting `input` along the `dim` dimension. $A$ represents the first half of the tensor, and $B$ represents the second half of the tensor.
    $$
    outputs=swiglu(x,dim=-1)=swish(A)*B=A*sigmoid(A)*B
    $$

## Prototype

```python
torch_npu.npu_swiglu(Tensor input, int dim=-1) -> (Tensor)
```

## Parameters

- **`input`** (`Tensor`): Required. Data to be computed, $x$ in the formula. The shape supports 1-8 dimensions, and the shape must be divisible by 2 along the dimension specified by the input parameter `dim`. Non-contiguous tensors and empty tensors are not supported. The data type can be `torch.float32`, `torch.float16`, or `torch.bfloat16`.

- **`dim`** (`int`): Optional. The default value is `-1`. The dimension index to split, which splits the corresponding axis of `input` in half. The data type is `int64`, and the value range is [-input.dim(), input.dim()-1].

## Return Values

`Tensor`

Corresponds to $outputs$ in the formula. The data type is consistent with the type of the computation input `input`, and the data layout can be $ND$, but non-contiguous tensors are not supported.

## Example

For example, divide the input equally along the last dimension, then apply SiLU to one half and multiply. The output's last dimension is half of the input.

- Single-operator call

  ```python
  import torch
  import torch_npu
  input_tensor = torch.randn(2, 32, 6, 6)
  output = torch_npu.npu_swiglu(input_tensor.npu(), dim = -1)
  ```

<!-- npu="950" id3 -->
- Graph mode call: Applicable only to Ascend 950PR&950DT products.

    ```python
    # Compile the SwiGLU gating computation with TorchAir, pass NPU tensors to the model, and display the output.
    import torch
    import torch_npu
    import torchair
    from torchair.configs.compiler_config import CompilerConfig

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()

        def forward(self, x, dim):
            return torch_npu.npu_swiglu(x, dim=dim)

    x = torch.rand((2, 32), dtype=torch.float32, device="npu")
    model = Net()
    config = CompilerConfig()
    npu_backend = torchair.get_npu_backend(compiler_config=config)
    model = torch.compile(model, fullgraph=True, backend=npu_backend, dynamic=False)
    output = model(x, dim=-1)
    ```
<!-- end id3 -->
