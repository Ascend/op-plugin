# torch_npu.npu_masked_causal_conv1d

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->

## Function

- API function: Performs masked causal 1D grouped convolution between tokens at the hidden layer.

- Formulas:

    For the given input tensor input with shape [S, B, H] and the convolution weight `weight` with shape `[W, H]` (W = 3), perform the following computation:

    1. Perform causal zero padding on `input` along the sequence dimension (W – 1 zeros are padded at the beginning of the sequence), and then perform depthwise 1D convolution.

        $$
        \text{output}[s, b, h] = \sum_{k=0}^{W-1} \text{weight}[k, h] \cdot \text{input}[s - (W-1-k), b, h]
        $$

        The out-of-bounds `input` index is considered as 0 (causal zero padding).

    2. If `mask` (shape: [B, S], where `true` indicates a valid position) is provided, masking is performed on the output.

        $$
        \text{output}[s, b, :] = 0, \quad \text{if } \text{mask}[b, s] = \text{false}
        $$

## Prototype

```python
torch_npu.npu_masked_causal_conv1d(input, weight, *, mask=None) -> Tensor
```

## Parameters

> [!NOTE]
>
> - The dimensions of the `input` and `weight` parameters are as follows: B (Batch Size) indicates the batch size of input samples, S (Sequence Length) indicates the sequence length of input samples, H (Head Size) indicates the size of the hidden layer, and W (Window Size) indicates the size of the convolution window.

- **`input`** (`Tensor`): Required. Convolution input tensor. Supports non-contiguous tensors, the data layout can be $ND$, the data type can be `torch.float16` or `torch.bfloat16`, shape is [S, B, H].
- **`weight`** (`Tensor`): Required. Convolution weight tensor. Supports non-contiguous tensors, the data layout can be $ND$, data type is the same as `input`, shape is [W, H], currently W only supports 3.
- **`*`**: Position delimiter used to distinguish positional arguments from keyword arguments. Variables before it are positional arguments and must be passed in order. Variables after it are optional keyword arguments that can be passed in any order using key-value pairs. If not specified, their default values are used.
- **`mask`** (`Tensor`): Optional. Mask of the convolution output. Non-contiguous tensors are not supported. The data layout can be ND. The data type can be `torch.bool`. The shape is `[B, S]`, where `true` indicates a valid position and `false` indicates a position to be zeroed out. The default value is `None`, indicating that no mask operation is performed.

## Return Values

`Tensor`

Output result of causal convolution, `output` in the formulas. The shape and data type must match those of `input`, and the data layout is ND.

## Constraints

- This API can be used in inference scenarios.
- This API supports both single-operator mode and graph mode.

## Example

- Single-operator call

    ```python
    import torch
    import torch_npu

    S, B, H, W = 2048, 4, 768, 3
    input  = torch.randn(S, B, H, dtype=torch.bfloat16).npu()
    weight = torch.randn(W, H, dtype=torch.bfloat16).npu()
    mask   = torch.rand(B, S).npu() > 0.3

    output = torch_npu.npu_masked_causal_conv1d(input, weight, mask=mask)
    # output shape: [S, B, H]
    ```

- Graph mode call

    ```python
    # Encapsulate masked causal convolution as a model, compile it with TorchAir, and execute it on the NPU.
    import torch
    import torch_npu
    import torchair as tng
    from torchair.configs.compiler_config import CompilerConfig

    torch_npu.npu.set_compile_mode(jit_compile=True)
    config = CompilerConfig()
    npu_backend = tng.get_npu_backend(compiler_config=config)

    class MaskedCausalConv1dModel(torch.nn.Module):
        def forward(self, input, weight, mask):
            return torch_npu.npu_masked_causal_conv1d(input, weight, mask=mask)

    S, B, H, W = 2048, 4, 768, 3
    input  = torch.randn(S, B, H, dtype=torch.bfloat16).npu()
    weight = torch.randn(W, H, dtype=torch.bfloat16).npu()
    mask   = torch.rand(B, S).npu() > 0.3

    model = MaskedCausalConv1dModel().npu()
    model = torch.compile(model, backend=npu_backend, dynamic=False)
    output = model(input, weight, mask)
    ```
