# torch_npu.npu_scaled_masked_softmax

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id3 -->
<!-- npu="310p" id4 -->
- <term>Atlas inference products</term>: Supported
<!-- end id4 -->
<!-- npu="910" id5 -->
- <term>Atlas training products</term>: Supported
<!-- end id5 -->

## Function

Computes the Softmax result after scaling the input tensor `x` and applying the `mask`.

- Formulas:

  $$
  \mathrm{out}=\operatorname{Softmax}_{\mathrm{dim}=-1}\left(\operatorname{Mask}(\mathrm{scale}\cdot x,\mathrm{mask})\right)
  $$

Here, `x` is the input logits, `scale` is the scaling factor, `mask` is the boolean mask, and `out` is the calculation result.

## Prototype

```python
torch_npu.npu_scaled_masked_softmax(x, mask, scale=1.0, fixed_triu_mask=False) -> Tensor
```

## Parameters

- **`x`** (`Tensor`): Required. Input logits. The data type can be `torch.float16`, `torch.float32`, or `torch.bfloat16`. The data layout can be ND or FRACTAL_NZ.
- **`mask`** (`Tensor`): Required. Input mask; `True` means masking the corresponding element, `False` means retaining. Supported data type: `torch.bool`. Supported format: $[ND, FRACTAL\_NZ]$.
- **`scale`** (`float`): Optional. Scaling factor of `x`. The default value is `1.0`. The supported data type is `torch.float32`.
- **`fixed_triu_mask`** (`bool`): Reserved parameter, functionality not yet implemented, default value is `False`, currently only `False` is supported. Once completed, this feature will support automatically generating an upper-triangular `torch.bool` mask.

## Return Values

`Tensor`

Output tensor, which is the Softmax result of the masked `x` on the last dimension. The output shape must be identical to that of `x`. The data type can be `torch.float16`, `torch.float32`, or `torch.bfloat16`. The data layout can be ND or FRACTAL_NZ.

## Constraints

- Currently, when the shape of `x` is converted to the `NCHW` layout, the lengths of the H axis and W axis must be within the range [32, 4096] and must be divisible by 32.
- The shape of `mask` must be broadcastable to that of `x`.

## Example

```python
>>> import torch
>>> import torch_npu
>>> shape = [4, 4, 2048, 2048]
>>> x = torch.rand(shape).npu()
>>> mask = torch.zeros_like(x).bool()
>>> scale = 1.0
>>> fixed_triu_mask = False
>>> output = torch_npu.npu_scaled_masked_softmax(x, mask, scale, fixed_triu_mask)  # Call this API to calculate the Softmax result. The output shape and data type are the same as those of input x.
>>> print(output.shape)
torch.Size([4, 4, 2048, 2048])
```
