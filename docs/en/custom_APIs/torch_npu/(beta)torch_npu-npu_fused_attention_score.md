# (beta) torch_npu.npu_fused_attention_score

> [!NOTICE]  
> This API has been deprecated. The underlying operator kernel implementation is no longer maintained, and performance, accuracy, and other indicators cannot be guaranteed. You are advised to use torch_npu.npu_fusion_attention.

## Supported Products

<!-- npu="310p" id1 -->
- <term>Atlas inference products</term>: Supported
<!-- end id1 -->
<!-- npu="910" id2 -->
- <term>Atlas training products</term>: Supported
<!-- end id2 -->

## Function

Implements the fusion computation logic for Transformer attention score, primarily fusing operations such as `matmul`, `transpose`, `add`, `softmax`, `dropout`, `batchmatmul`, and `permute`.

## Prototype

```python
torch_npu.npu_fused_attention_score(query_layer, key_layer, value_layer, attention_mask, scale, keep_prob, query_transpose=False, key_transpose=False, bmm_score_transpose_a=False, bmm_score_transpose_b=False, value_transpose=False, dx_transpose=False) -> Tensor
```

## Parameters

- **`query_layer`** (`Tensor`): Required. Only supports `torch.float16`. Without considering the transpose parameter, the shape is `[batch_size, num_heads, q_seq_len, head_dim]`.
- **`key_layer`** (`Tensor`): Required. Only supports `torch.float16`. Without considering the transpose parameter, the shape is `[batch_size, num_heads, k_seq_len, head_dim]`.
- **`value_layer`** (`Tensor`): Required. Only supports `torch.float16`. Without considering the transpose parameter, the shape is `[batch_size, num_heads, v_seq_len, head_dim]`, where v_seq_len must be equal to k_seq_len.
- **`attention_mask`** (`Tensor`): Attention mask added to attention scores before Softmax, used to control which key positions each query position can attend to. When a mask element is `0`, the corresponding score is retained; negative values reduce the corresponding score. Required. Supports only `torch.float16`. Without considering the transpose parameter, the shape is `[batch_size, num_heads, q_seq_len, k_seq_len]`.
- **`scale`** (`Scalar`): Required. Scaling factor. A floating-point scalar.
- **`keep_prob`** (`float`): Required. Probability of not applying dropout. A floating-point number in the range `[0, 1]`.
- **`query_transpose`** (`bool`): Optional. Specifies whether to transpose `query`. Default value: `False`.
- **`key_transpose`** (`bool`): Optional. Specifies whether to transpose `key`. Default value: `False`.
- **`bmm_score_transpose_a`** (`bool`): Optional. Specifies whether to transpose the left matrix in the bmm computation. Default value: `False`.
- **`bmm_score_transpose_b`** (`bool`): Optional. Specifies whether to transpose the right matrix in bmm calculation. Default value: `False`.
- **`value_transpose`** (`bool`): Optional. Specifies whether to transpose `value`. Default value: `False`.
- **`dx_transpose`** (`bool`): Optional. Specifies whether to transpose `dx` during backward computation. Default value: `False`.

## Return Values

`Tensor`

Returns the attention output of type `torch.float16`. With default parameters, if `query_layer` has a shape of `[batch_size, num_heads, q_seq_len, head_dim]`, the output shape will be `[batch_size * q_seq_len, num_heads * head_dim]`.

## Constraints

The format number of the input tensors is 29, and the data type is `torch.float16`. The `query_layer`, `key_layer`, and `value_layer` use the same `num_heads` and `head_dim`.

## Example

Construct attention inputs and masks, and perform fused attention computation. The main output is the attention context.

```python
# First convert the example Q/K/V and mask to FRACTAL_NZ format (number 29), then compute fused attention.
import torch
import torch_npu
query_layer = torch_npu.npu_format_cast(torch.rand(24, 16, 512, 64).npu(), 29).half()
key_layer = torch_npu.npu_format_cast(torch.rand(24, 16, 512, 64).npu(), 29).half()
value_layer = torch_npu.npu_format_cast(torch.rand(24, 16, 512, 64).npu(), 29).half()
attention_mask = torch_npu.npu_format_cast(torch.rand(24, 16, 512, 512).npu(), 29).half()
scale = 0.125
keep_prob = 0.5
context_layer = torch_npu.npu_fused_attention_score(query_layer, key_layer, value_layer, attention_mask, scale, keep_prob)
print(context_layer)
```

Output of one run:

```text
tensor([[0.5010, 0.4709, 0.4841,  ..., 0.4321, 0.4448, 0.4834],
        [0.5107, 0.5049, 0.5239,  ..., 0.4436, 0.4375, 0.4651],
        [0.5308, 0.4944, 0.5005,  ..., 0.5010, 0.5103, 0.5303],
        ...,
        [0.5142, 0.5068, 0.5176,  ..., 0.5498, 0.4868, 0.4805],
        [0.4941, 0.4731, 0.4863,  ..., 0.5161, 0.5239, 0.5190],
        [0.5459, 0.5107, 0.5415,  ..., 0.4641, 0.4688, 0.4531]],
       device='npu:0', dtype=torch.float16)
```
