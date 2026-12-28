# (beta) torch_npu.contrib.module.MultiheadAttention

## Supported Products

<!-- npu="A3" id1 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2 -->
<!-- npu="310p" id3 -->
- <term>Atlas inference products</term>: Supported
<!-- end id3 -->
<!-- npu="910" id4 -->
- <term>Atlas training products</term>: Supported
<!-- end id4 -->

## Function

Executes a multi-head attention operation.

## Prototype

```python
torch_npu.contrib.module.MultiheadAttention(embed_dim, num_heads, kdim=None, vdim=None, dropout=0.0, bias=True, add_bias_kv=False, add_zero_attn=False, self_attention=False, encoder_decoder_attention=False, q_noise=0.0, qn_block_size=8)
```

## Parameters

- **`embed_dim`** (`int`): Required. Total dimension of the model.
- **`num_heads`** (`int`): Required. The number of attention heads computed in parallel in multi-head attention.
- **`kdim`** (`int`): Optional. The total number of features of the key. The default value is `None`.
- **`vdim`** (`int`): Optional. The total number of features in value. The default value is `None`.
- **`dropout`** (`float`): Optional. Dropout probability. The value range is [0, 1]. The default value is `0.0`.
- **`bias`** (`bool`): Optional. If this parameter is specified, a bias is added to the input/output projection layer. The default value is `True`.
- **`add_bias_kv`** (`bool`): Optional. If this parameter is specified, a bias is added to the key-value sequence at dim=0. The default value is `False`.
- **`add_zero_attn`** (`bool`): Optional. If this parameter is specified, a new batch of zeros will be added to the key-value sequence at dim=1. The default value is `False`.
- **`self_attention`** (`bool`): Optional. Specifies whether this is a self-attention layer. If `True`, `embed_dim`, `kdim`, and `vdim` must have the same value. Default value: `False`.
- **`encoder_decoder_attention`** (`bool`): Optional. Marks cross-attention between the encoder and decoder. The default value is `False`. In this scenario, the caller passes the output of the decoder self-attention layer as `query` and the encoder output as `key` and `value`.
- **`q_noise`** (`float`): Optional. The amount of quantization noise, default value is `0.0`.
- **`qn_block_size`** (`int`): Optional. Used for the block size in subsequent iPQ quantization, default value is `8`.

**Parameters of forward computation**

- **query** (`Tensor`): Query, with shape `(bsz * tgt_len, embed_dim)`.
- **key** (`Tensor`): The key, with shape `(bsz * s_len, kdim)`. If `kdim` is not specified, `embed_dim` is used.
- **value** (`Tensor`): The values, with shape `(bsz * s_len, vdim)`. If `vdim` is not specified, `embed_dim` is used.
- **bsz**, **tgt_len**, **s_len** (`int`): batch size, query sequence length, and key-value sequence length.
- **`key_padding_mask`** (`Tensor | None`): Optional. The additive mask used in attention computation. The example uses a mask with shape `(bsz * tgt_len, s_len * num_heads)`.

## Return Values

Returns `(attn, None)`, where `attn` is the attention output tensor with shape `(bsz * tgt_len, embed_dim)`. Call `_MHAConfig.set_fussion()` before use to enable the fused implementation.

## Example

In this example, the batch dimension and sequence dimension are flattened, setting the batch size to 16 and both the query and key-value sequence lengths to 64. After enabling the fused implementation, forward computation is performed on the NPU.

```python
import torch
import torch_npu
from torch_npu.contrib.module import MultiheadAttention
from torch_npu.contrib.module.multihead_attention import _MHAConfig

_MHAConfig.set_fussion()
torch.npu.config.allow_internal_format = True
model = MultiheadAttention(embed_dim=1024, num_heads=16, dropout=0.1,
                           kdim=1024, vdim=1024, self_attention=True,
                           encoder_decoder_attention=True).npu()
bsz, tgt_len, s_len = 16, 64, 64
FRACTAL_NZ = 29
query, key, value = [
    torch_npu.npu_format_cast(torch.rand(1024, 1024, device="npu", dtype=torch.float16), FRACTAL_NZ)
    for _ in range(3)
]
key_padding_mask = torch_npu.npu_format_cast(
    torch.zeros((bsz * tgt_len, s_len * 16), device="npu", dtype=torch.float16), 29
)
output, weights = model(query, key, value, bsz, tgt_len, s_len, key_padding_mask)
print(output.shape)
print(weights)
```

The sample output is as follows.

```text
torch.Size([1024, 1024])
None
```
