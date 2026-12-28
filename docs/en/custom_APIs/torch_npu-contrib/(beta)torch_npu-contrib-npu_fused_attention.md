# (beta) torch_npu.contrib.npu_fused_attention

> [!NOTICE]  
> This API has been deprecated. The underlying operator kernel implementation is no longer maintained, and performance, accuracy, and other metrics cannot be guaranteed. You are advised to use torch_npu.npu_linear and torch_npu.npu_fusion_attention in combination.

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

Implementation of BERT self-attention fusion.

## Prototype

```python
torch_npu.contrib.npu_fused_attention(hidden_states, attention_mask, query_kernel, key_kernel, value_kernel, query_bias, key_bias, value_bias, scale=1, keep_prob=0)
```

## Parameters

- **`hidden_states`** (`Tensor`): Required. The hidden states from the last layer. The data layout can be FRACTAL_NZ. The shape is 2-dimensional, where the 0th dimension must be a multiple of 32, and the 1st dimension supports 768 or 1024.
- **`attention_mask`** (`Tensor`): Required. A mask tensor used to mask token positions that do not need to participate in attention computation (such as padding positions). The data layout can be FRACTAL_NZ. The shape is 4-dimensional, with shape $(B, 1, S, S)$, where B is the batch size and S is the sequence length.
- **`query_kernel`** (`Tensor`): Required. The weight matrix for the query. The data layout can be FRACTAL_NZ. The shape is 2-dimensional, with the 0th dimension supporting 768 or 1024.
- **`key_kernel`** (`Tensor`): Required. The weight matrix for the key. The data layout can be FRACTAL_NZ. The shape is 2-dimensional, with the 0th dimension supporting 768 or 1024.
- **`value_kernel`** (`Tensor`): Required. The weight matrix for value. The data layout can be FRACTAL_NZ. The shape is 2-dimensional, with the 0th dimension supporting 768 or 1024.
- **`query_bias`** (`Tensor`): Required. Bias of the query projection. It is a 1D tensor whose length equals the number of output features of the query projection. The data layout can be ND.
- **`key_bias`** (`Tensor`): Required. Bias of the key projection. It is a 1D tensor whose length equals the number of output features of the key projection. The data layout can be ND.
- **`value_bias`** (`Tensor`): Required. Bias of the value projection. It is a 1D tensor whose length equals the number of output features of the value projection. The data layout can be ND.
- **`scale`** (`float`): Optional. The scaling factor applied to the attention scores, with a default value of `1`. The operator receives this factor in `float16`. Scaled dot-product attention usually takes `1 / sqrt(head_dim)`, where `head_dim` is the dimension of the attention head.
- **keep_prob** (`float`): Indicates the probability of keeping elements in dropout, equal to `1 - drop_rate`. The default value is `0`.

## Return Values

`Tensor`

The result of self-attention.

## Example

The following constructs a sequence of length 32, a 768-dimensional hidden state, an all-zero mask, and the tensors required for Q/K/V projection.

```python
import torch
import torch_npu

# Convert tensors to the internal formats required by the operator.
torch.npu.config.allow_internal_format = True
batch, seq_len, hidden_size = 1, 32, 768
options = {"device": "npu", "dtype": torch.float16}
fractal_nz = 29

hidden = torch_npu.npu_format_cast(
    torch.randn(batch * seq_len, hidden_size, **options), fractal_nz
)
mask = torch_npu.npu_format_cast(
    torch.zeros(batch, 1, seq_len, seq_len, **options), fractal_nz
)
weight = torch_npu.npu_format_cast(torch.eye(hidden_size, **options), fractal_nz)
bias = torch.zeros(hidden_size, **options)

# Use the same weights and biases for Q/K/V, with a scaling factor of 1 / sqrt(64).
context = torch_npu.contrib.npu_fused_attention(
    hidden, mask, weight, weight, weight, bias, bias, bias, 0.125, 0.0
)
print(context.shape)
```

The shape of `context` is `(batch * seq_len, hidden_size)`.
