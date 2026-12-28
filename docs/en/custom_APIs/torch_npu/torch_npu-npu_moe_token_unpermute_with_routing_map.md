# torch_npu.npu_moe_token_unpermute_with_routing_map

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

## Function

- Description: For permuted_tokens processed by permute computation, accumulate them back to the original unpermuted_tokens based on sorted_indices and routing_map, supporting the drop_and_pad padding mode.

- Formulas:

  $$
  topK\_num = permuted\_tokens.size(0) // restore\_shape[0]
  $$

  Here, `topK_num` is the maximum number of expert slots reserved for each token. When `drop_and_pad` is `False`, the actual number of experts selected by each token can be less than or equal to `topK_num`. Unused slots are represented by `-1` in `sorted_indices` and are skipped during computation.

  (1) When probs is not None and drop_and_pad is `True`:

  `num_experts = probs.shape[1]`,`capacity = sorted_indices.shape[0] // num_experts`.

  $$
  permuteProbs[i//capacity,sorted\_indices[i]]=probs[i]
  $$

  $$
  permuted\_tokens = permuted\_tokens * permuteProbs
  $$

  $$
  unpermuted\_tokens = zeros(restore\_shape, dtype=permuted\_tokens.dtype, device=permuted\_tokens.device)
  $$

  $$
  permuteTokenId, outIndex= sorted\_indices.sort(dim=-1)
  $$

  $$
  unpermuted\_tokens[permuteTokenId[i]] += permuted\_tokens[outIndex[i]]
  $$

  (2) When probs is not None and drop_and_pad is `False` (T is the transpose operation):

  $$
  permuteProbs = probs.T.maskedSelect(routing\_map.T)
  $$

  $$
  permuted\_tokens = permuted\_tokens * permuteProbs
  $$

  $$
  unpermuted\_tokens = zeros(restore\_shape, dtype=permuted\_tokens.dtype, device=permuted\_tokens.device)
  $$

  $$
  if \space sorted\_indices[i] >= 0:
      unpermuted\_tokens[i//topK\_num] += permuted\_tokens[sorted\_indices[i]] * permuteProbs[i]
  $$

  (3) When probs is None and drop_and_pad is `True`:

  $$
  permuteTokenId, outIndex= sorted\_indices.sort(dim=-1)
  $$

  $$
  unpermuted\_tokens[permuteTokenId[i]] += permuted\_tokens[outIndex[i]]
  $$

  (4) When probs is None and drop_and_pad is `False`:

  $$
  if \space sorted\_indices[i] >= 0:
      unpermuted\_tokens[i//topK\_num] += permuted\_tokens[sorted\_indices[i]]
  $$

> [!NOTE]
>
> - This API uses a non-deterministic implementation by default. Deterministic computation can be enabled through aclrtCtxSetSysParamOpt.

## Prototype

```python
torch_npu.npu_moe_token_unpermute_with_routing_map(permuted_tokens, sorted_indices, restore_shape, *, probs=None, routing_map=None, drop_and_pad=False) -> Tensor
```

## Parameters

- **`permuted_tokens`** (`Tensor`): Required. Input tokens after the permute computation. It must be a 2D tensor. When `drop_and_pad` is `False`, the shape is `(tokens_num * topK_num, hidden_size)`. When `drop_and_pad` is `True`, the shape is `(experts_num * capacity, hidden_size)`, where `capacity` is the number of tokens that each expert can process. The data type can be `torch.float16`, `torch.bfloat16`, or `torch.float32`. The data layout can be ND. Non-contiguous tensors are supported.
- **`sorted_indices`** (`Tensor`): Required. Mapping between each element in `permuted_tokens` and the token index and expert slot. It must be a 1D tensor. When `drop_and_pad` is `False`, the shape is `(tokens_num * topK_num)`, and index values are in the range `[0, tokens_num * topK_num - 1]`. The value `-1` indicates an invalid slot, which is skipped during computation. When `drop_and_pad` is `True`, the shape is `(experts_num * capacity)`, and index values are in the range `[0, tokens_num - 1]`. The data type can be `torch.int32`. The data layout can be ND. Non-contiguous tensors are supported.
- **`restore_shape`** (`int[]`): Required. Shape of the output unpermuted_tokens. The size is 2, that is, (tokens_num, hidden_size).

- **`*`**: Position delimiter used to distinguish positional arguments from keyword arguments. Variables before it are positional arguments and must be passed in order. Variables after it are optional keyword arguments that can be passed in any order using key-value pairs. If not specified, their default values are used.

- **`probs`** (`Tensor`): Optional. Weight of the result obtained after the token at the corresponding position is processed by the corresponding expert in the final result. The default value is `None`. A 2D tensor with the same shape as routing_map, that is, (tokens_num, experts_num). The data type can be `torch.float16`, `torch.bfloat16`, or `torch.float32`: the data type is the same as that of permuted_tokens, and when the data type of permuted_tokens is `torch.bfloat16`, probs also supports `torch.float32`. The data layout can be ND. Non-contiguous tensors are supported. When probs is `None`, routing_map does not need to be passed.
- **`routing_map`** (`Tensor`): Optional. Flag tensor indicating whether the token at the corresponding position is processed by the corresponding expert. Default value: `None`. A 2D tensor with shape (tokens_num, experts_num). The data type can be `torch.int8` or `torch.bool`: when the data type is `torch.int8`, the values can be 0 or 1. When the data type is `torch.bool`, the values can be true or false. The data layout can be ND. Non-contiguous tensors are supported. When probs is `None`, this parameter does not need to be passed.
- **`drop_and_pad`** (`bool`): Optional. Specifies whether to enable padded mode. Default value: `False`.
  - `False`: Padded mode is disabled.
  - `True`: Padded mode is enabled.

## Return Values

 `Tensor`

 Forward output result after the unpermute computation. A 2D tensor with shape restore_shape, that is, (tokens_num, hidden_size). The data type is the same as that of permuted_tokens. The data layout can be ND.

## Constraints

- This API supports inference and training scenarios.
- This API supports both single-operator mode and graph mode.
- This API uses a non-deterministic implementation by default. Deterministic computation can be enabled through aclrtCtxSetSysParamOpt.
- topK_num must be less than or equal to 512. When drop_and_pad is `False`, a maximum of topK_num expert slots are reserved for each token, the number of 1 or true values in each row of routing_map must be less than or equal to topK_num, and `-1` can be used in sorted_indices to indicate an invalid slot.
- The following scenarios will be intercepted in later versions. If a warning is displayed, rectification is recommended:
  - drop_and_pad is `True` and topK_num is greater than experts_num.
  - drop_and_pad is `True` and capacity is greater than tokens_num.
  - The data type or shape of routing_map does not meet the requirements.
  - The input tensor's data layout is not ND.

## Example

- Single-operator call

    ```python
    # Merge the reordered expert outputs back to their original token positions according to the routing map.
    import torch
    import torch_npu

    permuted_tokens = torch.tensor([[1, 1, 1, 1], [2, 2, 2, 2]], dtype=torch.float16, device='npu')
    sorted_indices = torch.tensor([0, 1], dtype=torch.int32, device='npu')
    routing_map = torch.tensor([[1, 0], [0, 1]], dtype=torch.int8, device='npu')
    probs = torch.tensor([[1, 0], [0, 1]], dtype=torch.float16, device='npu')
    unpermuted_tokens = torch_npu.npu_moe_token_unpermute_with_routing_map(
        permuted_tokens, sorted_indices, [2, 4], probs=probs, routing_map=routing_map)
    print(unpermuted_tokens)
    ```

    The output example is as follows:

    ```text
    tensor([[1., 1., 1., 1.],
            [2., 2., 2., 2.]], device='npu:0', dtype=torch.float16)
    ```

    drop_and_pad mode call

    ```python
    # Merge the expert outputs processed by drop-and-pad according to the routing map, and display the restored tokens.
    import torch
    import torch_npu

    permuted_tokens = torch.tensor([[1, 1, 1, 1], [2, 2, 2, 2]], dtype=torch.float16, device='npu')
    sorted_indices = torch.tensor([0, 1], dtype=torch.int32, device='npu')
    routing_map = torch.tensor([[1, 0], [0, 1]], dtype=torch.int8, device='npu')
    probs = torch.tensor([[0.5, 0], [0, 0.5]], dtype=torch.float16, device='npu')
    unpermuted_tokens = torch_npu.npu_moe_token_unpermute_with_routing_map(
        permuted_tokens, sorted_indices, [2, 4], probs=probs, routing_map=routing_map, drop_and_pad=True)
    print(unpermuted_tokens)
    ```

    The output example is as follows:

    ```text
    tensor([[0.5000, 0.5000, 0.5000, 0.5000],
            [1.0000, 1.0000, 1.0000, 1.0000]], device='npu:0', dtype=torch.float16)
    ```

- Graph mode call

    ```python
    import torch
    import torch_npu
    import torchair

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
        def forward(self, permuted_tokens, sorted_indices, restore_shape, probs=None, routing_map=None, drop_and_pad=False):
            return torch_npu.npu_moe_token_unpermute_with_routing_map(permuted_tokens, sorted_indices, restore_shape,
                                                                      probs=probs, routing_map=routing_map,
                                                                      drop_and_pad=drop_and_pad)
    # Instantiate the model.
    model = Model().npu()
    # Obtain the default NPU backend from TorchAir.
    config = torchair.CompilerConfig()
    npu_backend = torchair.get_npu_backend(compiler_config=config)
    # Use the TorchAir backend to compile the model.
    model = torch.compile(model, backend=npu_backend)

    # Generate random data and send it to the NPU.
    permuted_tokens = torch.tensor([[1, 1, 1, 1], [2, 2, 2, 2]], dtype=torch.float16).npu()
    sorted_indices = torch.tensor([0, 1], dtype=torch.int32).npu()
    routing_map = torch.tensor([[1, 0], [0, 1]], dtype=torch.int8).npu()
    probs = torch.tensor([[1, 0], [0, 1]], dtype=torch.float16).npu()

    # Call the MoeTokenUnpermuteWithRoutingMap operator.
    unpermuted_tokens = model(permuted_tokens, sorted_indices, [2, 4], probs=probs, routing_map=routing_map)
    ```
