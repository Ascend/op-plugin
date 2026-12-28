# torch_npu.npu_moe_token_permute_with_routing_map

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

- Description: The permute computation of Mixture of Experts (MoE), which passes the token and expert labels as a routing_map, and sorts the tokens after broadcasting them with the optional probs according to the routing_map.

- Formulas: tokens_num is the size of dimension 0 of routing_map, and experts_num is the size of dimension 1 of routing_map.

  When drop_and_pad is `False`:

  $$
  expertIndex=arange(tokens\_num).expand(experts\_num, -1)
  $$

  $$
  sortedIndicesFirst=expertIndex.masked\_select(routingMap.T)
  $$

  $$
  sortedIndicesOut=argsort(sortedIndicesFirst)
  $$

  $$
  topK = num\_out\_tokens // tokens\_num
  $$

  $$
  outToken = topK * tokens\_num
  $$

  $$
  permutedTokensOut[sortedIndicesOut[i]]=tokens[i//topK]
  $$

  If probs is not None:

  $$
  permuteProbsOutOptional=probsOptional.T.masked\_select(routingMap.T)
  $$

  When drop_and_pad is `True`:

  $$
  capacity = num\_out\_tokens // experts\_num
  $$

  $$
  outToken = capacity * experts\_num
  $$

  $$
  sortedIndicesOut = argsort(routingMap.T, dim=-1, descending=True, stable=True)[:, :capacity]
  $$

  $$
  permutedTokensOut = tokens.index\_select(0, sortedIndicesOut.reshape(-1))
  $$

  If probs is not None:

  $$
  probs\_T\_1D = probsOptional.T.reshape(-1)
  $$

  $$
  indices\_dim0 = arange(experts\_num).view(experts\_num, 1)
  $$

  $$
  indices\_dim1 = sortedIndicesOut.view(experts\_num, capacity)
  $$

  $$
  indices\_1D = (indices\_dim0 * tokens\_num + indices\_dim1).view(-1)
  $$

  $$
  permuteProbsOutOptional = probs\_T\_1D.index\_select(0, indices\_1D)
  $$

> [!NOTE]
>
> - This API uses deterministic computation.
> - In non-drop_and_pad mode, the number of 1 or true values in each row of routing_map must be fixed (recorded as topK) and must be consistent with num_out_tokens // tokens_num.

## Prototype

```python
torch_npu.npu_moe_token_permute_with_routing_map(tokens, routing_map, *, probs=None, num_out_tokens=None, drop_and_pad=False) -> (Tensor, Tensor, Tensor)
```

## Parameters

- **`tokens`** (`Tensor`): Required. Input token features. It must be a 2D tensor with shape (tokens_num, hidden_size). Empty tensors are supported. The data type can be `torch.float16`, `torch.bfloat16`, or `torch.float32`, and data layouts supported are $ND$. Non-contiguous tensors are also supported.
- **`routing_map`** (`Tensor`): Required. Mapping from tokens to experts. It should be a 2D tensor with shape (tokens_num, experts_num). Empty tensors are supported. The data type can be `torch.int8` or `torch.bool`: when the data type is `torch.int8`, values can be 0 or 1. When the data type is `torch.bool`, values can be true or false. The data layout can be $ND$ and non-contiguous tensors are supported.
  - In non-drop_and_pad mode, the number of 1 or true values in each row must be fixed. This number is recorded as topK.

- **`*`**: Position delimiter used to distinguish positional arguments from keyword arguments. Variables before it are positional arguments and must be passed in order. Variables after it are optional keyword arguments that can be passed in any order using key-value pairs. If not specified, their default values are used.

- **`probs`** (`Tensor`): Optional. Probability value corresponding to the routing_map, default value is `None`. Supports null tensor. The number of elements must be the same as routing_map (shape is (tokens_num, experts_num)). The data type can be `torch.float16`, `torch.bfloat16`, or `torch.float32`: Only when probs data type is `torch.float32` and tokens is `torch.bfloat16` can the probs data type differ from tokens; other scenarios require probs data type to match tokens. The data layout can be $ND$ and non-contiguous tensor. When probs is `None`, the output permuted_probs is null.

- **`num_out_tokens`** (`int`): Optional. Number of valid output tokens, used to calculate topK and capacity. The default value is `None`, which is equivalent to tokens_num. The value range is [0, tokens_num \* experts_num].
  - In non-drop_and_pad mode, topK = num_out_tokens // tokens_num, and the actual number of output tokens outToken = topK \* tokens_num.
  - In drop_and_pad mode, capacity = num_out_tokens // experts_num, and the actual number of output tokens outToken = capacity \* experts_num.

- **`drop_and_pad`** (`bool`): Optional. Specifies whether to enable dropAndPad mode. Default value: `False`.
  - `False`: Non-dropAndPad mode.
  - `True`: dropAndPad mode. Each expert selects tokens according to a fixed capacity, and the insufficient part is padded.

## Return Values

- **`permuted_tokens`** (`Tensor`): Tokens that have been expanded, sorted, and filtered according to the routing_map. It is required to be a 2D tensor with shape (outToken, hidden_size). The data type is the same as tokens, and the data layout can be $ND$.
- **`permuted_probs`** (`Tensor`): `probs` sorted and filtered according to `routing_map`. This parameter must be a 1D tensor with shape `(outToken)` and has the same data type as `probs`. This output is empty when `probs` is `None`.
- **`sorted_indices`** (`Tensor`): the mapping between permuted_tokens and tokens. It is required to be a 1D tensor with shape (outToken), data type supporting `torch.int32`, and data layout supporting $ND$. In non-drop_and_pad mode, sorted_indices[i] indicates the position of the (i // topK)-th row of tokens in permuted_tokens, that is, permuted_tokens[sorted_indices[i]] = tokens[i // topK].

## Constraints

- This API supports inference and training scenarios.
- This API supports both single-operator mode and graph mode.
- This API uses deterministic computation.

- Because lossless float-to-int conversion is required, tokens_num and experts_num must be less than 16777215.
- When drop_and_pad is `False`, the number of 1 or true values in each row of routing_map must be fixed and less than 512, topK (num_out_tokens // tokens_num) must be less than 512, and topK \* tokens_num must be less than 16777215.

## Example

- Single-operator call

    ```python
    >>> import torch
    >>> import torch_npu
    >>>
    >>> tokens = torch.tensor([[0.1, 0.1, 0.1, 0.1],
    ...                        [0.2, 0.2, 0.2, 0.2],
    ...                        [0.3, 0.3, 0.3, 0.3]], dtype=torch.float16, device='npu')
    >>> routing_map = torch.ones((3, 2), dtype=torch.int8, device='npu')
    >>> permuted_tokens, _, sorted_indices = torch_npu.npu_moe_token_permute_with_routing_map(tokens, routing_map, num_out_tokens=6)
    >>> permuted_tokens
    tensor([[0.1000, 0.1000, 0.1000, 0.1000],
            [0.2000, 0.2000, 0.2000, 0.2000],
            [0.3000, 0.3000, 0.3000, 0.3000],
            [0.1000, 0.1000, 0.1000, 0.1000],
            [0.2000, 0.2000, 0.2000, 0.2000],
            [0.3000, 0.3000, 0.3000, 0.3000]], device='npu:0', dtype=torch.float16)
    >>> sorted_indices
    tensor([0, 3, 1, 4, 2, 5], device='npu:0', dtype=torch.int32)
    >>> permuted_tokens[sorted_indices]
    tensor([[0.1000, 0.1000, 0.1000, 0.1000],
            [0.1000, 0.1000, 0.1000, 0.1000],
            [0.2000, 0.2000, 0.2000, 0.2000],
            [0.2000, 0.2000, 0.2000, 0.2000],
            [0.3000, 0.3000, 0.3000, 0.3000],
            [0.3000, 0.3000, 0.3000, 0.3000]], device='npu:0', dtype=torch.float16)
    ```

    Specify probs for the permute computation:

    ```python
    >>> probs = torch.tensor([[0.5, 0.3], [0.4, 0.6], [0.2, 0.8]], dtype=torch.float16, device='npu')
    >>> permuted_tokens, permuted_probs, sorted_indices = torch_npu.npu_moe_token_permute_with_routing_map(
    ...     tokens, routing_map, probs=probs, num_out_tokens=6)
    >>> permuted_probs
    tensor([0.5000, 0.4000, 0.2000, 0.3000, 0.6000, 0.8000], device='npu:0',
           dtype=torch.float16)
    ```

    drop_and_pad mode call

    ```python
    >>> permuted_tokens, _, sorted_indices = torch_npu.npu_moe_token_permute_with_routing_map(
    ...     tokens, routing_map, num_out_tokens=4, drop_and_pad=True)
    >>> permuted_tokens.shape, sorted_indices.shape
    (torch.Size([4, 4]), torch.Size([4]))
    ```

- Graph mode call

    This example passes `probs` with the same shape as `routing_map`, and obtains the permuted tokens, probabilities, and indices simultaneously in graph mode.

    ```python
    import torch
    import torch_npu
    import torchair

    class Model(torch.nn.Module):
        def forward(self, tokens, routing_map, probs, num_out_tokens):
            return torch_npu.npu_moe_token_permute_with_routing_map(
                tokens, routing_map, probs=probs, num_out_tokens=num_out_tokens
            )

    config = torchair.CompilerConfig()
    npu_backend = torchair.get_npu_backend(compiler_config=config)
    model = torch.compile(Model().npu(), backend=npu_backend)

    tokens = torch.tensor([[0.1, 0.1, 0.1, 0.1],
                           [0.2, 0.2, 0.2, 0.2],
                           [0.3, 0.3, 0.3, 0.3]], dtype=torch.float16, device="npu")
    routing_map = torch.ones((3, 2), dtype=torch.int8, device="npu")
    probs = torch.tensor([[0.1, 0.9], [0.4, 0.6], [0.8, 0.2]], dtype=torch.float16, device="npu")

    permuted_tokens, permuted_probs, sorted_indices = model(tokens, routing_map, probs, num_out_tokens=6)
    print(permuted_probs.cpu())
    print(sorted_indices.cpu())
    ```

    The first row lists the permuted probabilities in expert order, and the second row gives the position of each token replica in `permuted_tokens`.

    ```text
    tensor([0.1000, 0.3999, 0.7998, 0.8999, 0.6001, 0.2000], dtype=torch.float16)
    tensor([0, 3, 1, 4, 2, 5], dtype=torch.int32)
    ```
