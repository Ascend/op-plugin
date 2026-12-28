# torch\_npu.npu\_moe\_re\_routing

## Supported Products

<!-- npu="A3" id1 -->
- <term>Atlas A3 products</term>: Supported
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 products</term>: Supported
<!-- end id2 -->

## Function

- Description: In the MoE network, after performing the All-to-All operation to obtain the tokens needed for computation from other cards, the tokens are rearranged according to the order of the experts.
    - MoE Network: Mixture of Experts (MoE) network, each layer contains multiple parallel 'expert' sub-networks, and a routing module determines which expert or experts handle each token.
    - **Token**: The fundamental unit of data processed by a model, typically a feature vector obtained by embedding a word or subword.
    - **Expert**: A subnetwork within an MoE architecture. In multi-device deployments, experts are distributed across different devices, with each device hosting several experts.
    - **`AlltoAll` operation**: A collective communication primitive in which each device partitions its local data according to the destination device and sends the corresponding data to all other devices while receiving data from all other devices.

- Formulas:

    $$SrcOffset=\sum_{r=0}^{cur\_rank-1}\sum_{e=0}^{E-1} C_{r,e} + \sum_{e=0}^{cur\_expert-1} C_{cur\_rank,e}$$

    $$DstOffset=\sum_{e=0}^{cur\_expert-1}\sum_{r=0}^{R-1} C_{r,e} + \sum_{r=0}^{cur\_rank-1} C_{r,cur\_expert}$$

    Here, $C_{r,e}$ is `expert_token_num_per_rank[r, e]`, $R$ is the number of source ranks (that is, the number of cards $N$), and $E$ is the number of experts on the current card. Indexing starts from 0, and the sum over an empty interval is 0.

    - `SrcOffset`: source offset of tokens to be moved, computed from the input `expert_token_num_per_rank`.
    - `DstOffset`: destination offset of tokens to be moved.
    - cur_rank is the vertical axis index of `expert_token_num_per_rank`, representing the original card where the token was located.
    - `cur_expert`: column index of `expert_token_num_per_rank`, representing the expert on the rank that processes the tokens.

- Process Description

    This operator is located at the **communication-computation transition stage** of the parallel inference process for an MoE model, as shown below:

    ```text
    Gating/TopK Routing
        ↓
    npu_moe_distribute_dispatch_v2  (AlltoAll distributes tokens to different devices)
        ↓
    npu_moe_re_routing  ← This operator: Rearranges tokens by expert
        ↓
    Expert FFN computation
        ↓
    npu_moe_distribute_combine_v2  (Aggregates results and returns them through AlltoAll)
    ```

  - Function Description:

    1. **Preceding stage**: `npu_moe_distribute_dispatch_v2` collects tokens from different devices through AlltoAll communication. At this point, the tokens are arranged in **source-rank order** in local memory.

    2. **Function of this operator**: Because each expert needs to process its assigned tokens contiguously and in batches, this operator converts the tokens from **source-rank order** to **expert order**, so that tokens assigned to the same expert are stored contiguously in memory. It also outputs `permute_token_idx`, which is used to restore the original token order after Expert computation is completed.

    3. **Following stage**: The Expert FFN layer sequentially reads contiguous data blocks from `permute_tokens` based on the number of tokens for each expert recorded in `expert_token_num` and performs computation.

    4. **Data restoration**: After Expert computation is completed, `npu_moe_distribute_combine_v2` uses the `permute_token_idx` output by this operator to aggregate and return the computation results along their original paths.

## Prototype

```python
torch_npu.npu_moe_re_routing(tokens, expert_token_num_per_rank, *, per_token_scales=None, expert_token_num_type=1, idx_type=0) -> (Tensor, Tensor, Tensor, Tensor)
```

## Parameters

> [!NOTE]  
> Variables used in tensor shapes:
>
> - `A`: indicates the number of tokens. The value is calculated as `Sum(expert_token_num_per_rank)`.
> - `H`: indicates the token length. The value range is: 0< `H` <16384.
> - `N`: indicates the number of ranks. The value is not limited.
> - `E`: indicates the number of experts on a rank. The value is not limited.

- **`tokens`** (`Tensor`): Required. Tokens to be rearranged. This parameter must be 2D with shape `(A, H)`. The data type can be `torch.float16`, `torch.bfloat16`, or `torch.int8`. The data layout can be ND.
- **expert\_token\_num\_per\_rank** (`Tensor`): Required. 2-dimensional matrix. The elements [i, j] in the matrix represent the number of tokens processed by expert j obtained from card i on the current card. Requirement is 2D, shape \[N, E], the data type can be `torch.int32` or `torch.int64`, data layout $ND$. Values must be greater than 0.
- **`*`**: Position delimiter used to distinguish positional arguments from keyword arguments. Variables before it are positional arguments and must be passed in order. Variables after it are optional keyword arguments that can be passed in any order using key-value pairs. If not specified, their default values are used.
- **per\_token\_scales** (`Tensor`): Optional parameter indicating the scale corresponding to each token, which needs to be rearranged with the token. Requirement is 1 dimension, shape is \[A], the data type can be `torch.float32`, data layout is $ND$.
- **`expert_token_num_type`** (`int`): Optional. Output mode of `expert_token_num`. The value `0` enables cumsum mode, and the value `1` (default) enables count mode. Currently, only the value `1` is supported.
- **`idx_type`** (`int`): Optional. Index type of the output `permute_token_idx`. The value `0` (default) enables gather indices, and the value `1` enables scatter indices. Currently, only the value `0` is supported.

## Return Values

- **`permute_tokens`** (`Tensor`): Rearranged tokens. This parameter must be 2D with shape `(A, H)`. The data type can be `torch.float16`, `torch.bfloat16`, or `torch.int8`. The data layout must be ND.
- **`permute_per_token_scales`** (`Tensor`): Rearranged `per_token_scales`. In scenarios where `per_token_scales` is not provided as input, this output is invalid. This parameter must be 1D with shape `(A,)`. The data type can be `torch.float32`. The data layout must be ND.
- **permute\_token\_idx** (`Tensor`): Indicates the index of each token in its original layout. Requirement is 1 dimension, shape is \[A], the data type can be `torch.int32`, data layout $ND$.
- **`expert_token_num`** (`Tensor`): Token count processed by each expert. This parameter must be 1D with shape `(E,)`. The data type can be `torch.int32` or `torch.int64`. The data layout must be ND.

## Constraints

- This API can be used in inference scenarios.
- This API supports both single-operator mode and graph mode.

## Example

- Single-operator call

    ```python
    # Reorder tokens and their corresponding scales according to the expert token counts on each rank, and return the reordering indices.
    import torch
    import torch_npu
    import random
    import copy
    import math

    tokens_num = 16384
    tokens_length = 7168
    rank_num = 16
    expert_num = 16
    tokens = torch.randint(low=-10, high = 20, size=(tokens_num, tokens_length), dtype=torch.int8)
    expert_token_num_per_rank = torch.ones(rank_num, expert_num, dtype = torch.int32)
    tokens_sum = 0
    for i in range(rank_num):
        for j in range(expert_num):
            if i == rank_num - 1 and j == expert_num - 1:
                expert_token_num_per_rank[i][j] = tokens_num - tokens_sum
                break
            if tokens_num >= rank_num * expert_num :
                floor = math.floor(tokens_num / (rank_num * expert_num))
                rand_num = random.randint(1, floor)
            elif tokens_sum >= tokens_num:
                rand_num = 0
            else:
                rand_int = tokens_num - tokens_sum
                rand_num = random.randint(0, rand_int)
            expert_token_num_per_rank[i][j] = rand_num
            tokens_sum += rand_num
    per_token_scales = torch.randn(tokens_num, dtype = torch.float32)
    expert_token_num_type = 1
    idx_type = 0
    tokens_npu = copy.deepcopy(tokens).npu()
    per_token_scales_npu = copy.deepcopy(per_token_scales).npu()
    expert_token_num_per_rank_npu = copy.deepcopy(expert_token_num_per_rank).npu()
    permute_tokens_npu, permute_per_token_scales_npu, permute_token_idx_npu, expert_token_num_npu = torch_npu.npu_moe_re_routing(tokens_npu, expert_token_num_per_rank_npu, per_token_scales=per_token_scales_npu, expert_token_num_type=expert_token_num_type, idx_type=idx_type)
    ```

- Graph mode call

    ```python
    # Encapsulate the steps of routing token rearrangement as a model, execute it through graph compilation, and read the new order.
    import torch
    import torch_npu
    import random
    import copy
    import math
    import torchair as tng
    from torchair.configs.compiler_config import CompilerConfig

    config = CompilerConfig()
    config.experimental_config.keep_inference_input_mutations = True
    npu_backend = tng.get_npu_backend(compiler_config=config)
    tokens_num = 16384
    tokens_length = 7168
    rank_num = 16
    expert_num = 16
    tokens = torch.randint(low=-10, high = 20, size=(tokens_num, tokens_length), dtype=torch.int8)
    expert_token_num_per_rank = torch.ones(rank_num, expert_num, dtype = torch.int32)
    tokens_sum = 0
    for i in range(rank_num):
        for j in range(expert_num):
            if i == rank_num - 1 and j == expert_num - 1:
                expert_token_num_per_rank[i][j] = tokens_num - tokens_sum
                break
            if tokens_num >= rank_num * expert_num :
                floor = math.floor(tokens_num / (rank_num * expert_num))
                rand_num = random.randint(1, floor)
            elif tokens_sum >= tokens_num:
                rand_num = 0
            else:
                rand_int = tokens_num - tokens_sum
                rand_num = random.randint(0, rand_int)
            expert_token_num_per_rank[i][j] = rand_num
            tokens_sum += rand_num
    per_token_scales = torch.randn(tokens_num, dtype = torch.float32)
    expert_token_num_type = 1
    idx_type = 0
    tokens_npu = copy.deepcopy(tokens).npu()
    per_token_scales_npu = copy.deepcopy(per_token_scales).npu()
    expert_token_num_per_rank_npu = copy.deepcopy(expert_token_num_per_rank).npu()

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
        def forward(self, tokens, expert_token_num_per_rank, per_token_scales=None, expert_token_num_type=1, idx_type=0):
            permute_tokens, permute_per_token_scales, permute_token_idx, expert_token_num = torch_npu.npu_moe_re_routing(tokens, expert_token_num_per_rank, per_token_scales=per_token_scales, expert_token_num_type=expert_token_num_type, idx_type=idx_type)
            return permute_tokens, permute_per_token_scales, permute_token_idx, expert_token_num

    model = Model().npu()
    model = torch.compile(model, backend=npu_backend, dynamic=False)
    permute_tokens_npu, permute_per_token_scales_npu, permute_token_idx_npu, expert_token_num_npu = model(tokens_npu, expert_token_num_per_rank_npu, per_token_scales_npu, expert_token_num_type, idx_type)
    ```
