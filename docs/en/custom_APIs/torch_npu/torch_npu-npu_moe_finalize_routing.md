# torch_npu.npu_moe_finalize_routing

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 products</term>: Supported
<!-- end id2 -->

## Function

- Description: merges the output results of the MoE FFN (feedforward neural network) at the end of the MoE computation.

- Formulas:

    $$
    expertid = expertForSourceRow[i,k] \\
    out(i,j) = skip1_{i,j} + skip2_{i,j} + \sum_{k=0}^{K-1}(scales_{i,k} * (expandPermutedRows_{expandedSrcToDstRow_{src(i,k)},j} + bias_{expertid,j}))
    $$

    $K$ is the number of experts selected per token, $num\_rows$ is the original number of tokens. If `drop_pad_mode` is 0 or 1, arrange by column: $src(i,k) = i + k\cdot num\_rows$. If 2 or 3, arrange by row, $src(i,k) = i\cdot K + k$.

- Equivalent computation logic:

    ```python
    import numpy as np
    from copy import deepcopy   

    def generate_input_data(expert_num=16, token_len=10, top_k=4, num_rows=50):
        expanded_permuted_rows = np.random.randn(num_rows * top_k, token_len).astype(np.float32)
        skip1 = np.random.randn(num_rows, token_len).astype(np.float32)
        skip2 = np.random.randn(num_rows, token_len).astype(np.float32)
        bias = np.random.randn(expert_num, token_len).astype(np.float32)
        scales = np.random.randn(num_rows, top_k).astype(np.float32)
        expanded_src_to_dst_row = np.arange(num_rows * top_k).astype(np.int32)
        np.random.shuffle(expanded_src_to_dst_row)
        expert_for_source_row = np.random.randint(low=0, high=expert_num, size=(num_rows, top_k)).astype(np.int32)
        return expanded_permuted_rows, skip1, skip2, bias, scales,expanded_src_to_dst_row, expert_for_source_row

    def generate_input_data_drop_pad(expert_num=16, token_len=10, c=20, top_k=4, num_rows=50):
        expanded_permuted_rows = np.random.randn(expert_num, c, token_len).astype(np.float32)
        skip1 = np.random.randn(num_rows, token_len).astype(np.float32)
        skip2 = np.random.randn(num_rows, token_len).astype(np.float32)
        bias = np.random.randn(expert_num, token_len).astype(np.float32)
        scales = None
        expanded_src_to_dst_row = np.arange(num_rows * top_k).astype(np.int32)
        np.random.shuffle(expanded_src_to_dst_row)
        # -1 indicates that the expert output for this token is discarded.
        expanded_src_to_dst_row[0] = -1
        expert_for_source_row = np.random.randint(low=0, high=expert_num, size=(num_rows, top_k)).astype(np.int32) 
        return expanded_permuted_rows, skip1, skip2, bias, scales,expanded_src_to_dst_row, expert_for_source_row


    def moe_finalize_routing_np(expanded_permuted_rows: np.array,skip1: np.array,skip2: np.array ,bias: np.array ,scales: np.array ,expanded_src_to_dst_row: np.array ,expert_for_source_row: np.array, k=1):
        NK = expanded_src_to_dst_row.shape[0]
        K = k if scales is None else scales.shape[1]
        num_rows = NK // K
        H = expanded_permuted_rows.shape[-1]
        expanded_permuted_rows = expanded_permuted_rows.reshape(-1, H)
        if (skip1 is not None) and (skip2 is not None):
            out = skip1 + skip2
        elif (skip2 is not None) and (skip1 is None):
            out = deepcopy(skip2)
        elif (skip2 is None) and (skip1 is not None):
            out = deepcopy(skip1)
        else:
            out = np.zeros([num_rows, H])
        for i in range(num_rows):
            for k in range(K):
                value = expanded_src_to_dst_row[k * num_rows + i]
                if value == -1:
                    dst_row = 0
                else:
                    dst_row = expanded_permuted_rows[value, :]
                expert_id = expert_for_source_row[i, k]

                scalesV = 1.0
                if scales is not None:
                    scalesV = scales[i, k]
                if bias is not None:
                    out[i, :] += scalesV * (dst_row + bias[expert_id, :])
                else:
                    out[i, :] += scalesV * dst_row
        return out

    if __name__ == "__main__":
        #test_moe_finalize_routing
        expanded_permuted_rows, skip1, skip2, bias, scales,expanded_src_to_dst_row, expert_for_source_row = generate_input_data(expert_num=16, token_len=5, top_k=4, num_rows=5)
        out1 = moe_finalize_routing_np(expanded_permuted_rows, skip1, skip2, bias, scales,expanded_src_to_dst_row, expert_for_source_row)
        print(f"\nout with moe finalize routing:{out1}")
        #moe_finalize_routing_np_drop_pad
        expanded_permuted_rows, skip1, skip2, bias, scales,expanded_src_to_dst_row, expert_for_source_row = generate_input_data_drop_pad(expert_num=16, token_len=5, top_k=1, num_rows=20)
        out2 = moe_finalize_routing_np(expanded_permuted_rows, skip1, skip2, bias, scales,expanded_src_to_dst_row, expert_for_source_row)
        print(f"\nout with moe finalize routing drop pad:{out2}")  
    ```

## Prototype

```python
torch_npu.npu_moe_finalize_routing(expanded_permuted_rows, skip1, skip2, bias, scales, expanded_src_to_dst_row, expert_for_source_row, drop_pad_mode=0, k=1) -> Tensor
```

## Parameters
>
> [!NOTE]  
> Description of the symbols in the shapes:
>
> - $NUM\_ROWS$: number of rows.
> - $K$: $K$ experts are selected from all experts $E$.
> - $H$: length of each token sequence, that is, the number of columns.
> - $E$: represents the number of experts, $E$ needs to be greater than or equal to $K$.
> - $C$: Represents the threshold of an expert's ability to handle the number of tokens.

- **`expanded_permuted_rows`** (`Tensor`): Required. Result after expert processing, $expandPermutedRows$ in the formula. This parameter must be a 2D or 3D tensor: it is 3D when `drop_pad_mode` is `1` or `3`. The data type can be `torch.float16`, `torch.bfloat16`, or `torch.float32`. The data layout must be ND. When `drop_pad_mode` is `0` or `2`, the shape is `(NUM_ROWS * K, H)`. When `drop_pad_mode` is `1` or `3`, the shape is `(E, C, H)`.
- **`skip1`** (`Tensor`): Required. This parameter can be set to `None`. The first input parameter for summation, $skip1$ in the formula. This parameter must be a 2D tensor. The data type must be identical to that of `expanded_permuted_rows`. The shape must be identical to the shape of the output `out`.
- **`skip2`** (`Tensor`): Required. This parameter can be set to `None`. The second input parameter for summation, $skip2$ in the formula. This parameter must be a 2D tensor. The data type must be identical to that of `expanded_permuted_rows`. The shape must be identical to the shape of the output `out`. When `skip1` is `None`, `skip2` must also be `None`.
- **`bias`** (`Tensor`): Required. Can be None. Corresponds to the $bias$ in the formula, representing the expert's bias. Must be a 2-dimensional tensor, with a data type consistent with `expanded_permuted_rows`. Shape supports $(E, H)$.
- **`scales`** (`Tensor`): Required. Allowed to be `None`, $scales$ in the formula, expert weight, required to be a 2D tensor, data type must match `expanded_permuted_rows`, shape supports $(NUM\_ROWS, K)$. When `scales` is None, `K` is obtained via parameter `k`.
- **`expanded_src_to_dst_row`** (`Tensor`): Required. Index of each expert processing result, $expandedSrcToDstRow$ in the formula. This parameter must be a 1D tensor. The data type is `torch.int32`. The shape can be `(NUM_ROWS * K,)`. When `drop_pad_mode` is `0` or `2`, the value range of the tensor is `[0, NUM_ROWS * K - 1]`. When `drop_pad_mode` is `1` or `3`, the value range of the tensor is `[-1, E * C - 1]`.
- **`expert_for_source_row`** (`Tensor`): Required. Allowed to be None, $expertForSourceRow$ in the formula, expert number per row processed, requires a 2D tensor, the data type can be `torch.int32`. shape supports $(NUM\_ROWS, K)$, and the tensor range is [0, E-1].
- **`drop_pad_mode`** (`int`): Optional. Specifies whether to enable drop-pad mode and the layout of `expanded_src_to_dst_row`. Valid values are `0`, `1`, `2`, or `3`. The default value is `0`.
     - 0 indicates the drop-less mode, and `expanded_src_to_dst_row` is arranged by column.
     - 1 indicates the drop mode, and `expanded_src_to_dst_row` is arranged by column.
     - 2 indicates the drop-less mode, and `expanded_src_to_dst_row` is arranged by row.
     - 3 indicates the drop mode, and `expanded_src_to_dst_row` is arranged by row.
- **`k`** (`int`): Optional. Number of top-K experts. The default value is `1`. When `scales` is None, the `k` value must be explicitly passed.

## Return Values

`Tensor`

Output parameter `out`, representing the final merged output result of the MoE FFN. Two dimensions are supported, the shape $(NUM\_ROWS, H)$ is supported, and the dtype is the same as that of expanded_permuted_rows.

## Constraints

- This API can be used only in inference scenarios.
- This API supports single-operator mode and graph mode.

## Example

- Single-operator call
    - Drop-less mode call example

        ```python
        # In the drop less scenario, reassemble the expert outputs back to the original token order according to the rearranged index.
        import torch
        import torch_npu
        expert_num = 16
        token_len = 10
        top_k = 4
        num_rows = 50
        device = torch.device('npu')
        dtype = torch.float32
        expanded_permuted_rows = torch.randn((num_rows * top_k, token_len), device=device, dtype=dtype)
        skip1 = torch.randn((num_rows, token_len), device=device, dtype=dtype)
        skip2 = torch.randn((num_rows, token_len), device=device, dtype=dtype)
        bias = torch.randn((expert_num, token_len), device=device, dtype=dtype)
        scales = torch.randn((num_rows, top_k), device=device, dtype=dtype)
        expert_for_source_row = torch.randint(low=0, high=expert_num, size=(num_rows, top_k), device=device, dtype=torch.int32)
        expanded_src_to_dst_row = torch.randint(low=0, high=num_rows * top_k, size=(num_rows * top_k,), device=device, dtype=torch.int32)
        drop_pad_mode = 0
        output = torch_npu.npu_moe_finalize_routing(expanded_permuted_rows, skip1, skip2, bias, scales, expanded_src_to_dst_row, expert_for_source_row, drop_pad_mode)
        ```

    - Drop-pad mode call example

        ```python
        # The drop pad scenario uses the given indices and weights to combine the padded expert outputs.
        import torch
        import torch_npu
        expert_num = 16
        token_len = 10
        top_k = 4
        num_rows = 50
        expert_capacity = 8
        device = torch.device('npu')
        dtype = torch.float32
        expanded_permuted_rows = torch.randn((expert_num, expert_capacity, token_len), device=device, dtype=dtype)
        skip1 = torch.randn((num_rows, token_len), device=device, dtype=dtype)
        skip2 = torch.randn((num_rows, token_len), device=device, dtype=dtype)
        bias = torch.randn((expert_num, token_len), device=device, dtype=dtype)
        scales = torch.randn((num_rows, top_k), device=device, dtype=dtype)
        expert_for_source_row = torch.randint(low=0, high=expert_num, size=(num_rows, top_k), device=device, dtype=torch.int32)
        expanded_src_to_dst_row = torch.randint(low=-1, high=expert_num * expert_capacity - 1, size=(num_rows * top_k,), device=device, dtype=torch.int32)
        drop_pad_mode = 1
        output = torch_npu.npu_moe_finalize_routing(expanded_permuted_rows, skip1, skip2, bias, scales, expanded_src_to_dst_row, expert_for_source_row, drop_pad_mode)
        ```

- Graph mode call

    ```python
    # Encapsulate the merging process of expert routing results as a model, and use TorchAir to compile and execute it.
    import torch
    import torch.nn as nn
    import torch_npu
    import torchair as tng
    from torchair.configs.compiler_config import CompilerConfig

    config = CompilerConfig()
    npu_backend = tng.get_npu_backend(compiler_config=config)

    class GMMModel(nn.Module):
        def __init__(self):
            super().__init__()

        def forward(self, expanded_permuted_rows, skip1, skip2, bias, scales, expanded_src_to_dst_row, expert_for_source_row, drop_pad_mode):
            return torch_npu.npu_moe_finalize_routing(expanded_permuted_rows, skip1, skip2, bias, scales, expanded_src_to_dst_row, expert_for_source_row, drop_pad_mode)

    def main():
        expert_num = 16
        token_len = 10
        top_k = 4
        num_rows = 50
        device =torch.device('npu')
        dtype = torch.float32

        expanded_permuted_rows = torch.randn((num_rows * top_k, token_len), device=device, dtype=dtype)
        skip1 = torch.randn((num_rows, token_len), device=device, dtype=dtype)
        skip2 = torch.randn((num_rows, token_len), device=device, dtype=dtype)
        bias = torch.randn((expert_num, token_len), device=device, dtype=dtype)
        scales = torch.randn((num_rows, top_k), device=device, dtype=dtype)
        expert_for_source_row = torch.randint(low=0, high=expert_num, size=(num_rows, top_k), device=device, dtype=torch.int32)
        expanded_src_to_dst_row = torch.randint(low=0, high=num_rows * top_k, size=(num_rows * top_k,), device=device, dtype=torch.int32)
        drop_pad_mode = 0

        model = GMMModel().npu()
        model = torch.compile(model, backend=npu_backend, dynamic=False)

        custom_output = model(expanded_permuted_rows, skip1, skip2, bias, scales, expanded_src_to_dst_row, expert_for_source_row, drop_pad_mode)
        print(custom_output.shape, custom_output.dtype)

    if __name__ == '__main__':
        main()
    ```

    The output example is as follows:

    ```text
    torch.Size([50, 10]) torch.float32
    ```
