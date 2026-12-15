# torch_npu.npu_advance_step_flashattn

## Supported Products

<!-- npu="A3" id1 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2 -->

## Function

- Implements the `advance_step_flashattn` functionality from the vLLM library on the NPU. It performs in-place updates of `input_tokens`, `input_positions`, `seq_lens`, and `slot_mapping` during each generation step.
- Non-speculative decoding scenarios: $blockIdx$ represents the hardware execution core index.
     $$
     blockTablesStride = blockTables.stride(0) \\
     inputTokens[blockIdx] = sampledTokenIds[blockIdx] \\
     inputPositions[blockIdx] = seqLens[blockIdx] \\
     seqLens[blockIdx] = seqLens[blockIdx] + 1 \\

     slotMapping[blockIdx] = ({blockTables}[blockIdx] + blockTablesStride * blockIdx) * blockSize + (seqLens[blockIdx]\%blockSize)
     $$

- Speculative decoding scenarios: $i$ represents the index of the active request, and $inputTokens$ is treated as a two-dimensional view with shape `[num_seqs, 1 + spec_num]`.
     $$
     lastToken = \text{last valid token of each request in }sampledTokenIds \\
     blockTablesStride = blockTables.stride(0) \\
     inputTokens[:numSeqs, 0] = lastToken \\
     inputTokens[:numSeqs, 1:] = specToken \\
     inputPositions[i] = inputPositions[i] + 1 + acceptedNum[i] \\
     seqLens[i] = inputPositions[i] + 1 \\
     slotMapping[i] = ({blockTables}[i] + blockTablesStride * i) * blockSize + (inputPositions[i]\%blockSize)
     $$

## Prototype

```python
torch_npu.npu_advance_step_flashattn(input_tokens, sampled_token_ids, input_positions, seq_lens, slot_mapping, block_tables, num_seqs, num_queries, block_size, *, spec_token=None, accepted_num=None) -> ()
```

## Parameters

- **`input_tokens`** (`Tensor`): Required. Input/output tensor, the output $inputTokens$ in the formula, used to update the token values in the vLLM model. The data type can be `torch.int64`. For non-speculative decoding scenarios, the shape is `[num_seqs]`. For speculative decoding scenarios, the shape is `[num_seqs * (1 + spec_num)]`. Empty tensors are not supported, and the value range is positive integers greater than 0.
- **`sampled_token_ids`** (`Tensor`): Required. Input tensor that stores token IDs, $sampledTokenIds$ in the formula. The data type can be `torch.int64`. In non-speculative decoding scenarios, the shape is `[num_queries, 1]`. In speculative decoding scenarios, the shape is `[num_seqs, 1 + spec_num]`. Empty tensors are not supported, and the values must be positive integers greater than 0.
- **`input_positions`** (`Tensor`): Required. Input/output tensor, the output $inputPositions$ in the formula, used to record the index of tokens. The data type can be `torch.int64`. In non-speculative decoding scenarios, the shape is `[num_seqs]`. In speculative decoding scenarios, the shape is `[num_seqs * (1 + spec_num)]`. Empty tensors are not supported, and values must be positive integers greater than 0.
- **`seq_lens`** (`Tensor`): Required. Input/output tensor, the input/output $seqLens$ in the formula, used to record the length of sequences under different `block_idx`. The data type can be `torch.int64`. For non-speculative decoding scenarios, the shape is `[num_seqs]`. For speculative decoding scenarios, the shape is `[num_seqs * (1 + spec_num)]`. Empty tensors are not supported, and values must be positive integers greater than 0.
- **`slot_mapping`** (`Tensor`): Required. Input/output tensor, the output $slotMapping$ in the formula, used to map the position of token values in the sequence to physical positions. The data type can be `torch.int64`. In non-speculative decoding scenarios, the shape is `[num_seqs]`. In speculative decoding scenarios, the shape is `[num_seqs * (1 + spec_num)]`. Empty tensors are not supported, and the values must be positive integers greater than 0.
- **`block_tables`** (`Tensor`): Required. Input tensor, the input $blockTables$ in the formula, used to record the physical block indices corresponding to logical blocks. The data type can be `torch.int64`. It is a 2D tensor with the first dimension length equal to `num_seqs` and the second dimension length greater than the integer part of the maximum value in `seq_lens` divided by `block_size`. Empty tensors are not supported, and values must be positive integers greater than 0.
- **`num_seqs`** (`int`): Required. Records the number of input sequences. The value must be a positive integer greater than 0.
- **`num_queries`** (`int`): Required. Records the number of input queries. The value must be a positive integer greater than 0.
- **`block_size`** (`int`): Required. Size of each block, $blockSize$ in the formulas. The value must be a positive integer greater than 0.
- **`spec_token`** (`Tensor`): Optional. Input tensor used to record token indices in speculative decoding scenarios. The data type can be `torch.int64`. If `spec_token` is omitted (defaults to `None`), non-speculative decoding applies. If provided, speculative decoding applies and the shape of this parameter is `[num_seqs, spec_num]`. `spec_token` must not be an empty tensor. The value must be a positive integer greater than 0.
- **`accepted_num`** (`Tensor`): Optional. The input tensor used to record the number of candidate tokens accepted for each request in a speculative decoding scenario. It is a one-dimensional tensor with shape `[num_seqs]` and supports the data type `torch.int64`. The default value is `None`.

## Return Values

This API will update the values of `input_tokens`, `input_positions`, `seq_lens`, and `slot_mapping` in place, with no return value.

## Constraints

- In non-speculative decoding scenarios, the first dimension lengths of `input_tokens`, `input_positions`, `seq_lens`, `slot_mapping`, and `block_tables` are the same as `num_seqs`.
- In speculative decoding scenarios, input `input_tokens`, `input_positions`, `seq_lens`, and `slot_mapping` are one-dimensional tensors with a length of `num_seqs * (1 + spec_num)`, where `spec_num` is the number of speculative tokens.
- The first dimension of `sampled_token_ids` must equal `num_queries`, and the second dimension must be `1` in non-speculative decoding scenarios or `1 + spec_num` in speculative decoding scenarios.
- The second dimension must be greater than the integer division of the maximum value in `seq_lens` by `block_size`.
- In non-speculative decoding scenarios, `num_seqs` must be greater than `num_queries`. In speculative decoding scenarios, `num_queries` must equal `num_seqs`.
- This API is restricted to inference scenarios only; backward propagation is not supported.

## Example

Non-speculative decoding scenarios:

```python
# In non-speculative decoding scenarios, update the next token, position, sequence length, and slot based on the already sampled tokens.
import numpy as np

import torch
import torch_npu

num_seqs = 16
num_queries = 8
block_size = 8

input_tokens = np.random.randint(10, size=(num_seqs,))
sampled_token_ids = np.random.randint(10, size=(num_queries,1))
input_positions = np.random.randint(10, size=(num_seqs,))
seq_lens = np.random.randint(10, size=(num_seqs,))
slot_mapping = np.random.randint(10, size=(num_seqs,))

input_tokens = torch.tensor(input_tokens, dtype=torch.int64, device="npu")
sampled_token_ids = torch.tensor(sampled_token_ids, dtype=torch.int64, device="npu")
input_positions = torch.tensor(input_positions, dtype=torch.int64, device="npu")
seq_lens = torch.tensor(seq_lens, dtype=torch.int64, device="npu")
slot_mapping = torch.tensor(slot_mapping, dtype=torch.int64, device="npu")

max_seq_len = seq_lens.max().item()
block_tables = np.random.randint(10, size=(num_seqs, max_seq_len // block_size + 1))
block_tables = torch.tensor(block_tables, dtype=torch.int64, device="npu")

torch_npu.npu_advance_step_flashattn(input_tokens, sampled_token_ids, input_positions, seq_lens, slot_mapping, block_tables, num_seqs, num_queries, block_size)
```

Speculative decoding scenarios:

```python
# In speculative decoding scenarios, spec_token and accepted_num are additionally passed to describe the candidate tokens and their accepted quantities.
import numpy as np

import torch
import torch_npu

num_seqs = 16
num_queries = 16
block_size = 8
spec_num = 2

input_tokens = np.random.randint(10, size=(num_seqs*(1 + spec_num),))
sampled_token_ids = np.random.randint(10, size=(num_seqs, 1 + spec_num))
input_positions = np.random.randint(10, size=(num_seqs*(1 + spec_num),))
seq_lens = np.random.randint(10, size=(num_seqs*(1 + spec_num),))
slot_mapping = np.random.randint(10, size=(num_seqs*(1 + spec_num),))
spec_token = np.random.randint(10, size=(num_seqs, spec_num))
accepted_num = np.random.randint(10, size=(num_seqs,))

input_tokens = torch.tensor(input_tokens, dtype=torch.int64, device="npu")
sampled_token_ids = torch.tensor(sampled_token_ids, dtype=torch.int64, device="npu")
input_positions = torch.tensor(input_positions, dtype=torch.int64, device="npu")
seq_lens = torch.tensor(seq_lens, dtype=torch.int64, device="npu")
slot_mapping = torch.tensor(slot_mapping, dtype=torch.int64, device="npu")
spec_token = torch.tensor(spec_token, dtype=torch.int64, device="npu")
accepted_num = torch.tensor(accepted_num, dtype=torch.int64, device="npu")

max_seq_len = seq_lens.max().item()
block_tables = np.random.randint(10, size=(num_seqs, max_seq_len // block_size + 1))
block_tables = torch.tensor(block_tables, dtype=torch.int64, device="npu")

torch_npu.npu_advance_step_flashattn(input_tokens, sampled_token_ids, input_positions,
                                     seq_lens, slot_mapping, block_tables, num_seqs,
                                     num_queries, block_size, spec_token=spec_token, accepted_num=accepted_num)
```
