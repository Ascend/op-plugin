# (beta) torch_npu.npu_lstm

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

Calculates the forward propagation of LSTM (Long Short-Term Memory network).

## Prototype

```python
torch_npu.npu_lstm(x, weight, bias, seqMask, h, c, has_biases, num_layers, dropout, train, bidirectional, batch_first, flag_seq, direction)
```

## Parameters

- **x** (`Tensor`): Input sequence with logical shape (seq_length, batch_size, input_size). The data type can be `torch.float16` or `torch.float32`; formats supported include `FRACTAL_NZ`.
- **`weight`** (`Tensor`): The concatenated input weight and recurrent weight, with a logical shape of (input_size + hidden_size, 4 × hidden_size). The data type can be `torch.float16` or `torch.float32`; formats supported include FRACTAL_NZ.
- **`bias`** (`Tensor`): Biases of the four gates, with a logical shape of `(4 * hidden_size,)`. The data type can be `torch.float16` or `torch.float32`, and the data layout can be ND.
- **`seqMask`** (`Tensor`): Used in packed-sequence scenarios to pass sequence length or mask information to the underlying RNN. When `flag_seq=False`, the underlying computation does not read this tensor. Only `torch.float16` in `FRACTAL_NZ` data layout and `torch.int32` in ND data layout are supported.
- **h** (`Tensor`): Initial hidden state, with a logical shape of (1, batch_size, hidden_size) for a single-layer unidirectional scenario. The data type can be `torch.float16` or `torch.float32`. The format supported is `FRACTAL_NZ`.
- **c** (`Tensor`): Initial cell state, with a logical shape of (1, batch_size, hidden_size) for a single-layer, unidirectional scenario. The data type can be `torch.float16` or `torch.float32`. The format supported is `FRACTAL_NZ`.
- **`has_biases`** (`bool`): If the value is `True`, there are biases.
- **`num_layers`** (`int`): Number of recurrent layers, currently only single layer is supported.
- **`dropout`** (`float`): Dropout probability, currently not supported, pass in `0.0`.
- **`train`** (`bool`): Specifies whether to enter training mode. Default value: `True`.
- **`bidirectional`** (`bool`): If the value is `True`, the LSTM is bidirectional. Currently not supported.
- **`batch_first`** (`bool`): If set to `True`, the input and output tensors will be represented as `(batch, seq, feature)`. Currently not supported.
- **`flag_seq`** (`bool`): If the value is `True`, the input is a `PackedSequence`. Currently not supported.
- **`direction`** (`bool`): If the value is `True`, the direction is "BIDIRECTIONAL". Otherwise, it is "UNIDIRECTIONAL."

## Output Description

- **`y`** (`Tensor`): Output at each time step, with a logical shape of `(seq_length, batch_size, hidden_size)`. The data type can be `torch.float16` or `torch.float32`, and the data layout can be `FRACTAL_NZ`.
- **`output_h`** (`Tensor`): Hidden state at each time step, with a logical shape of `(seq_length, batch_size, hidden_size)`. The data type can be `torch.float16` or `torch.float32`, and the data layout can be `FRACTAL_NZ`.
- **`output_c`** (`Tensor`): Cell state at each time step, with a logical shape of `(seq_length, batch_size, hidden_size)`. The data type can be `torch.float16` or `torch.float32`, and the data layout can be `FRACTAL_NZ`.
- **i** (`Tensor`): input gate. Supported data types are `torch.float16` and `torch.float32`. When train=True (training mode), the format is `FRACTAL_NZ`. When train=False (inference mode), the format is ND.
- **j** (`Tensor`): Candidate cell state. The data type can be `torch.float16` or `torch.float32`. When `train=True` (training mode), the format is `FRACTAL_NZ`. When `train=False` (inference mode), the format is ND.
- **f** (`Tensor`): Forget gate. Supported data types are `torch.float16` and `torch.float32`. When `train=True` (training mode), the format is `FRACTAL_NZ`. When `train=False` (inference mode), the format is ND.
- **o** (`Tensor`): output gate. Supported data types are `torch.float16` and `torch.float32`. When train=True (training mode), the format is `FRACTAL_NZ`. When train=False (inference mode), the format is ND.
- **`tanhct`** (`Tensor`): The value of the cell state after the tanh transformation. Supported data types are `torch.float16` and `torch.float32`. When train=True (training mode), the format is `FRACTAL_NZ`. When train=False (inference mode), the format is ND.

## Example

Example calculation of the forward output of a single-layer LSTM. The input tensor is arranged in the order of sequence length, batch size, and input feature count, and the required tensor layout is specified for the NPU. The example concatenates two sets of ND weights along dimension 0 into a two-dimensional tensor. The return values include outputs at each time step, states, and intermediate results of the gates.

```python
import torch
import torch_npu
format_nz = 29  # FRACTAL_NZ
format_nd = 2   # ND
input_size, hidden_size, batch_size, seq_length = 10, 5, 3, 5
x = torch_npu.npu_format_cast(torch.rand(seq_length, batch_size, input_size).npu(), format_nz).half()
weight_ih = torch_npu.npu_format_cast(torch.rand(input_size, 4 * hidden_size).npu(), format_nd).half()
weight_hh = torch_npu.npu_format_cast(torch.rand(hidden_size, 4 * hidden_size).npu(), format_nd).half()
weight = torch.cat((weight_ih, weight_hh), 0)
bias = torch_npu.npu_format_cast(torch.rand(4 * hidden_size).npu(), format_nd).half()
seq_mask = torch.tensor(seq_length, dtype=torch.int32).npu()
h = torch_npu.npu_format_cast(torch.rand(1, batch_size, hidden_size).npu(), format_nz).half()
c = torch_npu.npu_format_cast(torch.rand(1, batch_size, hidden_size).npu(), format_nz).half()
y, output_h, output_c, i, j, f, o, tanhct = torch_npu.npu_lstm(
    x, weight, bias, seq_mask, h, c, True, 1, 0.0, True, False, False, False, False)
print(y.shape, output_h.shape, output_c.shape)
```
