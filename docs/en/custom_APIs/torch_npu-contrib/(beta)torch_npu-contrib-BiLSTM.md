# (beta) torch_npu.contrib.BiLSTM

> [!NOTICE]  
>This API is planned for deprecation. You can refer to the [small operator concatenation solution](https://gitee.com/ascend/ModelZoo-PyTorch/blob/732cb7fc5ab59249ae62a905c0d43400a8250da7/PyTorch/contrib/audio/deepspeech/deepspeech_pytorch/bidirectional_lstm.py#L18) for replacement. The underlying operator kernel is no longer maintained, and performance and accuracy cannot be guaranteed. You are advised to use the alternative solution.

## Supported Products

<!-- npu="A3" id1 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2 -->
<!-- npu="910" id3 -->
- <term>Atlas training products</term>: Supported
<!-- end id3 -->
<!-- npu="310p" id4 -->
- <term>Atlas inference products</term>: Supported
<!-- end id4 -->

## Function

Applies NPU-compatible bidirectional LSTM operations on input sequences.

## Prototype

```python
torch_npu.contrib.BiLSTM(input_size, hidden_size)
```

## Parameters

- **`input_size`** (`int`): Required. The number of features at each time step, must be a positive integer, and must equal the size of the last dimension of the input.
- **`hidden_size`** (`int`): Required. The number of features in the hidden state for each direction, must be a positive integer.

## Example

The input shape is arranged according to sequence length, batch size, and number of features. The number of input features per example is 512, and the number of hidden state features in each direction is 256.

```python
import torch
import torch_npu
r = torch_npu.contrib.BiLSTM(512, 256).npu()
input_tensor = torch.randn(26, 2560, 512).npu()
output = r(input_tensor)
```

The bidirectional outputs are concatenated along the last dimension, resulting in a tensor with shape `(26, 2560, 512)`.
