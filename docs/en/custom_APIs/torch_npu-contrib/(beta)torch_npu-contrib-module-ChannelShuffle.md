# (beta) torch_npu.contrib.module.ChannelShuffle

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

- Applies an NPU-compatible channel shuffle operation.

- When `split_shuffle=False`, the calculation logic is as follows.

    ```python
    import torch

    def cpu_channel_shuffle(x1, x2, groups=2):
        x = torch.cat((x1, x2), dim=1)
        batchsize, channels, height, width = x.shape
        x = x.reshape(batchsize, groups, channels // groups, height, width)
        x = x.transpose(1, 2).contiguous()
        return x.reshape(batchsize, channels, height, width)
    ```

## Prototype

```python
torch_npu.contrib.module.ChannelShuffle(in_channels, groups=2, split_shuffle=True)
```

## Parameters

**Computation Parameters**

- **`in_channels`** (`int`): Required. Total number of channels in the input tensor. The value must be a positive integer divisible by `groups` and equal to the sum of the channel counts of `x1` and `x2`.
- **`groups`** (`int`): Optional. Number of shuffle groups. The default value is `2`.
- **`split_shuffle`** (`bool`): Optional. Specifies whether to perform a `chunk` operation after channel shuffling. The default value is `True`.

**Computation Input**

- **`x1`** (`Tensor`): Required. Input tensor. The shape is $(N, C_{in}, *)$, where `N` is the batch size and $C_{in}$ is the number of channels per input. The shape must match that of `x2`.
- **`x2`** (`Tensor`): Required. Input tensor with shape $(N, C_{in}, *)$. Its shape must be the same as that of `x1`.

## Return Values

- When `split_shuffle=True`, a tuple of two tensors is returned. The first output has `in_channels // groups` channels, and the second output contains the remaining channels.
- When `split_shuffle=False`, returns a tensor with `in_channels` channels.

The output preserves the batch and spatial dimensions of the input.

## Constraints

`groups` must be a positive integer that divides the total number of channels evenly.

## Example

Each input has 32 channels, so `in_channels=64`. With `split_shuffle=True`, the module splits the shuffled result evenly into two outputs.

```python
import torch, torch_npu
from torch_npu.contrib.module import ChannelShuffle
x1 = torch.randn(2, 32, 7, 7).npu()
x2 = torch.randn(2, 32, 7, 7).npu()
m = ChannelShuffle(64, split_shuffle=True)
out1, out2 = m(x1, x2)
print(out1.shape)
print(out2.shape)
```

The sample output is as follows.

```text
torch.Size([2, 32, 7, 7])
torch.Size([2, 32, 7, 7])
```
