# (beta) torch\_npu.npu\_bert\_apply\_adam

> [!NOTICE]  
> This API is planned for deprecation. The underlying operator kernel implementation is no longer maintained, and performance, accuracy, and other indicators cannot be guaranteed. This API is not recommended.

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

## Function

Obtains the computation results of the Adam optimizer for the BERT model.

## Prototype

```python
torch_npu.npu_bert_apply_adam(lr, beta1, beta2, epsilon, grad, max_grad_norm, global_grad_norm, weight_decay, step_size=None, adam_mode=0, *, out=(var, m, v)) -> (Tensor, Tensor, Tensor)
```

## Parameters

- **`lr`** (`Scalar`): Required. Learning rate. The data type must be identical to that of `var`.
- **`beta1`** (`Scalar`): Required. The exponential decay rate for the first moment of gradients. The data type must be identical to that of `var`.
- **`beta2`** (`Scalar`): Required. The exponential decay rate for the second moment of gradients. The data type is the same as `var`.
- **`epsilon`** (`Scalar`): Required. A value added to the denominator for numerical stability. The data type is the same as `var`.
- **`grad`** (`Tensor`): Required. The data type and shape must be identical to those of `var`.
- **`max_grad_norm`** (`Scalar`): Required. The data type must be identical to that of `var`.
- **`global_grad_norm`** (`Scalar`): Required. The data type must be identical to that of `var`.
- **`weight_decay`** (`Scalar`): Required. The data type must be identical to that of `var`.
- **`step_size`** (`Scalar`): Optional. The data type must be identical to that of `var`. Default value: `None`.
- **`adam_mode`** (`int`): Optional. Selects the Adam mode. Valid values are `0` (`adam`) or `1` (`mbert_adam`). Default value: `0`.
- **`out`** (`tuple[Tensor, Tensor, Tensor]`): Required keyword argument, a tuple containing the three output tensors `var`, `m`, and `v`. `var` is a tensor of type `torch.float16` or `torch.float32`. The data types and shapes of `m` and `v` must be identical to those of `var`.

## Return Values

`tuple[Tensor, Tensor, Tensor]`

Returns a tuple containing the tensors `var`, `m`, and `v`, which correspond to the `var`, `m`, and `v` input tensors in `out`.

## Example

Perform fused Adam updates using a set of parameters, first-order moments, and second-order moments as inputs. For example, with a learning rate of 0, the optimizer state updates can be observed.

```python
import torch
import torch_npu
var_in = torch.rand(321538).uniform_(-32., 21.).npu()
m_in = torch.zeros(321538).npu()
v_in = torch.zeros(321538).npu()
grad = torch.rand(321538).uniform_(-0.05, 0.03).npu()
max_grad_norm = -1.
beta1 = 0.9
beta2 = 0.99
weight_decay = 0.
lr = 0.
epsilon = 1e-06
global_grad_norm = 0.
var_out, m_out, v_out = torch_npu.npu_bert_apply_adam(lr, beta1, beta2, epsilon, grad, max_grad_norm, global_grad_norm, weight_decay, out=(var_in, m_in, v_in))
print(var_out)
```

Output of one run:

```text
tensor([ 14.7733, -30.1218,  -1.3647,  ..., -16.6840,   7.1518,   8.4872],
      device='npu:0')
```
