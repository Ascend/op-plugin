# torch_npu.npu.enable_deterministic_with_backward

## Supported Products

<!-- npu="A3" id1 -->
- <term>Atlas A3 products</term>: Supported
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 products</term>: Supported
<!-- end id2 -->
<!-- npu="310p" id3 -->
- <term>Atlas inference products</term>: Supported
<!-- end id3 -->
<!-- npu="910" id4 -->
- <term>Atlas training products</term>: Supported
<!-- end id4 -->
<!-- npu="310b" id5 -->
- <term>Atlas 200I/500 A2 inference products</term>: Supported
<!-- end id5 -->

## Function

- Enables deterministic computation. A deterministic algorithm ensures that the model produces identical outputs for identical inputs during each forward propagation.
- Deterministic algorithms can avoid the accumulation of small random errors during each forward propagation. They are very useful in scenarios where repeated testing or model performance comparison is required.

## Prototype

```python
torch_npu.npu.enable_deterministic_with_backward(tensor) -> Tensor
```

## Parameters

**`tensor`** (`Tensor`): Required. Tensor into which the determinism marker is to be inserted. It must be a transferable variable in the training network and must be associated with the overall network `output`. This API is a transparent transmission API and does not process data. The supported data types and data formats are those that PyTorch supports on various chips, with no API-level restrictions.

## Return Values

`Tensor`

Computation result of `enable_deterministic_with_backward`.

## Constraints

- The input `tensor` must be a tensor variable that can be propagated through the training network and is associated with the output of the entire network. Otherwise, backward deterministic capability cannot be enabled.
- Graph mode is not supported.

## Example

Single-operator call

```python
import unittest
import torch
import torch.nn as nn
import torch_npu



# Insert determinism markers in the forward propagation of the NPU model.
class DeterministicBackwardTest(unittest.TestCase):
    def test_enable_to_disable_deterministic_algorithms(self):
        target_dtype = torch.float16

        class DeterministicModel(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x, y):
                x = x + 1
                # Forward pass tensor, this flag is used to enable determinism when backpropagating here.
                x = torch_npu.npu.enable_deterministic_with_backward(x)
                add4 = x + y
                add1 = sum(add4)
                # Disable determinism after backpropagation reaches this point and restore the default global switch state.
                add1 = torch_npu.npu.disable_deterministic_with_backward(add1)
                add6 = add1 + add1
                return add6

        device = torch.device("npu:0")
        model = DeterministicModel()
        npu_mode = model.to(device)

        ins1 = torch.ones((2, 2), requires_grad=True).to(target_dtype).npu()
        ins2 = torch.ones((2, 2), requires_grad=True).to(target_dtype).npu()
        output_data = npu_mode(ins1, ins2)
        self.assertEqual(False, torch.are_deterministic_algorithms_enabled())

        loss_fn = nn.MSELoss()
        target_data = torch.randn_like(output_data)
        loss = loss_fn(output_data, target_data)
        loss.backward()
        self.assertEqual(False, torch.are_deterministic_algorithms_enabled())


if __name__ == "__main__":
    unittest.main()

```

The output example is as follows:

```text
----------------------------------------------------------------------
Ran 1 test in 4.636s

OK
```
