# (beta) torch_npu.jit.optimize

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id3 -->
<!-- npu="310p" id4 -->
- <term>Atlas inference products</term>: Supported
<!-- end id4 -->
<!-- npu="910" id5 -->
- <term>Atlas training products</term>: Supported
<!-- end id5 -->

## Function

Optimizes ScriptFunction or ScriptModule to achieve better performance.

## Prototype

```python
torch_npu.jit.optimize(jit_mod)
```

## Parameters

**`jit_mod`**: Required. Its type is ScriptFunction or ScriptModule, used for the ScriptFunction or ScriptModule to be optimized.

## Example

The example first traces the model as a `ScriptModule` using two inputs with shapes `(1, 3)`, and then applies TorchNPU's JIT optimization on that module.

```python
import torch
import torch_npu
from torch_npu import jit

class SimpleModel(torch.nn.Module):
    def forward(self, x, y):
        z = x + y
        return torch.relu(z)

model = SimpleModel().eval()
traced_model = torch.jit.trace(model, (torch.rand(1, 3), torch.rand(1, 3)))

torch_npu.jit.optimize(traced_model)
```
