# (beta) torch_npu.contrib.module.LabelSmoothingCrossEntropy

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

Performs label smoothing cross entropy loss calculation using NPU APIs.

## Prototype

```python
torch_npu.contrib.module.LabelSmoothingCrossEntropy(num_classes=1000, smooth_factor=0.)
```

## Parameters

**Computation Parameters**

- **num_classes** (`int`): Used to calculate the smoothing weight for non-target classes as `smooth_factor / (num_classes - 1)`. Should be an integer greater than 1 and consistent with `pred.size(1)`. The default value is `1000`.
- **`smooth_factor`** (`float`): If Label Smoothing is being used, you are advised to set it to 0.1. The value range for this parameter is [0, 1]. The default value is `0`.

**Computation Input**

- **`pred`** (`Tensor`): Required. Unnormalized classification scores with shape `(N, num_classes)`. The example uses `torch.float32`.
- **`target`** (`Tensor`): Required. A class index with shape `(N,)`, on the same device as `pred`. The index is an integer within the range `[0, num_classes - 1]`.

## Return Values

`Tensor`

Cross-entropy calculation result.

## Example

The example provides 10 class scores and the true class index for each of the 2 samples. During construction, 10 classes and a label smoothing factor of 0.1 are set, and backpropagation is performed on the loss.

```python
import torch, torch_npu
from torch_npu.contrib.module import LabelSmoothingCrossEntropy
pred = torch.randn(2, 10).npu()
target = torch.randint(0, 10, size=(2,)).npu()
pred.requires_grad = True
m = LabelSmoothingCrossEntropy(10, smooth_factor=0.1)
npu_output = m(pred, target)
npu_output.backward()
print(npu_output)
```

The output is a float32 scalar tensor, and `backward()` writes the gradient into `pred.grad`.
