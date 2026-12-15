# (beta) torch_npu.npu_softmax_cross_entropy_with_logits

> [!NOTICE]
> This API is planned for deprecation. The underlying operator kernel implementation is no longer maintained, and performance, accuracy, and other indicators cannot be guaranteed. This API is not recommended.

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

## Function

- Computes the cross-entropy loss for softmax.

- Formulas:

$$
     \mathrm{loss}_i = -\sum_{c=1}^{C} y_{i,c}\log\left(\mathrm{softmax}(x_{i,:})_c\right)
$$
Here, $x$ represents the `features`, and $y$ represents the `labels`. For each row i, softmax is computed along the last dimension over the C classes.

## Prototype

```python
torch_npu.npu_softmax_cross_entropy_with_logits(features, labels) -> Tensor
```

## Parameters

- **`features`** (`Tensor`): Required. Input features. The shape of the 2D logits is `[batch_size, num_classes]`. The data layout can be $ND$ and non-contiguous tensors. The input supports a maximum of 2 dimensions. Empty tensors are supported. The data type can be `torch.float`, `torch.float16`, or `torch.bfloat16`.

  <!-- npu="910,310p" id5 -->
  - Atlas training products, Atlas inference products: `torch.bfloat16` is not supported.
  <!-- end id5 -->

- **`labels`** (`Tensor`): Required. Input labels, with shape and data type consistent with `features`. Each row provides the target class distribution for the corresponding sample. The data layout can be $ND$ and non-contiguous tensors. Input supports up to 2 dimensions. Empty tensors are supported. Data types supported include `torch.float`, `torch.float16`, and `torch.bfloat16`.

  <!-- npu="910,310p" id6 -->
  - Atlas training products, Atlas inference products: `torch.bfloat16` is not supported.
  <!-- end id6 -->

## Return Values

`Tensor`

$loss$ in the corresponding formula represents the calculation result of the softmax cross-entropy loss.

## Example

Use logits and one-hot labels of 4 samples. Return the cross-entropy loss for each sample.

```python
import torch
import torch_npu

features = torch.rand(4, 12, device="npu")
targets = torch.tensor([0, 3, 7, 11])
labels = torch.nn.functional.one_hot(targets, num_classes=12).to(features)
loss = torch_npu.npu_softmax_cross_entropy_with_logits(features, labels)
print(loss.shape)
```

Output:

```text
torch.Size([4])
```
