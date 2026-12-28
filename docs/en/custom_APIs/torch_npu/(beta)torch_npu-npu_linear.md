# (beta) torch_npu.npu_linear

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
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

Performs a linear transformation on the input.

The calculation formula is `out = input @ weight.T + bias`. When `bias` is `None`, compute `out = input @ weight.T`.

## Prototype

```python
torch_npu.npu_linear(input, weight, bias=None) -> Tensor
```

## Parameters

- **`input`** (`Tensor`): Required. A 2D tensor of shape (N, in_features). The second dimension of the weight equals in_features. When passing a bias, its length equals the first dimension of the weight. The data type can be `torch.float32`, `torch.float16`, `torch.int32`, or `torch.int8`. Supported data layouts are $ND$, $NHWC$, $FRACTAL\_NZ$.

  <!-- npu="950" id6 -->
  - Ascend 950PR&950DT products: Data types `torch.int32` and `torch.int8` are not supported.
  <!-- end id6 -->

- **`weight`** (`Tensor`): Required. 2D matrix tensor. The data type can be `torch.float32`, `torch.float16`, `torch.int32`, or `torch.int8`. Supported data layouts are $ND$, $NHWC$, $FRACTAL\_NZ$.

  <!-- npu="950" id7 -->
  - Ascend 950PR&950DT products: Data types `torch.int32` and `torch.int8` are not supported.
  <!-- end id7 -->

- **bias**(`Tensor`): **Optional**. A 1D tensor. Supported data types are `torch.float32`, `torch.float16`, `torch.int32`. Supported data layouts are $ND$, $NHWC$. The default value is `None`.

  <!-- npu="950" id8 -->
  - Ascend 950PR&950DT products: Data type `torch.int32` is not supported.
  <!-- end id8 -->

## Return Values

- **out** (`Tensor`): The output tensor, with a data type consistent with the input `input` and `weight`. The data layout can be $ND$.

## Constraints

- This API supports only single-operator mode.

## Example

Example constructing a two-dimensional input and the weights before transposition. The last dimension of the input and the weights are the same, and the output shape is determined by the number of input rows and the number of weight rows. When passing in a bias, the length of the bias is equal to the number of output columns.

The single-operator mode is called as follows:

```python
# The input contains 2 samples and 16 features, and the weight defines 4 output features. Return a tensor of shape (2, 4).
import torch
import torch_npu
x = torch.rand(2, 16).npu()
w = torch.rand(4, 16).npu()
b = torch.rand(4).npu()
output = torch_npu.npu_linear(x, w, b)
print(output)
```

The following is an example output:

```text
tensor([[3.6335, 4.3713, 2.4440, 2.0081],
        [5.3273, 6.3089, 3.9601, 3.2410]], device='npu:0')
```
