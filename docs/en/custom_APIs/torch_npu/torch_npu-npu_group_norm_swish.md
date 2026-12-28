# torch_npu.npu_group_norm_swish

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

## Function

- API function: Performs group normalization and Swish activation on the input `input`, returning the activation result `y`, the mean `mean` of each group, and the reciprocal `rstd` of the standard deviation.
- Formulas:
  - GroupNorm: In the formula, $x$ represents `input`, $E[x] = \bar{x}$ represents the mean of $x$, $Var[x] = \frac{1}{n} * \sum_{i = 1}^{n} (x_i - E[x])^2$ represents the variance of $x$, $\gamma$ represents `weight`, $\beta$ represents `bias`, and the formula is as follows:
  $$
  \begin{cases}
  y & = \frac{x - E[x]}{\sqrt{{Var[x]} + eps}} * \gamma + \beta \\ 
  mean & = E[x] \\ 
  rstd & = \frac{1}{\sqrt{{Var[x]} + eps}}
  \end{cases}
  $$

  - swish: In the swish formula, $x$ is the $y$ obtained from the GroupNorm formula.
  $$
  y = \frac{x}{1 + e^{-swish\_scale \cdot x}}
  $$

> [!NOTE]
> 
> Forward default deterministic implementation.<br>
> <!-- npu="A3,910b" id4 -->
> The backward gradient is non-deterministic by default on Atlas A3 training products and Atlas A2 training products.
> <!-- end id4 -->
> <!-- npu="950" id5 -->
> The backward gradient is deterministic by default on Ascend 950DT products.
> <!-- end id5 -->
> When the backward gradient must be computed and randomness must be excluded from the output, [enable the deterministic computation switch](../determin_API_list.md).

## Prototype

```python
torch_npu.npu_group_norm_swish(input, num_groups, weight, bias, eps=1e-5, swish_scale=1.0) -> (Tensor, Tensor, Tensor)
```

## Parameters

- **`input`** (`Tensor`): Required. Data that needs to undergo group normalization. Supports 2-8D tensors, and the data type can be `torch.float16`, `torch.float32`, or `torch.bfloat16`.

- **`num_groups`** (`int`): Required. Number of groups that the first dimension of `input` is divided into. The size of the first dimension of `input` must be divisible by `num_groups`.
  - `num_groups=1`: Equivalent to LayerNorm (layer normalization), which normalizes the entire input. It is applicable to scenarios such as sequence modeling and the stage after fully connected layers.
  - `num_groups=C` (where `C` is the number of channels): Equivalent to InstanceNorm (instance normalization), which normalizes each channel independently and is suitable for scenarios such as style transfer and image generation.
  - `1 < num_groups < C`: Standard GroupNorm, which divides the channel dimension into multiple groups for normalization. `num_groups=32` is a commonly used default value.
  > [!NOTE]
  > 
  > When the backward gradient must be computed, the result of `input.shape[1] / num_groups` must not exceed 4000. Violating this constraint may cause errors during training.

- **`weight`** (`Tensor`): Required. Weight. Supports 1D tensors, and the size of dimension 0 must be the same as dimension 1 of `input`. The data type can be `torch.float16`, `torch.float32`, or `torch.bfloat16`, and it needs to be consistent with `input`.

- **`bias`** (`Tensor`): Required. Bias, supports 1D tensors, and the size of dimension 0 must be the same as dimension 1 of `input`. The data type can be `torch.float16`, `torch.float32`, or `torch.bfloat16`, and it needs to be consistent with `input`.

- **`eps`** (`float`): Optional. Added to the variance during group normalization to improve numerical stability. The default value is `1e-5`, and the value converted to `float32` must be non-negative and finite.

- **`swish_scale`** (`float`): Optional. Scaling factor for the input of the Swish activation function. The value converted to `float32` must be finite. The default value is `1.0`, in which case the activation function is $x \cdot \mathrm{sigmoid}(x)$.

## Return Values

- **y** (`Tensor`): Final output after GroupNorm and SiLU activation, used for forward propagation in the network. Its shape is identical to that of `input`. The data type can be `torch.float16`, `torch.float32`, or `torch.bfloat16`.

- **mean** (`Tensor`): Mean of each group, used for gradient computation during backward propagation and must be saved alongside `y`. Its shape is `(N, num_groups)`, where `N` is the size of the 0-th dimension of `input`. Its data type is identical to that of `input`.

- **rstd** (`Tensor`): Reciprocal of the standard deviation of each group, used for gradient computation during backward propagation and must be saved alongside `y`. Its shape is `(N, num_groups)`, where `N` is the size of the 0-th dimension of `input`. Its data type is identical to that of `input`.

## Constraints

- When the **backward gradient** must be computed, the result of `input.shape[1] / num_groups` must not exceed 4000. Violating this constraint may cause errors during training. This constraint applies only to the forward and backward propagation scenario and does not apply to inference-only scenarios.
- The `input`, `weight`, and `bias` parameters must not contain -inf, inf, or nan values.

## Example

```python
# After group normalization is applied to the input, Swish is executed; mean and rstd are the mean and reciprocal standard deviation used for normalization for each group.
import torch
import torch_npu

input = torch.randn(3, 4, 6, dtype=torch.float32).npu()
weight = torch.randn(input.size(1), dtype=torch.float32).npu()
bias = torch.randn(input.size(1), dtype=torch.float32).npu()
num_groups = input.size(1)
eps = 1e-5
swish_scale = 1.0
out, mean, rstd = torch_npu.npu_group_norm_swish(input, num_groups, weight, bias, eps=eps, swish_scale=swish_scale)
```
