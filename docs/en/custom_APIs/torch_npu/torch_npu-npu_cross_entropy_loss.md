# torch_npu.npu_cross_entropy_loss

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

## Function

- Description: Computes the cross-entropy loss between the input `input` and the target `target`. This API combines `log_softmax` and `nll_loss` from the native `CrossEntropyLoss`, reducing the memory used during computation.
- Formulas:

    In the formulas, *x* is the input `input`, *y* is the label `target`, *weight* is the weight, *C* is the number of classes, and *N* is the batch size.

    The formula for computing the cross-entropy loss `loss` is as follows:
    $$
    loss=\begin{cases}\sum_{n=1}^N\frac{1}{\sum_{n=1}^Nweight_{y_n}*1\{y_n\ !=\ ignoreIndex \}}l_n,&\text{if reduction = 'mean'} \\\sum_{n=1}^Nl_n,&\text{if reduction = 'sum'}\\\{l_0,l_1,...,l_n\},&\text{if reduction = 'none' }\end{cases}
    $$

    The formula for computing $l_n$ is as follows:
    $$
    l_n = -weight_{y_n}*log\frac{exp(x_{n,y_n})}{\sum_{c=1}^Cexp(x_{n,c})}*1\{y_n\ !=\ ignoreIndex \}
    $$

    The formula for computing the log probability `log_prob` of the *n*-th sample for the *c*-th class is as follows:
    $$
    lse_n = \log\left(\sum_{c=1}^{C}\exp(x_{n,c})\right)
    $$

    Here, $lse_n$ is the logarithm of the exponential sum of the input scores for the $n$-th sample along the class dimension.

    $$
    logProb_{n,c} = x_{n,c} - lse_n
    $$

## Prototype

```python
torch_npu.npu_cross_entropy_loss(input, target, weight=None, reduction="mean", ignore_index=-100, label_smoothing=0.0, lse_square_scale_for_zloss=0.0, return_zloss=False) -> (Tensor, Tensor, Tensor, Tensor)
```

## Parameters

- **`input`** (`Tensor`): Required. Input tensor, $x$ in the formulas. The data type can be `torch.float16`, `torch.float32`, or `torch.bfloat16`. The shape of this parameter is `[N, C]`, where $N$ is the batch size and $C$ is the number of labels ($C > 0$).
- **`target`** (`Tensor`): Required. Label tensor, $y$ in the formulas. The data type can be `torch.int64`. The shape of this parameter is `[N]`, which must match the zeroth dimension of `input`. The value range is [0, C).
- **`weight`** (`Tensor`): Optional. Scaling weight assigned to each class. The data type can be `torch.float32`. The shape of this parameter is `[C]`, which must match the second dimension of `input`. The value range is (0, 1]. If no value is provided, it defaults to all ones.
- **`reduction`** (`str`): Optional. Reduction method for loss calculation. Valid values are `"mean"` (enables mean reduction), `"sum"` (enables sum reduction), or `"none"` (applies no reduction). The default value is `"mean"`.
- **`ignore_index`** (`int`): Optional. Label to be ignored during computation. The value must be less than $C$. A value less than 0 indicates that no ignore label is specified. The default value is `-100`.
- **`label_smoothing`** (`float`): Optional. Smoothing amount used when calculating the loss. The value range is [0.0, 1.0). The default value is `0.0`.
- **`lse_square_scale_for_zloss`** (`float`): Optional. Scale factor required for z-loss computation. The value range is [0.0, 1.0). The default value is `0.0`. Currently, this parameter is not supported.
- **`return_zloss`** (`bool`): Optional. Specifies whether to output zloss. If `True`, zloss is output. If `False`, an empty tensor is output. Default value: `False`. Currently, this parameter is not supported.

## Return Values

- **`loss`** (`Tensor`): Output loss. The data type is the same as `input`. If `reduction` is `none`, the shape is [N], consistent with the zero-th dimension of `input`, otherwise the shape is [1].
- **`log_prob`** (`Tensor`): Output tensor used for backward computation. The data type must be identical to that of `input`. The shape of this parameter is `[N, C]`, which must be identical to that of `input`.
- **`zloss`** (`Tensor`): Auxiliary loss; data type is the same as `input`; shape is consistent with `loss`. When `return_zloss` is `True`, zloss is output, otherwise an empty tensor will be returned. Currently not supported.
- **`lse_for_zloss`** (`Tensor`): Output used for backward computation in the zloss scenario. The data type is the same as `input`; shape is [N], consistent with the zero-th dimension of `input`. If `lse_square_scale_for_zloss` is not `0.0`, this output will be returned, otherwise an empty tensor will be returned. Currently not supported.

## Constraints

- The value range of N in the input shape is (0, 200000].
- When `input.requires_grad=True`, modifying the default value of `label_smoothing` is not supported in `sum`/`none` modes; in `mean` mode, only passing the default values of optional parameters is supported, including `weight`, `ignore_index`, and `label_smoothing`.
- The inputs `lse_square_scale_for_zloss` and `return_zloss` are not supported currently.
- The outputs `zloss` and `lse_for_zloss` are not supported currently.
- Only `loss` in the outputs supports gradient computation.
- This API can be used only in training scenarios.
- This API supports eager mode and graph mode.

## Example

- When reduction is set to `mean`, the example is as follows:

    ```python
    import torch
    import torch_npu

    N = 4096
    C = 8080

    # Construct inputs and labels
    input = torch.randn(N, C, dtype=torch.float32, requires_grad=True).npu()
    target = torch.arange(0, N, dtype=torch.int64).npu()

    # Call the NPU cross-entropy loss function. When input.requires_grad=True, only the default values of the optional parameters can be passed in the default mean mode.
    loss, log_prob,_ , _ = torch_npu.npu_cross_entropy_loss(input, target)

    loss.backward()
    ```

- When reduction is set to `sum`, the example is as follows:

    ```python
    import torch
    import torch_npu

    N = 4096
    C = 8080

    # Construct inputs and labels
    input = torch.randn(N, C, dtype=torch.float32, requires_grad=True).npu()
    target = torch.arange(0, N, dtype=torch.int64).npu()

    # Call the NPU cross-entropy loss function. When input.requires_grad=True, modifying the default value of label_smoothing is not supported in sum mode.
    loss, log_prob,_ , _ = torch_npu.npu_cross_entropy_loss(input, target, reduction="sum", ignore_index=100)

    loss.backward()
    ```
