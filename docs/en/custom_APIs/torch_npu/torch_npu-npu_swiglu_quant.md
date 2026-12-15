# torch_npu.npu_swiglu_quant

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term>: Supported
<!-- end id3 -->

## Function

- Adds a quantization operation after the SwiGLU activation function to perform `SwiGluQuant` computation on the input `x`. This API supports `torch.int8` or `torch_npu.int4` quantized outputs, MoE and non-MoE scenarios (when `group_index` is omitted), group quantization, and dynamic or static quantization.
- Formulas:
    - swiglu activation: Apply swiglu to `x` (control left or right activation via `activate_left`). Taking left activation as an example:
        $$
        swiglu(x)=swish(x[:,0:N])*x[:,N:2N]
        $$

    - Grouping (`cumsum` or `count` modes are supported):

        Perform grouped computation on the result of applying SwiGLU to the input `x`. `group_index` is used to define group boundaries or the number of tokens in each group, depending on the `group_list_type` mode. A different quantization `smooth_scales` is used for each group.

        Example: Suppose x.shape = [6, 2N]. In the `cumsum` mode, the shape of `group_index` is [2, 4, 6], indicating that there are 3 groups, and the corresponding `smooth_scales` dimension is [3, N]. Each group's data uses different `smooth_scales` to perform quantization operations separately.

        - group0=x\[0:2, :\], scale0=smooth_scales\[0, :\]
        - group1=x\[2:4, :\], scale1=smooth_scales\[1, :\]
        - group2=x\[4:6, :\], scale2=smooth_scales\[2, :\]

        In `count` mode, `group_index` must be set to `[2, 2, 2]`, which indicates that each group contains two tokens.

    - Quantization:
        1. Perform smooth quantization, where `out` is the output of the SwiGLU activation in the previous step.
            $$
            out=out*smooth\_scales
            $$

        2. Perform dynamic or static quantization on the activation result. The following example shows the dynamic quantization (`dynamic_quant`) equation. For detailed mathematical formulas, see [aclnnSwiGluQuantV2](https://gitcode.com/cann/ops-nn/blob/9.3.0/quant/swi_glu_quant/docs/aclnnSwiGluQuantV2.md).
            $$
            out,scale=dynamic\_quant(out)
            $$

## Prototype

```python
torch_npu.npu_swiglu_quant(x, *, smooth_scales=None, offsets=None, group_index=None, activate_left=False, quant_mode=0, group_list_type=0, dst_type=None) -> (Tensor, Tensor)
```

## Parameters

> [!NOTE]  
> Variables used in tensor shapes:
>
> - G: Represents the number of `group_index` groups, with a value >0; in non-MoE scenarios (when `group_index` is empty), G is 1.
> - `N`: Half the size of the last dimension of the input `x`. The value is greater than 0.

- **`x`** (`Tensor`): Required. Target input tensor. The data type can be `torch.float16`, `torch.bfloat16`, or `torch.float32`. Non-contiguous tensors are supported. The data layout is ND. The number of dimensions must be greater than 1. The size of the last dimension must be even and cannot exceed 8192. When `dst_type` is `torch_npu.int4`, the last dimension of `x` must be a multiple of 4.
- **`*`**: Position delimiter used to distinguish positional arguments from keyword arguments. Variables before it are positional arguments and must be passed in order. Variables after it are optional keyword arguments that can be passed in any order using key-value pairs. If not specified, their default values are used.
- **`smooth_scales`** (`Tensor`): Optional. Smooth quantization coefficients. The data type can be `torch.float32`. Non-contiguous tensors are supported. The data layout is ND. The shape can be `[G, N]` or `[G,]`.
- **`offsets`** (`Tensor`): Optional. Offset in quantization. This parameter is ineffective in dynamic quantization scenarios and can be passed as `None`. In static quantization scenarios: The data type can be `torch.float32`, and non-contiguous `Tensor` is supported, with data layout $ND$. In `per_channel` mode, the shape supports [G, N]; in `per_tensor` mode, the shape supports [G, ], and the data type and shape need to be consistent with `smooth_scales`.
- **`group_index`** (`Tensor`): Optional. Currently, `cumsum` and `count` modes are supported. The data type can be `torch.int32`. The data layout is ND. This parameter must be 1D with shape `[G]`. Elements within `group_index` must be non-decreasing, and the maximum value cannot exceed the product of all dimensions of input `x` except the last dimension.
- **`activate_left`** (`bool`): Optional. Specifies whether to perform left activation during the SwiGLU process. The default value is `False`.
- **`quant_mode`** (`int`): Optional. The quantization type. The default value is `0`. Valid values are `0` (static quantization) or `1` (dynamic quantization).
- **`group_list_type`** (`int`): Optional. Type of `group_index`. The default value is `0`. Valid values are `0` (`cumsum` mode) or `1` (`count` mode).
- **`dst_type`** (`ScalarType`): Optional. Output quantization data type. Valid values are `torch.int8` or `torch_npu.int4`. If `None` is passed, it is treated as `torch.int8`. The default value is `None`.

## Return Values

- **`out`** (`Tensor`): Quantized output tensor. The data type can be `torch.int8` or `torch_npu.int4`. Non-contiguous tensors are supported. The data layout is ND.
- **`scale`** (`Tensor`): Quantization scale. Compared with the input `x`, the output `scale` lacks the final dimension, while all other dimensions remain identical to those of `x`. The data type can be `torch.float32`. The data layout is ND.

## Example

```python
# Split the input corresponding to hidden_size into gated and linear paths, perform SwiGLU, and then dynamically quantize by token.
import torch
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests


class TestNPUSwigluQuant(TestCase):
    def test_npu_swiglu_quant(self, device="npu"):
        batch_size, hidden_size = 4608, 2048
        num_groups = 8
        group_size = batch_size // num_groups

        npu_x = torch.randn(batch_size, hidden_size, dtype=torch.float32, device=device)
        g_index = torch.tensor([(i + 1) * group_size for i in range(num_groups)], dtype=torch.int32, device=device)
        s_scales = torch.randn(num_groups, hidden_size // 2, dtype=torch.float32, device=device)

        result = torch_npu.npu_swiglu_quant(
            npu_x,
            smooth_scales=s_scales,
            group_index=g_index,
            activate_left=False,
            quant_mode=1,
            group_list_type=0,
            dst_type=torch.int8
        )


if __name__ == "__main__":
    run_tests()
```
