# torch\_npu.npu\_dynamic\_dual\_level\_mx\_quant

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->

## Function

- Implements MX quantization with `FLOAT4`-class data types as the target data type. Only the last axis of the input tensor is quantized, while all other axes are treated as a single combined axis.
- Formulas:
    1. Input tensor `x` is divided into groups of `k_0 = 512` elements along the last axis. Each group contains `k_0` elements, represented as $x_{i=1}^{k_0}$, and each data block undergoes first-level dynamic quantization. The quantization scale and first-level quantization result for each group are calculated as follows. These individual results are then combined to obtain the quantization scale `level0_scale` and the first-level quantization result `temp`.

        $$
        input\_max_i = max_i(abs(x_i))
        $$

        $$
        level0\_scale_i = input\_max_i / (FP4\_E2M1\_MAX)
        $$

        $$
        temp_i = cast\_to\_x\_type(x_i / level0\_scale_i), \space i \space \text{ranges from} \space 1 \space \text{to} \space 512
        $$

    2. Then, group `temp` along the last dimension into groups of k<sub>1</sub> = 32 values. Perform second-level dynamic quantization on each group of k<sub>1</sub> values $temp_{i=1}^{k_1}$. The quantization scale for each group is as follows. Finally, combine the outputs to obtain the quantization scale `level1_scale`.

        $$
        shared\_exp_i = floor(log_2(max_i(|temp_i|))) - emax
        $$

        $$
        level1\_scale_i = 2^{shared\_exp_i}
        $$

    3. Finally, the data type is converted according to `round_mode` to obtain the quantized result $y_i$ for each group.

        $$
        y_i = cast\_to\_FP4\_E2M1(temp_i / level1\_scale_i, round\_mode), \space i \space \text{ranges from} \space 1 \space \text{to} \space 32
        $$

        Quantized $y_i$ values are arranged according to the positions of the corresponding $x_i$ elements to form the output $y$. Output `level0_scale` is formed by grouping $level0\_scale_i$ values along the last axis, and output `level1_scale` is formed by grouping $level1\_scale_i$ values along the last axis.

        $max_i$ represents the maximum value in the $i$-th group, and `emax` represents the exponent of the maximum finite normal positive number of the corresponding data type. The mappings are defined as follows.

        | dst_type | emax |
        | --- | --- |
        | `torch_npu.float4_e2m1fn_x2` | 2 |

## Prototype

```python
torch_npu.npu_dynamic_dual_level_mx_quant(input, *, smooth_scale=None, round_mode="rint") -> (Tensor, Tensor, Tensor)
```

## Parameters

- **`input`** (`Tensor`): Required. Data to be quantized, $x_i$ in the formulas. This parameter must be 1D to 7D, and the last dimension must be even. Non-contiguous tensors are supported. The data layout can be `ND`. The data type can be `torch.bfloat16` or `torch.float16`. Empty tensors are not supported.
- **`*`**: Position delimiter used to distinguish positional arguments from keyword arguments. Variables before it are positional arguments and must be passed in order. Variables after it are optional keyword arguments that can be passed in any order using key-value pairs. If not specified, their default values are used.
- **`smooth_scale`** (`Tensor`): Optional. Reserved smoothing scale coefficient. The current version supports only the default value `None`.
- **`round_mode`** (`str`): Optional. Data conversion mode, $round\_mode$ in the formula. Valid values are "rint", "round", and "floor". Default value: "rint".

## Return Values

- **`y`** (`Tensor`): Quantization result, $y_i$ in the formulas. The logical data type can be `torch_npu.float4_e2m1fn_x2`, but the actual returned data type is `torch.uint8`. The size of the last dimension is half that of the `input` (manual unpacking required to retrieve the actual values). The data layout can be `ND`.
- **`level0_scale`** (`Tensor`): Scale for first-level quantization, $level0\_scale_i$ in the formulas. The data type can be `torch.float32`. The size of the last dimension equals the size of the last dimension of `input` divided by 512 and rounded up. The data layout can be `ND`.

- **`level1_scale`** (`Tensor`): Second-level quantization scale, $level1\_scale_i$ in the formulas. The logical data type is `torch.float8_e8m0fnu`, and the actual returned data type is `torch.uint8`. To inspect the logical values, run `level1_scale.view(torch.float8_e8m0fnu)`. The rank is `input.dim() + 1`. The leading dimensions are unchanged, and the last two dimensions are `(ceil(ceil(input.shape[-1] / 32) / 2), 2)`. If the number of scales is odd, zero padding is applied. The data layout can be ND.

## Constraints

- This API supports training and inference scenarios.
- This API supports single-operator mode and graph mode.
- Shape constraints between `input` and outputs `y`, `level0_scale`, and `level1_scale`:
  - rank\(level1\_scale\) = rank\(input\) + 1
  - level0\_scale.shape\[-1\] = ceil\(input.shape\[-1\] / 512\)
  - level1\_scale.shape\[-2\] = ceil\(ceil\(input.shape\[-1\] / 32\) / 2\)
  - level1\_scale.shape\[-1\] = 2
  - Other dimensions are identical to those of `input`.

## Example

- Single-operator call

    ```python
    # Perform two-level MX quantization on the input and observe the quantization result y and the two-level scaling factors.
    import torch
    import torch_npu

    input = torch.randn((1, 512), dtype=torch.bfloat16).npu()
    y_tmp, level0_scale_tmp, level1_scale_tmp = torch_npu.npu_dynamic_dual_level_mx_quant(
        input,
        smooth_scale=None,
        round_mode="rint")
    y = y_tmp.cpu()
    level0_scale = level0_scale_tmp.cpu()
    level1_scale = level1_scale_tmp.cpu().view(torch.float8_e8m0fnu)
    ```

- Graph mode call

    ```python
    # Wrap two-level MX quantization into a model, compile it, and retrieve the quantized tensor and two-level scaling factors.
    import torch
    import torch_npu
    import torchair

    class DynamicDualLevelMxQuantModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
        def forward(self, x, smooth_scale=None, round_mode='rint'):
            return torch_npu.npu_dynamic_dual_level_mx_quant(x, smooth_scale=smooth_scale, round_mode=round_mode)
    def dynamic_dual_level_mx_quant_test():
        input = torch.randn((1, 512), dtype=torch.bfloat16).npu()
        model = DynamicDualLevelMxQuantModel()
        model.to('npu')

        config = torchair.CompilerConfig()
        npu_backend = torchair.get_npu_backend(compiler_config=config)
        model = torch.compile(model, fullgraph=True, backend=npu_backend, dynamic=False)

        y_tmp, level0_scale_tmp, level1_scale_tmp = model(input, smooth_scale=None)

        y = y_tmp.cpu()
        level0_scale = level0_scale_tmp.cpu()
        level1_scale = level1_scale_tmp.cpu()
    if __name__ == "__main__":
        dynamic_dual_level_mx_quant_test()
    ```
