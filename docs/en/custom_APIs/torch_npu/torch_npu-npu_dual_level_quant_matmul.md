# torch_npu.npu_dual_level_quant_matmul

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->

## Function

- **API function**: Two-level quantization for QuantMatmul to reduce precision loss.

- **Formulas**:

  $$
  out_{m,n} = bias_n + \sum_{i=0}^{G_0-1} \left(s^{(0)}_{x1,m,i}\,s^{(0)}_{x2,i,n}
  \sum_{j=0}^{G_1(i)-1} s^{(1)}_{x1,m,i,j}\,s^{(1)}_{x2,n,i,j}
  \sum_{p\in B_{i,j}} x1_{m,p}\,x2_{n,p}\right)
  $$

  - $G_0=\lceil K/level0GroupSize\rceil$ is the number of zero-level groups along the $K$ axis. The $i$ group contains $L_i=\min(level0GroupSize, K-i\cdot level0GroupSize)$ elements, divided into $G_1(i)=\lceil L_i/level1GroupSize\rceil$ first-level groups. $B_{i,j}$ is the $k$ axis position of the $j$th first-level group, and $s^{(0)}$ and $s^{(1)}$ are the two-order inverse quantization coefficients, respectively.
  - $s^{(1)}_{x1}$ is the first-level dequantization parameter of $x1$, using MX quantization, and $level1GroupSize$ is 32.
  - $s^{(1)}_{x2}$ is the first-level dequantization parameter of $x2$, quantized using MX, and $level1GroupSize$ is 32.
  - $s^{(0)}_{x1}$ is the level-0 dequantization parameter for $x1$, and it is per-group quantization, with $level0GroupSize$ being 512.
  - $s^{(0)}_{x2}$ is the level-0 dequantization parameter for $x2$, using per-group quantization, with $level0GroupSize$ being 512.
  - $m$ and $n$ are the row and column indices of the output, respectively. $x2_{n,p}$ uses the transpose layout when passed as the right matrix. $bias$ is an optional bias, which defaults to 0 if not provided.

## Prototype

```python
torch_npu.npu_dual_level_quant_matmul(x1, x2, x1_level0_scale, x2_level0_scale, x1_level1_scale, x2_level1_scale, *, bias=None, output_dtype=torch.bfloat16) -> Tensor
```

## Parameters

- **`x1`** (`Tensor`): Required. Input left matrix, $x1$ in the formula, 2-dimensional tensor, not transposed, with shape $[M, K]$. Only $ND$ data layout is supported. Only `torch_npu.float4_e2m1fn_x2` data type is supported.
- **`x2`** (`Tensor`): Required. Input right matrix, $x2$ in the formula, 2D tensor, transpose, shape $[N, K]$. Only $FRACTAL\_NZ$ is supported in data format. Only `torch_npu.float4_e2m1fn_x2` is supported.
- **`x1_level0_scale`** (`Tensor`): Required. Level-0 dequantization parameter of the left matrix, $s^{(0)}_{x1}$ in the formula. It is a 2-dimensional tensor, not transposed, with shape $[M, ceil(K/level0GroupSize)]$. The data layout only supports $ND$. The data type only supports `torch.float32`.
- **`x2_level0_scale`** (`Tensor`): Required. Level-0 dequantization parameter of the right matrix, $s^{(0)}_{x2}$ in the formula. It is a 2-dimensional tensor, not transposed, with shape $[ceil(K/level0GroupSize), N]$. Only the $ND$ data layout is supported. Only the `torch.float32` data type is supported.
- **`x1_level1_scale`** (`Tensor`): Required. First-level dequantization parameter of the left matrix, $s^{(1)}_{x1}$ in the formula. It is a 3-dimensional tensor, not transposed, with shape $[M, ceil(K/(2\cdot level1GroupSize)), 2]$. The two elements in the last dimension store the scaling factors of two adjacent first-level groups, respectively. Only $ND$ data layout is supported. Only `torch.float8_e8m0fnu` data type is supported.
- **`x2_level1_scale`** (`Tensor`): Required. First-level dequantization parameter of the right matrix, $s^{(1)}_{x2}$ in the formula. It is a 3-dimensional tensor, transposed, with shape $[N, ceil(K/(2\cdot level1GroupSize)), 2]$. The two elements of the last dimension store the scaling factors of two adjacent first-level groups. Data layout only supports $ND$. Data type only supports `torch.float8_e8m0fnu`.
- **`bias`** (`Tensor`): Optional. Bias input matrix, $bias$ in the formula. A 1D tensor with shape $[N]$. Non-contiguous tensors are not supported. The data layout can be ND only. The data type can be `torch.float32` only.
- **`output_dtype`** (`torch.dtype` or `int`): Optional. Output data type. Valid values are `torch.float16` (`torch.half`) and `torch.bfloat16`. Default value: `torch.bfloat16`.

## Return Values

**`y`** (`Tensor`): Computation result, $out$ in the formula. The data type is determined by `output_dtype`. The data layout can be ND.

## Constraints

- This API supports training and inference scenarios.
- This API supports only single-operator mode.
- Empty tensors and non-contiguous tensors are not supported for any input or output tensor.
- The first-level dequantization (level 1, corresponding to the parameters `x1_level1_scale` and `x2_level1_scale`) only supports MX quantization, with level1GroupSize = 32.
- The zeroth-level dequantization (level0, corresponding to `x1_level0_scale` and `x2_level0_scale`) supports only per-group quantization, and level0GroupSize must be 512.

## Example

Single-operator call

```python
# Perform dequantized matrix multiplication on compressed float4 input using two-level scaled tensors, with output shape determined by M and N.
import torch
import torch_npu
import math
class A4W4Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x1, x2, x1_level0_scale, x2_level0_scale, x1_level1_scale, x2_level1_scale, bias=None,
                output_dtype=torch.bfloat16):
        return torch_npu.npu_dual_level_quant_matmul(x1, x2, x1_level0_scale, x2_level0_scale, x1_level1_scale,
                                                     x2_level1_scale, bias=bias, output_dtype=output_dtype)
def main():
    m = 256
    k = 1024
    n = 2048
    l0_group_size = 512
    l1_group_size = 32
    # The float4_e2m1fn_x2 data type can be represented by int8.
    cpu_x1 = torch.randint(-5, 5, (m, math.ceil(k / 2)), dtype=torch.int8)
    cpu_x2 = torch.randint(-5, 5, (n, math.ceil(k / 2)), dtype=torch.int8)
    x1_level0_scale = torch.randint(-5, 5, (m, math.ceil(k / l0_group_size)), dtype=torch.float32)
    x2_level0_scale = torch.randint(-5, 5, (math.ceil(k / l0_group_size), n), dtype=torch.float32)
    # The float8_e8m0fnu data type can be represented by uint8.
    x1_level1_scale = torch.randint(124, 130, (m, math.ceil(k / l1_group_size / 2), 2), dtype=torch.uint8)
    x2_level1_scale = torch.randint(124, 130, (n, math.ceil(k / l1_group_size / 2), 2), dtype=torch.uint8)
    FRACTAL_NZ = 29
    x2 = torch_npu.npu_format_cast(cpu_x2.npu(), FRACTAL_NZ, customize_dtype=cpu_x2.dtype)
    bias = torch.randint(-5, 5, (n,), dtype=torch.float32)
    model = A4W4Net().npu()
    npu_out = model(cpu_x1.npu(), x2.npu(), x1_level0_scale.npu(), x2_level0_scale.npu(), x1_level1_scale.npu(),
                    x2_level1_scale.npu(), bias=bias.npu(), output_dtype=torch.bfloat16)
    print(npu_out.cpu())
if __name__ == '__main__':
    main()
```
