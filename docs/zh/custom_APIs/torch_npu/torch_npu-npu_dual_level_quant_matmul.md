# torch_npu.npu_dual_level_quant_matmul

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->

## 功能说明

- **API功能**：QuantMatmul的二级量化功能，减少精度损失。

- **计算公式**：

  $$
  out_{m,n} = bias_n + \sum_{i=0}^{G_0-1} \left(s^{(0)}_{x1,m,i}\,s^{(0)}_{x2,i,n}
  \sum_{j=0}^{G_1(i)-1} s^{(1)}_{x1,m,i,j}\,s^{(1)}_{x2,n,i,j}
  \sum_{p\in B_{i,j}} x1_{m,p}\,x2_{n,p}\right)
  $$

  - $G_0=\lceil K/level0GroupSize\rceil$为沿$K$轴的第零级组数。第$i$组中有$L_i=\min(level0GroupSize, K-i\cdot level0GroupSize)$个元素，分为$G_1(i)=\lceil L_i/level1GroupSize\rceil$个第一级组。$B_{i,j}$为其中第$j$个第一级组的$K$轴位置，$s^{(0)}$和$s^{(1)}$分别为两级反量化系数。
  - $s^{(1)}_{x1}$为$x1$的第一级反量化参数，为MX量化，$level1GroupSize$为32。
  - $s^{(1)}_{x2}$为$x2$的第一级反量化参数，为MX量化，$level1GroupSize$为32。
  - $s^{(0)}_{x1}$为$x1$的第零级反量化参数，为pergroup量化，$level0GroupSize$为512。
  - $s^{(0)}_{x2}$为$x2$的第零级反量化参数，为pergroup量化，$level0GroupSize$为512。
  - $m$和$n$分别是输出的行和列索引。$x2_{n,p}$使用右矩阵传入时的转置布局。$bias$为可选偏置，不传入时为0。

## 函数原型

```python
torch_npu.npu_dual_level_quant_matmul(x1, x2, x1_level0_scale, x2_level0_scale, x1_level1_scale, x2_level1_scale, *, bias=None, output_dtype=torch.bfloat16) -> Tensor
```

## 参数说明

- **x1**(`Tensor`)：必选参数，表示输入的左矩阵，对应公式中的$x1$，2维Tensor，不转置，shape为$[M, K]$。数据格式仅支持$ND$。数据类型仅支持`torch_npu.float4_e2m1fn_x2`。
- **x2**(`Tensor`)：必选参数，表示输入的右矩阵，对应公式中的$x2$，2维Tensor，转置，shape为$[N, K]$。数据格式仅支持$FRACTAL\_NZ$。数据类型仅支持`torch_npu.float4_e2m1fn_x2`。
- **x1\_level0\_scale**(`Tensor`)：必选参数，表示左矩阵的第零级反量化参数，对应公式中的$s^{(0)}_{x1}$，2维Tensor，不转置，shape为$[M, ceil(K/level0GroupSize)]$。数据格式仅支持$ND$。数据类型仅支持`torch.float32`。
- **x2\_level0\_scale**(`Tensor`)：必选参数，表示右矩阵的第零级反量化参数，对应公式中的$s^{(0)}_{x2}$，2维Tensor，不转置，shape为$[ceil(K/level0GroupSize), N]$。数据格式仅支持$ND$。数据类型仅支持`torch.float32`。
- **x1\_level1\_scale**(`Tensor`)：必选参数，表示左矩阵的第一级反量化参数，对应公式中的$s^{(1)}_{x1}$，3维Tensor，不转置，shape为$[M, ceil(K/(2\cdot level1GroupSize)), 2]$，末维的两个元素分别保存相邻两个第一级分组的缩放因子。数据格式仅支持$ND$。数据类型仅支持`torch.float8_e8m0fnu`。
- **x2\_level1\_scale**(`Tensor`)：必选参数，表示右矩阵的第一级反量化参数，对应公式中的$s^{(1)}_{x2}$，3维Tensor，转置，shape为$[N, ceil(K/(2\cdot level1GroupSize)), 2]$，末维的两个元素分别保存相邻两个第一级分组的缩放因子。数据格式仅支持$ND$。数据类型仅支持`torch.float8_e8m0fnu`。
- **bias**(`Tensor`)：可选参数，表示输入的偏置矩阵，对应公式中的$bias$，1维Tensor，shape为$[N]$。不支持非连续的Tensor。数据格式仅支持$ND$。数据类型仅支持`torch.float32`。
- **output\_dtype**(`torch.dtype`或`int`)：可选参数，表示输出的类型，可选类型为`torch.float16`/`torch.half`、`torch.bfloat16`，默认为`torch.bfloat16`。

## 返回值说明

**y**(`Tensor`)：表示计算结果，对应公式中的$out$，数据类型由`output_dtype`决定。数据格式支持$ND$。

## 约束说明

- 该接口支持训练、推理场景下使用。
- 该接口仅支持单算子模式调用。
- 所有输入和输出张量不支持空Tensor，不支持非连续的Tensor。
- 第一级反量化（level1，对应参数`x1_level1_scale`和`x2_level1_scale`）的量化类型仅支持MX量化，level1GroupSize = 32。
- 第零级反量化（level0，对应参数`x1_level0_scale`和`x2_level0_scale`）的量化类型仅支持pergroup量化，level0GroupSize仅支持512。

## 调用示例

<!-- npu="950" id2 -->
以下示例适用于<term>Ascend 950PR&950DT系列产品</term>。

单算子模式调用：

```python
# 用两级缩放张量对压缩的float4输入执行反量化矩阵乘，输出形状由M和N决定。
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
    # float4_e2m1fn_x2数据类型可用int8表示
    cpu_x1 = torch.randint(-5, 5, (m, math.ceil(k / 2)), dtype=torch.int8)
    cpu_x2 = torch.randint(-5, 5, (n, math.ceil(k / 2)), dtype=torch.int8)
    x1_level0_scale = torch.randint(-5, 5, (m, math.ceil(k / l0_group_size)), dtype=torch.float32)
    x2_level0_scale = torch.randint(-5, 5, (math.ceil(k / l0_group_size), n), dtype=torch.float32)
    # float8_e8m0fnu数据类型可用uint8表示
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
<!-- end id2 -->
