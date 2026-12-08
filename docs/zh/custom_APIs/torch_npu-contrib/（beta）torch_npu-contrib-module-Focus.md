# （beta）torch_npu.contrib.module.Focus

## 产品支持情况

<!-- npu="A3" id1 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id2 -->
<!-- npu="310p" id3 -->
- <term>Atlas推理系列产品</term>：支持
<!-- end id3 -->
<!-- npu="910" id4 -->
- <term>Atlas训练系列产品</term>：支持
<!-- end id4 -->

## 功能说明

使用NPU亲和写法替换YOLOv5中的原生Focus。

## 函数原型

```python
torch_npu.contrib.module.Focus(c1, c2, k=1, s=1, p=None, g=1, act=True)
```

## 参数说明

**计算参数**

- **c1** (`int`)：必选参数，输入图像中的通道数，取值为正整数。
- **c2** (`int`)：必选参数，卷积产生的通道数，取值为正整数。
- **k** (`int`)：可选参数，卷积核大小，默认值为1。
- **s** (`int`)：可选参数，卷积步长，默认值为1。
- **p** (`int`)：可选参数，卷积填充大小，默认值为None，表示根据卷积核大小自动计算填充量，取值范围为大于等于0的整数。
- **g** (`int`)：可选参数，从输入通道到输出通道的分组数，默认值为1。
- **act** (`bool`)：可选参数，是否使用激活函数，默认值为True。

**计算输入**

- **x** (`Tensor`)：必选参数，形状为 `(N, c1, H, W)`。`N`为批大小，通道数须与构造参数`c1`一致，高`H`和宽`W`均须为偶数。

## 返回值说明

`Tensor`

Focus计算结果。

## 调用示例

示例输入有8个通道。Focus从四组间隔位置取样并拼接，再用卷积生成13个输出通道。输入允许计算梯度，以便验证反向传播。

```python
import torch, torch_npu
from torch_npu.contrib.module import Focus
input = torch.randn(4, 8, 300, 40).npu()
input.requires_grad_(True)
fast_focus = Focus(8, 13).npu()
output = fast_focus(input)
output.sum().backward()
print(output.shape)
```

输出形状为 `(4, 13, 150, 20)`。
