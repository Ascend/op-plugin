# （beta）torch_npu.npu_bmmV2

> [!NOTICE]  
> 该接口已废弃，其内部通过`torch.Tensor.view`/`torch.Tensor.expand`对输入张量进行形状变换（1D扩展、批维度广播），再调用`torch.bmm`等价操作（BatchMatMul），最后`torch.Tensor.view`至目标形状。可使用`torch.bmm`和`torch.Tensor.view`接口进行替换。

## 产品支持情况

<!-- npu="A3" id1 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id2 -->
<!-- npu="910" id3 -->
- <term>Atlas训练系列产品</term>：支持
<!-- end id3 -->
<!-- npu="310p" id4 -->
- <term>Atlas推理系列产品</term>：支持
<!-- end id4 -->

## 功能说明

计算`self`与`mat2`的矩阵乘积，支持FakeTensor模式。

## 函数原型

```python
torch_npu.npu_bmmV2(self, mat2, output_sizes) -> Tensor
```

## 参数说明

- **self**（`Tensor`）：必选参数，维数至少为1。一维输入按行向量`(1, K)`参与计算。矩阵乘法的内积维度需相等，batch维度按广播规则对齐。数据类型支持`torch.float16`、`torch.float32`、`torch.int32`。格式支持`[ND, NHWC, FRACTAL_NZ]`。
- **mat2**（`Tensor`）：必选参数，维数至少为1。一维输入按列向量`(K, 1)`参与计算。数据类型支持`torch.float16`、`torch.float32`、`torch.int32`。格式支持$[ND, NHWC, FRACTAL\_NZ]$。
- **output_sizes**（`List[int]`）：必选参数。传入空列表`[]`时，按输入形状推导输出。也可传入非空形状，例如对`(10, 3, 4)`和`(10, 4, 5)`的输入传入`[10, 3, 5]`。非空形状须与接口根据输入推导出的矩阵乘结果兼容。

## 调用示例

示例一：

```python
>>> # 计算两个三维张量的批量矩阵乘。每个批次的输出矩阵形状为(3, 5)。
>>> mat1 = torch.randn(10, 3, 4).npu()
>>> mat2 = torch.randn(10, 4, 5).npu()
>>> res = torch_npu.npu_bmmV2(mat1, mat2, [])
>>> print(res.shape)
torch.Size([10, 3, 5])
```

示例二：

```python
# FakeTensor模式
>>> from torch._subclasses.fake_tensor import FakeTensorMode
>>> with FakeTensorMode():
...     mat1 = torch.randn(10, 3, 4).npu()
...     mat2 = torch.randn(10, 4, 5).npu()
...     result = torch_npu.npu_bmmV2(mat1, mat2, [])
...
>>> print(result)
FakeTensor(..., device='npu:0', size=(10, 3, 5))
```
