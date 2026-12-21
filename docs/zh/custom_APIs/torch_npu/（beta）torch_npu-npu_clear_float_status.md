# （beta）torch_npu.npu_clear_float_status

> [!NOTICE]  
> 该接口已废弃，底层算子Kernel实现不再维护，性能、精度等指标无法保障，不建议使用该接口。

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

清除溢出检测相关标志位。

## 函数原型

```python
torch_npu.npu_clear_float_status(self) -> Tensor
```

## 参数说明

**self**(`Tensor`)：必选参数，提供返回张量的设备和数据类型等属性，数据类型为`torch.float32`。

## 返回值说明

`Tensor`

形状为`(8,)`、数据类型为`torch.float32`的张量。接口通过设备上的状态清除操作生效。

## 调用示例

清除设备浮点溢出状态。示例传入一个NPU张量以指定设备。

```python
import torch, torch_npu
x = torch.rand(2).npu()
torch_npu.npu_clear_float_status(x)
```

一次运行的输出：

```text
tensor([0., 0., 0., 0., 0., 0., 0., 0.], device='npu:0')
```
