# （beta）torch\_npu.npu.get\_npu\_overflow\_flag

## 产品支持情况

<!-- npu="910" id1 -->
- <term>Atlas训练系列产品</term>：支持
<!-- end id1 -->

## 功能说明

检测NPU计算过程中是否有数值溢出。

## 函数原型

```python
torch_npu.npu.get_npu_overflow_flag()
```

## 返回值说明

`bool`值。为`True`时表示当前NPU溢出状态已置位，为`False`时表示未置位。

## 调用示例

```python
import torch
import torch_npu
# 从torch.float16的最大有限值开始，下一次加法将超出该类型的表示范围。
a = torch.full((1,), torch.finfo(torch.float16).max, dtype=torch.float16, device="npu")
a = a + a
ret = torch_npu.npu.get_npu_overflow_flag()
print(ret)  # 读取加法执行后的浮点溢出标志。
```
