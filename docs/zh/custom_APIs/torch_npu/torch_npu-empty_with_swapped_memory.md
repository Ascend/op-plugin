# torch_npu.empty_with_swapped_memory

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id3 -->

## 功能说明

申请一个设备信息为NPU且实际内存在Host侧的Tensor。

## 函数原型

```python
torch_npu.empty_with_swapped_memory(size, *, dtype=None, device=None) -> Tensor
```

## 参数说明

- **size** (`List[int]`)：必选参数，定义输出张量形状的整数序列，传入列表或元组。
- **dtype** (`torch.dtype`)：可选参数，表示生成Tensor的数据类型，默认值为None，表示使用全局默认dtype类型。
- **device** (`torch.device`)：可选参数，表示生成Tensor的设备信息，默认值为None，表示使用当前默认device。

## 返回值说明

`Tensor`

代表生成的特殊Tensor。

## 约束说明

- 该接口暂不支持图模式。

- 该接口申请的特殊`Tensor`当前仅支持以下算子。
    - `Tensor.fill_`
    - `Tensor.zero_`
    - `Tensor.mul_`
    - `torch_npu.npu_apply_adam_w`
    - `torch_npu.npu_hans_encode`
    - `torch_npu.npu_hans_decode`

- 当安装CANN版本8.5.0及以上，且Ascend HDK版本26.0.rc1及以上时，该接口申请的特殊Tensor支持直接打印。
- 当安装CANN版本小于8.5.0或者Ascend HDK版本小于26.0.rc1时，该接口申请的特殊Tensor不支持直接打印，此时会打印warning日志，需要查看值时要先通过`mul_`转为普通Tensor再打印。

## 调用示例

单算子模式调用：

```python
# 创建运行时标识为 NPU 张量的对象，底层内存实际位于 Host。
import torch
import torch_npu
swapped_tensor = torch_npu.empty_with_swapped_memory([2, 2], dtype=torch.float32, device=torch.device("npu:0"))
tmp_tensor = swapped_tensor.fill_(3.14)
out = torch.empty_like(swapped_tensor).fill_(1).mul_(tmp_tensor)
print(out)
```

输出示例如下：

```text
tensor([[3.1400, 3.1400],
        [3.1400, 3.1400]], device='npu:0')
```
