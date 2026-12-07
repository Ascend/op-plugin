# torch_npu.npu.empty_virt_addr_cache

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

轻量化的缓存释放接口，对应于`torch.npu.empty_cache`。只释放虚拟内存，解除空闲内存段的虚拟地址映射，保留物理内存供后续复用。需启用`expandable_segments`。

## 定义文件

torch_npu/npu/memory.py

## 函数原型

```python
torch_npu.npu.empty_virt_addr_cache() -> None
```

## 参数说明

无

## 返回值说明

无

## 约束说明

该接口需要将环境变量`PYTORCH_NPU_ALLOC_CONF`的值设置为`expandable_segments:True`时才生效，否则会runtime报错。

## 调用示例

```python
import os
import torch
import torch_npu
# 在分配NPU张量前启用可扩展内存段。
os.environ["PYTORCH_NPU_ALLOC_CONF"] = "expandable_segments:True"
x = torch.empty((15000, 1024, 1024), device="npu")
del x
# 删除张量引用后，清理已释放内存对应的虚拟地址缓存。
torch_npu.npu.empty_virt_addr_cache()
print(torch_npu.npu.memory_summary())
```
