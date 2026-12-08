# torch_npu.npu.change_current_allocator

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
<!-- npu="310p" id4 -->
- <term>Atlas推理系列产品</term>：支持
<!-- end id4 -->
<!-- npu="910" id5 -->
- <term>Atlas训练系列产品</term>：支持
<!-- end id5 -->

## 功能说明

更改使用的内存分配器。

## 定义文件

torch_npu/npu/memory.py

## 函数原型

```python
torch_npu.npu.change_current_allocator(allocator) -> None
```

## 参数说明

- **allocator**（`torch_npu.npu.memory._NPUAllocator`）：必选参数，要设置为使用的内存分配器，取值为内存分配器实例，例如`torch_npu.npu.memory.NPUPluggableAllocator`对象。

## 约束说明

如果内存分配器已被初始化，调用该函数将失败。

## 调用示例

完整调用示例可参考[test_pluggable_allocator_extensions.py](https://gitcode.com/Ascend/pytorch/blob/master/test/allocator/test_pluggable_allocator_extensions.py)。

**Python代码示例**：

```python
>>> import torch
>>> import torch_npu
# Load the allocator
>>> new_alloc = torch_npu.npu.memory.NPUPluggableAllocator('pluggable_allocator_extensions.so', 'my_malloc', 'my_free')
# Swap the current allocator
>>> torch_npu.npu.change_current_allocator(new_alloc)
#This will allocate memory in the device using the new allocator
>>> npu_tensor = torch.zeros(10, device='npu')
```

风险提示：自定义的so建议严格参照安全代码示例，内存申请、释放函数必须正确实现。错误的so文件可能出现内存申请失败、内存泄漏等问题。

建议处理方式：用户可在内存申请、释放等内存相关操作函数中，增加日志记录内存行为，方便后续定位问题。

**C++安全代码示例**：

```cpp
#include <sys/types.h>
#include <iostream>
#include <torch/extension.h>
#include "third_party/acl/inc/acl/acl_base.h"
#include "third_party/acl/inc/acl/acl_rt.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
extern "C" {
 
// 分配回调接收申请字节数以及调用方传入的设备和流。
void* my_malloc(ssize_t size, int device, aclrtStream stream)
{
    void* ptr = nullptr;
    const aclError status = aclrtMallocAlign32(&ptr, size, aclrtMemMallocPolicy::ACL_MEM_MALLOC_HUGE_FIRST);
    if (status != ACL_SUCCESS) {
        std::cerr << "aclrtMallocAlign32 failed: " << status << std::endl;
        return nullptr;
    }
    std::cout<<"alloc ptr = "<<ptr<<", size = "<<size<<std::endl;
    return ptr;
}
 
// 释放回调通过aclrtFree归还申请到的设备内存。
void my_free(void* ptr, ssize_t size, int device, aclrtStream stream)
{
    std::cout<<"free ptr = "<<ptr<<std::endl;
    aclrtFree(ptr);
}
}
 
```

**日志记录示例**：可使用torch_npu自带的debug级别日志打印。日志需注意存放至安全路径。

```cpp
#include "torch_npu/csrc/core/npu/npu_log.h"
 
ASCEND_LOGD("Pluggable Allocator malloc: malloc = %zu", size);
 
ASCEND_LOGD("Pluggable Allocator free: free= %zu", size);
```
