# torch_npu.npu.NPUPluggableAllocator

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

从so文件加载的NPU内存分配器。

## 定义文件

torch_npu/npu/memory.py

## 函数原型

```python
torch_npu.npu.memory.NPUPluggableAllocator(path_to_so_file, alloc_fn_name, free_fn_name)
```

## 参数说明

- **path_to_so_file**（`str`）：必须参数，so文件路径。
- **alloc_fn_name**（`str`）：必须参数，内存申请函数名（与C/C++文件中函数名一致）。
- **free_fn_name**（`str`）：必须参数，内存释放函数名（与C/C++文件中函数名一致）。

## 约束说明

`alloc_fn_name`内存申请函数名必须与C/C++文件中函数名一致。

`free_fn_name`内存释放函数名必须与C/C++文件中函数名一致。

## 调用示例

本例在Linux环境中编译并加载自定义内存分配器。请先安装g++并加载CANN环境变量，确保`ASCEND_HOME_PATH`指向CANN安装目录。以下步骤在同一个工作目录中执行。完整测试用例可参考[test_pluggable_allocator_extensions.py](https://gitcode.com/Ascend/pytorch/blob/master/test/allocator/test_pluggable_allocator_extensions.py)。

**编写分配和释放函数**

将以下代码保存为`pluggable_allocator_extensions.cpp`。使用`extern "C"`导出函数，使Python可以按函数名加载它们。

```cpp
#include <acl/acl_rt.h>
#include <sys/types.h>
#include <iostream>

extern "C" {
void* my_malloc(ssize_t size, int device, aclrtStream stream)
{
    if (size < 0) {
        return nullptr;
    }
    void* ptr = nullptr;
    const aclError status = aclrtMallocAlign32(&ptr, static_cast<size_t>(size), ACL_MEM_MALLOC_HUGE_FIRST);
    if (status != ACL_SUCCESS) {
        std::cerr << "aclrtMallocAlign32 failed: " << status << std::endl;
        return nullptr;
    }
    return ptr;
}

void my_free(void* ptr, ssize_t size, int device, aclrtStream stream)
{
    const aclError status = aclrtFree(ptr);
    if (status != ACL_SUCCESS) {
        std::cerr << "aclrtFree failed: " << status << std::endl;
    }
}
}
```

**编译动态库**

```bash
g++ -std=c++17 -O2 -fPIC -shared pluggable_allocator_extensions.cpp \
    -I"${ASCEND_HOME_PATH}/include" -L"${ASCEND_HOME_PATH}/lib64" \
    -lascendcl -o pluggable_allocator_extensions.so
```

**加载并切换内存分配器**

在新的Python进程中运行以下代码。在首次分配NPU内存之前切换分配器。传入动态库的绝对路径，两个函数名须与C++代码导出的名称一致。

```python
from pathlib import Path

import torch
import torch_npu

so_path = Path("pluggable_allocator_extensions.so").resolve(strict=True)
new_alloc = torch_npu.npu.memory.NPUPluggableAllocator(str(so_path), "my_malloc", "my_free")
torch_npu.npu.memory.change_current_allocator(new_alloc)
npu_tensor = torch.zeros(10, device="npu")
print(npu_tensor.cpu())
```

新分配器创建的张量包含10个零元素。

```text
tensor([0., 0., 0., 0., 0., 0., 0., 0., 0., 0.])
```

> [!CAUTION]
> 仅加载来源可信的动态库。分配和释放函数必须配套使用，否则可能导致内存分配失败或内存泄漏。如需记录分配和释放日志，请将日志保存在安全路径。
