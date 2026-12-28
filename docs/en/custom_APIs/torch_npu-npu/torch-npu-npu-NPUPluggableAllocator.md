# torch_npu.npu.NPUPluggableAllocator

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id3 -->
<!-- npu="310p" id4 -->
- <term>Atlas inference products</term>: Supported
<!-- end id4 -->
<!-- npu="910" id5 -->
- <term>Atlas training products</term>: Supported
<!-- end id5 -->

## Function

Creates an NPU memory allocator from a custom so file.

## Definition File

torch_npu/npu/memory.py

## Prototype

```python
torch_npu.npu.memory.NPUPluggableAllocator(path_to_so_file, alloc_fn_name, free_fn_name)
```

## Parameters

- **`path_to_so_file`** (`str`): Required. Path to the `.so` file.
- **`alloc_fn_name`** (`str`): Required. Memory allocation function name. This name must match the function name in the C/C++ implementation.
- **`free_fn_name`** (`str`): Required. Memory deallocation function name. This name must match the function name in the C/C++ implementation.

## Constraints

`alloc_fn_name` must match the corresponding allocation function defined in the C/C++ source code.

`free_fn_name` must match the corresponding deallocation function defined in the C/C++ source code.

## Example

This example compiles and loads a custom memory allocator in a Linux environment. Install g++ and load the CANN environment variables first, ensuring that `ASCEND_HOME_PATH` points to the CANN installation directory. The following steps are performed in the same working directory. For the complete test case, see [test_pluggable_allocator_extensions.py](https://gitcode.com/Ascend/pytorch/blob/master/test/allocator/test_pluggable_allocator_extensions.py).

**Write allocation and deallocation functions**

Save the following code as `pluggable_allocator_extensions.cpp`. Export the functions with `extern "C"` so that Python can load them by function name.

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

**Compile the dynamic library**

```bash
g++ -std=c++17 -O2 -fPIC -shared pluggable_allocator_extensions.cpp \
    -I"${ASCEND_HOME_PATH}/include" -L"${ASCEND_HOME_PATH}/lib64" \
    -lascendcl -o pluggable_allocator_extensions.so
```

**Load and switch the memory allocator**

Run the following code in a new Python process. Switch the allocator before the first NPU memory allocation. Pass the absolute path of the dynamic library; the two function names must match those exported by the C++ code.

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

The tensor created by the new allocator contains 10 zero elements.

```text
tensor([0., 0., 0., 0., 0., 0., 0., 0., 0., 0.])
```

> [!CAUTION]
> Load only dynamic libraries from trusted sources. Allocation and deallocation functions must be used together; otherwise, memory allocation failures or memory leaks may occur. To log allocations and deallocations, save the logs to a secure path.
