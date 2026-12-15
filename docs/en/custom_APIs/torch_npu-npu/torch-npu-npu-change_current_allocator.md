# torch_npu.npu.change_current_allocator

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

Changes the current memory allocator.

## Definition File

torch_npu/npu/memory.py

## Prototype

```python
torch_npu.npu.change_current_allocator(allocator) -> None
```

## Parameters

- **`allocator`** (`torch_npu.npu.memory._NPUAllocator`): Required. Memory allocator instance to use, for example a `torch_npu.npu.memory.NPUPluggableAllocator` object.

## Constraints

This function fails if the memory allocator has already been initialized.

## Example

For details about the complete call example, see [test_pluggable_allocator_extensions.py](https://gitcode.com/Ascend/pytorch/blob/master/test/allocator/test_pluggable_allocator_extensions.py).

**Python Code Sample**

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

Custom .so implementations must strictly adhere to secure coding requirements. Memory allocation and deallocation functions must be correctly implemented. Invalid library files may cause issues such as memory allocation failures and memory leaks.

You are advised to add logging in custom memory allocation and deallocation functions to track memory behavior and facilitate subsequent fault locating.

**C++ Security Code Sample**

```cpp
#include <sys/types.h>
#include <iostream>
#include <torch/extension.h>
#include "third_party/acl/inc/acl/acl_base.h"
#include "third_party/acl/inc/acl/acl_rt.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
extern "C" {

// The allocation callback receives the number of requested bytes and the device and stream passed in by the caller.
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

// The callback releases the allocated device memory through aclrtFree.
void my_free(void* ptr, ssize_t size, int device, aclrtStream stream)
{
    std::cout<<"free ptr = "<<ptr<<std::endl;
    aclrtFree(ptr);
}
}

```

**Log Recording Example**: You can use the debug-level log printing provided by torch_npu. Logs should be stored in a secure path.

```cpp
#include "torch_npu/csrc/core/npu/npu_log.h"

ASCEND_LOGD("Pluggable Allocator malloc: malloc = %zu", size);

ASCEND_LOGD("Pluggable Allocator free: free= %zu", size);
```
