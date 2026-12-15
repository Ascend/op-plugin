# Example of Adding Entries to a Binary Blacklist

This document presents single-operator and multiple-operator examples to describe how to add operator names as entries to the binary blacklist by setting the `NPU_FUZZY_COMPILE_BLACKLIST` option through `torch.npu.set_option`.

`NPU_FUZZY_COMPILE_BLACKLIST` accepts a string, taking either a single operator name or multiple operator names separated by commas. The list is initially empty. Please set this option before running the target operator. When JIT compilation is globally disabled, operators on the list will still follow the JIT compilation path.

The following example adds `DynamicGRUV2` to the blacklist.

```python
import torch
import torch_npu

option = {}
option['NPU_FUZZY_COMPILE_BLACKLIST'] = "DynamicGRUV2"  # Add DynamicGRUV2 to the binary blacklist. Once matched, it always uses the just-in-time compilation path.
torch.npu.set_option(option)
```

The following example adds `DynamicGRUV2` and `DynamicRNN` to the blacklist at once.

```python
import torch
import torch_npu

option = {}
option['NPU_FUZZY_COMPILE_BLACKLIST'] = "DynamicGRUV2,DynamicRNN"  # Add DynamicGRUV2 and DynamicRNN to the binary blacklist. Once matched, they always use the just-in-time compilation path.
torch.npu.set_option(option)
```
