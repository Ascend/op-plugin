# Example of Adding Entries to a Binary Blacklist

See the following single-operator and multiple-operator examples to learn how to use `torch.npu.set_option` to set the `NPU_FUZZY_COMPILE_BLACKLIST` option and add operator names as entries to a binary blacklist.

Example for a single operator:

```python
import torch
import torch_npu

option = {}
option['NPU_FUZZY_COMPILE_BLACKLIST'] = "DynamicGRUV2"       # Configure based on the actual situation
torch.npu.set_option(option)
```

Example for multiple operators:

```python
import torch
import torch_npu

option = {}
option['NPU_FUZZY_COMPILE_BLACKLIST'] = "DynamicGRUV2,DynamicRNN"          # Configure based on the actual situation
torch.npu.set_option(option)
```
