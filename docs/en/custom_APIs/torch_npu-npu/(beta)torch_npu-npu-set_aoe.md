# (beta) torch_npu.npu.set_aoe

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

Enables AOE optimization.

## Prototype

```python
torch_npu.npu.set_aoe(dump_path)
```

## Parameters

**`dump_path`** (`str`): Required. Specifies the directory to save the Dump operator graph, such as `./aoe_dump`. If the directory does not exist, the API will attempt to create it. Please ensure that you have the corresponding permissions to create and write to the directory.

## Example

```python
import torch
import torch_npu
import os

# Create a directory to store AOE tuning data, and then pass this path to set_aoe.
os.mkdir("./aoe_dump")
dump_path = "./aoe_dump"
torch_npu.npu.set_aoe(dump_path)

```
