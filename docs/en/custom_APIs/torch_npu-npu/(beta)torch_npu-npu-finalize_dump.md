# (beta) torch_npu.npu.finalize_dump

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

Ends the model data dump, turns off the dump switch, and stops collection. It is usually called after the required model execution is completed.

## Prototype

```python
torch_npu.npu.finalize_dump()
```

## Example

Replace the path with a Dump JSON configuration file that already exists on the local machine. For configuration file requirements, refer to [set_dump]((beta)torch_npu-npu-set_dump.md)

```python
>>> import torch
>>> import torch_npu
>>>
>>> # 1. Initialize Dump
>>> torch_npu.npu.init_dump()
>>>
>>> # 2. Specify the path of the Dump configuration file. The actual path of dump.json is specified by the user; this is just an example
>>> torch_npu.npu.set_dump("/home/HwHiAiUser/dump.json")
>>>
>>> # 3. Execute model inference (example)
>>> # output = model(input_data)
>>>
>>> # 4. End Dump
>>> torch_npu.npu.finalize_dump()
```
