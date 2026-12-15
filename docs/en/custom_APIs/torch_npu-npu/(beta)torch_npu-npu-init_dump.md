# (beta) torch_npu.npu.init_dump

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

Initializes the dump configuration, which is the starting API of the dump process.

Call in the order of `init_dump()` → `set_dump(cfg_file)` → execute the model → `finalize_dump()`. `init_dump()` initializes the model data dump.

## Prototype

```python
torch_npu.npu.init_dump()
```

## Example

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
