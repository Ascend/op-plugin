# (beta) torch_npu.npu.set_dump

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

Configures `dump` parameters using a configuration file.

## Prototype

```python
torch_npu.npu.set_dump(cfg_file)
```

## Parameters

**`cfg_file`** (`str`): Required. Specifies the path of the Dump configuration file, including the file name. The configuration file must be in JSON format. Specify the actual path for your local environment; `/home/HwHiAiUser/dump.json` in the example is for reference only. For configuration options, see [set_dump](https://gitcode.com/cann/runtime/blob/9.2.0/python/docs/en/api_ref/runtime/dump/function-set_dump.md) in the "CANN Runtime API".

## Example

```python
>>> import torch
>>> import torch_npu
>>>
>>> # 1. Initialize Dump
>>> torch_npu.npu.init_dump()
>>>
>>> # 2. Specify the path of the Dump configuration file
>>> torch_npu.npu.set_dump("/home/HwHiAiUser/dump.json")
>>>
>>> # 3. Execute model inference (example)
>>> # output = model(input_data)
>>>
>>> # 4. End Dump
>>> torch_npu.npu.finalize_dump()
```
