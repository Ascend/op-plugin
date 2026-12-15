# (beta) torch\_npu.npu.get\_task\_queue\_enable

## Supported Products

<!-- npu="A3" id1 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2 -->
<!-- npu="910b" id6 -->
- <term>Atlas 800I A2</term>: Supported
<!-- end id6 -->
<!-- npu="310p" id3 -->
- <term>Atlas inference products</term>: Supported
<!-- end id3 -->
<!-- npu="910" id4 -->
- <term>Atlas training products</term>: Supported
<!-- end id4 -->
<!-- npu="950" id5 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id5 -->

## Function

This API returns the currently effective TaskQueue optimization level. It returns `0` when the process is running with blocking dispatch enabled. In other cases, it primarily uses the level set by `torch_npu.npu.set_task_queue_enable`, and if not called, it reads the `TASK_QUEUE_ENABLE` environment variable.

`ASCEND_LAUNCH_BLOCKING=1` is a synchronous execution mode (used for fault localization) and is mutually exclusive with the asynchronous pipeline mechanism of the TaskQueue. When this mode is enabled, regardless of the TaskQueue optimization level setting, this API always returns 0.

## Prototype

```python
torch_npu.npu.get_task_queue_enable()
```

## Return Values

**int**: The currently effective TaskQueue optimization level, with the following meanings:

- 0: TaskQueue optimization disabled.
- 1: Level 1 Optimization.
- 2: Level 2 optimization.

## Example

```python
import torch
import torch_npu

# Query the current mode (the default value is 1 if not set)
print(torch_npu.npu.get_task_queue_enable())  # 1

# Query After Dynamic Switching
torch_npu.npu.set_task_queue_enable(2)
print(torch_npu.npu.get_task_queue_enable())  # 2
```
