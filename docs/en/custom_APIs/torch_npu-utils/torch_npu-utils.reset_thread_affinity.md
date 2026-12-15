# torch_npu.utils.reset_thread_affinity

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3 inference products</term>: Supported
<!-- end id3 -->
<!-- npu="910b" id4 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id4 -->
<!-- npu="910b" id5 -->
- <term>Atlas A2 inference products</term>: Supported
<!-- end id5 -->
<!-- npu="310p" id6 -->
- <term>Atlas inference products</term>: Supported
<!-- end id6 -->
<!-- npu="910" id7 -->
- <term>Atlas training products</term>: Supported
<!-- end id7 -->

## Function

Restores the CPU pinning range for the current thread to the main thread.

## Prototype

```python
torch_npu.utils.reset_thread_affinity()
```

## Parameters

None

## Return Values

None

## Constraints

Set `CPU_AFFINITY_CONF=1` or `CPU_AFFINITY_CONF=2` before running the script to enable the CPU affinity feature. It is generally used after launching child threads, and the CPU affinity interval of the current thread is restored to the main thread interval. You are advised to use it together with [torch_npu.utils.set_thread_affinity](torch_npu-utils.set_thread_affinity.md).

## Example

Run the saved example script using `CPU_AFFINITY_CONF=1 python affinity_example.py`.

The following example first sets the CPU binding range and starts a child thread, and then restores the current thread's CPU binding range to the main thread's range.

```python
import torch_npu
import threading

def run_thread():
    print("This is a child thread.")

torch_npu.utils.set_thread_affinity([12, 19])
child_thread = threading.Thread(target=run_thread)
child_thread.start()
torch_npu.utils.reset_thread_affinity()
child_thread.join()
```

When the child thread runs, it prints `This is a child thread.`.
