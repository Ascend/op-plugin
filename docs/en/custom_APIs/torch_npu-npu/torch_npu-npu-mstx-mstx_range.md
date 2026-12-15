# torch_npu.npu.mstx.mstx_range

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

Provides the `mstx_range` decorator to collect the execution duration of the range of the decorated function.

## Prototype

```python
torch_npu.npu.mstx.mstx_range(msg: str='None', stream=None, domain: str='default')
```

## Parameters

- **`msg`** (`str`): Optional. String carrying information for the instrumentation point. The default value is `None`.
- **`stream`** (`torch_npu.npu.Stream`): Optional. Stream used to execute the instrumentation task (default value: `None`).
  - When configured as `None`, only time period events on the host side are marked.
  - When configured as a valid stream, mark the time period events on the host side and the corresponding device side.
- **`domain`** (`str`): Optional. Specifies the domain to which the time-period event belongs. You can use a custom string, such as `"training"`, to facilitate filtering collected records by domain. The default value is `"default"`.

## Return Values

Returns a decorator. When the decorated function is called, it will record the time period event of that call and return the result of the original function.

## Example

The following code sample demonstrates the key steps and is for reference only. Do not directly copy or run the code.

Provide `epochs` (number of training rounds), `steps` (steps per round), as well as the data loader, model, optimizer, and loss function in the training script, then run the following collection logic.

```python
import torch
import torch_npu

# Mark each training step, and view this range in the results collected by mstx's profiler.
@torch_npu.npu.mstx.mstx_range("train_one_step")
def train_one_step(step, steps, train_loader, model, optimizer, criterion):
    # Function code
    pass

experimental_config = torch_npu.profiler._ExperimentalConfig(
    profiler_level=torch_npu.profiler.ProfilerLevel.Level_none,
    # Enable the profiler to collect MSTX markers.
    mstx=True,
    export_type=[
        torch_npu.profiler.ExportType.Db
        ])
with torch_npu.profiler.profile(
    schedule=torch_npu.profiler.schedule(wait=1, warmup=1, active=2, repeat=1, skip_first=1),
    on_trace_ready=torch_npu.profiler.tensorboard_trace_handler("./result"),
    experimental_config=experimental_config) as prof:

    for epoch in range(epochs):
        for step in range(steps):
            train_one_step(step, steps, train_loader, model, optimizer, criterion)
            prof.step()
```
