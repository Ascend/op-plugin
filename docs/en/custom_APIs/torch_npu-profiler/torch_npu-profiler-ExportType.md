# torch_npu.profiler.ExportType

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
<!-- npu="910" id4 -->
- <term>Atlas training products</term>: Supported
<!-- end id4 -->

## Function

Sets the file format of exported profile data result files, List type. It serves as the `export_type` parameter of the `_ExperimentalConfig` class.

## Prototype

```python
torch_npu.profiler.ExportType
```

## Parameters

- **`torch_npu.profiler.ExportType.Text`**: Optional. Parses data into `.json` and `.csv` timeline and summary files, and a `.db` file (`ascend_pytorch_profiler_{Rank_ID}.db` or `analysis.db`) that aggregates all profile data.
- **`torch_npu.profiler.ExportType.Db`**: Optional. Indicating that the data is parsed into a `.db` format file summarizing all performance data (`ascend_pytorch_profiler_{Rank_ID}.db`, `analysis.db`), which can be displayed using the MindStudio Insight tool. Only supports export via the `on_trace_ready` API and offline parsing export, and requires the installation of the Toolkit package that supports exporting .db format.

When an invalid value is set or not configured, the default value `torch_npu.profiler.ExportType.Text` is used.

## Return Values

None

## Example

The following code sample demonstrates the key steps and is for reference only. Do not directly copy or run the code.

```python
import torch
import torch_npu

...

experimental_config = torch_npu.profiler._ExperimentalConfig(
       export_type=[
              torch_npu.profiler.ExportType.Text
              ],
       )
with torch_npu.profiler.profile(
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler("./result"),
        experimental_config=experimental_config) as prof:
        for step in range(steps): # Training function
                train_one_step() # Training function
                prof.step()
```
