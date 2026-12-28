# torch_npu.npu.graph_task_update_end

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

## Function

Marks the end of the task to be updated in `NPUGraph` scenarios.

## Prototype

```python
torch_npu.npu.graph_task_update_end(stream) -> None
```

## Parameters

- **`stream`** (`torch_npu.npu.Stream`): Required. Stream in graph update mode.

## Return Values

None

## Constraints

- In the graph capture phase, call [torch_npu.npu.graph_task_group_begin](torch_npu-npu-graph_task_group_begin.md) and [torch_npu.npu.graph_task_group_end](torch_npu-npu-graph_task_group_end.md) together to generate a task group handle.
- In the graph update phase, use this API together with [torch_npu.npu.graph_task_update_begin](torch_npu-npu-graph_task_update_begin.md) to mark the beginning and end of the task to be updated.
- The input `stream` must be the same as that of [torch_npu.npu.graph_task_update_begin](torch_npu-npu-graph_task_update_begin.md).

## Example

```python
import torch
import torch_npu

torch.npu.set_device(0)

length = [29]  # Valid sequence length used during graph capture.
length_new = [100]  # Valid sequence length used for this graph update.
scale = 128.0  # The graph call and direct call use the same attention scaling factor.
query = torch.randn(1, 32, 1, 128, dtype=torch.float16).npu()
key = torch.randn(1, 32, 1, 128, dtype=torch.float16).npu()
value = torch.randn(1, 32, 1, 128, dtype=torch.float16).npu()

stream = None
update_stream = torch.npu.Stream()

handle = None
event = torch.npu.ExternalEvent()
workspace = None
output = None
softmax_lse = None

res = torch_npu.npu_fused_infer_attention_score(
    query, key, value, num_heads=32,
    input_layout="BNSD", scale=scale, pre_tokens=65535, next_tokens=65535, softmax_lse_flag=False,
    actual_seq_lengths=length_new)
print(f"res: {res}")


with torch.no_grad():
    g = torch_npu.npu.NPUGraph()
    # When capturing a graph, put the attention call into a task group, and obtain an updatable handle after the task group ends.
    with torch.npu.graph(g):
        stream = torch_npu.npu.current_stream()
        workspace = torch_npu._npu_fused_infer_attention_score_get_max_workspace(
            query, key, value, num_heads=32, input_layout="BNSD", scale=scale, pre_tokens=65535, next_tokens=65535,
            softmax_lse_flag=False, actual_seq_lengths=length)
        output = torch.empty(1, 32, 1, 128, dtype=torch.float16, device="npu")
        softmax_lse = torch.empty(1, dtype=torch.float16, device="npu")

        event.wait(stream)
        event.reset(stream)
        torch.npu.graph_task_group_begin(stream)
        torch_npu.npu_fused_infer_attention_score.out(
            query, key, value, workspace=workspace, num_heads=32,
            input_layout="BNSD", scale=scale, pre_tokens=65535, next_tokens=65535, softmax_lse_flag=False,
            actual_seq_lengths=length, out=[output, softmax_lse])
        handle = torch.npu.graph_task_group_end(stream)

    # Switch to the update stream and use the saved handle to update the captured tasks.
    with torch.npu.stream(update_stream):
        torch.npu.graph_task_update_begin(update_stream, handle)
        torch_npu.npu_fused_infer_attention_score.out(
            query, key, value, workspace=workspace, num_heads=32,
            input_layout="BNSD", scale=scale, pre_tokens=65535, next_tokens=65535, softmax_lse_flag=False,
            actual_seq_lengths=length_new, out=[output, softmax_lse])
        torch.npu.graph_task_update_end(update_stream)
        event.record(update_stream)

    # Replay the graph containing the updated tasks.
    g.replay()

    print(f"output: {output}")
    print(f"softmax_lse: {softmax_lse}")

    # Compare the output replayed after the update with the direct call result for the same input.
    print(f"equal: {torch.equal(output, res[0])}")


```
