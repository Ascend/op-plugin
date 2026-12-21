# torch_npu.npu.graph_task_group_end

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3推理系列产品</term>：支持
<!-- end id3 -->
<!-- npu="910b" id4 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id4 -->
<!-- npu="910b" id5 -->
- <term>Atlas A2推理系列产品</term>：支持
<!-- end id5 -->

## 功能说明

NPUGraph场景下，用于标记任务组结束位置。

## 函数原型

```python
torch_npu.npu.graph_task_group_end(stream) -> handle
```

## 参数说明

 **stream** (`torch_npu.npu.Stream`)：必选参数，指定图捕获状态的Stream。

## 返回值说明

 **handle**：标识任务组的句柄，[torch_npu.npu.graph_task_update_begin](torch_npu-npu-graph_task_update_begin.md)接口入参。

## 约束说明

- 图捕获阶段，与[torch_npu.npu.graph_task_group_begin](torch_npu-npu-graph_task_group_begin.md)配合使用生成任务组handle。
- 入参stream需要同[torch_npu.npu.graph_task_group_begin](torch_npu-npu-graph_task_group_begin.md)保持一致。

## 调用示例

```python
import torch
import torch_npu

torch.npu.set_device(0)

# 记录捕获时和图更新后的有效序列长度。
length = [29]
length_new = [100]
scale = 128.0
attention_window = 65535
num_heads = 32
head_dim = 128

# BNSD顺序为批次、注意力头、序列长度和每个头的特征维度。
query = torch.randn(1, num_heads, 1, head_dim, dtype=torch.float16).npu()
key = torch.randn(1, num_heads, 1, head_dim, dtype=torch.float16).npu()
value = torch.randn(1, num_heads, 1, head_dim, dtype=torch.float16).npu()

stream = None
update_stream = torch.npu.Stream()

handle = None
event = torch.npu.ExternalEvent()
workspace = None
output = None
softmax_lse = None

res = torch_npu.npu_fused_infer_attention_score(
    query, key, value, num_heads=num_heads,
    input_layout="BNSD", scale=scale, pre_tokens=attention_window, next_tokens=attention_window, softmax_lse_flag=False,
    actual_seq_lengths=length_new)
print(f"res: {res}")


with torch.no_grad():
    g = torch_npu.npu.NPUGraph()
    # 捕获图时把attention调用放进任务组，结束任务组后取得可更新的句柄。
    with torch.npu.graph(g):
        stream = torch_npu.npu.current_stream()
        workspace = torch_npu._npu_fused_infer_attention_score_get_max_workspace(
            query, key, value, num_heads=num_heads, input_layout="BNSD", scale=scale, pre_tokens=attention_window, next_tokens=attention_window,
            softmax_lse_flag=False, actual_seq_lengths=length)
        output = torch.empty(1, num_heads, 1, head_dim, dtype=torch.float16, device="npu")
        softmax_lse = torch.empty(1, dtype=torch.float16, device="npu")

        event.wait(stream)
        event.reset(stream)
        torch.npu.graph_task_group_begin(stream)
        torch_npu.npu_fused_infer_attention_score.out(
            query, key, value, workspace=workspace, num_heads=num_heads,
            input_layout="BNSD", scale=scale, pre_tokens=attention_window, next_tokens=attention_window, softmax_lse_flag=False,
            actual_seq_lengths=length, out=[output, softmax_lse])
        handle = torch.npu.graph_task_group_end(stream)

    # 切换到更新流，使用保存的句柄更新已捕获的任务。
    with torch.npu.stream(update_stream):
        torch.npu.graph_task_update_begin(update_stream, handle)
        torch_npu.npu_fused_infer_attention_score.out(
            query, key, value, workspace=workspace, num_heads=num_heads,
            input_layout="BNSD", scale=scale, pre_tokens=attention_window, next_tokens=attention_window, softmax_lse_flag=False,
            actual_seq_lengths=length_new, out=[output, softmax_lse])
        torch.npu.graph_task_update_end(update_stream)
        event.record(update_stream)

    # 重放包含更新后任务的图。
    g.replay()

    print(f"output: {output}")
    print(f"softmax_lse: {softmax_lse}")

    # 预期输出True，表示图更新后的计算结果与直接调用结果一致，说明任务组更新生效。
    # 对照任务组更新后的重放输出与相同输入的直接调用结果。
    print(f"equal: {torch.equal(output, res[0])}")


```
