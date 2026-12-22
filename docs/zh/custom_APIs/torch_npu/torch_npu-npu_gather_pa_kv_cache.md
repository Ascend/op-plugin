# torch_npu.npu_gather_pa_kv_cache

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：支持
<!-- end id3 -->

## 功能说明

- **API功能**：从分页KV Cache中收集每个token的key和value，写入目标`key`和`value`张量。本接口是`torch_npu.npu_scatter_pa_kv_cache`的逆操作：scatter按给定槽位更新Cache，gather则通过`block_tables`与`seq_lens`把Cache按token读回成连续张量。

- **输入输出场景（Norm模式）**：

    ```python
    key_cache: [num_blocks, block_size, num_heads, head_size_k]
    value_cache: [num_blocks, block_size, num_heads, head_size_v]
    block_tables: [batch, max_num_blocks]
    seq_lens: [batch]
    key: [total_tokens, num_heads, head_size_k]
    value: [total_tokens, num_heads, head_size_v]
    ```

    `key`和`value`为原位写入，输出恒为ND格式。`total_tokens`等于`seq_lens`之和（`is_seq_lens_cumsum=False`时）或`seq_lens[-1]`（`is_seq_lens_cumsum=True`时）。

- **输入输出场景（PA_NZ模式，仅Ascend 950PR&950DT系列产品）**：

    ```python
    key_cache: [num_blocks, num_heads * head_size_k // last_dim_k, block_size, last_dim_k]  # FRACTAL_NZ排布
    value_cache: [num_blocks, num_heads * head_size_v // last_dim_v, block_size, last_dim_v]  # FRACTAL_NZ排布
    # last_dim_k/last_dim_v 为32B对齐的块内维大小：float16/bfloat16为16，int8/FP8为32
    block_tables: [batch, max_num_blocks]
    seq_lens: [batch]
    key: [total_tokens, num_heads * head_size_k]  # ND格式，2D
    value: [total_tokens, num_heads * head_size_v]  # ND格式，2D
    ```

## 函数原型

```python
torch_npu.npu_gather_pa_kv_cache(key_cache, value_cache, block_tables, seq_lens, key, value, *, seq_offset = None, is_seq_lens_cumsum = False) -> ()
```

## 参数说明

- **`key_cache`**（`Tensor`）：必填。作为读取源的分页key Cache，支持4D。Atlas A2/A3系列产品仅支持ND排布（Norm模式），数据类型支持`torch.int8`、`torch.float16`、`torch.bfloat16`。Ascend 950PR&950DT系列产品支持ND排布（Norm模式）和`FRACTAL_NZ`排布（PA_NZ模式），数据类型支持`torch.float16`、`torch.bfloat16`、`torch.float32`、`torch.int8`、`torch.uint8`、`torch.int16`、`torch.uint16`、`torch.int32`、`torch.uint32`、`torch.float8_e4m3fn`、`torch.float8_e5m2`、`torch_npu.hifloat8`。
- **`value_cache`**（`Tensor`）：必填。作为读取源的分页value Cache。Norm模式下除最后一维（`head_size_v`可与`head_size_k`不同）外，形状与排布需与`key_cache`保持一致；PA_NZ模式下`num_blocks`与`block_size`需与`key_cache`一致，dim 1与dim 3随`head_size_v`与数据类型变化。数据类型约束与`key_cache`一致；Ascend 950PR&950DT系列产品还支持`key_cache`为`torch.float8_e4m3fn`、`value_cache`为`torch.float16`或`torch.bfloat16`的混合类型组合。
- **`block_tables`**（`Tensor`）：必填。每条序列各block对应的物理block id，形状为`[batch, max_num_blocks]`。Atlas A2/A3系列产品支持`torch.int32`；Ascend 950PR&950DT系列产品支持`torch.int32`和`torch.int64`。
- **`seq_lens`**（`Tensor`）：必填。每条序列的有效token数。默认（`is_seq_lens_cumsum=False`）时形状为`[batch]`，`total_tokens = sum(seq_lens)`；当`is_seq_lens_cumsum=True`时，传以0开头的累计长度，形状为`[batch + 1]`，`total_tokens = seq_lens[-1]`。数据类型与`block_tables`一致。
- **`key`**（`Tensor`）：必填。收集后key的写出目标张量，原位更新，输出恒为ND格式。Norm模式下形状为`[total_tokens, num_heads, head_size_k]`；PA_NZ模式下形状为`[total_tokens, num_heads * head_size_k]`。数据类型与`key_cache`一致。每个token的数据量不超过148KB。
- **`value`**（`Tensor`）：必填。收集后value的写出目标张量，原位更新，输出恒为ND格式。Norm模式下形状为`[total_tokens, num_heads, head_size_v]`；PA_NZ模式下形状为`[total_tokens, num_heads * head_size_v]`。数据类型与`value_cache`一致。每个token的数据量不超过148KB。
- `*`：之前的入参为位置参数，需按顺序传入；之后的入参为选填参数，无顺序要求，需以key-value形式赋值，不赋值时使用默认值。
- **`seq_offset`**（`Tensor`）：选填。第`i`条序列从块表的第`seq_offset[i] // block_size`列开始读取，形状为`[batch]`。数据类型与`block_tables`一致。默认值为None（从第0列开始）。
- **`is_seq_lens_cumsum`**（`bool`）：选填。`seq_lens`是否以累加和形式存储。为True时，`seq_lens`为以0开头的`[batch + 1]`累加张量，各序列长度由相邻元素之差推导，`total_tokens = seq_lens[-1]`。默认值为False。

## 返回值说明

无返回值，`key`和`value`为原位更新。同时提供functional变体`torch_npu.npu_gather_pa_kv_cache_functional`，先克隆`key`和`value`再写出并返回`(key, value)`。

## 约束说明

- 本接口是`torch_npu.npu_scatter_pa_kv_cache`的逆操作，共用同一套分页KV Cache排布。
- `key`的数据类型与`key_cache`一致，`value`的数据类型与`value_cache`一致。Atlas A2/A3系列产品要求两个Cache类型相同；Ascend 950PR&950DT系列产品还支持`key_cache`为`torch.float8_e4m3fn`、`value_cache`为`torch.float16`或`torch.bfloat16`的组合。
- `block_tables`、`seq_lens`、`seq_offset`的数据类型需相同。
- `key`与`value`的第一维（`total_tokens`）需等于由`seq_lens`推导的各序列有效token数之和。
- `block_tables`应覆盖各序列要读取的全部块，块编号取值为`[0, num_blocks)`。在Ascend 950PR&950DT系列产品上，超出表宽或块编号越界的位置填零；Atlas A2/A3系列产品的调用方需提供有效块编号和足够的表宽。

## 调用示例

单算子调用

```python
import torch
import torch_npu

num_blocks, block_size, num_heads, head_size = 4, 2, 1, 8
torch.manual_seed(0)
key_cache = torch.randn(num_blocks, block_size, num_heads, head_size, dtype=torch.float16).npu()
value_cache = torch.randn(num_blocks, block_size, num_heads, head_size, dtype=torch.float16).npu()
block_tables = torch.tensor([[0, 1], [1, 2]], dtype=torch.int32).npu()
seq_lens = torch.tensor([2, 2], dtype=torch.int32).npu()
key = torch.zeros(4, num_heads, head_size, dtype=torch.float16).npu()
value = torch.zeros(4, num_heads, head_size, dtype=torch.float16).npu()
torch_npu.npu_gather_pa_kv_cache(key_cache, value_cache, block_tables, seq_lens, key, value)
torch.npu.synchronize()
torch.testing.assert_close(key, key_cache[:2].reshape_as(key))
torch.testing.assert_close(value, value_cache[:2].reshape_as(value))
```
