# torch_npu.npu.mstx.range_end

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
<!-- npu="310p" id6 -->
- <term>Atlas推理系列产品</term>：支持
<!-- end id6 -->
<!-- npu="910" id7 -->
- <term>Atlas训练系列产品</term>：支持
<!-- end id7 -->

## 功能说明

标识打点结束，进程级。

与[torch_npu.npu.mstx.range_start](./torch_npu-npu-mstx-range_start.md)成对使用。

## 函数原型

```python
torch_npu.npu.mstx.range_end(range_id: int, domain: str='default') -> None
```

## 参数说明

- **range_id** (`int`)：必选参数，传入由torch_npu.npu.mstx.range_start接口返回的ID，取值范围为range_start接口返回的有效ID，请勿传入接口未返回的其他值。
- **domain** (`str`)：可选参数，指定的domain名称，默认为'default'，表示在指定的domain内，标识时间段事件的结束。需要与torch_npu.npu.mstx.range_start接口的domain配置一致。

## 返回值说明

无

## 调用示例

以下是关键步骤的代码示例，不可直接拷贝运行，仅供参考。

```python
# 记录主机侧dataloader代码段的起点。
id = torch_npu.npu.mstx.range_start("dataloader", None)
dataloader()
# 传回同一个范围ID，结束本次打点。
torch_npu.npu.mstx.range_end(id)
```
