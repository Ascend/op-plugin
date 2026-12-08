# （beta）torch_npu.utils.npu_combine_tensors

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id3 -->
<!-- npu="310p" id4 -->
- <term>Atlas推理系列产品</term>：支持
<!-- end id4 -->
<!-- npu="910" id5 -->
- <term>Atlas训练系列产品</term>：支持
<!-- end id5 -->

## 功能说明

应用基于NPU的Tensor融合操作，将NPU上的多个Tensor融合为内存连续的一个新Tensor，访问原Tensor时实际访问新融合Tensor的对应偏移地址。

## 函数原型

```python
torch_npu.utils.npu_combine_tensors(list_of_tensor, require_copy_value=True) -> Tensor | None
```

## 参数说明

- **list_of_tensor** (`List[Tensor]`)：必选参数，需要进行融合的Tensor列表。
- **require_copy_value** (`bool`)：可选参数，默认值为True，是否将原Tensor的值拷贝到新融合Tensor的对应偏移地址。

## 返回值说明
`Tensor | None`

输入列表为空或所有输入Tensor的总存储大小为0时，返回`None`。其他情况下返回融合后的新Tensor。

## 约束说明

`list_of_tensor`列表中须全部为内存连续的、dtype相同的NPU Tensor。
