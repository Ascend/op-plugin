# （beta）at_npu::native::npu_dropout_gen_mask

## 产品支持情况

<!-- npu="910" id1 -->
- <term>Atlas训练系列产品</term>：支持
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id3 -->
<!-- npu="310p" id4 -->
- <term>Atlas推理系列产品</term>：支持
<!-- end id4 -->

## 功能说明

训练过程中，按照概率p随机生成掩码，用于元素置零。

## 定义文件

third_party/op-plugin/op_plugin/include/ops.h

## 函数原型

```cpp
at::Tensor npu_dropout_gen_mask(const at::Tensor &self, at::IntArrayRef size, double p, int64_t seed, int64_t offset, c10::optional<bool> parallel, c10::optional<bool> sync);
```

## 参数说明

- self：Tensor类型，输入的张量。
- size：IntArrayRef类型，待应用掩码的张量形状。按各维度乘积计算元素数，向上对齐到128位后，每8位打包为一个uint8元素。
- p：double类型，元素置零的概率，取值范围为 [0, 1]。
- seed：int64_t类型，随机数的种子，影响生成的随机数序列。
- offset：int64_t类型，随机数的偏移量，影响生成的随机数序列的位置。
- parallel：可选bool参数，未指定时按True处理。True时在二级流生成掩码，False时使用当前流。
- sync：可选bool参数，未指定时按False处理。仅当parallel为True时读取该参数。设为True时同步原计算流，设为False时不执行该同步。
