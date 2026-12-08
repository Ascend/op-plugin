# （beta）at_npu::native::empty_with_format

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

获取指定格式的NPU空Tensor，返回值类型Tensor，表示获取的空Tensor。

## 定义文件

torch_npu/csrc/core/npu/NPUFormat.h

## 函数原型

```cpp
at::Tensor at_npu::native::empty_with_format(c10::IntArrayRef sizes, const c10::TensorOptions& options, int64_t format, bool keep_format = false)
```

## 参数说明

- sizes：IntArrayRef类型，必选参数，指定Tensor的维度，各维度取值须为非负整数，取值示例：{2, 3}。

- options：TensorOptions类型，指定Tensor的可选信息，如dtype、device等。

- format：int64_t类型，必选参数，指定Tensor的存储格式，取值范围为NPU支持的格式枚举值（如ACL_FORMAT_ND、ACL_FORMAT_NCHW、ACL_FORMAT_NHWC）。

- keep_format：bool类型，是否保持指定格式，true表示固定Tensor的格式，false表示允许根据算子实际需求调整Tensor的格式。
