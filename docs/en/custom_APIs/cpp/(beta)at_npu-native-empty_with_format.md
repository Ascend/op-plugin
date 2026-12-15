# (beta) at_npu::native::empty_with_format

## Supported Products

<!-- npu="910" id1 -->
- <term>Atlas training products</term>: Supported
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id3 -->
<!-- npu="310p" id4 -->
- <term>Atlas inference products</term>: Supported
<!-- end id4 -->

## Function

Obtains an empty NPU tensor in a specified format. The return value type is `Tensor`, which represents the obtained empty tensor.

## Definition File

torch_npu/csrc/core/npu/NPUFormat.h

## Prototype

```cpp
at::Tensor at_npu::native::empty_with_format(c10::IntArrayRef sizes, const c10::TensorOptions& options, int64_t format, bool keep_format = false)
```

## Parameters

- **`sizes`** (`IntArrayRef`): Required. Dimensions of the tensor. Each dimension must be a non-negative integer, for example `{2, 3}`.

- **`options`** (`TensorOptions`): Optional information about the tensor, such as `dtype` and `device`.

- **`format`** (`int64_t`): Required. Storage format of the tensor. The value must be a format enumeration supported by the NPU, such as `ACL_FORMAT_ND`, `ACL_FORMAT_NCHW`, or `ACL_FORMAT_NHWC`.

- **`keep_format`** (`bool`): Specifies whether to retain the specified format. If `true`, the tensor format is fixed. If `false`, the format can be adjusted according to the operator requirements.
