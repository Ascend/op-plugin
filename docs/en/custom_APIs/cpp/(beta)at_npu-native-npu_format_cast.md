# (beta) at_npu::native::npu_format_cast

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
<!-- npu="310p" id5 -->
- <term>Atlas inference products</term>: Supported
<!-- end id5 -->

## Function

Converts the format of an NPU tensor. The return value type is `Tensor`, which represents the converted tensor.

## Definition File

torch_npu/csrc/core/npu/NPUFormat.h

## Prototype

```cpp
at::Tensor at_npu::native::npu_format_cast(const at::Tensor& self, int64_t acl_format);
```

## Parameters

**`self`** (`Tensor`): Required. The tensor whose format is to be converted.

**`acl_format`** (`int64_t`): Required. The value is an ACL format enumeration. For example, ND is `ACL_FORMAT_ND` (`2`), FRACTAL_NZ is `ACL_FORMAT_FRACTAL_NZ` (`29`). The available format combinations depend on the chip and input tensor.

To specify the data type of the target layout, see the `customize_dtype` parameter of [Python npu_format_cast](../torch_npu/(beta)torch_npu-npu_format_cast.md).

## Constraints

<!-- npu="950" id6 -->
In the context of the Ascend 950DT products, the behavior of this API converting to a private format (such as FRACTAL_NZ) is not constrained by `allow_internal_format = False`.
<!-- end id6 -->

<!-- npu="950" id7 -->
In the context of Ascend 950DT products, when converting a tensor to FRACTAL_NZ data layout, the following special scenarios are currently not supported:

- When the data type of `self` is `torch.float16` or `torch.bfloat16`, if the dimensions of `self` are represented as [k, n], the scenario where k is 1 is not currently supported.
- After this API is called to convert a tensor to the FRACTAL_NZ data layout, operations that modify the tensor are not supported, including `contiguous`, `pad`, `view`, and `slice`.
- In scenarios where either of the last two dimensions of `self`'s shape equals 1, transposing after converting to FRACTAL_NZ is not allowed.
<!-- end id7 -->
