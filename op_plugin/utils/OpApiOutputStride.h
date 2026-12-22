// Copyright (c) 2025 Huawei Technologies Co., Ltd
// All rights reserved.
//
// Licensed under the BSD 3-Clause License  (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// https://opensource.org/licenses/BSD-3-Clause
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef OP_PLUGIN_UTILS_OP_API_OUTPUT_STRIDE_H_
#define OP_PLUGIN_UTILS_OP_API_OUTPUT_STRIDE_H_

#include <ATen/TensorIterator.h>
#include <c10/core/MemoryFormat.h>
#include "op_plugin/utils/op_api_common.h"

namespace op_plugin {
namespace utils {

// Strictly standard contiguous layout (suffix-product strides). Stricter than
// is_contiguous(), which tolerates non-standard strides on size-1 dims that
// TensorIterator preserves in broadcast outputs (e.g. (5,1,5)/(5,999,1)).
inline bool has_standard_contiguous_strides(const at::Tensor& tensor) {
  if (tensor.numel() == 0 || !tensor.is_contiguous()) {
    return false;
  }
  int64_t expected = 1;
  const auto sizes = tensor.sizes();
  const auto strides = tensor.strides();
  for (int64_t d = static_cast<int64_t>(sizes.size()) - 1; d >= 0; --d) {
    if (strides[d] != expected) {
      return false;
    }
    expected *= sizes[d];
  }
  return true;
}

// 4D channels-last output, allocated the way FastSetupType::CHANNELS_LAST lays
// it out. TensorIterator reaches that layout through
// at::empty(..., MemoryFormat::ChannelsLast), which the NPU tensor factory
// rejects (only MemoryFormat::Contiguous is accepted there), so the same sizes
// and strides are requested through at::empty_strided instead.
inline at::Tensor apply_tensor_channels_last(const at::Tensor& reference, const at::TensorOptions& options) {
  return at::empty_strided(reference.sizes(), c10::get_channels_last_strides_2d(reference.sizes()),
      options.memory_format(c10::nullopt));
}

// Output allocation that reproduces the upstream TensorIterator layout for
// element-wise ops whose output dtype equals the TensorIterator common dtype.
//
// Contiguous inputs keep the single apply_tensor_without_format allocation
// (FastSetupType::CONTIGUOUS), so the hot path adds no extra dispatch.
// Everything else hands an undefined result to TensorIterator, which allocates
// once through at::empty_strided with the inherited layout instead of going
// through empty({0}) -> resize_ -> as_strided_.
inline at::Tensor apply_tensor_with_unary_stride(const at::Tensor& self, const at::TensorOptions& options) {
  if (self.is_contiguous()) {
    return at_npu::native::OpPreparation::apply_tensor_without_format(self.sizes(), options);
  }
  if (self.is_contiguous(at::MemoryFormat::ChannelsLast)) {
    return apply_tensor_channels_last(self, options);
  }
  at::Tensor result;
  {
    at::NoNamesGuard guard;
    auto iter = at::TensorIterator::unary_op(result, self);
    result = iter.output(0);
  }
  TORCH_CHECK(result.scalar_type() == c10::typeMetaToScalarType(options.dtype()),
      "apply_tensor_with_unary_stride requires the declared output dtype to match the TensorIterator "
      "common dtype, but got ", options.dtype(), " and ", result.scalar_type(), OPS_ERROR(ErrCode::TYPE));
  return result;
}

// Binary counterpart: equal-shape contiguous inputs, equal-shape channels-last
// inputs and standard-contiguous broadcasts/scalars take a direct allocation
// matching the upstream fast-setup layout; the remaining boundary
// cases (non-contiguous, overlapping, permuted-empty, size-1 dims carrying
// non-standard strides) are allocated by TensorIterator in one call.
inline at::Tensor apply_tensor_with_binary_stride(
    const at::Tensor& self,
    const at::Tensor& other,
    const at::TensorOptions& options) {
  if (self.sizes().equals(other.sizes())) {
    if (self.is_contiguous() && other.is_contiguous()) {
      return at_npu::native::OpPreparation::apply_tensor_without_format(self.sizes(), options);
    }
    if (self.is_contiguous(at::MemoryFormat::ChannelsLast) && other.is_contiguous(at::MemoryFormat::ChannelsLast)) {
      return apply_tensor_channels_last(self, options);
    }
  }
  const bool self_is_scalar = self.dim() == 0;
  const bool other_is_scalar = other.dim() == 0;
  if ((self_is_scalar || has_standard_contiguous_strides(self)) &&
      (other_is_scalar || has_standard_contiguous_strides(other))) {
    if (other_is_scalar) {
      return at_npu::native::OpPreparation::apply_tensor_without_format(self.sizes(), options);
    }
    if (self_is_scalar) {
      return at_npu::native::OpPreparation::apply_tensor_without_format(other.sizes(), options);
    }
    auto output_size = op_infer::broadcast_ops_npu_output_size(self, other);
    return at_npu::native::OpPreparation::apply_tensor_without_format(output_size, options);
  }
  at::Tensor result;
  {
    at::NoNamesGuard guard;
    auto iter = at::TensorIterator::binary_op(result, self, other);
    result = iter.output(0);
  }
  TORCH_CHECK(result.scalar_type() == c10::typeMetaToScalarType(options.dtype()),
      "apply_tensor_with_binary_stride requires the declared output dtype to match the TensorIterator "
      "common dtype, but got ", options.dtype(), " and ", result.scalar_type(), OPS_ERROR(ErrCode::TYPE));
  return result;
}

} // namespace utils
} // namespace op_plugin

#endif // OP_PLUGIN_UTILS_OP_API_OUTPUT_STRIDE_H_
