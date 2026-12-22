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

#include "op_plugin/AclOpsInterface.h"
#include "op_plugin/OpApiInterface.h"
#include "op_plugin/utils/op_api_common.h"
#include <ATen/native/Resize.h>

namespace op_api {
using npu_preparation = at_npu::native::OpPreparation;

// SORT_POLICY: 0 means default sort, 1 means bitonic sort
static const int64_t SORT_POLICY = 1;

namespace {
// opapi kernels bypass TORCH_META_FUNC(topk), so replicate the meta checks
// (ATen/native/Sorting.cpp) with the exception types and messages of the
// PyTorch version being built: 2.1-2.8 have no complex/bool check, 2.9-2.14
// raise RuntimeError with an "on CPU" suffix, 2.15 switches to
// TypeError/NotImplementedError, and 2.16 drops the suffix.
void topk_check_inputs(const at::Tensor& self, int64_t k, int64_t dim) {
  int64_t wrapped_dim = at::maybe_wrap_dim(dim, self.dim(), /*wrap_scalar=*/true);
  TORCH_CHECK(
      k >= 0 && k <= (self.dim() > 0 ? self.size(wrapped_dim) : 1),
      "selected index k out of range");
#if VERSION_BETWEEN(V2R16, VERSION_NEWEST)
  TORCH_CHECK_TYPE(
      !self.is_complex(),
      "topk does not support complex dtypes");
  TORCH_CHECK_NOT_IMPLEMENTED(
      !(self.scalar_type() == at::kBool),
      "topk does not support bool dtypes");
#elif VERSION_BETWEEN(V2R15, V2R15)
  TORCH_CHECK_TYPE(
      !self.is_complex(),
      " topk does not support complex dtypes on CPU");
  TORCH_CHECK_NOT_IMPLEMENTED(
      !(self.scalar_type() == at::kBool),
      "topk does not support bool dtypes on CPU");
#elif VERSION_BETWEEN(V2R9, V2R14)
  TORCH_CHECK(
      !self.is_complex(),
      " topk does not support complex dtypes on CPU");
  TORCH_CHECK(
      !(self.scalar_type() == at::kBool),
      "topk does not support bool dtypes on CPU");
#endif
}
} // namespace

std::tuple<at::Tensor&, at::Tensor&> topk_out(
    const at::Tensor& self,
    int64_t k,
    int64_t dim,
    bool largest,
    bool sorted,
    at::Tensor& values,
    at::Tensor& indices) {
  topk_check_inputs(self, k, dim);
  if (self.dim() == 0) {
    // 0-dim scalar: return (value, 0) directly, matching aten CPU semantics.
    TORCH_CHECK(
        self.options().dtype() == values.dtype(),
        "Expected out tensor to have dtype ",
        self.options().dtype(),
        ", but got ",
        values.dtype(),
        " instead");
    TORCH_CHECK(
        self.options().device() == values.device(),
        "Expected out tensor to have device ",
        self.options().device(),
        ", but got ",
        values.device(),
        " instead");
    at::native::resize_output(values, self.sizes());
    TORCH_CHECK(
        self.options().dtype(at::kLong).dtype() == indices.dtype(),
        "Expected out tensor to have dtype ",
        self.options().dtype(at::kLong).dtype(),
        ", but got ",
        indices.dtype(),
        " instead");
    TORCH_CHECK(
        self.options().device() == indices.device(),
        "Expected out tensor to have device ",
        self.options().device(),
        ", but got ",
        indices.device(),
        " instead");
    at::native::resize_output(indices, self.sizes());
    values.copy_(self);
    indices.zero_();
    return std::tuple<at::Tensor&, at::Tensor&>(values, indices);
  }
  static const bool is_aclnn_top_k_v2_available = check_aclnn_kernel_available("aclnnTopkV2");
  if (!is_aclnn_top_k_v2_available) {
    DO_COMPATIBILITY(aclnnTopk, acl_op::topk_out(self, k, dim, largest, sorted, values, indices));
  }
  auto output_size = op_infer::topk_npu_output_size(self, k, dim);
  npu_preparation::check_tensor({self}, values, self.scalar_type(), output_size);
  npu_preparation::check_tensor({self}, indices, at::ScalarType::Long, output_size);

  if (is_aclnn_top_k_v2_available) {
    EXEC_NPU_CMD(aclnnTopkV2, self, k, dim, largest, sorted, SORT_POLICY, values, indices);
  } else {
    EXEC_NPU_CMD(aclnnTopk, self, k, dim, largest, sorted, values, indices);
  }
  return std::tuple<at::Tensor&, at::Tensor&>(values, indices);
}

std::tuple<at::Tensor, at::Tensor> topk(const at::Tensor& self, int64_t k, int64_t dim, bool largest, bool sorted) {
  topk_check_inputs(self, k, dim);
  if (self.dim() == 0) {
    at::Tensor values = at::zeros_like(self).fill_(self);
    at::Tensor indices = at::zeros_like(self, at::kLong);
    return std::tuple<at::Tensor, at::Tensor>(values, indices);
  }
  static const bool is_aclnn_top_k_v2_available = check_aclnn_kernel_available("aclnnTopkV2");
  if (!is_aclnn_top_k_v2_available) {
    DO_COMPATIBILITY(aclnnTopk, acl_op::topk(self, k, dim, largest, sorted));
  }
  auto output_size = op_infer::topk_npu_output_size(self, k, dim);
  at::Tensor values = npu_preparation::apply_tensor_without_format(output_size, self.options());
  at::Tensor indices = npu_preparation::apply_tensor_without_format(output_size, self.options().dtype(at::kLong));

  if (is_aclnn_top_k_v2_available) {
    EXEC_NPU_CMD(aclnnTopkV2, self, k, dim, largest, sorted, SORT_POLICY, values, indices);
  } else {
    EXEC_NPU_CMD(aclnnTopk, self, k, dim, largest, sorted, values, indices);
  }
  return std::tuple<at::Tensor, at::Tensor>(values, indices);
}

} // namespace op_api
