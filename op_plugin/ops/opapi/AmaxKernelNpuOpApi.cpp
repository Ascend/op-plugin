// Copyright (c) 2026 Huawei Technologies Co., Ltd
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

namespace op_api {
using npu_preparation = at_npu::native::OpPreparation;

namespace {
// The opapi path bypasses TORCH_META_FUNC(amax) (ATen/native/ReduceOps.cpp),
// so replicate its zero-numel checks (ATen/native/ReduceOpsUtils.h
// zero_numel_check_dims) with the upstream exception types and messages.
// Without them, a zero-numel full reduction reaches aclnnAmax, which neither
// raises nor writes the output, returning uninitialized memory.
void amax_check_zero_numel(const at::Tensor& self, at::IntArrayRef dim) {
  if (self.numel() != 0) {
    return;
  }
  TORCH_CHECK(
      !dim.empty(),
      "amax(): Expected reduction dim to be specified for input.numel() == 0. ",
      "Specify the reduction dim with the 'dim' argument.");
  for (const int64_t d : dim) {
    TORCH_CHECK_INDEX(
        self.size(d) != 0,
        "amax(): Expected reduction dim ", d, " to have non-zero size.");
  }
}
} // namespace

at::Tensor amax(const at::Tensor& self, at::IntArrayRef dim, bool keepdim) {
  amax_check_zero_numel(self, dim);
  DO_COMPATIBILITY(aclnnAmax, acl_op::amax(self, dim, keepdim));
  auto output_size = op_infer::reduce_ops_npu_output_size(self, dim, keepdim);
  auto result = npu_preparation::apply_tensor_without_format(self, output_size);
  EXEC_NPU_CMD(aclnnAmax, self, dim, keepdim, result);
  return result;
}

at::Tensor& amax_out(
    const at::Tensor& self,
    at::IntArrayRef dim,
    bool keepdim,
    at::Tensor& out) {
  amax_check_zero_numel(self, dim);
  DO_COMPATIBILITY(aclnnAmax, acl_op::amax_out(self, dim, keepdim, out));
  auto output_size = op_infer::reduce_ops_npu_output_size(self, dim, keepdim);
  npu_preparation::check_tensor({self}, out, out, output_size);
  EXEC_NPU_CMD(aclnnAmax, self, dim, keepdim, out);
  return out;
}
} // namespace op_api
