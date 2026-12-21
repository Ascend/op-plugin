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
#include "op_plugin/utils/TernaryMemoryOverlap.h"
#include "op_plugin/utils/op_api_common.h"

namespace op_api {
using npu_preparation = at_npu::native::OpPreparation;

at::Tensor& lerp_out(
    const at::Tensor& self,
    const at::Tensor& end,
    const at::Tensor& weight,
    at::Tensor& out) {
  op_plugin::utils::check_ternary_memory_overlap(out, self, end, weight);
  DO_COMPATIBILITY(aclnnLerp, acl_op::lerp_out(self, end, weight, out));
  DO_COMPATIBILITY(aclnnLerps, acl_op::lerp_out(self, end, weight, out));

  auto input_size = op_infer::broadcast_ops_npu_output_size(self, end);
  auto output_size = op_infer::broadcast_ops_npu_output_size(input_size, weight.sizes());
  npu_preparation::check_tensor({self, end, weight}, out, out.scalar_type(), output_size);
  if (npu_preparation::IsCPUScalar(weight)) {
    at::Scalar weight_scalar = weight.item();
    EXEC_NPU_CMD(aclnnLerps, self, end, weight_scalar, out);
  } else {
    EXEC_NPU_CMD(aclnnLerp, self, end, weight, out);
  }
  return out;
}

at::Tensor& lerp_(at::Tensor& self, const at::Tensor& end, const at::Tensor& weight) {
  op_plugin::utils::check_ternary_memory_overlap(self, self, end, weight);
  DO_COMPATIBILITY(aclnnInplaceLerp, acl_op::lerp_(self, end, weight));
  DO_COMPATIBILITY(aclnnInplaceLerps, acl_op::lerp_(self, end, weight));

  if (npu_preparation::IsCPUScalar(weight)) {
    at::Scalar weight_scalar = weight.item();
    EXEC_NPU_CMD(aclnnInplaceLerps, self, end, weight_scalar);
  } else {
    EXEC_NPU_CMD(aclnnInplaceLerp, self, end, weight);
  }
  return self;
}
} // namespace op_api
