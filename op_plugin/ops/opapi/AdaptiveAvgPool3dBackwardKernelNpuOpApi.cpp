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

at::Tensor _adaptive_avg_pool3d_backward(
    const at::Tensor& grad_output,
    const at::Tensor& self) {
  DO_COMPATIBILITY(aclnnAdaptiveAvgPool3dBackward, acl_op::_adaptive_avg_pool3d_backward(grad_output, self));
  TORCH_CHECK_VALUE(
      (self.dim() == 4 || self.dim() == 5),
      "adaptive_avg_pool3d_backward(): Expected 4D or 5D tensor, but got ",
      self.sizes(),
      OPS_ERROR(ErrCode::VALUE));
  TORCH_CHECK_VALUE(
      grad_output.dim() == self.dim(),
      "adaptive_avg_pool3d_backward(): Expected dimensions ",
      self.dim(),
      " for `grad_output` but got dimensions ",
      grad_output.dim(),
      OPS_ERROR(ErrCode::VALUE));
  for (int64_t i = 0; i < self.dim() - 3; i++) {
    TORCH_CHECK_VALUE(
        self.size(i) == grad_output.size(i),
        "adaptive_avg_pool3d_backward(): input and grad_output must have the same size at dim ",
        i,
        ", but got ",
        self.size(i),
        " and ",
        grad_output.size(i),
        OPS_ERROR(ErrCode::VALUE));
  }
  TORCH_CHECK_VALUE(
      grad_output.scalar_type() == self.scalar_type(),
      "adaptive_avg_pool3d_backward(): Expected dtype ",
      self.scalar_type(),
      " for `grad_output` but got dtype ",
      grad_output.scalar_type(),
      OPS_ERROR(ErrCode::VALUE));
  // construct the output tensor of the NPU
  at::Tensor output = npu_preparation::apply_tensor_without_format(self);
  // calculate the output result of the NPU
  EXEC_NPU_CMD(aclnnAdaptiveAvgPool3dBackward, grad_output, self, output);
  return output;
}
}  // namespace op_api
