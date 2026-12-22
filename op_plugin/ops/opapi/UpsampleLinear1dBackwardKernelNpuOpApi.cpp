// Copyright (c) 2023 Huawei Technologies Co., Ltd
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

at::Tensor upsample_linear1d_backward(
    const at::Tensor& grad_output,
    at::IntArrayRef output_size,
    at::IntArrayRef input_size,
    bool align_corners,
    c10::optional<double> scales) {
  DO_COMPATIBILITY(
      aclnnUpsampleLinear1dBackward,
      acl_op::upsample_linear1d_backward(grad_output, output_size, input_size, align_corners, scales));
  double scales_attr = scales.value_or(0);

  at::Tensor grad_input = npu_preparation::apply_tensor(grad_output, input_size);
  if (grad_input.numel() == 0) {
    ASCEND_LOGI("upsample_linear1d_backward: skipping empty grad_input.");
    return grad_input;
  }

  EXEC_NPU_CMD(
      aclnnUpsampleLinear1dBackward, grad_output, output_size, input_size, align_corners, scales_attr, grad_input);
  return grad_input;
}
} // namespace op_api
