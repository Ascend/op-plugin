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

at::Tensor _adaptive_avg_pool3d(const at::Tensor& self, at::IntArrayRef output_size) {
  DO_COMPATIBILITY(aclnnAdaptiveAvgPool3d, acl_op::_adaptive_avg_pool3d(self, output_size));
  TORCH_CHECK_VALUE(
      output_size.size() == 3,
      "adaptive_avg_pool3d: output_size must be 3",
      OPS_ERROR(ErrCode::VALUE));
  TORCH_CHECK_VALUE(
      (self.dim() == 4 || self.dim() == 5),
      "adaptive_avg_pool3d(): Expected 4D or 5D tensor, but got ",
      self.sizes(),
      OPS_ERROR(ErrCode::VALUE));

  const auto ndim = self.dim();
  for (const auto i : c10::irange(ndim - 3, ndim)) {
    TORCH_CHECK_VALUE(
        self.size(i) > 0,
        "adaptive_avg_pool3d(): Expected input to have non-zero size for non-batch dimensions, "
        "but input has sizes ",
        self.sizes(),
        " with dimension ",
        i,
        " being empty",
        OPS_ERROR(ErrCode::VALUE));
  }

  // infer the output size: 0 means keeping the corresponding input dim
  c10::SmallVector<int64_t, 8> out_size(self.sizes().begin(), self.sizes().end());
  for (const auto i : c10::irange(3)) {
    if (output_size[i] != 0) {
      out_size[ndim - 3 + i] = output_size[i];
    }
  }
  // construct the output tensor of the NPU
  at::Tensor output = npu_preparation::apply_tensor_without_format(out_size, self.options());
  // calculate the output result of the NPU
  EXEC_NPU_CMD(aclnnAdaptiveAvgPool3d, self, output_size, output);
  return output;
}
}  // namespace op_api
