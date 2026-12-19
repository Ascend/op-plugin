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

static void upsample_nearest3d_dtype_check(const at::Tensor& self) {
  const auto dtype = self.scalar_type();
  TORCH_CHECK_NOT_IMPLEMENTED(
      dtype == at::ScalarType::Float || dtype == at::ScalarType::Double || dtype == at::ScalarType::Half ||
          dtype == at::ScalarType::BFloat16 || dtype == at::ScalarType::Byte,
      "\"upsample_nearest3d\" not implemented for '", toString(dtype), "'", OPS_ERROR(ErrCode::TYPE));
}

at::Tensor& upsample_nearest3d_out(
    const at::Tensor& self,
    at::IntArrayRef output_size,
    c10::optional<double> scales_d,
    c10::optional<double> scales_h,
    c10::optional<double> scales_w,
    at::Tensor& out) {
  DO_COMPATIBILITY(
      aclnnUpsampleNearest3d, acl_op::upsample_nearest3d_out(self, output_size, scales_d, scales_h, scales_w, out));
  auto output_osize = op_infer::upsample_nearest3d_npu_output_size(self, output_size);
  upsample_nearest3d_dtype_check(self);
  npu_preparation::check_tensor({self}, out, self, output_osize);
  double scales_d_attr = scales_d.value_or(0);
  double scales_h_attr = scales_h.value_or(0);
  double scales_w_attr = scales_w.value_or(0);
  EXEC_NPU_CMD(aclnnUpsampleNearest3d, self, output_size, scales_d_attr, scales_h_attr, scales_w_attr, out);
  return out;
}

at::Tensor upsample_nearest3d(
    const at::Tensor& self,
    at::IntArrayRef output_size,
    c10::optional<double> scales_d,
    c10::optional<double> scales_h,
    c10::optional<double> scales_w) {
  DO_COMPATIBILITY(aclnnUpsampleNearest3d, acl_op::upsample_nearest3d(self, output_size, scales_d, scales_h, scales_w));
  auto output_osize = op_infer::upsample_nearest3d_npu_output_size(self, output_size);
  upsample_nearest3d_dtype_check(self);
  at::Tensor result = npu_preparation::apply_tensor_without_format(self, output_osize);
  double scales_d_attr = scales_d.value_or(0);
  double scales_h_attr = scales_h.value_or(0);
  double scales_w_attr = scales_w.value_or(0);
  EXEC_NPU_CMD(aclnnUpsampleNearest3d, self, output_size, scales_d_attr, scales_h_attr, scales_w_attr, result);
  return result;
}
} // namespace op_api
