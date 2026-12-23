// Copyright (c) 2023 Huawei Technologies Co., Ltd
// Copyright (c) 2019, Facebook CORPORATION.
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

#include <ATen/MemoryOverlap.h>
#include "op_plugin/AclOpsInterface.h"
#include "op_plugin/OpApiInterface.h"
#include "op_plugin/utils/op_api_common.h"
#include "torch_npu/csrc/core/npu/register/OptionsManager.h"

namespace op_api {
using npu_preparation = at_npu::native::OpPreparation;

static inline bool needs_float_scalar_opmath(
    const at::ScalarType dtype,
    const at::Scalar& scalar) {
  return scalar.isFloatingPoint() &&
      (dtype == at::ScalarType::Half || dtype == at::ScalarType::BFloat16);
}

// Ascend950 and later keep fp32 opmath for the scalar operand of
// aclnnMuls/aclnnInplaceMuls natively, so the fp32-upload workaround below is
// only needed on earlier SoCs, where aclnnMuls truncates the scalar to the
// compute dtype.
static inline bool is_soc_before_950() {
  return c10_npu::GetSocVersion() < c10_npu::SocVersion::Ascend950;
}

static at::Tensor self_tensor_to_device(
    const at::Tensor& tensor,
    const at::ScalarType result_type,
    const c10::Device device) {
  if (npu_preparation::is_scalar_wrapped_to_tensor(tensor) ||
      (tensor.dim() == 0 && !torch_npu::utils::is_npu(tensor))) {
    at::Scalar scalar = tensor.item();
    // keep floating scalar at opmath precision
    at::ScalarType scalar_type = needs_float_scalar_opmath(result_type, scalar)
        ? at::ScalarType::Float
        : result_type;
    return npu_preparation::copy_scalar_to_device(scalar, scalar_type, device);
  }
  return tensor;
}

at::Tensor& inplace_mul_out_npu_no_check(at::Tensor& self, const at::Tensor& other) {
  // check if other scalar tensor
  if (other.dim() == 0 && !torch_npu::utils::is_npu(other)) {
    c10::Scalar other_scalar = other.item();
    // in-place: result is self, so self.scalar_type() is the result dtype.
    if (is_soc_before_950() && needs_float_scalar_opmath(self.scalar_type(), other_scalar)) {
      at::Tensor other_cp = npu_preparation::copy_scalar_to_device(
          other_scalar, at::ScalarType::Float, self.device());
      EXEC_NPU_CMD(aclnnInplaceMul, self, other_cp);
    } else {
      EXEC_NPU_CMD(aclnnInplaceMuls, self, other_scalar);
    }
  } else {
    EXEC_NPU_CMD(aclnnInplaceMul, self, other);
  }
  return self;
}

at::Tensor& mul_out_npu_no_check(const at::Tensor& self, const at::Tensor& other, at::Tensor& result) {
  // check if other scalar tensor
  if (other.dim() == 0 && !torch_npu::utils::is_npu(other)) {
    c10::Scalar other_scalar = other.item();
    // Judge on the result dtype: when the result is promoted beyond the
    // operands (e.g. fp16 x fp64, or a wider out=), the scalar must keep the
    // promoted precision instead of taking the Half/BFloat16 opmath branch.
    if (is_soc_before_950() && needs_float_scalar_opmath(result.scalar_type(), other_scalar)) {
      at::Tensor other_cp = npu_preparation::copy_scalar_to_device(
          other_scalar, at::ScalarType::Float, result.device());
      EXEC_NPU_CMD(aclnnMul, self, other_cp, result);
    } else {
      EXEC_NPU_CMD(aclnnMuls, self, other_scalar, result);
    }
  } else {
    EXEC_NPU_CMD(aclnnMul, self, other, result);
  }
  return result;
}

static at::Tensor mul_dest_output(const at::Tensor& self, const at::Tensor& other) {
  bool isSelfWrapped = npu_preparation::is_scalar_wrapped_to_tensor(self);
  return isSelfWrapped ? other : self;
}

at::Tensor& mul_out(const at::Tensor& self, const at::Tensor& other, at::Tensor& result) {
  DO_COMPATIBILITY(aclnnMul, acl_op::mul_out(self, other, result));
  DO_COMPATIBILITY(aclnnMuls, acl_op::mul_out(self, other, result));
  // calculate the output size
  at::Tensor output_tensor = mul_dest_output(self, other);
  auto output_size = op_infer::broadcast_ops_npu_output_size(self, other);
  at::ScalarType result_type = at::native::result_type(self, other);
  at::Tensor self_cp = self_tensor_to_device(self, result_type, result.device());
  npu_preparation::check_tensor({self}, result, result.scalar_type(), output_size);
  // calculate the output result of the NPU
  mul_out_npu_no_check(self_cp, other, result);
  return result;
}

at::Tensor mul(const at::Tensor& self, const at::Tensor& other) {
  DO_COMPATIBILITY(aclnnMul, acl_op::mul(self, other));
  DO_COMPATIBILITY(aclnnMuls, acl_op::mul(self, other));
  // calculate the output size
  at::Tensor output_tensor = mul_dest_output(self, other);
  auto output_size = op_infer::broadcast_ops_npu_output_size(self, other);

  at::ScalarType result_type = at::native::result_type(self, other);
  at::Tensor self_cp = self_tensor_to_device(self, result_type, output_tensor.device());

  // construct the output tensor of the NPU
  at::Tensor result =
      npu_preparation::apply_tensor_without_format(output_size, output_tensor.options().dtype(result_type));

  // calculate the output result of the NPU
  mul_out_npu_no_check(self_cp, other, result);
  return result;
}

at::Tensor mul(const at::Tensor& self, const at::Scalar& other) {
  DO_COMPATIBILITY(aclnnMuls, acl_op::mul(self, other));
  // A weak floating scalar never promotes the result dtype, so the result
  // dtype equals self.scalar_type() whenever this branch can trigger.
  const bool use_float_scalar =
      is_soc_before_950() && needs_float_scalar_opmath(self.scalar_type(), other);
  if (use_float_scalar) {
    DO_COMPATIBILITY(aclnnMul, acl_op::mul(self, other));
  }
  auto output_size = op_infer::input_same_output_size(self);
  at::ScalarType result_type = at::native::result_type(self, other);
  // construct the output tensor of the Npu
  at::Tensor result = npu_preparation::apply_tensor_without_format(output_size, self.options().dtype(result_type));
  // calculate the output result of the NPU
  if (use_float_scalar) {
    at::Tensor other_cp = npu_preparation::copy_scalar_to_device(
        other, at::ScalarType::Float, result.device());
    EXEC_NPU_CMD(aclnnMul, self, other_cp, result);
  } else {
    EXEC_NPU_CMD(aclnnMuls, self, other, result);
  }
  return result;
}

at::Tensor& mul_(at::Tensor& self, const at::Tensor& other) {
  DO_COMPATIBILITY(aclnnInplaceMul, acl_op::mul_(self, other));
  DO_COMPATIBILITY(aclnnInplaceMuls, acl_op::mul_(self, other));
  TORCH_CHECK(torch_npu::utils::is_npu(self), "Inplace tensor self must be NPU-Tensor.", OPS_ERROR(ErrCode::PARAM));
  npu_preparation::check_memory({self, other}, {self});
  inplace_mul_out_npu_no_check(self, other);
  return self;
}

at::Tensor& mul_(at::Tensor& self, const at::Scalar& other) {
  at::assert_no_internal_overlap(self);
  DO_COMPATIBILITY(aclnnInplaceMuls, acl_op::mul_(self, other));
  TORCH_CHECK(torch_npu::utils::is_npu(self), "Inplace tensor self must be NPU-Tensor.", OPS_ERROR(ErrCode::PARAM));
  EXEC_NPU_CMD(aclnnInplaceMuls, self, other);
  return self;
}
} // namespace op_api
