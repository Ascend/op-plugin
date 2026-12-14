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

namespace {
// CPU semantics: integer division/remainder/fmod with a zero divisor raises
// ZeroDivisionError. The aclnn kernels produce wrapped byte-level results
// instead (see #628: div->-1, remainder->dividend, fmod->0). Check the
// divisor is checked only when the promoted result type (at::native::
// result_type) is still integral; mixed float paths keep CUDA-compatible
// IEEE semantics per upstream behavior. The tensor-tensor check performs one
// host synchronization per call, accepted here for correctness; revisit if
// hot paths need a cheaper contract.
// An empty operand performs no element-wise computation on either backend, so
// CPU returns an empty result without raising (torch.remainder(empty(0), 0) is
// valid). Exempt that case before reading the divisor, otherwise a zero
// divisor scalar fails the check for a result that has no elements at all.
inline void check_int_divisor_nonzero_npu(const at::Tensor& self, const at::Tensor& divisor)
{
  if (self.numel() == 0 || divisor.numel() == 0 ||
      !at::isIntegralType(at::native::result_type(self, divisor), /*includeBool=*/false)) {
    return;
  }
  TORCH_CHECK(divisor.ne(0).all().item<bool>(), "ZeroDivisionError: integer division or modulo by zero");
}

// remainder.Scalar_Tensor: the dividend is a Scalar, the divisor is the tensor
// handed to aclnnRemainderScalarTensor, so it needs the same zero check gated
// on the promoted type (an integral scalar keeps CPU's ZeroDivisionError, a
// floating scalar keeps IEEE NaN results).
inline void check_int_divisor_nonzero_npu(const at::Scalar& self, const at::Tensor& divisor)
{
  if (divisor.numel() == 0 ||
      !at::isIntegralType(at::native::result_type(self, divisor), /*includeBool=*/false)) {
    return;
  }
  TORCH_CHECK(divisor.ne(0).all().item<bool>(), "ZeroDivisionError: integer division or modulo by zero");
}
}  // namespace


static const int64_t SIZE_INT64 = 8;

// get the shape result after broadcast
static at::Tensor remainder_dest_output(const at::Tensor& self, const at::Tensor& other) {
  bool isSelfWrapped = !torch_npu::utils::is_npu(self);
  return isSelfWrapped ? other : self;
}

// tensor + scalar
at::Tensor& remainder_out(const at::Tensor& self, const at::Scalar& other, at::Tensor& out) {
  DO_COMPATIBILITY(aclnnRemainderTensorScalar, acl_op::remainder_out(self, other, out));
  npu_preparation::check_tensor({self}, out, out.scalar_type(), self.sizes());
  EXEC_NPU_CMD(aclnnRemainderTensorScalar, self, other, out);
  return out;
}

at::Tensor remainder(const at::Tensor& self, const at::Scalar& other) {
  DO_COMPATIBILITY(aclnnRemainderTensorScalar, acl_op::remainder(self, other));
  at::ScalarType result_type = at::native::result_type(self, other); // promote_type
  at::Tensor result = npu_preparation::apply_tensor(self, self.options().dtype(result_type));
  EXEC_NPU_CMD(aclnnRemainderTensorScalar, self, other, result);
  return result;
}

at::Tensor& remainder_(at::Tensor& self, const at::Scalar& other) {
  DO_COMPATIBILITY(aclnnInplaceRemainderTensorScalar, acl_op::remainder_(self, other));
  EXEC_NPU_CMD(aclnnInplaceRemainderTensorScalar, self, other);
  return self;
}

// scalar + tensor
at::Tensor remainder(const at::Scalar& self, const at::Tensor& other) {
  check_int_divisor_nonzero_npu(self, other);
  at::ScalarType result_type = at::native::result_type(self, other); // promote_type
  at::Tensor result = npu_preparation::apply_tensor(other, other.options().dtype(result_type));
  EXEC_NPU_CMD(aclnnRemainderScalarTensor, self, other, result);
  return result;
}

// tensor + tensor
at::Tensor& remainder_out(const at::Tensor& self, const at::Tensor& other, at::Tensor& out) {
  check_int_divisor_nonzero_npu(self, other);
  DO_COMPATIBILITY(aclnnRemainderTensorTensor, acl_op::remainder_out(self, other, out));
  auto broadcast_shape = op_infer::broadcast_ops_npu_output_size(self, other);
  npu_preparation::check_tensor({self, other}, out, out.scalar_type(), broadcast_shape);

  if (npu_preparation::IsCPUScalar(self)) {
    const at::Scalar self_scalar = self.item();
    EXEC_NPU_CMD(aclnnRemainderScalarTensor, self_scalar, other, out);
  } else if (npu_preparation::IsCPUScalar(other)) {
    const at::Scalar other_scalar = other.item();
    EXEC_NPU_CMD(aclnnRemainderTensorScalar, self, other_scalar, out);
  } else {
    EXEC_NPU_CMD(aclnnRemainderTensorTensor, self, other, out);
  }
  return out;
}

at::Tensor remainder(const at::Tensor& self, const at::Tensor& other) {
  check_int_divisor_nonzero_npu(self, other);
  DO_COMPATIBILITY(aclnnRemainderTensorTensor, acl_op::remainder(self, other));
  at::Tensor output_tensor = remainder_dest_output(self, other);
  auto output_size = op_infer::broadcast_ops_npu_output_size(self, other);
  at::ScalarType result_type = at::native::result_type(self, other); // promote_type
  at::Tensor result =
      npu_preparation::apply_tensor(output_size, output_tensor.options().dtype(result_type), output_tensor);

  if (npu_preparation::IsCPUScalar(self)) {
    const at::Scalar self_scalar = self.item();
    EXEC_NPU_CMD(aclnnRemainderScalarTensor, self_scalar, other, result);
  } else if (npu_preparation::IsCPUScalar(other)) {
    const at::Scalar other_scalar = other.item();
    EXEC_NPU_CMD(aclnnRemainderTensorScalar, self, other_scalar, result);
  } else {
    EXEC_NPU_CMD(aclnnRemainderTensorTensor, self, other, result);
  }

  return result;
}

at::Tensor& remainder_(at::Tensor& self, const at::Tensor& other) {
  check_int_divisor_nonzero_npu(self, other);
  DO_COMPATIBILITY(aclnnInplaceRemainderTensorTensor, acl_op::remainder_(self, other));
  if (npu_preparation::IsCPUScalar(other)) {
    const at::Scalar other_scalar = other.item();
    return op_api::remainder_(self, other_scalar);
  }
  at::ScalarType promote_type = at::native::result_type(self, other);
  EXEC_NPU_CMD(aclnnInplaceRemainderTensorTensor, self, other);

  return self;
}
} // namespace op_api
