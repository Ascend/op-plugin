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

namespace op_api {
using npu_preparation = at_npu::native::OpPreparation;

namespace {
// 反向梯度应在所有输入 type promotion 后的公共 dtype 下计算，而不是降到 target 的 dtype。
// aclnnBinaryCrossEntropyWithLogitsBackward 要求所有输入与输出同 dtype，因此需要把输入
// 统一 cast 到公共 dtype。
at::ScalarType bce_with_logits_backward_compute_dtype(
    const at::Tensor& self,
    const at::Tensor& target,
    const c10::optional<at::Tensor>& weight_opt,
    const c10::optional<at::Tensor>& pos_weight_opt) {
  at::ScalarType compute_dtype = c10::promoteTypes(self.scalar_type(), target.scalar_type());
  if (weight_opt.has_value() && weight_opt->defined()) {
    compute_dtype = c10::promoteTypes(compute_dtype, weight_opt->scalar_type());
  }
  if (pos_weight_opt.has_value() && pos_weight_opt->defined()) {
    compute_dtype = c10::promoteTypes(compute_dtype, pos_weight_opt->scalar_type());
  }
  return compute_dtype;
}

// dtype 相同时直接返回原张量，避免同 dtype 场景的额外拷贝。
at::Tensor bce_with_logits_backward_cast(const at::Tensor& tensor, at::ScalarType dtype) {
  return tensor.scalar_type() == dtype ? tensor : tensor.to(dtype);
}

c10::optional<at::Tensor> bce_with_logits_backward_cast_opt(
    const c10::optional<at::Tensor>& tensor_opt,
    at::ScalarType dtype) {
  if (!tensor_opt.has_value() || !tensor_opt->defined()) {
    return c10::nullopt;
  }
  return bce_with_logits_backward_cast(*tensor_opt, dtype);
}
} // namespace

at::Tensor npu_binary_cross_entropy_with_logits_backward(
    const at::Tensor& grad_output,
    const at::Tensor& self,
    const at::Tensor& target,
    const c10::optional<at::Tensor>& weight_opt,
    const c10::optional<at::Tensor>& pos_weight_opt,
    int64_t reduction) {
  DO_COMPATIBILITY(
      aclnnBinaryCrossEntropyWithLogitsBackward,
      acl_op::npu_binary_cross_entropy_with_logits_backward(
          grad_output, self, target, weight_opt, pos_weight_opt, reduction));

  auto compute_dtype = bce_with_logits_backward_compute_dtype(self, target, weight_opt, pos_weight_opt);
  // EXEC_NPU_CMD 的参数按左值引用传递，cast 结果需先落到具名局部变量。
  at::Tensor grad_output_cast = bce_with_logits_backward_cast(grad_output, compute_dtype);
  at::Tensor self_cast = bce_with_logits_backward_cast(self, compute_dtype);
  at::Tensor target_cast = bce_with_logits_backward_cast(target, compute_dtype);
  c10::optional<at::Tensor> weight_cast = bce_with_logits_backward_cast_opt(weight_opt, compute_dtype);
  c10::optional<at::Tensor> pos_weight_cast = bce_with_logits_backward_cast_opt(pos_weight_opt, compute_dtype);
  at::Tensor out = npu_preparation::apply_tensor_without_format(
      target.sizes(), grad_output.options().dtype(compute_dtype));

  EXEC_NPU_CMD(
      aclnnBinaryCrossEntropyWithLogitsBackward,
      grad_output_cast,
      self_cast,
      target_cast,
      weight_cast,
      pos_weight_cast,
      reduction,
      out);
  return out;
}

} // namespace op_api
