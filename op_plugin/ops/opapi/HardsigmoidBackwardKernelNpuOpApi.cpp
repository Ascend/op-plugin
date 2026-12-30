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

#include <ATen/ExpandUtils.h>
#include <ATen/MemoryOverlap.h>

#include "op_plugin/AclOpsInterface.h"
#include "op_plugin/OpApiInterface.h"
#include "op_plugin/utils/op_api_common.h"

namespace op_api {
using npu_preparation = at_npu::native::OpPreparation;

// AOT functionalization rewrites .grad_input to this overload followed by a copy.
// ACLNN requires both inputs to have the broadcast output shape.
at::Tensor hardsigmoid_backward(const at::Tensor & grad_output, const at::Tensor & self)
{
    auto [expanded_grad, expanded_self] = at::expand_outplace(grad_output, self);
    DO_COMPATIBILITY(aclnnHardsigmoidBackward, acl_op::hardsigmoid_backward(*expanded_grad, *expanded_self));
    auto output_dtype = at::native::result_type(grad_output, self);
    at::Tensor result = npu_preparation::apply_tensor_without_format(
        expanded_grad->sizes(), grad_output.options().dtype(output_dtype));
    EXEC_NPU_CMD(aclnnHardsigmoidBackward, *expanded_grad, *expanded_self, result);
    return result;
}

at::Tensor & hardsigmoid_backward_out(
    const at::Tensor & grad_output,
    const at::Tensor & self,
    at::Tensor & grad_input)
{
    auto output_size_0 = op_infer::broadcast_ops_npu_output_size(grad_output, self);
    auto output_dtype_0 = at::native::result_type(grad_output, self);
    TORCH_CHECK(c10::canCast(output_dtype_0, grad_input.scalar_type()),
        "result type ", output_dtype_0, " can't be cast to the desired output type ", grad_input.scalar_type(),
        OPS_ERROR(ErrCode::TYPE));
    at::assert_no_partial_overlap(grad_input, grad_output);
    at::assert_no_partial_overlap(grad_input, self);
    npu_preparation::check_tensor({grad_output, self}, grad_input, output_size_0);
    auto expanded_grad = at::expand_size(grad_output, output_size_0);
    auto expanded_self = at::expand_size(self, output_size_0);
    DO_COMPATIBILITY(aclnnHardsigmoidBackward,
        grad_input.copy_(acl_op::hardsigmoid_backward(*expanded_grad, *expanded_self)));
    EXEC_NPU_CMD(aclnnHardsigmoidBackward, *expanded_grad, *expanded_self, grad_input);
    return grad_input;
}

} // namespace op_api
