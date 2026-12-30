// Copyright (c) 2026 Huawei Technologies Co., Ltd
// All rights reserved.
//
// Licensed under the BSD 3-Clause License  (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <ATen/MemoryOverlap.h>

#include "op_plugin/OpApiInterface.h"
#include "op_plugin/AclOpsInterface.h"
#include "op_plugin/utils/op_api_common.h"
#include "torch_npu/csrc/framework/utils/InternalFormatOpAdapter.h"

namespace op_api {
using npu_preparation = at_npu::native::OpPreparation;

namespace {
bool gelu_use_v1_route() {
    static auto gelu_sc = at_npu::native::env::CheckCompatibleImpl();
    return !c10_npu::IsAclnnOnly() && !gelu_sc;
}

} // namespace

at::Tensor gelu_backward(const at::Tensor & grad_output, const at::Tensor & self, std::string_view approximate)
{
    auto output_size_0 = op_infer::broadcast_ops_npu_output_size(grad_output, self);
    auto output_dtype_0 = at::native::result_type(grad_output, self);
    at::Tensor grad_input = npu_preparation::apply_tensor_without_format(output_size_0,
                                                                         grad_output.options().dtype(output_dtype_0));
    auto approximate_str = op_infer::npu_gelu_approximate_str(approximate);
    auto approximate_ptr = const_cast<char *>(approximate_str.c_str());
    if (gelu_use_v1_route()) {
        DO_COMPATIBILITY(aclnnGeluBackward, acl_op::gelu_backward(grad_output, self, approximate));
        EXEC_NPU_CMD(aclnnGeluBackward, grad_output, self, grad_input);
    } else {
        EXEC_NPU_CMD(aclnnGeluBackwardV2, grad_output, self, approximate_ptr, grad_input);
    }
    return grad_input;
}

at::Tensor & gelu_backward_out(
    const at::Tensor & grad_output,
    const at::Tensor & self,
    std::string_view approximate,
    at::Tensor & grad_input)
{
    auto output_size_0 = op_infer::broadcast_ops_npu_output_size(grad_output, self);
    auto output_dtype_0 = at::native::result_type(grad_output, self);
    TORCH_CHECK(c10::canCast(output_dtype_0, grad_input.scalar_type()),
        "result type ", output_dtype_0, " can't be cast to the desired output type ", grad_input.scalar_type(),
        OPS_ERROR(ErrCode::TYPE));
    auto approximate_str = op_infer::npu_gelu_approximate_str(approximate);
    auto approximate_ptr = const_cast<char *>(approximate_str.c_str());
    at::assert_no_partial_overlap(grad_input, grad_output);
    at::assert_no_partial_overlap(grad_input, self);
    npu_preparation::check_tensor({grad_output, self}, grad_input, output_size_0);
    if (grad_input.scalar_type() != output_dtype_0) {
        at::Tensor result = op_api::gelu_backward(grad_output, self, approximate);
        return grad_input.copy_(result);
    }
    if (gelu_use_v1_route()) {
        DO_COMPATIBILITY(aclnnGeluBackward,
            grad_input.copy_(acl_op::gelu_backward(grad_output, self, approximate)));
        EXEC_NPU_CMD(aclnnGeluBackward, grad_output, self, grad_input);
    } else {
        EXEC_NPU_CMD(aclnnGeluBackwardV2, grad_output, self, approximate_ptr, grad_input);
    }
    return grad_input;
}

} // namespace op_api
