// Copyright (c) 2026 Huawei Technologies Co., Ltd.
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

#include <ATen/NativeFunctions.h>
#include <ATen/core/grad_mode.h>
#include <c10/core/InferenceMode.h>

#include "op_plugin/AclOpsInterface.h"
#include "op_plugin/OpApiInterface.h"
#include "op_plugin/utils/op_api_common.h"

namespace op_api {
at::Tensor& fill_diagonal_(at::Tensor& self, const at::Scalar& fill_value, bool wrap)
{
    if ((at::GradMode::is_enabled() && self.requires_grad()) ||
        self._fw_grad(/*level=*/0).defined()) {
        return at::native::fill_diagonal_(self, fill_value, wrap);
    }

    TORCH_CHECK(!self.is_inference() || c10::InferenceMode::is_enabled(),
        "Inplace update to inference tensor outside InferenceMode is not allowed.");
    DO_COMPATIBILITY(aclnnInplaceFillDiagonal, acl_op::fill_diagonal_(self, fill_value, wrap));
    EXEC_NPU_CMD(aclnnInplaceFillDiagonal, self, fill_value, wrap);
    // The device call writes in place without going through an ATen inplace kernel.
    self.unsafeGetTensorImpl()->bump_version();
    return self;
}

} // namespace op_api
