// Copyright (c) 2025 Huawei Technologies Co., Ltd
// All rights reserved.
//
// Licensed under the BSD 3-Clause License  (the "License");
// you may not use this file except in compliance with the License.
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef OP_PLUGIN_UTILS_KERNEL_NPU_NEW_PARAMS
#define OP_PLUGIN_UTILS_KERNEL_NPU_NEW_PARAMS

#include <ATen/ATen.h>
#include <string_view>

#include "torch_npu/csrc/core/npu/NPUException.h"
#include "op_plugin/utils/AdvancedIndex.h"
#include "op_plugin/utils/OpUtils.h"
#include "op_plugin/utils/Export.h"

namespace op_infer {

OP_PLUGIN_HIDDEN int64_t npu_gelu_approximate_mode(std::string_view approximate);
OP_PLUGIN_HIDDEN std::string npu_gelu_approximate_str(std::string_view approximate);
OP_PLUGIN_HIDDEN bool npu_add_rms_norm_quant_param_check(
    c10::optional<at::Tensor> scales2,
    c10::optional<at::Tensor> zero_points2,
    int64_t axis,
    bool div_mode);

enum class ClampBoundSide {
  LOWER = 0,
  UPPER = 1
};

// Prepares a scalar clamp bound for the op_api path: an out-of-range bound that cannot change any
// element is saturated to the dtype limit (same result as dropping it), a bound that would force
// every element out of range raises, and a representable bound is returned as is. For non-integral
// result dtypes the bound is only checked against the operation math type range, as the scalar
// kernels do.
OP_PLUGIN_HIDDEN c10::optional<at::Scalar> prepare_clamp_bound(
    const c10::optional<at::Scalar>& bound, at::ScalarType result_dtype, ClampBoundSide side);

// hardtanh keeps the input dtype for integral tensors, so its bounds are truncated to int64
// before being prepared like clamp bounds.
OP_PLUGIN_HIDDEN at::Scalar prepare_hardtanh_bound(
    const at::Scalar& bound, at::ScalarType result_dtype, ClampBoundSide side);

} // namespace op_infer

#include "op_plugin/utils/SearchsortedSideUtil.h"
#include "op_plugin/utils/SearchsortedValidateUtil.h"
#include "op_plugin/utils/SearchsortedWarnUtil.h"

#endif // OP_PLUGIN_UTILS_KERNEL_NPU_NEW_PARAMS
