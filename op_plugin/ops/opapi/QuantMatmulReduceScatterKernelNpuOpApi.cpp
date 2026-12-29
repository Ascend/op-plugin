// Copyright (c) 2025 Huawei Technologies Co., Ltd
// All rights reserved.
//
// Licensed under the BSD 3-Clause License (the "License");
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

#include "op_plugin/utils/OpUtils.h"
#include <set>
#include "op_plugin/OpApiInterface.h"
#include "op_plugin/utils/op_api_common.h"
#include "torch_npu/csrc/framework/utils/InternalFormatOpAdapter.h"

namespace op_api {
using npu_preparation = at_npu::native::OpPreparation;

static bool is_transpose_last_two_dims(const at::Tensor& tensor) {
  if (tensor.dim() < 2 || tensor.dim() > 6) {
    return false;
  }
  int64_t dim1 = tensor.dim() - 1;
  int64_t dim2 = tensor.dim() - 2;
  if (tensor.stride(dim2) == 1 && tensor.stride(dim1) == tensor.size(dim2)) {
    int64_t tmpNxD = tensor.size(dim1) * tensor.size(dim2);
    for (int64_t batchDim = tensor.dim() - 3; batchDim >= 0; batchDim--) {
      if (tensor.stride(batchDim) != tmpNxD) {
        return false;
      }
      tmpNxD *= tensor.size(batchDim);
    }
    if (tensor.size(dim1) == 1 && tensor.size(dim2) == 1) {
      return false;
    }
    return true;
  }
  return false;
}

const std::set<int> SUPPORT_WORLD_SIZE_LIST{2, 4, 8, 16, 32, 64};
static const int DIM_TWO = 2;
static const int64_t FP4_FACTOR = 2;
std::tuple<at::Tensor, at::Tensor> npu_quant_mm_reduce_scatter(const at::Tensor &self, const at::Tensor &x2,
    std::string_view hcom, int64_t world_size, std::string_view reduce_op, const c10::optional<at::Tensor> &bias,
    const c10::optional<at::Tensor> &x1_scale, const c10::optional<at::Tensor> &x2_scale,
    const c10::optional<at::Tensor> &quant_scale, int64_t block_size, int64_t comm_turn,
    c10::OptionalIntArrayRef group_sizes, bool amax_output, c10::optional<int64_t> y_dtype,
    c10::optional<int64_t> x1_dtype, c10::optional<int64_t> x2_dtype, c10::optional<int64_t> x1_scale_dtype,
    c10::optional<int64_t> x2_scale_dtype, c10::optional<std::string_view> comm_mode) {
    TORCH_CHECK(SUPPORT_WORLD_SIZE_LIST.find(world_size) != SUPPORT_WORLD_SIZE_LIST.end(),
        "world_size should be in [2, 4, 8, 16, 32, 64], but the actual value is ", world_size,
        OPS_ERROR(ErrCode::VALUE));
    TORCH_CHECK(self.dim() == DIM_TWO && x2.dim() == DIM_TWO,
        "Both inputs of mm are required to be 2D, but the actual inputs are ", self.dim(), "D and ", x2.dim(), "D",
        OPS_ERROR(ErrCode::PARAM));
    TORCH_CHECK(world_size != 0, "world_size cannot be zero", OPS_ERROR(ErrCode::PARAM));
    TORCH_CHECK(self.size(0) % world_size == 0, "The M-axis in input of Matmul should be be divisible by world_size",
        OPS_ERROR(ErrCode::PARAM));
    std::string_view default_comm_mode =
        op_plugin::utils::is_lt_soc_version_950() ? "aiv" : "ai_cpu";
    std::string_view comm_mode_value = comm_mode.value_or(default_comm_mode);
    std::string hcom_str = std::string(hcom);
    std::string reduce_op_str = std::string(reduce_op);
    std::string comm_mode_str = std::string(comm_mode_value);
    at::IntArrayRef group_size_list = group_sizes.value_or(at::IntArrayRef{});
    int64_t group_size = op_plugin::utils::check_and_get_group_size(group_size_list);
    TORCH_CHECK(group_size != -1, "Invalid group_sizes.", OPS_ERROR(ErrCode::PARAM));
    const auto fp4_dtype = static_cast<int64_t>(c10_npu::DType::FLOAT4_E2M1);
    const auto hif4_dtype = static_cast<int64_t>(c10_npu::DType::HIFLOAT4);
    const bool is_check_mxfp4 = x1_dtype == fp4_dtype || x2_dtype == fp4_dtype;
    // 仅在原生与显式 FP4 混用时补齐缺省类型，不转换 Tensor 数据。
    if (is_check_mxfp4) {
        if (!x1_dtype.has_value() && self.scalar_type() == at::ScalarType::Float4_e2m1fn_x2) {
            x1_dtype = fp4_dtype;
        }
        if (!x2_dtype.has_value() && x2.scalar_type() == at::ScalarType::Float4_e2m1fn_x2) {
            x2_dtype = fp4_dtype;
        }
    }
    bool is_fp4 = x1_dtype == x2_dtype && (x1_dtype == fp4_dtype || x1_dtype == hif4_dtype);
    // 两侧均省略 dtype 时仅识别原生 FP4，保留 TensorWrapper 的自动类型推导。
    if (!x1_dtype.has_value() && !x2_dtype.has_value()) {
        is_fp4 = self.scalar_type() == at::ScalarType::Float4_e2m1fn_x2 &&
                 x2.scalar_type() == at::ScalarType::Float4_e2m1fn_x2;
    }
    bool is_transpose_x2 = is_transpose_last_two_dims(x2);
    const bool packed_k = (is_check_mxfp4 || is_fp4) && !is_transpose_x2;
    if (!packed_k) {
        TORCH_CHECK(self.size(1) == x2.size(0),
            "The K-axis in the two inputs of Matmul must be equal, but in reality, the K-axis of x1 is ", self.size(1),
            " and the K-axis of x2 is ", x2.size(0), OPS_ERROR(ErrCode::PARAM));
    } else {
        TORCH_CHECK(self.size(1) * 2 == x2.size(0),
            "The K-axis in the two inputs of Matmul must be equal, but in reality, the K-axis of x1 is ", self.size(1) * 2,
            " and the K-axis of x2 is ", x2.size(0), OPS_ERROR(ErrCode::PARAM));
    }
    int64_t output_size_m = self.size(0) / (world_size != 0 ? world_size : 1);
    int64_t output_size_n = (is_fp4 && !is_transpose_x2) ? x2.size(1) * FP4_FACTOR : x2.size(1);
    auto output_size = {output_size_m, output_size_n};
    auto output_scalar_type = self.scalar_type();
    bool is_fp16_or_bf16 = ((output_scalar_type == at::kBFloat16) || (output_scalar_type == at::kHalf));
    if (is_fp16_or_bf16) {
        if (y_dtype.has_value()) {
            auto y_scalar_type = npu_preparation::convert_to_scalar_type(c10_npu::GetAclDataType(y_dtype.value()));
            auto selfType = c10::getDtypeNames(self.scalar_type()).first;
            auto yType = c10::getDtypeNames(y_scalar_type).first;
            TORCH_CHECK(y_scalar_type == self.scalar_type(), "When input is float16 or bfloat16, output should ",
                "be the same as input dtype. Expected output dtype:", selfType, ", but got:", yType,
                OPS_ERROR(ErrCode::PARAM));
        }
    } else {
        TORCH_CHECK(
            y_dtype.has_value(), "input dtype is not bf16 or fp16, but no input y_dtype", OPS_ERROR(ErrCode::PARAM));
        auto output_acltype = c10_npu::GetAclDataType(y_dtype.value());
        output_scalar_type = npu_preparation::convert_to_scalar_type(output_acltype);
    }
    c10::TensorOptions options = self.options().dtype(output_scalar_type);
    auto result = npu_preparation::apply_tensor_without_format(output_size, options);
    char *reduce_op_ptr = const_cast<char *>(reduce_op_str.data());
    char *hcom_ptr = const_cast<char *>(hcom_str.data());
    char *comm_mode_ptr = const_cast<char *>(comm_mode_str.data());
    const at::Tensor &bias_real = bias.value_or(at::Tensor());
    const at::Tensor &quant_scale_real = quant_scale.value_or(at::Tensor());
    int64_t stream_mode = ACL_STOP_ON_FAILURE;
    auto amax_output_result = at::Tensor();
    if (amax_output) {
        amax_output_result = npu_preparation::apply_tensor_without_format({1}, self.options().dtype(at::kFloat));
    }
    if (is_check_mxfp4) {
        TORCH_CHECK(x1_dtype.has_value(), "In the mxfp4 scenario, x1_dtype is required pram and cannot be None.",
            OPS_ERROR(ErrCode::PARAM));
        TORCH_CHECK(x2_dtype.has_value(), "In the mxfp4 scenario, x2_dtype is required pram and cannot be None.",
            OPS_ERROR(ErrCode::PARAM));
        TORCH_CHECK(x1_dtype.value() == fp4_dtype && x2_dtype.value() == fp4_dtype,
            "In the mxfp4 scenario, both x1_dtype and x2_dtype must be torch_npu.float4_e2m1fn_x2, but got "
            "x1_dtype: [", op_plugin::utils::DTypeToString(x1_dtype.value()), "], x2_dtype: [",
            op_plugin::utils::DTypeToString(x2_dtype.value()), "].", OPS_ERROR(ErrCode::VALUE));
        TORCH_CHECK(x1_scale_dtype.has_value(),
            "In the mxfp4 scenario, x1_scale_dtype is required pram and cannot be None.", OPS_ERROR(ErrCode::PARAM));
        TORCH_CHECK(x2_scale_dtype.has_value(),
            "In the mxfp4 scenario, x2_scale_dtype is required pram and cannot be None.", OPS_ERROR(ErrCode::PARAM));
        TORCH_CHECK(x1_scale_dtype.value() == static_cast<int64_t>(c10_npu::DType::FLOAT8_E8M0) &&
                x2_scale_dtype.value() == static_cast<int64_t>(c10_npu::DType::FLOAT8_E8M0),
            "In the mxfp4 scenario, both x1_scale_dtype and x2_scale_dtype must be torch_npu.float8_e8m0fnu, but got "
            "x1_scale_dtype: [", op_plugin::utils::DTypeToString(x1_scale_dtype.value()), "], x2_scale_dtype: [",
            op_plugin::utils::DTypeToString(x2_scale_dtype.value()), "].", OPS_ERROR(ErrCode::VALUE));
    }
    TensorWrapper x1_wrapper = make_wrapper(self, x1_dtype);
    TensorWrapper x2_wrapper = make_wrapper(x2, x2_dtype);
    const at::Tensor &x1_scale_real = x1_scale.value_or(at::Tensor());
    const at::Tensor &x2_scale_real = x2_scale.value_or(at::Tensor());
    TensorWrapper x1_scale_wrapper = make_wrapper(x1_scale_real, x1_scale_dtype);
    TensorWrapper x2_scale_wrapper = make_wrapper(x2_scale_real, x2_scale_dtype);
    EXEC_NPU_CMD(aclnnMatmulReduceScatterV2, x1_wrapper, x2_wrapper, bias_real, x1_scale_wrapper, x2_scale_wrapper,
        quant_scale_real, block_size, hcom_ptr, reduce_op_ptr, comm_turn, stream_mode, group_size, comm_mode_ptr,
        result, amax_output_result);

    FLOP_COUNT(FlopCounter::mm_flop, self, x2);
    return std::tie(result, amax_output_result);
}
} // namespace op_api
