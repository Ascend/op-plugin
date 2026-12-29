// Copyright (c) 2025 Huawei Technologies Co., Ltd
// All rights reserved.
//
// Licensed under the BSD 3-Clause License (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <set>
#include <cstring>
#include <op_plugin/OpApiInterface.h>
#include <torch_npu/csrc/framework/utils/InternalFormatOpAdapter.h>
#include "op_plugin/utils/op_api_common.h"
#include "op_plugin/utils/OpUtils.h"

namespace op_api {

using npu_preparation = at_npu::native::OpPreparation;

static const int TWO_DIMS = 2;
static const int64_t PERTOKEN_QUANT_MODE = 3;
static const int64_t PERCHANNEL_QUANT_MODE = 2;
static const int64_t HIFLOAT4_QUANT_MODE = 8;
static const int64_t NON_QUANT = 0;
static const int64_t ACL_UNDEFINED = -1;
static const int64_t MIN_DIM = 2;
static const int64_t MAX_DIM = 6;
static const int64_t PACKED_FACTOR = 2;

static bool is_transpose_last_two_dims(const at::Tensor& tensor) {
  if (tensor.dim() < MIN_DIM || tensor.dim() > MAX_DIM) {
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

// world_size
const std::set<int> SUPPORT_WORLD_SIZE_LIST{2, 4, 8, 16};

at::Tensor npu_quant_matmul_all_to_all(
    const at::Tensor& x1,
    const at::Tensor& x2,
    std::string_view hcom,
    int64_t world_size,
    const c10::optional<at::Tensor>& bias,
    const c10::optional<at::Tensor>& x1_scale,
    const c10::optional<at::Tensor>& x2_scale,
    const c10::optional<at::Tensor>& common_scale,
    const c10::optional<at::Tensor>& x1_offset,
    const c10::optional<at::Tensor>& x2_offset,
    c10::optional<int64_t> x1_quant_mode,
    c10::optional<int64_t> x2_quant_mode,
    c10::optional<int64_t> common_quant_mode,
    c10::OptionalIntArrayRef group_sizes,
    c10::OptionalIntArrayRef all2all_axes,
    c10::optional<int64_t> comm_quant_dtype,
    c10::optional<int64_t> x1_dtype,
    c10::optional<int64_t> x2_dtype,
    c10::optional<int64_t> x1_scale_dtype,
    c10::optional<int64_t> x2_scale_dtype,
    c10::optional<int64_t> output_scale_dtype,
    c10::optional<int64_t> comm_scale_dtype,
    c10::optional<int64_t> y_dtype,
    c10::optional<std::string_view> comm_mode) {
  // 校验x的shape, 2维(m, k) or (k, n)
  TORCH_CHECK(
      x1.dim() == TWO_DIMS,
      "The x1 input of quantmatmulalltoall is required to be 2D, but the actual x1 input is ",
      x1.dim(),
      "D." + OPS_ERROR(ErrCode::PARAM));
  TORCH_CHECK(
      x2.dim() == TWO_DIMS,
      "The x2 input of quantmatmulalltoall is required to be 2D, but the actual x2 input is ",
      x2.dim(),
      "D." + OPS_ERROR(ErrCode::PARAM));

  // 校验world_size
  TORCH_CHECK(
      SUPPORT_WORLD_SIZE_LIST.find(world_size) != SUPPORT_WORLD_SIZE_LIST.end(),
      "The world_size should be in [2, 4, 8, 16], but the actual value is ",
      world_size,
      "." + OPS_ERROR(ErrCode::VALUE));
  // HiF4特殊适配: 仅aclnnQuantMatmulAlltoAllV2接口支持，非转置时N需要乘2恢复真实shape
  bool isHif4Mode = (x1_quant_mode.has_value() && (x1_quant_mode.value() == HIFLOAT4_QUANT_MODE)) &&
      (x2_quant_mode.has_value() && (x2_quant_mode.value() == HIFLOAT4_QUANT_MODE));
  bool isTransposeX2View = is_transpose_last_two_dims(x2);
  int64_t x2LogicalN = (isHif4Mode && !isTransposeX2View) ? x2.size(1) * PACKED_FACTOR : x2.size(1);
  TORCH_CHECK(
      x2LogicalN % world_size == 0, "The x2 second-axis should be divisible by world_size.", OPS_ERROR(ErrCode::PARAM));

  // 处理group_sizes
  at::IntArrayRef group_size_list = group_sizes.value_or(at::IntArrayRef{});
  int64_t group_size = op_plugin::utils::check_and_get_group_size(group_size_list);

  // pta主要是为了推导output的shape和dtype，如果这里的output_dtype没有传入，则默认是fp32
  int64_t output_default_dtype = static_cast<int64_t>(at::ScalarType::Float);
  if (y_dtype.has_value() && y_dtype.value() != ACL_UNDEFINED) {
    // 这里应该校验output_dtype，但是目前没有bfloat16的类型定义。怕影响正常功能，因此这里不校验了
    output_default_dtype = y_dtype.value();
  }
  if (isHif4Mode) {
    // HiF4 输出 y 不支持 FP32: y_dtype 须为 FP16/BF16, 未传入时默认 BF16(覆盖通用 FP32 默认)
    int64_t hif4YDtype = (y_dtype.has_value() && y_dtype.value() != ACL_UNDEFINED)
        ? y_dtype.value()
        : static_cast<int64_t>(at::ScalarType::BFloat16);
    TORCH_CHECK(
        hif4YDtype == static_cast<int64_t>(at::ScalarType::Half) ||
            hif4YDtype == static_cast<int64_t>(at::ScalarType::BFloat16),
        "In hif4 quant scenario, y_dtype only supports float16 or bfloat16 (fp32 is not supported), but now is ",
        op_plugin::utils::DTypeToString(hif4YDtype),
        "." + OPS_ERROR(ErrCode::VALUE));
    output_default_dtype = hif4YDtype;
    if (x1_dtype.has_value()) {
      TORCH_CHECK(
          x1_dtype.value() == static_cast<int64_t>(c10_npu::DType::HIFLOAT4),
          "In hif4 quant scenario, x1_dtype only supports hifloat4_x2, but now is ",
          c10_npu::CustomDataTypeToString(x1_dtype.value()),
          "." + OPS_ERROR(ErrCode::VALUE));
    }
    if (x2_dtype.has_value()) {
      TORCH_CHECK(
          x2_dtype.value() == static_cast<int64_t>(c10_npu::DType::HIFLOAT4),
          "In hif4 quant scenario, x2_dtype only supports hifloat4_x2, but now is ",
          c10_npu::CustomDataTypeToString(x2_dtype.value()),
          "." + OPS_ERROR(ErrCode::VALUE));
    }
    if (x1_scale_dtype.has_value()) {
      auto x1ScaleAclType = c10_npu::GetAclDataType(x1_scale_dtype.value());
      TORCH_CHECK(
          x1ScaleAclType == aclDataType::ACL_HIFLOAT4_SCALE,
          "In hif4 quant scenario, x1_scale_dtype only supports torch_npu.hifloat4_scale, but now is ",
          c10_npu::CustomDataTypeToString(x1_scale_dtype.value()),
          "." + OPS_ERROR(ErrCode::VALUE));
    }
    if (x2_scale_dtype.has_value()) {
      auto x2ScaleAclType = c10_npu::GetAclDataType(x2_scale_dtype.value());
      TORCH_CHECK(
          x2ScaleAclType == aclDataType::ACL_HIFLOAT4_SCALE,
          "In hif4 quant scenario, x2_scale_dtype only supports torch_npu.hifloat4_scale, but now is ",
          c10_npu::CustomDataTypeToString(x2_scale_dtype.value()),
          "." + OPS_ERROR(ErrCode::VALUE));
    }
    // HiF4 仅在 v2 接口(aclnnQuantMatmulAlltoAllV2)上使能, comm_mode 为 v2 专属入参, HiF4 场景未传 comm_mode
    // 时默认其为ai_cpu
    if (!comm_mode.has_value()) {
      comm_mode = "ai_cpu";
    }
  }
  aclDataType output_acl_type = c10_npu::GetAclDataType(output_default_dtype);
  at::ScalarType output_scalar_type = npu_preparation::convert_to_scalar_type(output_acl_type);
  // 推导输出output_tensor的shape
  // 不允许转置，因此可以确定直接确定m和n的值；out_n 使用恢复后的逻辑 N(HiF4 非转置 x2 的内轴已 ×2 恢复)
  int64_t out_m = x1.size(0) * world_size;
  int64_t out_n = x2LogicalN / world_size;
  auto output_size = {out_m, out_n};
  // output_tensor按照实际的shape和dtype去创建
  at::Tensor output_tensor = npu_preparation::apply_tensor_without_format(output_size, c10::dtype(output_scalar_type));

  // 生成aclnn接口需要的默认值
  char* group_ptr = const_cast<char*>(hcom.data());
  int64_t x1QuantMode = x1_quant_mode.has_value() ? x1_quant_mode.value() : PERTOKEN_QUANT_MODE;
  int64_t x2QuantMode = x2_quant_mode.has_value() ? x2_quant_mode.value() : PERCHANNEL_QUANT_MODE;
  int64_t commonQuantMode = common_quant_mode.has_value() ? common_quant_mode.value() : NON_QUANT;
  int64_t commQuantDtype = comm_quant_dtype.has_value() ? comm_quant_dtype.value() : ACL_UNDEFINED;
  bool transpose_x1 = false;
  bool transpose_x2 = false;

  // mx量化下scale为fp8_e8m0，mxfp4量化下x为fp4_e2m1，均需要wrapper包装
  // HiF4量化同理: x1/x2载体(uint8, hifloat4 2:1打包)配x1_dtype/x2_dtype=hifloat4_x2,
  // scale载体(int32/uint32)配x1_scale_dtype/x2_scale_dtype=hifloat4_scale
  TensorWrapper x1_wrapper = make_wrapper(x1, x1_dtype);
  TensorWrapper x2_wrapper = make_wrapper(x2, x2_dtype);
  const at::Tensor& x1_scale_real = x1_scale.value_or(at::Tensor());
  const at::Tensor& x2_scale_real = x2_scale.value_or(at::Tensor());
  TensorWrapper x1_scale_wrapper = make_wrapper(x1_scale_real, x1_scale_dtype);
  TensorWrapper x2_scale_wrapper = make_wrapper(x2_scale_real, x2_scale_dtype);

  // 前面的wrapper打包传进去之后，这里直接调用aclnn接口
  if (comm_mode.has_value()) {
    static const bool is_quant_matmul_allto_all_v2_available =
        check_aclnn_kernel_available("aclnnQuantMatmulAlltoAllV2");
    TORCH_CHECK(
        is_quant_matmul_allto_all_v2_available,
        "Too old ops-transformer package, please update. Or use comm_mode = None." + OPS_ERROR(ErrCode::PARAM));
    char* comm_mode_ptr = const_cast<char*>(comm_mode.value().data());
    EXEC_NPU_CMD(
        aclnnQuantMatmulAlltoAllV2,
        x1_wrapper,
        x2_wrapper,
        bias,
        x1_scale_wrapper,
        x2_scale_wrapper,
        common_scale,
        x1_offset,
        x2_offset,
        all2all_axes,
        group_ptr,
        comm_mode_ptr,
        x1QuantMode,
        x2QuantMode,
        commonQuantMode,
        commQuantDtype,
        group_size,
        transpose_x1,
        transpose_x2,
        output_tensor);
  } else {
    EXEC_NPU_CMD(
        aclnnQuantMatmulAlltoAll,
        x1_wrapper,
        x2_wrapper,
        bias,
        x1_scale_wrapper,
        x2_scale_wrapper,
        common_scale,
        x1_offset,
        x2_offset,
        all2all_axes,
        group_ptr,
        x1QuantMode,
        x2QuantMode,
        commonQuantMode,
        commQuantDtype,
        group_size,
        transpose_x1,
        transpose_x2,
        output_tensor);
  }
  return output_tensor;
}
} // namespace op_api
