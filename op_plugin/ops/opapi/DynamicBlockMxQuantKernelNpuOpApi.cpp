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

#include <ATen/MemoryOverlap.h>

#include "op_plugin/AclOpsInterface.h"
#include "op_plugin/OpApiInterface.h"
#include "op_plugin/utils/op_api_common.h"

namespace op_api {
using npu_preparation = at_npu::native::OpPreparation;
namespace {
constexpr int64_t BLOCK_SIZE_BASE_NUM = 32;
constexpr int64_t ALIGN_NUM = 2;
constexpr int64_t FP4_IN_UINT8_NUM = 2;
constexpr int64_t MIN_INPUT_DIM = 2;

struct BlockMxQuantOutputMeta {
  c10::SmallVector<int64_t, op_infer::SIZE> y_shape;
  c10::SmallVector<int64_t, op_infer::SIZE> scale1_shape;
  c10::SmallVector<int64_t, op_infer::SIZE> scale2_shape;
  aclDataType y_acltype;
  at::ScalarType y_dtype;
};

BlockMxQuantOutputMeta infer_block_mx_quant_outputs(const at::Tensor& input, int64_t dst_type) {
  TORCH_CHECK(input.dim() >= MIN_INPUT_DIM, "The input should be at least 2D" + OPS_ERROR(ErrCode::PARAM));
  auto y_shape = op_infer::array_to_small_vector(input.sizes());
  auto scale1_shape = y_shape;
  auto scale2_shape = y_shape;
  scale1_shape.emplace_back(ALIGN_NUM);
  scale2_shape.emplace_back(ALIGN_NUM);
  const auto last_axis = input.dim() - 1;
  const auto second_to_last_axis = input.dim() - 2;
  scale1_shape[last_axis] = op_infer::CeilDiv(y_shape[last_axis], BLOCK_SIZE_BASE_NUM * ALIGN_NUM);
  scale2_shape[second_to_last_axis] =
      op_infer::CeilDiv(y_shape[second_to_last_axis], BLOCK_SIZE_BASE_NUM * ALIGN_NUM);

  const bool packed_fp4 = dst_type == static_cast<int64_t>(c10_npu::DType::FLOAT4_E2M1) ||
      dst_type == static_cast<int64_t>(c10_npu::DType::FLOAT4_E1M2);
  ASCEND_LOGI("[npu_dynamic_block_mx_quant]: Getting aclTensor y dtype by Parameter(dst_type): %ld", dst_type);
  if (packed_fp4) {
    TORCH_CHECK(
        y_shape[last_axis] % FP4_IN_UINT8_NUM == 0,
        "The last dim input shape must be divisible by 2 if "
        "y dtype is torch_npu.float4_e2m1fn_x2 or torch_npu.float4_e1m2" +
            OPS_ERROR(ErrCode::PARAM));
    y_shape[last_axis] /= FP4_IN_UINT8_NUM;
  }
  const auto y_acltype = c10_npu::GetAclDataType(dst_type);
  const auto y_dtype = packed_fp4 ? at::kByte : npu_preparation::convert_to_scalar_type(y_acltype);
  return {std::move(y_shape), std::move(scale1_shape), std::move(scale2_shape), y_acltype, y_dtype};
}

void check_block_mx_quant_output(
    const at::Tensor& input,
    const at::Tensor& output,
    at::IntArrayRef shape,
    at::ScalarType dtype,
    const char* name) {
  TORCH_CHECK(output.device() == input.device(), name, " must be on ", input.device(), OPS_ERROR(ErrCode::PARAM));
  TORCH_CHECK(output.scalar_type() == dtype, name, " must have dtype ", dtype, OPS_ERROR(ErrCode::PARAM));
  TORCH_CHECK(output.sizes() == shape, name, " must have shape ", shape, OPS_ERROR(ErrCode::PARAM));
  TORCH_CHECK(output.is_contiguous(), name, " must be contiguous", OPS_ERROR(ErrCode::PARAM));
  // A non-dense input can share storage with an output even when overlap cannot be computed.
  TORCH_CHECK(
      !input.is_alias_of(output) || at::get_overlap_status(input, output) == at::MemOverlapStatus::No,
      name,
      " must not overlap input",
      OPS_ERROR(ErrCode::PARAM));
}

void run_block_mx_quant(
    const at::Tensor& input,
    std::string_view round_mode,
    aclDataType y_acltype,
    int64_t scale_alg,
    double dst_type_max,
    const at::Tensor& y,
    const at::Tensor& scale1,
    const at::Tensor& scale2) {
  char* round_mode_ptr = const_cast<char*>(round_mode.data());
  TensorWrapper y_wrapper = {y, y_acltype};
  TensorWrapper scale1_wrapper = {scale1, aclDataType::ACL_FLOAT8_E8M0};
  TensorWrapper scale2_wrapper = {scale2, aclDataType::ACL_FLOAT8_E8M0};
  EXEC_NPU_CMD(
      aclnnDynamicBlockMxQuant,
      input,
      round_mode_ptr,
      y_acltype,
      scale_alg,
      dst_type_max,
      y_wrapper,
      scale1_wrapper,
      scale2_wrapper);
}
} // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor> npu_dynamic_block_mx_quant(
    const at::Tensor& input,
    std::string_view round_mode,
    int64_t dst_type,
    int64_t scale_alg,
    double dst_type_max) {
  const auto meta = infer_block_mx_quant_outputs(input, dst_type);
  auto y = npu_preparation::apply_tensor_without_format(meta.y_shape, c10::dtype(meta.y_dtype));
  auto scale1 = npu_preparation::apply_tensor_without_format(meta.scale1_shape, c10::dtype(at::kByte));
  auto scale2 = npu_preparation::apply_tensor_without_format(meta.scale2_shape, c10::dtype(at::kByte));
  run_block_mx_quant(input, round_mode, meta.y_acltype, scale_alg, dst_type_max, y, scale1, scale2);
  return std::make_tuple(y, scale1, scale2);
}

void npu_dynamic_block_mx_quant_out(
    const at::Tensor& input,
    std::string_view round_mode,
    int64_t dst_type,
    int64_t scale_alg,
    double dst_type_max,
    at::TensorList out) {
  TORCH_CHECK(out.size() == 3, "expected tuple of 3 elements but got ", out.size(), OPS_ERROR(ErrCode::PARAM));
  const auto& y = out[0];
  const auto& scale1 = out[1];
  const auto& scale2 = out[2];
  const auto meta = infer_block_mx_quant_outputs(input, dst_type);
  check_block_mx_quant_output(input, y, meta.y_shape, meta.y_dtype, "y");
  check_block_mx_quant_output(input, scale1, meta.scale1_shape, at::kByte, "scale1");
  check_block_mx_quant_output(input, scale2, meta.scale2_shape, at::kByte, "scale2");
  at::assert_no_overlap(y, scale1);
  at::assert_no_overlap(y, scale2);
  at::assert_no_overlap(scale1, scale2);
  run_block_mx_quant(input, round_mode, meta.y_acltype, scale_alg, dst_type_max, y, scale1, scale2);
}

} // namespace op_api
