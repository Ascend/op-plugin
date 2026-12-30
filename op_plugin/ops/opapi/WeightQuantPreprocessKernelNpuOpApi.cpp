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

#include "op_plugin/utils/OpUtils.h"
#include <unordered_map>
#include "op_plugin/AclOpsInterface.h"
#include "op_plugin/OpApiInterface.h"
#include "op_plugin/utils/Version.h"
#include "op_plugin/utils/op_api_common.h"
#include "torch_npu/csrc/core/NPUBridge.h"
#include "torch_npu/csrc/framework/StorageDescHelper.h"

namespace op_api {
using npu_preparation = at_npu::native::OpPreparation;

namespace {
constexpr int64_t NZ_16 = 16;
constexpr int64_t NZ_C0_8 = 8;
constexpr int64_t NZ_C0_16 = 16;
constexpr int64_t DIMS_1 = 1;
constexpr int64_t NZ_C0_32 = 32;
constexpr int64_t NZ_C0_64 = 64;
constexpr int64_t GROUP_SIZE_32 = 32;
constexpr int64_t MX_SCALE_LAST_DIM = 2;
constexpr int64_t INT4_PACK_FACTOR = 2;
constexpr int64_t DIMS_2 = 2;
constexpr int64_t DIMS_3 = 3;
constexpr int64_t DIMS_4 = 4;
constexpr int64_t DIMS_MAX = 5;
constexpr int64_t IDX_0 = 0;
constexpr int64_t IDX_1 = 1;
constexpr int64_t IDX_2 = 2;
constexpr int64_t IDX_3 = 3;

struct QuantContext {
  const at::Tensor& weight;
  const at::Tensor& weight_scale;
  const c10::optional<at::Tensor>& weight_offset;
  const c10::optional<at::Tensor>& bias;
  int64_t x_dtype;
  int64_t weight_dtype;
  c10::optional<int64_t> x_scale_dtype;
  int64_t weight_scale_dtype;
  int64_t k_group_size;
  c10_npu::SocVersion soc_version;
  bool is_weight_trans = false;

  at::Tensor out_weight;
  at::Tensor out_weight_scale;
  at::Tensor out_weight_offset;
  at::Tensor out_bias;
};

using PrepareFunc = void (*)(QuantContext& ctx);
using DataFlowJudgeFunc = bool (*)(QuantContext& ctx);
using DataFlowConfig = std::pair<DataFlowJudgeFunc, std::vector<PrepareFunc>>;

inline int64_t ceil_div(int64_t a, int64_t b) {
  TORCH_CHECK(b != 0, "Division by zero in ceil_div." + OPS_ERROR(ErrCode::VALUE));
  return (a + b - 1) / b;
}

static bool is_transpose_certain_two_dims(const at::Tensor& tensor, int64_t first_dim) {
  TORCH_CHECK(
      first_dim >= 0 && first_dim + 1 < tensor.dim(),
      "first_dim out of bounds: first_dim=",
      first_dim,
      ", tensor.dim()=",
      tensor.dim(),
      OPS_ERROR(ErrCode::PARAM));
  return tensor.stride(first_dim + 1) == tensor.stride(first_dim) * tensor.size(first_dim);
}

static bool is_nd_format(const at::Tensor& tensor) {
  return torch_npu::NPUBridge::GetNpuStorageImpl(tensor)->npu_desc_.npu_format_ == ACL_FORMAT_ND;
}

// A16W4（INT4 / FP4 E2M1，含 MX）weight 载体校验：uint8 物理打包（每字节 2 个 4-bit 元素），
// 与 aclnnWeightQuantBatchMatmulV2 的 uint8 packed 输入约定一致；其他载体直接拒绝
static void check_a16w4_uint8_carrier(const QuantContext& ctx) {
#if VERSION_BETWEEN(V2R8, VERSION_NEWEST)
  // torch 2.8+ 原生 float4_e2m1fn_x2 与 uint8 载体物理等价（1 字节 2 个 FP4），逻辑类型为 FP4_E2M1 时放行
  bool is_native_fp4 = ctx.weight.scalar_type() == at::ScalarType::Float4_e2m1fn_x2 &&
      c10_npu::GetAclDataType(ctx.weight_dtype) == ACL_FLOAT4_E2M1;
  TORCH_CHECK(
      ctx.weight.scalar_type() == at::kByte || is_native_fp4,
      "A16W4 4-bit weight must be packed into a uint8 tensor (2 elements per byte) or passed as native "
      "float4_e2m1fn_x2, but got ",
      ctx.weight.scalar_type(),
      OPS_ERROR(ErrCode::PARAM));
#else
  TORCH_CHECK(
      ctx.weight.scalar_type() == at::kByte,
      "A16W4 4-bit weight must be packed into a uint8 tensor (2 elements per byte), but got ",
      ctx.weight.scalar_type(),
      OPS_ERROR(ErrCode::PARAM));
#endif
}

static std::pair<int64_t, int64_t> get_a16_kn(const QuantContext& ctx) {
  if (ctx.is_weight_trans) {
    return {ctx.weight.size(IDX_0) * INT4_PACK_FACTOR, ctx.weight.size(IDX_1)};
  }
  return {ctx.weight.size(IDX_0), ctx.weight.size(IDX_1) * INT4_PACK_FACTOR};
}

static bool set_a16_layout(QuantContext& ctx) {
  if ((ctx.weight.scalar_type() != at::kChar && ctx.weight.scalar_type() != at::kByte) || ctx.weight.dim() != DIMS_2) {
    return false;
  }
  ctx.is_weight_trans = is_transpose_certain_two_dims(ctx.weight, IDX_0);
  TORCH_CHECK(
      ctx.is_weight_trans || ctx.weight.is_contiguous(),
      "A16 B4 weight must be transposed or contiguous.",
      OPS_ERROR(ErrCode::PARAM));
  return true;
}

static bool set_a16_c016_layout(QuantContext& ctx) {
  if ((ctx.weight.scalar_type() != at::kChar && ctx.weight.scalar_type() != at::kByte) || ctx.weight.dim() != DIMS_2) {
    return false;
  }
  ctx.is_weight_trans = is_transpose_certain_two_dims(ctx.weight, IDX_0);
  return true;
}

bool judge_mm_mx_a8w4(QuantContext& ctx) {
  aclDataType x_acl_dtype = c10_npu::GetAclDataType(ctx.x_dtype);
  aclDataType weight_acl_dtype = c10_npu::GetAclDataType(ctx.weight_dtype);
  aclDataType x_scale_acl_dtype =
      ctx.x_scale_dtype.has_value() ? c10_npu::GetAclDataType(ctx.x_scale_dtype.value()) : ACL_DT_UNDEFINED;
  aclDataType weight_scale_acl_dtype = c10_npu::GetAclDataType(ctx.weight_scale_dtype);

  OP_LOG_DEBUG(
      "judge_mm_mx_a8w4: x_acl_dtype=%d, weight_acl_dtype=%d, x_scale_acl_dtype=%d, "
      "weight_scale_acl_dtype=%d, weight_dim=%d",
      static_cast<int>(x_acl_dtype),
      static_cast<int>(weight_acl_dtype),
      static_cast<int>(x_scale_acl_dtype),
      static_cast<int>(weight_scale_acl_dtype),
      static_cast<int>(ctx.weight.dim()));

  bool dtype_match = (x_acl_dtype == ACL_FLOAT8_E4M3FN) && (weight_acl_dtype == ACL_FLOAT4_E2M1) &&
      (x_scale_acl_dtype == ACL_FLOAT8_E8M0) && (weight_scale_acl_dtype == ACL_FLOAT8_E8M0);
  if (!dtype_match || ctx.weight.dim() != DIMS_2) {
    return false;
  }
  TORCH_CHECK(
      ctx.weight_scale.dim() == DIMS_3,
      "Input weight scale tensor should be 3D, but got ",
      ctx.weight_scale.dim(),
      OPS_ERROR(ErrCode::PARAM));
  TORCH_CHECK(
      is_nd_format(ctx.weight),
      "Input weight tensor must be ND for MM MX A8W4 preprocess.",
      OPS_ERROR(ErrCode::PARAM));
  TORCH_CHECK(
      is_transpose_certain_two_dims(ctx.weight, 0),
      "Input weight tensor should be transposed, please check input.",
      OPS_ERROR(ErrCode::PARAM));
  TORCH_CHECK(
      is_nd_format(ctx.weight_scale),
      "Input weight scale tensor must be ND for MM MX A8W4 preprocess.",
      OPS_ERROR(ErrCode::PARAM));
  TORCH_CHECK(
      is_transpose_certain_two_dims(ctx.weight_scale, 0),
      "Input weight scale tensor should be transposed, please check input.",
      OPS_ERROR(ErrCode::PARAM));
  ctx.is_weight_trans = true;
  return true;
}

bool judge_gmm_mx_a8w4(QuantContext& ctx) {
  aclDataType x_acl_dtype = c10_npu::GetAclDataType(ctx.x_dtype);
  aclDataType weight_acl_dtype = c10_npu::GetAclDataType(ctx.weight_dtype);
  aclDataType x_scale_acl_dtype =
      ctx.x_scale_dtype.has_value() ? c10_npu::GetAclDataType(ctx.x_scale_dtype.value()) : ACL_DT_UNDEFINED;
  aclDataType weight_scale_acl_dtype = c10_npu::GetAclDataType(ctx.weight_scale_dtype);

  OP_LOG_DEBUG(
      "judge_gmm_mx_a8w4: x_acl_dtype=%d, weight_acl_dtype=%d, x_scale_acl_dtype=%d, "
      "weight_scale_acl_dtype=%d, weight_dim=%d",
      static_cast<int>(x_acl_dtype),
      static_cast<int>(weight_acl_dtype),
      static_cast<int>(x_scale_acl_dtype),
      static_cast<int>(weight_scale_acl_dtype),
      static_cast<int>(ctx.weight.dim()));

  bool dtype_match = (x_acl_dtype == ACL_FLOAT8_E4M3FN) && (weight_acl_dtype == ACL_FLOAT4_E2M1) &&
      (x_scale_acl_dtype == ACL_FLOAT8_E8M0) && (weight_scale_acl_dtype == ACL_FLOAT8_E8M0);
  if (dtype_match && ctx.weight.dim() == DIMS_3) {
    TORCH_CHECK(
        ctx.weight_scale.dim() == DIMS_4,
        "Input weight scale tensor should be 4D, but got ",
        ctx.weight_scale.dim(),
        OPS_ERROR(ErrCode::PARAM));
    TORCH_CHECK(
        is_transpose_certain_two_dims(ctx.weight, 1),
        "Input weight tensor should be transposed, please check input.",
        OPS_ERROR(ErrCode::PARAM));
    TORCH_CHECK(
        is_transpose_certain_two_dims(ctx.weight_scale, 1),
        "Input weight scale tensor should be transposed, please check input.",
        OPS_ERROR(ErrCode::PARAM));
    ctx.is_weight_trans = true;
    return true;
  }
  return false;
}

static bool judge_mm_c064_a16w4(QuantContext& ctx) {
  aclDataType x_dtype = c10_npu::GetAclDataType(ctx.x_dtype);
  aclDataType weight_dtype = c10_npu::GetAclDataType(ctx.weight_dtype);
  aclDataType scale_dtype = c10_npu::GetAclDataType(ctx.weight_scale_dtype);

  aclDataType x_scale_dtype =
      ctx.x_scale_dtype.has_value() ? c10_npu::GetAclDataType(ctx.x_scale_dtype.value()) : ACL_DT_UNDEFINED;
  OP_LOG_DEBUG(
      "judge_mm_c064_a16w4: x_acl_dtype=%d, weight_acl_dtype=%d, x_scale_acl_dtype=%d, "
      "weight_scale_acl_dtype=%d, weight_dim=%d",
      static_cast<int>(x_dtype),
      static_cast<int>(weight_dtype),
      static_cast<int>(x_scale_dtype),
      static_cast<int>(scale_dtype),
      static_cast<int>(ctx.weight.dim()));

  bool weight_supported = weight_dtype == ACL_INT4 || weight_dtype == ACL_FLOAT4_E2M1;
  bool dtype_match = (x_dtype == ACL_FLOAT16 || x_dtype == ACL_BF16) && weight_supported && scale_dtype == x_dtype &&
      npu_preparation::convert_to_acl_data_type(ctx.weight_scale.scalar_type()) == x_dtype;
  bool offset_defined = ctx.weight_offset.has_value() && ctx.weight_offset.value().defined();
  if (!dtype_match || ctx.k_group_size != 0 || offset_defined || !set_a16_layout(ctx)) {
    return false;
  }

  auto [k, n] = get_a16_kn(ctx);
  bool scale_match = ctx.weight_scale.dim() == 1 && ctx.weight_scale.size(IDX_0) == n && n != 1;
  if (ctx.weight_scale.dim() == DIMS_2) {
    scale_match = ctx.weight_scale.size(IDX_0) == 1 && ctx.weight_scale.size(IDX_1) == n;
  }
  return scale_match && k % NZ_C0_64 == 0 && n % NZ_C0_64 == 0;
}

static bool judge_mm_a16s4_pertensor(QuantContext& ctx) {
  aclDataType x_dtype = c10_npu::GetAclDataType(ctx.x_dtype);
  aclDataType weight_dtype = c10_npu::GetAclDataType(ctx.weight_dtype);
  aclDataType scale_dtype = c10_npu::GetAclDataType(ctx.weight_scale_dtype);

  aclDataType x_scale_dtype =
      ctx.x_scale_dtype.has_value() ? c10_npu::GetAclDataType(ctx.x_scale_dtype.value()) : ACL_DT_UNDEFINED;
  OP_LOG_DEBUG(
      "judge_mm_a16s4_pertensor: x_acl_dtype=%d, weight_acl_dtype=%d, x_scale_acl_dtype=%d, "
      "weight_scale_acl_dtype=%d, weight_dim=%d",
      static_cast<int>(x_dtype),
      static_cast<int>(weight_dtype),
      static_cast<int>(x_scale_dtype),
      static_cast<int>(scale_dtype),
      static_cast<int>(ctx.weight.dim()));

  bool dtype_match = (x_dtype == ACL_FLOAT16 || x_dtype == ACL_BF16) && weight_dtype == ACL_INT4 &&
      scale_dtype == x_dtype && npu_preparation::convert_to_acl_data_type(ctx.weight_scale.scalar_type()) == x_dtype;
  return dtype_match && set_a16_c016_layout(ctx) && ctx.weight_scale.dim() == 1 && ctx.weight_scale.size(IDX_0) == 1;
}

static bool judge_mm_a16s4_perchannel(QuantContext& ctx) {
  aclDataType x_dtype = c10_npu::GetAclDataType(ctx.x_dtype);
  aclDataType weight_dtype = c10_npu::GetAclDataType(ctx.weight_dtype);
  aclDataType scale_dtype = c10_npu::GetAclDataType(ctx.weight_scale_dtype);

  aclDataType x_scale_dtype =
      ctx.x_scale_dtype.has_value() ? c10_npu::GetAclDataType(ctx.x_scale_dtype.value()) : ACL_DT_UNDEFINED;
  OP_LOG_DEBUG(
      "judge_mm_a16s4_perchannel: x_acl_dtype=%d, weight_acl_dtype=%d, x_scale_acl_dtype=%d, "
      "weight_scale_acl_dtype=%d, weight_dim=%d",
      static_cast<int>(x_dtype),
      static_cast<int>(weight_dtype),
      static_cast<int>(x_scale_dtype),
      static_cast<int>(scale_dtype),
      static_cast<int>(ctx.weight.dim()));

  bool dtype_match = (x_dtype == ACL_FLOAT16 || x_dtype == ACL_BF16) && weight_dtype == ACL_INT4 &&
      scale_dtype == x_dtype && npu_preparation::convert_to_acl_data_type(ctx.weight_scale.scalar_type()) == x_dtype;
  if (!dtype_match || !set_a16_c016_layout(ctx)) {
    return false;
  }

  auto [k, n] = get_a16_kn(ctx);
  (void)k;
  bool scale_match = ctx.weight_scale.dim() == 1 && ctx.weight_scale.size(IDX_0) == n && n != 1;
  if (ctx.weight_scale.dim() == DIMS_2) {
    scale_match = ctx.weight_scale.size(IDX_0) == 1 && ctx.weight_scale.size(IDX_1) == n;
  }
  return scale_match;
}

static bool judge_mm_c064_pergroup_a16w4(QuantContext& ctx) {
  aclDataType x_dtype = c10_npu::GetAclDataType(ctx.x_dtype);
  aclDataType weight_dtype = c10_npu::GetAclDataType(ctx.weight_dtype);
  aclDataType scale_dtype = c10_npu::GetAclDataType(ctx.weight_scale_dtype);

  aclDataType x_scale_dtype =
      ctx.x_scale_dtype.has_value() ? c10_npu::GetAclDataType(ctx.x_scale_dtype.value()) : ACL_DT_UNDEFINED;
  OP_LOG_DEBUG(
      "judge_mm_c064_pergroup_a16w4: x_acl_dtype=%d, weight_acl_dtype=%d, x_scale_acl_dtype=%d, "
      "weight_scale_acl_dtype=%d, weight_dim=%d",
      static_cast<int>(x_dtype),
      static_cast<int>(weight_dtype),
      static_cast<int>(x_scale_dtype),
      static_cast<int>(scale_dtype),
      static_cast<int>(ctx.weight.dim()));

  bool weight_supported = weight_dtype == ACL_INT4 || weight_dtype == ACL_FLOAT4_E2M1;
  bool dtype_match = (x_dtype == ACL_FLOAT16 || x_dtype == ACL_BF16) && weight_supported && scale_dtype == x_dtype &&
      npu_preparation::convert_to_acl_data_type(ctx.weight_scale.scalar_type()) == x_dtype;
  bool offset_defined = ctx.weight_offset.has_value() && ctx.weight_offset.value().defined();
  bool group_size_supported = ctx.k_group_size == 64 || ctx.k_group_size == 128;
  if (!dtype_match || !group_size_supported || offset_defined || !set_a16_layout(ctx)) {
    return false;
  }

  auto [k, n] = get_a16_kn(ctx);
  if (k % NZ_C0_64 != 0 || n % NZ_C0_64 != 0 || k % ctx.k_group_size != 0) {
    return false;
  }
  int64_t group_num = k / ctx.k_group_size;
  bool scale_gn_view = ctx.weight_scale.dim() == DIMS_2 && ctx.weight_scale.size(IDX_0) == group_num &&
      ctx.weight_scale.size(IDX_1) == n;
  return scale_gn_view;
}

static bool judge_mm_a16s4_pergroup(QuantContext& ctx) {
  aclDataType x_dtype = c10_npu::GetAclDataType(ctx.x_dtype);
  aclDataType weight_dtype = c10_npu::GetAclDataType(ctx.weight_dtype);
  aclDataType scale_dtype = c10_npu::GetAclDataType(ctx.weight_scale_dtype);

  aclDataType x_scale_dtype =
      ctx.x_scale_dtype.has_value() ? c10_npu::GetAclDataType(ctx.x_scale_dtype.value()) : ACL_DT_UNDEFINED;
  OP_LOG_DEBUG(
      "judge_mm_a16s4_pergroup: x_acl_dtype=%d, weight_acl_dtype=%d, x_scale_acl_dtype=%d, "
      "weight_scale_acl_dtype=%d, weight_dim=%d",
      static_cast<int>(x_dtype),
      static_cast<int>(weight_dtype),
      static_cast<int>(x_scale_dtype),
      static_cast<int>(scale_dtype),
      static_cast<int>(ctx.weight.dim()));

  bool dtype_match = (x_dtype == ACL_FLOAT16 || x_dtype == ACL_BF16) && weight_dtype == ACL_INT4 &&
      scale_dtype == x_dtype && npu_preparation::convert_to_acl_data_type(ctx.weight_scale.scalar_type()) == x_dtype;
  if (!dtype_match || !set_a16_c016_layout(ctx)) {
    return false;
  }

  auto [k, n] = get_a16_kn(ctx);
  (void)k;
  return ctx.weight_scale.dim() == DIMS_2 && ctx.weight_scale.size(IDX_1) == n && ctx.weight_scale.size(IDX_0) != 1;
}

static bool judge_mm_a16fp4_pergroup(QuantContext& ctx) {
  aclDataType x_dtype = c10_npu::GetAclDataType(ctx.x_dtype);
  aclDataType weight_dtype = c10_npu::GetAclDataType(ctx.weight_dtype);
  aclDataType scale_dtype = c10_npu::GetAclDataType(ctx.weight_scale_dtype);

  aclDataType x_scale_dtype =
      ctx.x_scale_dtype.has_value() ? c10_npu::GetAclDataType(ctx.x_scale_dtype.value()) : ACL_DT_UNDEFINED;
  OP_LOG_DEBUG(
      "judge_mm_a16fp4_pergroup: x_acl_dtype=%d, weight_acl_dtype=%d, x_scale_acl_dtype=%d, "
      "weight_scale_acl_dtype=%d, weight_dim=%d",
      static_cast<int>(x_dtype),
      static_cast<int>(weight_dtype),
      static_cast<int>(x_scale_dtype),
      static_cast<int>(scale_dtype),
      static_cast<int>(ctx.weight.dim()));

  bool dtype_match = (x_dtype == ACL_FLOAT16 || x_dtype == ACL_BF16) && weight_dtype == ACL_FLOAT4_E2M1 &&
      scale_dtype == x_dtype && npu_preparation::convert_to_acl_data_type(ctx.weight_scale.scalar_type()) == x_dtype;
  if (!dtype_match || !set_a16_c016_layout(ctx)) {
    return false;
  }

  auto [k, n] = get_a16_kn(ctx);
  (void)k;
  return ctx.weight_scale.dim() == DIMS_2 && ctx.weight_scale.size(IDX_1) == n && ctx.weight_scale.size(IDX_0) != 1;
}

static bool judge_mm_mx_a16w4(QuantContext& ctx) {
  aclDataType x_dtype = c10_npu::GetAclDataType(ctx.x_dtype);
  aclDataType weight_dtype = c10_npu::GetAclDataType(ctx.weight_dtype);
  aclDataType scale_dtype = c10_npu::GetAclDataType(ctx.weight_scale_dtype);

  aclDataType x_scale_dtype =
      ctx.x_scale_dtype.has_value() ? c10_npu::GetAclDataType(ctx.x_scale_dtype.value()) : ACL_DT_UNDEFINED;
  OP_LOG_DEBUG(
      "judge_mm_mx_a16w4: x_acl_dtype=%d, weight_acl_dtype=%d, x_scale_acl_dtype=%d, "
      "weight_scale_acl_dtype=%d, weight_dim=%d",
      static_cast<int>(x_dtype),
      static_cast<int>(weight_dtype),
      static_cast<int>(x_scale_dtype),
      static_cast<int>(scale_dtype),
      static_cast<int>(ctx.weight.dim()));

  bool dtype_match = (x_dtype == ACL_FLOAT16 || x_dtype == ACL_BF16) && weight_dtype == ACL_FLOAT4_E2M1 &&
      scale_dtype == ACL_FLOAT8_E8M0 && ctx.weight_scale.scalar_type() == at::kFloat8_e8m0fnu;
  return dtype_match && set_a16_layout(ctx);
}

static bool judge_mm_mx_a8hif4(QuantContext& ctx) {
  aclDataType x_dtype = c10_npu::GetAclDataType(ctx.x_dtype);
  aclDataType weight_dtype = c10_npu::GetAclDataType(ctx.weight_dtype);
  aclDataType x_scale_dtype =
      ctx.x_scale_dtype.has_value() ? c10_npu::GetAclDataType(ctx.x_scale_dtype.value()) : ACL_DT_UNDEFINED;
  aclDataType scale_dtype = c10_npu::GetAclDataType(ctx.weight_scale_dtype);

  OP_LOG_DEBUG(
      "judge_mm_mx_a8hif4: x_acl_dtype=%d, weight_acl_dtype=%d, x_scale_acl_dtype=%d, "
      "weight_scale_acl_dtype=%d, weight_dim=%d",
      static_cast<int>(x_dtype),
      static_cast<int>(weight_dtype),
      static_cast<int>(x_scale_dtype),
      static_cast<int>(scale_dtype),
      static_cast<int>(ctx.weight.dim()));

  bool dtype_match = x_dtype == ACL_FLOAT8_E4M3FN && weight_dtype == aclDataType::ACL_HIFLOAT4 && x_scale_dtype == ACL_FLOAT8_E8M0 &&
      scale_dtype == aclDataType::ACL_HIFLOAT4_SCALE;
  if (dtype_match && ctx.weight.dim() == DIMS_2) {
    TORCH_CHECK(
        ctx.weight_scale.dim() == DIMS_3,
        "Input weight scale tensor should be 3-dimensional.",
        OPS_ERROR(ErrCode::PARAM));
    ctx.is_weight_trans = true;
    TORCH_CHECK(
        is_transpose_certain_two_dims(ctx.weight_scale, IDX_0),
        "Input weight scale tensor should be transposed, please check input.",
        OPS_ERROR(ErrCode::PARAM));
    return true;
  }
  return false;
}

static bool judge_mm_mx_a16hif4(QuantContext& ctx) {
  aclDataType x_dtype = c10_npu::GetAclDataType(ctx.x_dtype);
  aclDataType weight_dtype = c10_npu::GetAclDataType(ctx.weight_dtype);
  aclDataType x_scale_dtype =
      ctx.x_scale_dtype.has_value() ? c10_npu::GetAclDataType(ctx.x_scale_dtype.value()) : ACL_DT_UNDEFINED;
  aclDataType scale_dtype = c10_npu::GetAclDataType(ctx.weight_scale_dtype);

  OP_LOG_DEBUG(
      "judge_mm_mx_a16hif4: x_acl_dtype=%d, weight_acl_dtype=%d, x_scale_acl_dtype=%d, "
      "weight_scale_acl_dtype=%d, weight_dim=%d",
      static_cast<int>(x_dtype),
      static_cast<int>(weight_dtype),
      static_cast<int>(x_scale_dtype),
      static_cast<int>(scale_dtype),
      static_cast<int>(ctx.weight.dim()));

  bool dtype_match = (x_dtype == ACL_FLOAT16 || x_dtype == ACL_BF16) && weight_dtype == aclDataType::ACL_HIFLOAT4 &&
      scale_dtype == aclDataType::ACL_HIFLOAT4_SCALE;
  if (dtype_match && ctx.weight.dim() == DIMS_2) {
    TORCH_CHECK(
        ctx.weight_scale.dim() == DIMS_3,
        "Input weight scale tensor should be 3-dimensional.",
        OPS_ERROR(ErrCode::PARAM));
    ctx.is_weight_trans = true;
    TORCH_CHECK(
        is_transpose_certain_two_dims(ctx.weight_scale, 0),
        "Input weight scale tensor should be transposed, please check input.",
        OPS_ERROR(ErrCode::PARAM));
    return true;
  }
  return false;
}

bool judge_mm_a16s4_per_tensor(QuantContext& ctx) {
  aclDataType x_acl_dtype = c10_npu::GetAclDataType(ctx.x_dtype);
  aclDataType weight_acl_dtype = c10_npu::GetAclDataType(ctx.weight_dtype);

  bool x_dtype_match = (x_acl_dtype == ACL_FLOAT16 || x_acl_dtype == ACL_BF16);

  // A16S4 per-tensor：scale 仅含单个元素（{1}/{1,1}），不支持 NZ，一律 ND 直拷（转置/非转置均支持，
  // ND 直拷为物理透传，与转置状态无关）
  if (x_dtype_match && weight_acl_dtype == ACL_INT4 && ctx.weight.dim() == DIMS_2 &&
      ctx.weight_scale.numel() == 1) {
    check_a16w4_uint8_carrier(ctx);
    ctx.is_weight_trans = is_transpose_certain_two_dims(ctx.weight, 0);
    return true;
  }
  return false;
}

bool judge_mm_a16s4_per_channel(QuantContext& ctx) {
  aclDataType x_acl_dtype = c10_npu::GetAclDataType(ctx.x_dtype);
  aclDataType weight_acl_dtype = c10_npu::GetAclDataType(ctx.weight_dtype);

  OP_LOG_DEBUG(
      "judge_mm_a16s4_per_channel: x_acl_dtype=%d, weight_acl_dtype=%d, "
      "weight_dim=%d, weight_stride=[%d,%d], weight_size=[%d,%d]",
      static_cast<int>(x_acl_dtype),
      static_cast<int>(weight_acl_dtype),
      static_cast<int>(ctx.weight.dim()),
      ctx.weight.dim() >= 2 ? static_cast<int>(ctx.weight.stride(0)) : -1,
      ctx.weight.dim() >= 2 ? static_cast<int>(ctx.weight.stride(1)) : -1,
      ctx.weight.dim() >= 2 ? static_cast<int>(ctx.weight.size(0)) : -1,
      ctx.weight.dim() >= 2 ? static_cast<int>(ctx.weight.size(1)) : -1);

  bool x_dtype_match = (x_acl_dtype == ACL_FLOAT16 || x_acl_dtype == ACL_BF16);

  if (x_dtype_match && weight_acl_dtype == ACL_INT4 && ctx.weight.dim() == DIMS_2) {
    int64_t scale_dim = ctx.weight_scale.dim();
    bool is_per_channel = (scale_dim == DIMS_1) || (scale_dim == DIMS_2 && ctx.weight_scale.size(0) == 1);
    // 转置状态内部分流：转置 → ND 直拷，非转置 → NZ 转换（prepare_out_weight_a16w4）
    if (is_per_channel && ctx.weight_scale.numel() > 1) {
      check_a16w4_uint8_carrier(ctx);
      ctx.is_weight_trans = is_transpose_certain_two_dims(ctx.weight, 0);
      return true;
    }
  }
  return false;
}

bool judge_mm_a16s4_per_group(QuantContext& ctx) {
  aclDataType x_acl_dtype = c10_npu::GetAclDataType(ctx.x_dtype);
  aclDataType weight_acl_dtype = c10_npu::GetAclDataType(ctx.weight_dtype);
  aclDataType x_scale_acl_dtype =
      ctx.x_scale_dtype.has_value() ? c10_npu::GetAclDataType(ctx.x_scale_dtype.value()) : ACL_DT_UNDEFINED;

  bool x_dtype_match = (x_acl_dtype == ACL_FLOAT16 || x_acl_dtype == ACL_BF16);

  // A16S4 per-group：转置状态内部分流，转置 → ND 直拷，非转置 → NZ 转换（prepare_out_weight_a16w4）
  if (x_dtype_match && weight_acl_dtype == ACL_INT4 && x_scale_acl_dtype == ACL_DT_UNDEFINED &&
      ctx.weight.dim() == DIMS_2 && ctx.weight_scale.dim() == DIMS_2 && ctx.weight_scale.size(0) > 1) {
    check_a16w4_uint8_carrier(ctx);
    ctx.is_weight_trans = is_transpose_certain_two_dims(ctx.weight, 0);
    return true;
  }
  return false;
}

bool judge_mm_a16f4_nz_pergroup(QuantContext& ctx) {
  aclDataType x_acl_dtype = c10_npu::GetAclDataType(ctx.x_dtype);
  aclDataType weight_acl_dtype = c10_npu::GetAclDataType(ctx.weight_dtype);
  aclDataType weight_scale_acl_dtype = c10_npu::GetAclDataType(ctx.weight_scale_dtype);
  aclDataType x_scale_acl_dtype =
      ctx.x_scale_dtype.has_value() ? c10_npu::GetAclDataType(ctx.x_scale_dtype.value()) : ACL_DT_UNDEFINED;

  bool x_dtype_match = (x_acl_dtype == ACL_FLOAT16 || x_acl_dtype == ACL_BF16);
  bool scale_dtype_match = (weight_scale_acl_dtype == ACL_FLOAT16 || weight_scale_acl_dtype == ACL_BF16);

  // A16F4 per-group NZ：FP4 weight + per-group scale [G, N]（G > 1），仅支持非转置 weight
  // （pergroup 转置无下游 wqbmmv2 支持，整体不支持；MX 转置 ND 直拷见 judge_mm_a16f4_mx）
  if (x_dtype_match && scale_dtype_match && weight_acl_dtype == ACL_FLOAT4_E2M1 &&
      x_scale_acl_dtype == ACL_DT_UNDEFINED && ctx.weight.dim() == DIMS_2 && ctx.weight_scale.dim() == DIMS_2 &&
      ctx.weight_scale.size(0) > 1 && !is_transpose_certain_two_dims(ctx.weight, 0)) {
    check_a16w4_uint8_carrier(ctx);
    ctx.is_weight_trans = false;
    return true;
  }
  return false;
}

bool judge_mm_a16f4_mx(QuantContext& ctx) {
  aclDataType x_acl_dtype = c10_npu::GetAclDataType(ctx.x_dtype);
  aclDataType weight_acl_dtype = c10_npu::GetAclDataType(ctx.weight_dtype);
  aclDataType weight_scale_acl_dtype = c10_npu::GetAclDataType(ctx.weight_scale_dtype);
  aclDataType x_scale_acl_dtype =
      ctx.x_scale_dtype.has_value() ? c10_npu::GetAclDataType(ctx.x_scale_dtype.value()) : ACL_DT_UNDEFINED;

  bool x_dtype_match = (x_acl_dtype == ACL_FLOAT16 || x_acl_dtype == ACL_BF16);

  // A16 MXFP4：FP4 weight + MX scale（E8M0，2D [K/32, N]，转置时为 strides [1, K/32] 视图）；
  // 转置状态内部分流：转置 → ND 直拷（wqbmmv2 MX kernel 支持 ND 转置），非转置 → NZ 转换
  if (x_dtype_match && weight_acl_dtype == ACL_FLOAT4_E2M1 && weight_scale_acl_dtype == ACL_FLOAT8_E8M0 &&
      x_scale_acl_dtype == ACL_DT_UNDEFINED && ctx.weight.dim() == DIMS_2 && ctx.weight_scale.dim() == DIMS_2) {
    check_a16w4_uint8_carrier(ctx);
    ctx.is_weight_trans = is_transpose_certain_two_dims(ctx.weight, 0);
    return true;
  }
  return false;
}

// A16INT8 per-tensor：scale 单元素（{1}/{1,1}），转置/非转置均 ND 直拷
bool judge_mm_a16int8_per_tensor(QuantContext& ctx) {
  aclDataType x_acl_dtype = c10_npu::GetAclDataType(ctx.x_dtype);
  aclDataType weight_acl_dtype = c10_npu::GetAclDataType(ctx.weight_dtype);
  aclDataType weight_scale_acl_dtype = c10_npu::GetAclDataType(ctx.weight_scale_dtype);

  bool x_dtype_match = (x_acl_dtype == ACL_FLOAT16 || x_acl_dtype == ACL_BF16);
  bool scale_dtype_match = (weight_scale_acl_dtype == ACL_FLOAT16 || weight_scale_acl_dtype == ACL_BF16);

  if (x_dtype_match && weight_acl_dtype == ACL_INT8 && scale_dtype_match && ctx.weight.dim() == DIMS_2 &&
      ctx.weight_scale.numel() == 1) {
    ctx.is_weight_trans = is_transpose_certain_two_dims(ctx.weight, 0);
    return true;
  }
  return false;
}

// A16INT8 per-channel：转置/非转置均 ND 直拷（A16W8 weight ND 场景，不做 NZ 转换）
bool judge_mm_a16int8_per_channel(QuantContext& ctx) {
  aclDataType x_acl_dtype = c10_npu::GetAclDataType(ctx.x_dtype);
  aclDataType weight_acl_dtype = c10_npu::GetAclDataType(ctx.weight_dtype);
  aclDataType weight_scale_acl_dtype = c10_npu::GetAclDataType(ctx.weight_scale_dtype);

  bool x_dtype_match = (x_acl_dtype == ACL_FLOAT16 || x_acl_dtype == ACL_BF16);
  bool scale_dtype_match = (weight_scale_acl_dtype == ACL_FLOAT16 || weight_scale_acl_dtype == ACL_BF16);

  if (x_dtype_match && weight_acl_dtype == ACL_INT8 && scale_dtype_match && ctx.weight.dim() == DIMS_2) {
    int64_t scale_dim = ctx.weight_scale.dim();
    bool is_per_channel = (scale_dim == DIMS_1) || (scale_dim == DIMS_2 && ctx.weight_scale.size(0) == 1);
    if (is_per_channel && ctx.weight_scale.numel() > 1) {
      ctx.is_weight_trans = is_transpose_certain_two_dims(ctx.weight, 0);
      return true;
    }
  }
  return false;
}

// A16INT8 per-group：scale {G, N}（G > 1），转置/非转置均 ND 直拷（wqbmmv2 INT8-NZ 不支持 per-group）
bool judge_mm_a16int8_per_group(QuantContext& ctx) {
  aclDataType x_acl_dtype = c10_npu::GetAclDataType(ctx.x_dtype);
  aclDataType weight_acl_dtype = c10_npu::GetAclDataType(ctx.weight_dtype);
  aclDataType weight_scale_acl_dtype = c10_npu::GetAclDataType(ctx.weight_scale_dtype);
  aclDataType x_scale_acl_dtype =
      ctx.x_scale_dtype.has_value() ? c10_npu::GetAclDataType(ctx.x_scale_dtype.value()) : ACL_DT_UNDEFINED;

  bool x_dtype_match = (x_acl_dtype == ACL_FLOAT16 || x_acl_dtype == ACL_BF16);
  bool scale_dtype_match = (weight_scale_acl_dtype == ACL_FLOAT16 || weight_scale_acl_dtype == ACL_BF16);

  if (x_dtype_match && weight_acl_dtype == ACL_INT8 && scale_dtype_match && x_scale_acl_dtype == ACL_DT_UNDEFINED &&
      ctx.weight.dim() == DIMS_2 && ctx.weight_scale.dim() == DIMS_2 && ctx.weight_scale.size(0) > 1) {
    ctx.is_weight_trans = is_transpose_certain_two_dims(ctx.weight, 0);
    return true;
  }
  return false;
}

bool judge_mm_a8f4_tcg(QuantContext& ctx) {
  aclDataType x_acl_dtype = c10_npu::GetAclDataType(ctx.x_dtype);
  aclDataType weight_acl_dtype = c10_npu::GetAclDataType(ctx.weight_dtype);
  aclDataType weight_scale_acl_dtype = c10_npu::GetAclDataType(ctx.weight_scale_dtype);
  aclDataType x_scale_acl_dtype =
      ctx.x_scale_dtype.has_value() ? c10_npu::GetAclDataType(ctx.x_scale_dtype.value()) : ACL_DT_UNDEFINED;

  bool scale_dtype_match = (weight_scale_acl_dtype == ACL_FLOAT16 || weight_scale_acl_dtype == ACL_BF16);

  // A8F4 T-CG：FP4 weight + FP16/BF16 per-group scale [G, N]（G>1，gs=32）+ FP8 x，
  // 与 MX（scale=E8M0）、A16（x=F16/BF16）按 dtype 互斥；kGroupSize 不下发，gs!=32 由下游拦截
  if (x_acl_dtype == ACL_FLOAT8_E4M3FN && weight_acl_dtype == ACL_FLOAT4_E2M1 && scale_dtype_match &&
      x_scale_acl_dtype == ACL_DT_UNDEFINED && ctx.weight.dim() == DIMS_2 && ctx.weight_scale.dim() == DIMS_2 &&
      ctx.weight_scale.size(0) > 1) {
    check_a16w4_uint8_carrier(ctx);
    ctx.is_weight_trans = is_transpose_certain_two_dims(ctx.weight, 0);
    return true;
  }
  return false;
}

// A16FP8HIF8 per-channel：weight FLOAT8_E4M3FN/HIFLOAT8，仅 per-channel（C 量化），
// 转置/非转置均 ND 直拷（wqbmmv2 FP8、HIF8不支持 weightNZ），offset 不支持
bool judge_mm_a16fp8hif8_per_channel(QuantContext& ctx) {
  aclDataType x_acl_dtype = c10_npu::GetAclDataType(ctx.x_dtype);
  aclDataType weight_acl_dtype = c10_npu::GetAclDataType(ctx.weight_dtype);
  aclDataType weight_scale_acl_dtype = c10_npu::GetAclDataType(ctx.weight_scale_dtype);
  aclDataType x_scale_acl_dtype =
      ctx.x_scale_dtype.has_value() ? c10_npu::GetAclDataType(ctx.x_scale_dtype.value()) : ACL_DT_UNDEFINED;

  bool x_dtype_match = (x_acl_dtype == ACL_FLOAT16 || x_acl_dtype == ACL_BF16);
  bool scale_dtype_match = (weight_scale_acl_dtype == ACL_FLOAT16 || weight_scale_acl_dtype == ACL_BF16);
  bool weight_dtype_match = (weight_acl_dtype == ACL_FLOAT8_E4M3FN || weight_acl_dtype == ACL_HIFLOAT8);

  if (x_dtype_match && weight_dtype_match && scale_dtype_match && x_scale_acl_dtype == ACL_DT_UNDEFINED &&
      ctx.weight.dim() == DIMS_2) {
    int64_t scale_dim = ctx.weight_scale.dim();
    bool is_per_channel = (scale_dim == DIMS_1) || (scale_dim == DIMS_2 && ctx.weight_scale.size(0) == 1);
    if (is_per_channel && ctx.weight_scale.numel() > 1) {
      ctx.is_weight_trans = is_transpose_certain_two_dims(ctx.weight, 0);
      return true;
    }
  }
  return false;
}

// 直拷输出：out 直接别名输入（共享 storage 与 view）
static void prepare_out_weight_scale_direct(QuantContext& ctx) {
  ctx.out_weight_scale = ctx.weight_scale;
}

static void prepare_out_weight_nd_direct(QuantContext& ctx) {
  // ND 直拷为物理透传，out_weight 直接别名 weight（共享 storage 与 view，转置场景尤为关键）
  ctx.out_weight = ctx.weight;
}

template <bool IsGmm, int64_t NzC0, aclFormat OutWeightFormat>
static void prepare_out_weight_nz(QuantContext& ctx) {
  auto weight_sizes = ctx.weight.sizes();
  int64_t weight_dim = ctx.weight.dim();
  int64_t k = weight_sizes[weight_dim - IDX_2];
  int64_t n = weight_sizes[weight_dim - IDX_1];

  c10::SmallVector<int64_t, DIMS_MAX> storage_shape;
  c10::SmallVector<int64_t, DIMS_MAX> trans_stride;

  if (ctx.is_weight_trans) {
    if constexpr (IsGmm) {
      int64_t group_num = weight_sizes[IDX_0];
      storage_shape = {group_num, ceil_div(k, NzC0), ceil_div(n, NZ_16), NZ_16, NzC0};
      trans_stride = {k * n, 1, k};
    } else {
      storage_shape = {ceil_div(k, NzC0), ceil_div(n, NZ_16), NZ_16, NzC0};
      trans_stride = {1, k};
    }
  } else {
    if constexpr (IsGmm) {
      int64_t group_num = weight_sizes[IDX_0];
      storage_shape = {group_num, ceil_div(n, NzC0), ceil_div(k, NZ_16), NZ_16, NzC0};
    } else {
      storage_shape = {ceil_div(n, NzC0), ceil_div(k, NZ_16), NZ_16, NzC0};
    }
  }

  int64_t storage_size = 1;
  for (auto dim : storage_shape) {
    storage_size *= dim;
  }

  ctx.out_weight = npu_preparation::apply_tensor_without_format({storage_size}, ctx.weight.options());

  auto weight_view_shape = op_infer::array_to_small_vector(ctx.weight.sizes());

  if (ctx.is_weight_trans) {
    ctx.out_weight = ctx.out_weight.as_strided_(weight_view_shape, trans_stride);
  } else {
    ctx.out_weight.unsafeGetTensorImpl()->set_sizes_contiguous(weight_view_shape);
  }

  at_npu::native::StorageDescHelper::SetDesc(
      ctx.out_weight,
      ctx.out_weight.sizes(),
      storage_shape,
      ctx.out_weight.strides(),
      static_cast<aclFormat>(OutWeightFormat));
}

// A16W4（INT4/FP4）NZ（非转置）专用 prepare：torch 侧 uint8 [K, N/2] 非转置输入
// out_weight: torch 侧保持 uint8 物理打包视图 [K, N/2] + NZ_C0_8 标签（C0=8 字节=16 个 4-bit），
// storage 为物理分形 [N/16, K/16, 16, 8]（uint8 字节数精确）；经 ConvertType 统一 ×2 还原为
// ACL 4-bit view [K, N]、storage [N/16, K/16, 16, 16]、format NZ_C0_16，与 ops-math 校验一致。
static void prepare_out_weight_nz_a16w4(QuantContext& ctx) {
  auto weight_sizes = ctx.weight.sizes();
  int64_t weight_dim = ctx.weight.dim();
  int64_t k = weight_sizes[weight_dim - IDX_2];
  int64_t n_packed = weight_sizes[weight_dim - IDX_1]; // uint8 物理打包字节数（N/2）
  int64_t n_logical = n_packed * 2; // 每字节 2 个 INT4

  c10::SmallVector<int64_t, DIMS_MAX> storage_shape = {ceil_div(n_logical, NZ_16), ceil_div(k, NZ_16), NZ_16, NZ_C0_8};

  int64_t storage_size = 1;
  for (auto dim : storage_shape) {
    storage_size *= dim;
  }

  ctx.out_weight = npu_preparation::apply_tensor_without_format({storage_size}, ctx.weight.options());

  // 物理打包视图 [K, N/2]：4-bit 的 dtype/format 语义由 ConvertType 与 fake format 标签承担
  c10::SmallVector<int64_t, DIMS_MAX> out_view_shape = {k, n_packed};
  ctx.out_weight.unsafeGetTensorImpl()->set_sizes_contiguous(out_view_shape);

  at_npu::native::StorageDescHelper::SetDesc(
      ctx.out_weight, ctx.out_weight.sizes(), storage_shape, ctx.out_weight.strides(), ACL_FORMAT_FRACTAL_NZ_C0_8);
}

// A16W4（INT4/FP4）转置分流：转置 weight → ND 直拷（物理透传，与转置布局无关）；非转置 → NZ 转换
static void prepare_out_weight_a16w4(QuantContext& ctx) {
  if (ctx.is_weight_trans) {
    prepare_out_weight_nd_direct(ctx);
  } else {
    prepare_out_weight_nz_a16w4(ctx);
  }
}

// F8F4 T-CG 转置分流：转置 → ND 直拷；非转置 → FRACTAL_NZ_C0_32 转换
// 非转置分支：uint8 [K, N/2] 打包视图挂假标签 NZ_C0_16（字节口径），ConvertType 经 FAKE_TO_REAL
// 映射为真实 FRACTAL_NZ_C0_32（元素口径，16B = 32 个 FP4，N 块在前）
static void prepare_out_weight_f8f4(QuantContext& ctx) {
  if (ctx.is_weight_trans) {
    prepare_out_weight_nd_direct(ctx);
  } else {
    prepare_out_weight_nz<false, NZ_C0_16, ACL_FORMAT_FRACTAL_NZ_C0_16>(ctx);
  }
}

static void prepare_a16_c016_weight(QuantContext& ctx) {
  auto [k, n] = get_a16_kn(ctx);
  c10::SmallVector<int64_t, DIMS_MAX> storage_shape = {
      ceil_div(n, NZ_16), ceil_div(k, NZ_16), NZ_16, NZ_C0_16 / INT4_PACK_FACTOR};
  c10::SmallVector<int64_t, DIMS_MAX> view_shape = {k, n / INT4_PACK_FACTOR};
  c10::SmallVector<int64_t, DIMS_MAX> view_stride = {n / INT4_PACK_FACTOR, 1};

  int64_t storage_size = 1;
  for (auto dim : storage_shape) {
    storage_size *= dim;
  }
  ctx.out_weight = npu_preparation::apply_tensor_without_format({storage_size}, ctx.weight.options());
  ctx.out_weight = ctx.out_weight.as_strided_(view_shape, view_stride);
  at_npu::native::StorageDescHelper::SetDesc(
      ctx.out_weight, ctx.out_weight.sizes(), storage_shape, ctx.out_weight.strides(), ACL_FORMAT_FRACTAL_NZ);
}

static c10::SmallVector<int64_t, DIMS_MAX> get_a16_c016_param_shape(const QuantContext& ctx, const at::Tensor& input) {
  c10::SmallVector<int64_t, DIMS_MAX> output_shape(input.sizes().begin(), input.sizes().end());
  if (input.dim() == DIMS_2) {
    output_shape = {1, get_a16_kn(ctx).second};
  }
  return output_shape;
}

static at::Tensor create_a16_c016_param_output(const QuantContext& ctx, const at::Tensor& input) {
  auto output_shape = get_a16_c016_param_shape(ctx, input);
  auto output = npu_preparation::apply_tensor_without_format(output_shape, input.options());
  if (output_shape.size() == DIMS_2) {
    at_npu::native::StorageDescHelper::SetDesc(output, output.sizes(), output_shape, output.strides(), ACL_FORMAT_ND);
  }
  return output;
}

static void prepare_a16_c016_scale(QuantContext& ctx) {
  ctx.out_weight_scale = create_a16_c016_param_output(ctx, ctx.weight_scale);
}

static void prepare_a16_c016_offset(QuantContext& ctx) {
  if (ctx.weight_offset.has_value() && ctx.weight_offset.value().defined()) {
    ctx.out_weight_offset = create_a16_c016_param_output(ctx, ctx.weight_offset.value());
  }
}

static at::Tensor create_a16_c016_pergroup_output(const at::Tensor& input) {
  auto output_shape = op_infer::array_to_small_vector(input.sizes());
  return npu_preparation::apply_tensor_without_format(output_shape, input.options());
}

static void prepare_a16_c016_pergroup_scale(QuantContext& ctx) {
  ctx.out_weight_scale = create_a16_c016_pergroup_output(ctx.weight_scale);
}

static void prepare_a16_c016_pergroup_offset(QuantContext& ctx) {
  if (ctx.weight_offset.has_value() && ctx.weight_offset.value().defined()) {
    ctx.out_weight_offset = create_a16_c016_pergroup_output(ctx.weight_offset.value());
  }
}

template <bool IsGmm, bool UseNzScale = true>
static void prepare_out_weight_scale_mx(QuantContext& ctx) {
  auto scale_view_shape = op_infer::array_to_small_vector(ctx.weight_scale.sizes());

  int64_t scale_dim = ctx.weight_scale.dim();
  int64_t k_scale = scale_view_shape[scale_dim - IDX_3];
  int64_t n = scale_view_shape[scale_dim - IDX_2];

  c10::SmallVector<int64_t, DIMS_MAX> trans_stride; // 对应内存转置存储
  if constexpr (IsGmm) {
    ctx.out_weight_scale = npu_preparation::apply_tensor_without_format(scale_view_shape, ctx.weight_scale.options());
    if (ctx.is_weight_trans) {
      trans_stride = {
          MX_SCALE_LAST_DIM * k_scale * n,
          MX_SCALE_LAST_DIM,
          MX_SCALE_LAST_DIM * k_scale,
          1}; // 对应内存中的 [group_num, n, k_scale, 2]
      ctx.out_weight_scale = ctx.out_weight_scale.as_strided_(scale_view_shape, trans_stride);
    }
  } else if constexpr (!UseNzScale) {
    ctx.out_weight_scale = npu_preparation::apply_tensor_without_format(scale_view_shape, ctx.weight_scale.options());
    if (ctx.is_weight_trans) {
      trans_stride = {MX_SCALE_LAST_DIM, MX_SCALE_LAST_DIM * k_scale, 1};
      ctx.out_weight_scale = ctx.out_weight_scale.as_strided_(scale_view_shape, trans_stride);
    }
  } else {
    if (ctx.is_weight_trans) {
      c10::SmallVector<int64_t, DIMS_MAX> storage_shape;
      storage_shape = {ceil_div(n, NZ_16), k_scale, NZ_16, MX_SCALE_LAST_DIM};
      int64_t storage_size = 1;
      for (auto dim : storage_shape) {
        storage_size *= dim;
      }

      ctx.out_weight_scale = npu_preparation::apply_tensor_without_format({storage_size}, ctx.weight_scale.options());
      ctx.out_weight_scale.unsafeGetTensorImpl()->set_sizes_contiguous(scale_view_shape);

      at_npu::native::StorageDescHelper::SetDesc(
          ctx.out_weight_scale,
          ctx.out_weight_scale.sizes(),
          storage_shape,
          ctx.out_weight_scale.strides(),
          ACL_FORMAT_FRACTAL_NZ_C0_2);
    } else {
      ctx.out_weight_scale = npu_preparation::apply_tensor_without_format(scale_view_shape, ctx.weight_scale.options());
    }
  }
}

static void prepare_a16_c064_weight(QuantContext& ctx)
{
    auto [k, n] = get_a16_kn(ctx);
    c10::SmallVector<int64_t, DIMS_MAX> storage_shape = {
        ceil_div(k, NZ_C0_64), ceil_div(n, NZ_16), NZ_16, NZ_C0_32};
    c10::SmallVector<int64_t, DIMS_MAX> view_shape = {k / INT4_PACK_FACTOR, n};
    c10::SmallVector<int64_t, DIMS_MAX> view_stride = {1, k / INT4_PACK_FACTOR};

    int64_t storage_size = 1;
    for (auto dim : storage_shape) {
        storage_size *= dim;
    }
    ctx.out_weight = npu_preparation::apply_tensor_without_format({storage_size}, ctx.weight.options());
    ctx.out_weight = ctx.out_weight.as_strided_(view_shape, view_stride);
    at_npu::native::StorageDescHelper::SetDesc(ctx.out_weight,
        ctx.out_weight.sizes(), storage_shape, ctx.out_weight.strides(), ACL_FORMAT_FRACTAL_NZ);
}

static void prepare_a16_mx_fp4_scale(QuantContext& ctx)
{
    auto [k, n] = get_a16_kn(ctx);
    int64_t group_num = ceil_div(k, GROUP_SIZE_32);
    int64_t block_num = ceil_div(group_num, MX_SCALE_LAST_DIM);
    c10::SmallVector<int64_t, DIMS_3> viewShape = {
        block_num, n, MX_SCALE_LAST_DIM};
    c10::SmallVector<int64_t, DIMS_3> storageShape = {
        n, block_num, MX_SCALE_LAST_DIM};
    c10::SmallVector<int64_t, DIMS_3> viewStride = {
        MX_SCALE_LAST_DIM, block_num * MX_SCALE_LAST_DIM, 1};
    int64_t storageSize = n * block_num * MX_SCALE_LAST_DIM;

    auto scale_dtype = npu_preparation::convert_to_scalar_type(
        c10_npu::GetAclDataType(ctx.weight_scale_dtype));
    ctx.out_weight_scale =
        npu_preparation::apply_tensor_without_format(
            {storageSize}, ctx.weight_scale.options().dtype(scale_dtype));
    ctx.out_weight_scale.as_strided_(viewShape, viewStride);
    at_npu::native::StorageDescHelper::SetDesc(
        ctx.out_weight_scale, ctx.out_weight_scale.sizes(), storageShape,
        ctx.out_weight_scale.strides(), ACL_FORMAT_ND);
}

static void prepare_a16_c064_scale(QuantContext& ctx)
{
    auto output_shape = op_infer::array_to_small_vector(ctx.weight_scale.sizes());
    if (ctx.weight_scale.dim() == DIMS_2) {
        output_shape = {get_a16_kn(ctx).second, 1};
    }
    ctx.out_weight_scale = npu_preparation::apply_tensor_without_format(
        output_shape, ctx.weight_scale.options().dtype(at::kUInt64));
}

static void prepare_a16_c064_pergroup_scale(QuantContext& ctx)
{
    auto [k, n] = get_a16_kn(ctx);
    c10::SmallVector<int64_t, DIMS_2> output_shape = {k / ctx.k_group_size, n};
    ctx.out_weight_scale = npu_preparation::apply_tensor_without_format(
        output_shape, ctx.weight_scale.options());
}

template<bool IsGmm>
static void prepare_out_weight_scale_mx_hif4(QuantContext& ctx)
{
    auto scale_view_shape = op_infer::array_to_small_vector(ctx.weight_scale.sizes());
    ctx.out_weight_scale = npu_preparation::apply_tensor_without_format(scale_view_shape, ctx.weight_scale.options());

    if (ctx.is_weight_trans) {
        int64_t scale_dim = ctx.weight_scale.dim();
        int64_t k_scale = scale_view_shape[scale_dim - IDX_3];
        int64_t n = scale_view_shape[scale_dim - IDX_2];
        c10::SmallVector<int64_t, DIMS_MAX> trans_stride; // 对应内存转置存储
        if constexpr (IsGmm) {
            trans_stride = {k_scale * n, 1, k_scale, 1}; // 对应内存中的 [g, n, k_scale, 1]
        } else {
            trans_stride = {1, k_scale, 1}; // 对应内存中的 [n, k_scale, 1]
        }
        ctx.out_weight_scale = ctx.out_weight_scale.as_strided_(scale_view_shape, trans_stride);
    }
}

static void prepare_out_weight_offset_direct(QuantContext& ctx) {
  if (ctx.weight_offset.has_value() && ctx.weight_offset.value().defined()) {
    // offset 为直拷，out 直接别名输入（共享 storage 与 view，转置场景 strides 一并继承）
    ctx.out_weight_offset = ctx.weight_offset.value();
  }
}

static void prepare_out_bias_direct(QuantContext& ctx) {
  if (ctx.bias.has_value() && ctx.bias.value().defined()) {
    // bias 为直拷，out 直接别名输入
    ctx.out_bias = ctx.bias.value();
  }
}

static void prepare_out_weight_offset(QuantContext& ctx) {
  if (ctx.weight_offset.has_value() && ctx.weight_offset.value().defined()) {
    const auto& offset = ctx.weight_offset.value();
    ctx.out_weight_offset = npu_preparation::apply_tensor_without_format(offset.sizes(), offset.options());
  }
}

static void prepare_out_bias(QuantContext& ctx) {
  if (ctx.bias.has_value() && ctx.bias.value().defined()) {
    const auto& bias = ctx.bias.value();
    ctx.out_bias = npu_preparation::apply_tensor_without_format(bias.sizes(), bias.options());
  }
}

static void execute_prepares(const std::vector<PrepareFunc>& prepares, QuantContext& ctx) {
  for (const auto& prepare : prepares) {
    prepare(ctx);
  }
}

static const std::unordered_map<c10_npu::SocVersion, std::vector<DataFlowConfig>> SOC_DATA_FLOW_CONFIG_MAP = {
    {c10_npu::SocVersion::Ascend950,
     {{judge_mm_mx_a8w4,
       {// FP4 逻辑 C0 为 32，torch 层用 1 个 int8/uint8 元素打包 2 个 FP4，因此物理存储的 C0 维长度为 16
        prepare_out_weight_nz<false, NZ_C0_16, ACL_FORMAT_FRACTAL_NZ_C0_16>,
        prepare_out_weight_scale_mx<false>,
        prepare_out_weight_offset_direct,
        prepare_out_bias_direct}},
      {judge_gmm_mx_a8w4,
       {// FP4 逻辑 C0 为 32，torch 层用 1 个 int8/uint8 元素打包 2 个 FP4，因此物理存储的 C0 维长度为 16
        prepare_out_weight_nz<true, NZ_C0_16, ACL_FORMAT_FRACTAL_NZ_C0_16>,
        prepare_out_weight_scale_mx<true>,
        prepare_out_weight_offset_direct,
        prepare_out_bias_direct}},
      {judge_mm_a16s4_per_tensor,
       {prepare_out_weight_nd_direct,
        prepare_out_weight_scale_direct,
        prepare_out_weight_offset_direct,
        prepare_out_bias_direct}},
      {judge_mm_a16s4_per_channel,
       {prepare_out_weight_a16w4,
        prepare_out_weight_scale_direct,
        prepare_out_weight_offset_direct,
        prepare_out_bias_direct}},
      {judge_mm_a16s4_per_group,
       {prepare_out_weight_a16w4,
        prepare_out_weight_scale_direct,
        prepare_out_weight_offset_direct,
        prepare_out_bias_direct}},
      {judge_mm_a16f4_nz_pergroup,
       {prepare_out_weight_nz_a16w4,
        prepare_out_weight_scale_direct,
        prepare_out_weight_offset_direct,
        prepare_out_bias_direct}},
      {judge_mm_a16f4_mx,
       {// 转置 → ND 直拷，非转置 → NZ 转换（prepare_out_weight_a16w4 内部分流）
        prepare_out_weight_a16w4,
        prepare_out_weight_scale_direct,
        prepare_out_weight_offset_direct,
        prepare_out_bias_direct}},
      // A16W8：INT8 pertensor/perchannel/pergroup 转置/非转置均 ND 直拷
      {judge_mm_a16int8_per_tensor,
       {prepare_out_weight_nd_direct,
        prepare_out_weight_scale_direct,
        prepare_out_weight_offset_direct,
        prepare_out_bias_direct}},
      {judge_mm_a16int8_per_channel,
       {prepare_out_weight_nd_direct,
        prepare_out_weight_scale_direct,
        prepare_out_weight_offset_direct,
        prepare_out_bias_direct}},
      {judge_mm_a16int8_per_group,
       {prepare_out_weight_nd_direct,
        prepare_out_weight_scale_direct,
        prepare_out_weight_offset_direct,
        prepare_out_bias_direct}},
      // A16FP8HIF8：E4M3FN/HIFLOAT8 per-channel（转置/非转置均 ND 直拷，无 offset）
      {judge_mm_a16fp8hif8_per_channel,
       {prepare_out_weight_nd_direct,
        prepare_out_weight_scale_direct,
        prepare_out_weight_offset_direct,
        prepare_out_bias_direct}},
      {judge_mm_a8f4_tcg,
       {// 转置 → ND 直拷，非转置 → FRACTAL_NZ 转换（prepare_out_weight_f8f4 内部分流）
        prepare_out_weight_f8f4,
        prepare_out_weight_scale_direct,
        prepare_out_weight_offset_direct,
        prepare_out_bias_direct}}}},
    {static_cast<c10_npu::SocVersion>(op_plugin::utils::kAscend960SocVersion),
     {
         {judge_mm_mx_a8w4,
          {// 实际 C0 为 32，torch 层用 1 个 int8/uint8 打包 2 个 fp4，最后一位需要除以 2
           prepare_out_weight_nz<false, NZ_C0_32, ACL_FORMAT_FRACTAL_NZ>,
           prepare_out_weight_scale_mx<false, false>,
           prepare_out_weight_offset,
           prepare_out_bias}},
         {judge_mm_mx_a8hif4,
          {// C0=64 HiF4 values are packed into 32 int8/uint8 elements.
           prepare_out_weight_nz<false, NZ_C0_32, ACL_FORMAT_FRACTAL_NZ>,
           prepare_out_weight_scale_mx_hif4<false>,
           prepare_out_weight_offset,
           prepare_out_bias}},
         {judge_mm_mx_a16w4,
          {prepare_a16_c064_weight, prepare_a16_mx_fp4_scale, prepare_out_weight_offset, prepare_out_bias}},
         {judge_mm_c064_a16w4,
          {prepare_a16_c064_weight, prepare_a16_c064_scale, prepare_out_weight_offset, prepare_out_bias}},
         {judge_mm_a16s4_pertensor,
          {prepare_a16_c016_weight, prepare_a16_c016_scale, prepare_a16_c016_offset, prepare_out_bias}},
         {judge_mm_a16s4_perchannel,
          {prepare_a16_c016_weight, prepare_a16_c016_scale, prepare_a16_c016_offset, prepare_out_bias}},
         {judge_mm_c064_pergroup_a16w4,
          {prepare_a16_c064_weight, prepare_a16_c064_pergroup_scale, prepare_out_weight_offset, prepare_out_bias}},
         {judge_mm_a16s4_pergroup,
          {prepare_a16_c016_weight,
           prepare_a16_c016_pergroup_scale,
           prepare_a16_c016_pergroup_offset,
           prepare_out_bias}},
         {judge_mm_a16fp4_pergroup,
          {prepare_a16_c016_weight, prepare_a16_c016_pergroup_scale, prepare_out_weight_offset, prepare_out_bias}},
         {judge_mm_mx_a16hif4,
          {// 实际 C0 为 32，torch 层用 1 个 int8/uint8 打包 2 个 fp4，最后一位需要除以 2
           prepare_out_weight_nz<false, NZ_C0_32, ACL_FORMAT_FRACTAL_NZ>,
           prepare_out_weight_scale_mx_hif4<false>,
           prepare_out_weight_offset,
           prepare_out_bias}},
     }},
};

} // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> npu_weight_quant_preprocess(
    const at::Tensor& weight,
    const at::Tensor& weight_scale,
    int64_t x_dtype,
    int64_t weight_dtype,
    int64_t weight_scale_dtype,
    const c10::optional<at::Tensor>& weight_offset,
    const c10::optional<at::Tensor>& bias,
    c10::optional<int64_t> x_scale_dtype,
    c10::optional<int64_t> k_group_size) {
  auto soc_version = c10_npu::GetSocVersion();
  auto it = SOC_DATA_FLOW_CONFIG_MAP.find(soc_version);
  TORCH_CHECK(
      it != SOC_DATA_FLOW_CONFIG_MAP.end(),
      "Unsupported NPU architecture: " + std::to_string(static_cast<int>(soc_version)) +
          OPS_ERROR(ErrCode::NOT_SUPPORT));

  int64_t k_group_size_real = k_group_size.value_or(0);

  QuantContext ctx{
      weight,
      weight_scale,
      weight_offset,
      bias,
      x_dtype,
      weight_dtype,
      x_scale_dtype,
      weight_scale_dtype,
      k_group_size_real,
      soc_version,
      false,
      at::Tensor(),
      at::Tensor(),
      at::Tensor(),
      at::Tensor()};

  bool matched = false;
  for (const auto& [judge, prepares] : it->second) {
    if (judge(ctx)) {
      execute_prepares(prepares, ctx);
      matched = true;
      break;
    }
  }
  TORCH_CHECK(matched, "Unsupported data flow combination." + OPS_ERROR(ErrCode::PARAM));

  TensorWrapper weight_wrapper = make_wrapper(ctx.weight, c10::optional<int64_t>(ctx.weight_dtype));
  TensorWrapper scale_wrapper = make_wrapper(ctx.weight_scale, c10::optional<int64_t>(ctx.weight_scale_dtype));
  TensorWrapper out_weight_wrapper = make_wrapper(ctx.out_weight, c10::optional<int64_t>(ctx.weight_dtype));
  TensorWrapper out_scale_wrapper = ctx.out_weight_scale.scalar_type() == at::kUInt64
      ? TensorWrapper{ctx.out_weight_scale, ACL_UINT64}
      : make_wrapper(ctx.out_weight_scale, c10::optional<int64_t>(ctx.weight_scale_dtype));

  aclDataType x_acl_type = c10_npu::GetAclDataType(x_dtype);
  aclDataType x_scale_acl_type =
      x_scale_dtype.has_value() ? c10_npu::GetAclDataType(x_scale_dtype.value()) : ACL_DT_UNDEFINED;
  at::Tensor weight_offset_tensor = weight_offset.value_or(at::Tensor());
  at::Tensor bias_tensor = bias.value_or(at::Tensor());

  EXEC_NPU_CMD(
      aclnnWeightQuantPreprocess,
      weight_wrapper,
      scale_wrapper,
      weight_offset_tensor,
      bias_tensor,
      x_acl_type,
      x_scale_acl_type,
      ctx.k_group_size,
      out_weight_wrapper,
      out_scale_wrapper,
      ctx.out_weight_offset,
      ctx.out_bias);

  return std::make_tuple(ctx.out_weight, ctx.out_weight_scale, ctx.out_weight_offset, ctx.out_bias);
}

} // namespace op_api
