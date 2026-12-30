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

#include "op_plugin/utils/OpUtils.h"
#include <vector>
#include "op_plugin/AclOpsInterface.h"
#include "op_plugin/OpApiInterface.h"
#include "op_plugin/utils/op_api_common.h"
#include "torch_npu/csrc/framework/utils/InternalFormatOpAdapter.h"

namespace op_api {
using npu_preparation = at_npu::native::OpPreparation;
using npu_utils = at_npu::native::NpuUtils;
using tensor_list = std::tuple<
    at::Tensor,
    at::Tensor,
    at::Tensor,
    at::Tensor,
    at::Tensor,
    at::Tensor,
    at::Tensor>;
const int DIM_ONE = 1;
const int DIM_TWO = 2;

static bool check_v3_param(
    const c10::optional<at::Tensor>& elastic_info,
    int64_t zero_expert_num,
    int64_t copy_expert_num,
    int64_t const_expert_num) {
  if (elastic_info.has_value()) {
    return true;
  }
  if (zero_expert_num != 0) {
    return true;
  }
  if (copy_expert_num != 0) {
    return true;
  }
  if (const_expert_num != 0) {
    return true;
  }
  return false;
}

tensor_list npu_moe_distribute_dispatch_v2(
    const at::Tensor& x,
    const at::Tensor& expert_ids,
    std::string_view group_ep,
    int64_t ep_world_size,
    int64_t ep_rank_id,
    int64_t moe_expert_num,
    const c10::optional<at::Tensor>& scales,
    const c10::optional<at::Tensor>& x_active_mask,
    const c10::optional<at::Tensor>& expert_scales,
    const c10::optional<at::Tensor>& elastic_info,
    const c10::optional<at::Tensor>& performance_info,
    std::string_view group_tp,
    int64_t tp_world_size,
    int64_t tp_rank_id,
    int64_t expert_shard_type,
    int64_t shared_expert_num,
    int64_t shared_expert_rank_num,
    int64_t quant_mode,
    int64_t global_bs,
    int64_t expert_token_nums_type,
    std::string_view comm_alg,
    int64_t zero_expert_num,
    int64_t copy_expert_num,
    int64_t const_expert_num,
    c10::optional<int64_t> y_dtype,
    c10::optional<int64_t> x_dtype,
    c10::optional<int64_t> scales_dtype) {
  TORCH_CHECK(
      (x.dim() == DIM_TWO) && (expert_ids.dim() == DIM_TWO),
      "The x and expert_ids should be 2D",
      OPS_ERROR(ErrCode::PARAM));
  TORCH_CHECK(
      (ep_rank_id >= 0) && (ep_rank_id < ep_world_size),
      "ep_rank_id should be in [0, ep_world_size), but got",
      " ep_world_size: ",
      ep_world_size,
      ", ep_rank_id: ",
      ep_rank_id,
      ". " + OPS_ERROR(ErrCode::PARAM));
  TORCH_CHECK(
      (shared_expert_rank_num >= 0) && (shared_expert_rank_num < ep_world_size),
      "shared_expert_rank_num should be in [0, ep_world_size), but got",
      " ep_world_size: ",
      ep_world_size,
      ", shared_expert_rank_num: ",
      shared_expert_rank_num,
      ". " + OPS_ERROR(ErrCode::PARAM));
  bool is_shared_default =
      ((shared_expert_num == 1) && (shared_expert_rank_num == 0));
  bool is_no_shared =
      ((shared_expert_num == 0) && (shared_expert_rank_num == 0));
  bool is_valid_shared =
      ((shared_expert_num > 0) &&
       ((shared_expert_rank_num / shared_expert_num) > 0) &&
       ((shared_expert_rank_num % shared_expert_num) == 0));
  TORCH_CHECK(
      is_shared_default || is_no_shared || is_valid_shared,
      "shared_expert_num and shared_expertrank_num have obvious value situations: "
      "1. shared_expert_num is 1, shared_expert_rank_num is 0; 2. shared_expert num is 0, "
      "shared_expert_rank_num is 0; 3. shared_expert_num in (0, shared_expert_rank_num] and "
      "shared_expert_rank_num % shared_expert_num = 0. but the current input value is ",
      " shared_expert_num: ",
      shared_expert_num,
      ", shared_expert_rank_num: ",
      shared_expert_rank_num,
      ". " + OPS_ERROR(ErrCode::PARAM));
  TORCH_CHECK(
      (expert_token_nums_type == 0) || (expert_token_nums_type == 1),
      "The expert_token_nums_type should be 0 or 1.",
      OPS_ERROR(ErrCode::PARAM));
  auto x_size = x.sizes();
  auto expert_ids_size = expert_ids.sizes();

  int64_t bs = x_size[0];
  int64_t h = x_size[1];
  int64_t k = expert_ids_size[1];

  // a2 expert_shard_type、shared_expert_rank_num 应为0
  bool shared_front = (expert_shard_type == 0);
  int64_t local_moe_expert_num = 1;
  int64_t global_bs_real = (global_bs == 0) ? (bs * ep_world_size) : global_bs;
  int64_t a = 0;
  int64_t ep_recv_cnt_num = 0;
  bool is_shared_expert = (shared_front && ep_rank_id < shared_expert_rank_num);
  if (is_shared_expert) {
    local_moe_expert_num = 1;
    int64_t max_bs =
        global_bs_real / ep_world_size; // 前面已有拦截，保证ep_world_size > 0
    int64_t rank_num_per_shared_expert = shared_expert_rank_num /
        shared_expert_num; // 前面已有拦截, 保证进入该分支时shared_expert_num >
                           // 0
    int64_t max_shared_group_num =
        (ep_world_size + rank_num_per_shared_expert - 1) /
        rank_num_per_shared_expert;
    a = max_bs * max_shared_group_num;
  } else {
    local_moe_expert_num =
        moe_expert_num / (ep_world_size - shared_expert_rank_num);
    a = global_bs_real * std::min(local_moe_expert_num, k);
  }
  if (shared_front && elastic_info.has_value()) {
    if ((is_shared_default) || (is_no_shared)) {
      local_moe_expert_num = std::max(
          local_moe_expert_num,
          moe_expert_num / (ep_world_size - shared_expert_rank_num));
      a = global_bs_real * std::min(local_moe_expert_num, k);
    } else {
      int64_t max_bs = global_bs_real / ep_world_size;
      int64_t rank_num_per_shared_expert =
          shared_expert_rank_num / shared_expert_num;
      int64_t max_shared_group_num =
          (ep_world_size + rank_num_per_shared_expert - 1) /
          rank_num_per_shared_expert;
      a = std::max(
          max_bs * max_shared_group_num,
          global_bs_real *
              std::min(
                  moe_expert_num / (ep_world_size - shared_expert_rank_num),
                  k));
      local_moe_expert_num = std::max(
          local_moe_expert_num,
          moe_expert_num / (ep_world_size - shared_expert_rank_num));
    }
  }
  if (tp_world_size == DIM_TWO) {
    ep_recv_cnt_num = ep_world_size * local_moe_expert_num * tp_world_size;
  } else {
    ep_recv_cnt_num = ep_world_size * local_moe_expert_num;
  }

  auto output_dtype = at::kChar;
  if (quant_mode == op_plugin::utils::QuantMode::QUANT_MODE_NO_QUANT) {
    output_dtype = x.scalar_type();
  }
  if (y_dtype.has_value()) {
    output_dtype = npu_preparation::convert_to_scalar_type(
        c10_npu::GetAclDataType(y_dtype.value()));
  }

  char* group_ep_ptr = const_cast<char*>(group_ep.data());
  std::string group_tp_str = std::string(group_tp);
  char* group_tp_ptr = const_cast<char*>(group_tp_str.c_str());
  at::Tensor expand_x = npu_preparation::apply_tensor_without_format(
      {std::max(a, a * tp_world_size), h}, x.options().dtype(output_dtype));
  bool is_fp4 = y_dtype.has_value() &&
      (y_dtype.value() == static_cast<int64_t>(c10_npu::DType::FLOAT4_E2M1) ||
       y_dtype.value() == static_cast<int64_t>(c10_npu::DType::FLOAT4_E1M2));
  bool is_hif4 = y_dtype.has_value() &&
      y_dtype.value() == static_cast<int64_t>(c10_npu::DType::HIFLOAT4);
  if ((is_fp4 && !scales.has_value()) ||
      (is_hif4 && quant_mode != op_plugin::utils::QuantMode::QUANT_MODE_NO_QUANT)) {
    TORCH_CHECK(
        h % 2 == 0,
        "The last dim input shape must be divisible by 2 if "
        "y dtype is torch_npu.float4_e2m1, torch_npu.float4_e1m2 or torch_npu.hifloat4_x2" +
            OPS_ERROR(ErrCode::PARAM));
    expand_x = npu_preparation::apply_tensor_without_format(
        {std::max(a, a * tp_world_size), h / 2},
        x.options().dtype(output_dtype));
  }
  at::Tensor dynamic_scales{nullptr};
  aclDataType acl_dynamic_scale_dtype =
      op_plugin::utils::get_dynamic_scales_dtype(
          x, scales, scales_dtype, quant_mode);
  auto scalar_dynamic_scale_dtype =
      npu_preparation::convert_to_scalar_type(acl_dynamic_scale_dtype);
  if (c10_npu::IsAclnnOnly()) {
    auto dynamic_scales_shape = op_plugin::utils::get_dynamic_shape(
        scales, quant_mode, std::max(a, a * tp_world_size), h);
    dynamic_scales = npu_preparation::apply_tensor_without_format(
        dynamic_scales_shape, x.options().dtype(scalar_dynamic_scale_dtype));
  } else {
    if (tp_world_size == 0) {
      dynamic_scales = npu_preparation::apply_tensor_without_format(
          {a}, x.options().dtype(scalar_dynamic_scale_dtype));
    } else {
      dynamic_scales = npu_preparation::apply_tensor_without_format(
          {a * tp_world_size}, x.options().dtype(scalar_dynamic_scale_dtype));
    }
  }

  at::Tensor expert_token_nums = npu_preparation::apply_tensor_without_format(
      {local_moe_expert_num}, x.options().dtype(at::kLong));
  at::Tensor ep_recv_counts = npu_preparation::apply_tensor_without_format(
      {ep_recv_cnt_num}, x.options().dtype(at::kInt));
  at::Tensor tp_recv_counts = npu_preparation::apply_tensor_without_format(
      {tp_world_size}, x.options().dtype(at::kInt));
  at::Tensor assist_info_forcombine =
      npu_preparation::apply_tensor_without_format(
          {std::max(bs * k, a * 128)}, x.options().dtype(at::kInt));

  // a2分层方案
  at::Tensor expand_scales = npu_preparation::apply_tensor_without_format(
      {a}, x.options().dtype(at::kFloat));
  if (expert_scales.has_value() && expert_scales.value().defined() &&
      (!c10_npu::IsAclnnOnly())) {
    ep_recv_cnt_num = ep_world_size * local_moe_expert_num +
        2 * global_bs_real * k *
            (ep_world_size / 8); // 2: 2 buffer, 8 ranknum per server
    ep_recv_counts = npu_preparation::apply_tensor_without_format(
        {ep_recv_cnt_num}, x.options().dtype(at::kInt));
  }

  std::string comm_alg_str = std::string(comm_alg);
  char* comm_alg_ptr = const_cast<char*>(comm_alg_str.c_str());
  TensorWrapper x_wrapper = {
      x,
      (x_dtype.has_value())
          ? c10_npu::GetAclDataType(x_dtype.value())
          : npu_preparation::convert_to_acl_data_type(x.scalar_type())};
  auto scales_scalar_dtype =
      scales.has_value() ? scales.value().scalar_type() : at::kFloat;
  TensorWrapper scales_wrapper = {
      scales.has_value() ? scales.value() : at::Tensor(),
      (scales_dtype.has_value())
          ? c10_npu::GetAclDataType(scales_dtype.value())
          : npu_preparation::convert_to_acl_data_type(scales_scalar_dtype)};
  TensorWrapper expand_x_wrapper = {
      expand_x,
      (y_dtype.has_value())
          ? c10_npu::GetAclDataType(y_dtype.value())
          : npu_preparation::convert_to_acl_data_type(output_dtype)};
  TensorWrapper dynamic_scales_wrapper = {
      dynamic_scales, acl_dynamic_scale_dtype};

  static const bool is_moe_distribute_dispatch_v4_available = check_aclnn_kernel_available("aclnnMoeDistributeDispatchV4");
  static const bool is_moe_distribute_dispatch_v3_available = check_aclnn_kernel_available("aclnnMoeDistributeDispatchV3");
  if (is_moe_distribute_dispatch_v4_available) {
    EXEC_NPU_CMD(
        aclnnMoeDistributeDispatchV4,
        x_wrapper,
        expert_ids,
        scales_wrapper,
        x_active_mask,
        expert_scales,
        elastic_info,
        performance_info,
        group_ep_ptr,
        ep_world_size,
        ep_rank_id,
        moe_expert_num,
        group_tp_ptr,
        tp_world_size,
        tp_rank_id,
        expert_shard_type,
        shared_expert_num,
        shared_expert_rank_num,
        quant_mode,
        global_bs_real,
        expert_token_nums_type,
        comm_alg_ptr,
        zero_expert_num,
        copy_expert_num,
        const_expert_num,
        expand_x_wrapper,
        dynamic_scales_wrapper,
        assist_info_forcombine,
        expert_token_nums,
        ep_recv_counts,
        tp_recv_counts,
        expand_scales);
  } else if (is_moe_distribute_dispatch_v3_available) {
    TORCH_CHECK(
        !performance_info.has_value(),
        "The performance_info is not supported in this CANN version, aclnnMoeDistributeDispatchV4 is not "
        "available, please update CANN version.",
        OPS_ERROR(ErrCode::PARAM));
    EXEC_NPU_CMD(
        aclnnMoeDistributeDispatchV3,
        x_wrapper,
        expert_ids,
        scales_wrapper,
        x_active_mask,
        expert_scales,
        elastic_info,
        group_ep_ptr,
        ep_world_size,
        ep_rank_id,
        moe_expert_num,
        group_tp_ptr,
        tp_world_size,
        tp_rank_id,
        expert_shard_type,
        shared_expert_num,
        shared_expert_rank_num,
        quant_mode,
        global_bs_real,
        expert_token_nums_type,
        comm_alg_ptr,
        zero_expert_num,
        copy_expert_num,
        const_expert_num,
        expand_x_wrapper,
        dynamic_scales_wrapper,
        assist_info_forcombine,
        expert_token_nums,
        ep_recv_counts,
        tp_recv_counts,
        expand_scales);
  } else {
    TORCH_CHECK(
        !check_v3_param(
            elastic_info, zero_expert_num, copy_expert_num, const_expert_num),
        "The aclnnMoeDistributeDispatchV3 is not supported",
        OPS_ERROR(ErrCode::PARAM));
    EXEC_NPU_CMD(
        aclnnMoeDistributeDispatchV2,
        x_wrapper,
        expert_ids,
        scales_wrapper,
        x_active_mask,
        expert_scales,
        group_ep_ptr,
        ep_world_size,
        ep_rank_id,
        moe_expert_num,
        group_tp_ptr,
        tp_world_size,
        tp_rank_id,
        expert_shard_type,
        shared_expert_num,
        shared_expert_rank_num,
        quant_mode,
        global_bs_real,
        expert_token_nums_type,
        comm_alg_ptr,
        expand_x_wrapper,
        dynamic_scales_wrapper,
        assist_info_forcombine,
        expert_token_nums,
        ep_recv_counts,
        tp_recv_counts,
        expand_scales);
  }
  return std::tie(
      expand_x,
      dynamic_scales,
      assist_info_forcombine,
      expert_token_nums,
      ep_recv_counts,
      tp_recv_counts,
      expand_scales);
}
} // namespace op_api
