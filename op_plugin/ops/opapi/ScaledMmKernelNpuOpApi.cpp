// Copyright (c) 2023 Huawei Technologies Co., Ltd
// Copyright (c) 2019, Facebook CORPORATION.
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
#include <limits>
#include <vector>
#include "op_plugin/OpApiInterface.h"
#include "op_plugin/utils/MxScaleUtils.h"
#include "op_plugin/utils/op_api_common.h"
#include "torch_npu/csrc/framework/utils/InternalFormatOpAdapter.h"

namespace op_api {
constexpr size_t LAST_SECOND_DIM_INDEX = 2;
constexpr int64_t PERGROUP_DIM_NUM = 2;
constexpr int64_t INT4_NUMS_IN_INT32 = 8;
constexpr int64_t MX_BLOCK_SIZE = 32;      // ScalingType::BlockWise1x32
constexpr int64_t SWIZZLE_TILE_ROWS = 128; // rows per SWIZZLE_32_4_4 tile
constexpr int64_t SWIZZLE_TILE_COLS = 4;   // blocks per SWIZZLE_32_4_4 tile
static const uint64_t GROUP_MAX = 65535UL;
static const size_t A8W4_GROUP_DIM = 3;
static const size_t A8W4_INPUT_DIM = 2;
using npu_preparation = at_npu::native::OpPreparation;

bool static is_transpose_last_two_dims(const at::Tensor& tensor) {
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

static bool is_transpose_certain_two_dims(const at::Tensor& tensor, int64_t dim) {
  return tensor.stride(dim + 1) == tensor.stride(dim) * tensor.size(dim);
}

static bool is_x_scale_same_transpose(
    const at::Tensor& x, const at::Tensor& scale, int64_t dim_x, int64_t dim_scale, bool is_mx) {
  if (x.dim() < dim_x + 2 || scale.dim() < dim_scale + 2) { // make sure dims after the start dim are no less than 2
    return true;
  }
  // In MX, a singleton axis makes transpose inference ambiguous because
  // contiguous() may retain that axis's stride from a transposed view.
  if (is_mx && (x.size(dim_x) == 1 || x.size(dim_x + 1) == 1 ||
                scale.size(dim_scale) == 1 || scale.size(dim_scale + 1) == 1)) {
    return true;
  }
  if ((x.size(dim_x) == 1 && x.size(dim_x + 1) == 1) ||
      (scale.size(dim_scale) == 1 && scale.size(dim_scale + 1) == 1)) {
    return true;
  }
  bool x_trans = is_transpose_certain_two_dims(x, dim_x);
  bool scale_trans = is_transpose_certain_two_dims(scale, dim_scale);
  if (x_trans == scale_trans) {
    return true;
  }
  return false;
}
static bool is_nz_format(const at::Tensor& x2) {
  const torch_npu::NPUStorageDesc& tensor_desc = torch_npu::NPUBridge::GetNpuStorageImpl(x2)->npu_desc_;
  return tensor_desc.npu_format_ == ACL_FORMAT_FRACTAL_NZ || tensor_desc.npu_format_ == ACL_FORMAT_FRACTAL_NZ_C0_4 ||
      tensor_desc.npu_format_ == ACL_FORMAT_FRACTAL_NZ_C0_16;
}

bool static is_fp8_dtype(const at::Tensor& t) {
  return t.scalar_type() == c10::ScalarType::Float8_e4m3fn ||
         t.scalar_type() == c10::ScalarType::Float8_e5m2;
}

bool static is_fp4_dtype(const at::Tensor& t) {
  return t.scalar_type() == c10::ScalarType::Float4_e2m1fn_x2;
}

static uint64_t infer_out_batch_shape(const at::Tensor& x1, const at::Tensor& x2, std::vector<uint64_t>& batch_record) {
  TORCH_CHECK(
      at_npu::native::FormatHelper::IsBaseFormatType(x2) || is_nz_format(x2),
      "x2 should be in the original image format or nz format, but it is ",
      npu_preparation::get_tensor_npu_format(x2),
      OPS_ERROR(ErrCode::PARAM));
  uint64_t batch_val = 1;
  auto x1_dim_num = x1.dim();
  auto x2_dim_num = x2.dim();
  auto out_dim_num = std::max(x1_dim_num, x2_dim_num);
  auto& shape_long = x1_dim_num > x2_dim_num ? x1 : x2;
  auto& shape_short = x1_dim_num > x2_dim_num ? x2 : x1;
  int64_t vaild_offset = out_dim_num - std::min(x1_dim_num, x2_dim_num);
  for (int64_t i = 0; i < out_dim_num - LAST_SECOND_DIM_INDEX; i++) {
    auto short_dim = i < vaild_offset ? 1 : shape_short.size(i - vaild_offset);
    auto long_dim = shape_long.size(i);
    TORCH_CHECK(
        !(short_dim > 1 && long_dim > 1 && short_dim != long_dim),
        "the x1 shape and x2 shape not supported for broadcast, the short_dim is ",
        short_dim,
        " and  the long_dim is ",
        long_dim,
        OPS_ERROR(ErrCode::PARAM));
    uint64_t cur_batch_value = static_cast<uint64_t>(std::max(short_dim, long_dim));
    batch_val = batch_val * cur_batch_value;
    batch_record.push_back(cur_batch_value);
  }
  return batch_val;
}

static int64_t check_and_get_groups(at::IntArrayRef group_size_list) {
  int64_t groups = 0;
  if (group_size_list.empty()) {
    return groups;
  }
  size_t group_dim = group_size_list.size();
  TORCH_CHECK(
      group_dim == A8W4_GROUP_DIM,
      "group_sizes only support input with three elements, but got ",
      group_dim,
      OPS_ERROR(ErrCode::PARAM));
  int64_t group_m = static_cast<int64_t>(group_size_list[0]);
  int64_t group_n = static_cast<int64_t>(group_size_list[1]);
  int64_t group_k = static_cast<int64_t>(group_size_list[2]);
  bool invalid_group_param =
      ((group_m <= GROUP_MAX && group_m >= 0) && (group_n <= GROUP_MAX && group_n >= 0) &&
       (group_k <= GROUP_MAX && group_k >= 0));
  TORCH_CHECK(invalid_group_param, "group param value must conform to range [0, 65535]", OPS_ERROR(ErrCode::VALUE));
  groups = static_cast<int64_t>(
      (static_cast<uint64_t>(group_m) << 32) + (static_cast<uint64_t>(group_n) << 16) +
      (static_cast<uint64_t>(group_k)));
  return groups;
}

static const std::map<c10::ScalarType, int64_t> SCALAR_TO_INT_TYPE_MAP = {
    {c10::ScalarType::Char, static_cast<int64_t>(at::kChar)}, /**< int8 */
    {c10::ScalarType::Int, static_cast<int64_t>(at::kInt)}, /**< int32 */
    {c10::ScalarType::BFloat16, static_cast<int64_t>(at::kBFloat16)}, /**< bfp16 */
    {c10::ScalarType::Half, static_cast<int64_t>(at::kHalf)}, /**< fp16 */
    {c10::ScalarType::Float, static_cast<int64_t>(at::kFloat)}, /**< fp32 */

    {c10::ScalarType::Float8_e4m3fn, static_cast<int64_t>(at::kFloat8_e4m3fn)}, /**< fp8e4m3 */
    {c10::ScalarType::Float8_e5m2, static_cast<int64_t>(at::kFloat8_e5m2)}, /**< fp8e5m2 */
    {c10::ScalarType::Byte, static_cast<int64_t>(c10_npu::DType::HIFLOAT8)} /**< hif8 */
};

static c10::optional<int64_t> ToIntType(const std::optional<c10::ScalarType>& torchType) {
  c10::optional<int64_t> int_type = c10::nullopt;
  if (torchType.has_value()) {
    const auto& it = SCALAR_TO_INT_TYPE_MAP.find(torchType.value());
    if (it != SCALAR_TO_INT_TYPE_MAP.cend()) {
      int_type = c10::make_optional(it->second);
    }
  }
  return int_type;
}

// SWIZZLE_32_4_4 packs every E8M0 scale byte of a 128-row x 4-block tile at
// (row % 32) * 16 + ((row / 32) % 4) * 4 + block (see
// QuantizeTensorKernelNpuOpApi.cpp::pack_swizzled_scale_bytes). This is the
// inverse: a packed (1, L) scale becomes the compact (rows, K / 32) layout.
// All moves stay on uint8 and the float8_e8m0fnu tensor is only viewed, because
// contiguous copies of that dtype fault in aicpu.
static at::Tensor unswizzle_e8m0_scale_bytes(const at::Tensor& scale, int64_t rows, int64_t blocks)
{
  TORCH_CHECK(
      scale.dim() == 2,
      "blockwise _scaled_mm requires a 2D E8M0 scale, but got dim ",
      scale.dim(),
      OPS_ERROR(ErrCode::PARAM));
  TORCH_CHECK(
      scale.is_contiguous(),
      "blockwise _scaled_mm requires a contiguous E8M0 scale",
      OPS_ERROR(ErrCode::PARAM));
  if (scale.sizes()[1] == blocks) {
    return scale.view(at::ScalarType::Byte);
  }
  const int64_t row_tiles = (rows + SWIZZLE_TILE_ROWS - 1) / SWIZZLE_TILE_ROWS;
  const int64_t col_tiles = (blocks + SWIZZLE_TILE_COLS - 1) / SWIZZLE_TILE_COLS;
  const int64_t packed_bytes = row_tiles * col_tiles * SWIZZLE_TILE_ROWS * SWIZZLE_TILE_COLS;
  TORCH_CHECK(
      scale.size(0) == 1 && scale.size(1) == packed_bytes,
      "blockwise _scaled_mm expects an E8M0 scale in compact (rows, K/32) or "
      "SWIZZLE_32_4_4 packed (1, L) layout, but got ",
      scale.size(0),
      "x",
      scale.size(1),
      " with L=",
      packed_bytes,
      OPS_ERROR(ErrCode::PARAM));
  return scale.view(at::ScalarType::Byte)
      .view({row_tiles * col_tiles, 32, SWIZZLE_TILE_COLS, SWIZZLE_TILE_COLS})
      .permute({0, 2, 1, 3})
      .reshape({row_tiles, col_tiles, SWIZZLE_TILE_ROWS, SWIZZLE_TILE_COLS})
      .permute({0, 2, 1, 3})
      .reshape({row_tiles * SWIZZLE_TILE_ROWS, col_tiles * SWIZZLE_TILE_COLS})
      .narrow(0, 0, rows)
      .narrow(1, 0, blocks)
      .contiguous();
}

// Exact inverse of the 1x32 block quantization: decode each E8M0 byte
// (2^(code - 127), code 0 -> 0, code 255 -> NaN), repeat it over its 32-element
// block and multiply with the fp8 operand in fp32. That product is the value
// the CUDA MX GEMM accumulates.
static at::Tensor dequantize_e8m0_blockscaled(const at::Tensor& qdata, const at::Tensor& compact)
{
  at::Tensor codes = compact.to(at::ScalarType::Int);
  at::Tensor scale_f = at::exp2((codes - 127).to(at::ScalarType::Float));
  scale_f = at::where(codes.eq(0), at::scalar_tensor(0.0, scale_f.options()), scale_f);
  scale_f = at::where(
      codes.eq(255),
      at::scalar_tensor(std::numeric_limits<float>::quiet_NaN(), scale_f.options()),
      scale_f);
  at::Tensor expanded = scale_f.repeat_interleave(MX_BLOCK_SIZE, 1);
  return qdata.to(at::ScalarType::Float) * expanded;
}

at::Tensor _scaled_mm(
    const at::Tensor& mat_a,
    const at::Tensor& mat_b,
    const at::Tensor& scale_a,
    const at::Tensor& scale_b,
    const std::optional<at::Tensor>& bias,
    const std::optional<at::Tensor>& scale_result, // 对result做scale，仅当output为float8时才有用，
    std::optional<c10::ScalarType> out_dtype, // 当前不支持float8
    bool use_fast_accum)

{
  // check A5
  TORCH_CHECK(
      op_plugin::utils::is_gte_soc_version_950(),
      "_scaled_mm is supported only on the Ascend950 platform and after.",
      OPS_ERROR(ErrCode::PARAM));

  // Detect whether the inputs use the packed FP4 format (MXFP4).
  const bool mat_a_is_fp4 = is_fp4_dtype(mat_a);
  const bool mat_b_is_fp4 = is_fp4_dtype(mat_b);
  const bool is_fp4_input = mat_a_is_fp4 || mat_b_is_fp4;

  // FP4 inputs must be paired; mixed fp8/fp4 would fall into the fp8 low-bit
  // path with undefined behavior, so reject it explicitly.
  TORCH_CHECK(
      !is_fp4_input || (mat_a_is_fp4 && mat_b_is_fp4),
      "mat_a and mat_b must both be Float4_e2m1fn_x2 when fp4 is used, but got mat_a ",
      mat_a.scalar_type(),
      " and mat_b ",
      mat_b.scalar_type(),
      OPS_ERROR(ErrCode::TYPE));

  // Check data types: mat_a and mat_b must be float8 or float4 type
  TORCH_CHECK(
      is_fp8_dtype(mat_a) || mat_a_is_fp4,
      "mat_a must be float8 type (Float8_e4m3fn or Float8_e5m2 or Float4_e2m1fn_x2), but got ",
      mat_a.scalar_type(),
      OPS_ERROR(ErrCode::TYPE));
  TORCH_CHECK(
      is_fp8_dtype(mat_b) || mat_b_is_fp4,
      "mat_b must be float8 type (Float8_e4m3fn or Float8_e5m2 or Float4_e2m1fn_x2), but got ",
      mat_b.scalar_type(),
      OPS_ERROR(ErrCode::TYPE));

  // Check multiplication of two Float8_e5m2 is not supported (reference: _scaled_mm_out_cuda)
  TORCH_CHECK(
      mat_a.scalar_type() != c10::ScalarType::Float8_e5m2 || mat_b.scalar_type() != c10::ScalarType::Float8_e5m2,
      "Multiplication of two Float8_e5m2 matrices is not supported",
      OPS_ERROR(ErrCode::TYPE));

  // Check data types: scale_a and scale_b must be float32 or float8_e8m0 type
  TORCH_CHECK(
      scale_a.scalar_type() == c10::ScalarType::Float ||
          scale_a.scalar_type() ==
              npu_preparation::convert_to_scalar_type(c10_npu::GetAclDataType(c10_npu::DType::FLOAT8_E8M0)),
      "scale_a must be float32 or float8_e8m0 type, but got ",
      scale_a.scalar_type(),
      OPS_ERROR(ErrCode::TYPE));
  TORCH_CHECK(
      scale_b.scalar_type() == c10::ScalarType::Float ||
          scale_b.scalar_type() ==
              npu_preparation::convert_to_scalar_type(c10_npu::GetAclDataType(c10_npu::DType::FLOAT8_E8M0)),
      "scale_b must be float32 or float8_e8m0 type, but got ",
      scale_b.scalar_type(),
      OPS_ERROR(ErrCode::TYPE));

  // FP4 (MXFP4) only supports block-wise float8_e8m0fnu scales; fp32 scales
  // are not valid for fp4 inputs (reference: aclnnQuantMatmulV5 MX quant).
  if (is_fp4_input) {
    TORCH_CHECK(
        scale_a.scalar_type() ==
            npu_preparation::convert_to_scalar_type(c10_npu::GetAclDataType(c10_npu::DType::FLOAT8_E8M0)),
        "scale_a must be float8_e8m0fnu type when mat_a/mat_b are Float4_e2m1fn_x2, but got ",
        scale_a.scalar_type(),
        OPS_ERROR(ErrCode::TYPE));
    TORCH_CHECK(
        scale_b.scalar_type() ==
            npu_preparation::convert_to_scalar_type(c10_npu::GetAclDataType(c10_npu::DType::FLOAT8_E8M0)),
        "scale_b must be float8_e8m0fnu type when mat_a/mat_b are Float4_e2m1fn_x2, but got ",
        scale_b.scalar_type(),
        OPS_ERROR(ErrCode::TYPE));
  }

  // Check bias (reference: _scaled_mm_out_cuda)
  if (bias.has_value()) {
    if (is_fp4_input) {
      // MXFP4 only accepts a float32 bias (or None); its size must match the
      // logical N (the packed mat_b last dim is expanded by FP4_IN_INT8 when
      // mat_b is not transposed, matching the output_size logic below).
      bool trans_b = is_transpose_last_two_dims(mat_b);
      int64_t logical_n = trans_b ? mat_b.sizes()[1] : mat_b.sizes()[1] * FP4_IN_INT8;
      TORCH_CHECK(
          bias->scalar_type() == c10::ScalarType::Float,
          "bias must be Float32 when mat_a/mat_b are Float4_e2m1fn_x2, but got ",
          bias->scalar_type(),
          OPS_ERROR(ErrCode::TYPE));
      TORCH_CHECK(
          bias->numel() == logical_n,
          "Bias must be size ",
          logical_n,
          " but got ",
          bias->numel(),
          OPS_ERROR(ErrCode::PARAM));
    } else {
      TORCH_CHECK(
          bias->numel() == mat_b.sizes()[1],
          "Bias must be size ",
          mat_b.sizes()[1],
          " but got ",
          bias->numel(),
          OPS_ERROR(ErrCode::PARAM));
      // Check out_dtype vs bias compatibility
      auto out_dtype_value = out_dtype.value_or(c10::ScalarType::BFloat16);
      TORCH_CHECK(
          out_dtype_value != c10::ScalarType::Float,
          "Bias is not supported when out_dtype is set to Float32",
          OPS_ERROR(ErrCode::TYPE));
      TORCH_CHECK(
          bias->scalar_type() == c10::ScalarType::BFloat16 || bias->scalar_type() == c10::ScalarType::Half,
          "Bias must be BFloat16 or Half, but got ",
          bias->scalar_type(),
          OPS_ERROR(ErrCode::TYPE));
      TORCH_CHECK(
          (out_dtype_value != c10::ScalarType::Float && out_dtype_value != c10::ScalarType::BFloat16) ||
              bias->scalar_type() == c10::ScalarType::BFloat16,
          "Bias must be BFloat16 to compute ",
          out_dtype_value,
          " output, but got ",
          bias->scalar_type(),
          OPS_ERROR(ErrCode::TYPE));
      TORCH_CHECK(
          out_dtype_value != c10::ScalarType::Half || bias->scalar_type() == c10::ScalarType::Half,
          "Bias must be Float16 to compute ",
          out_dtype_value,
          " output, but got ",
          bias->scalar_type(),
          OPS_ERROR(ErrCode::TYPE));
    }
  }

  // Check scale_result: currently only supports null/empty because output float8 is not supported
  TORCH_CHECK(
      !scale_result.has_value() || scale_result == c10::nullopt,
      "scale_result is not supported currently, as output float8 type is not enabled. "
      "scale_result is only utilized when output is float8 type.",
      OPS_ERROR(ErrCode::NOT_SUPPORT));

  // Check out_dtype: currently only supports Float32, BFloat16, and Float16
  if (out_dtype.has_value()) {
    TORCH_CHECK(
        out_dtype.value() == c10::ScalarType::Float || out_dtype.value() == c10::ScalarType::BFloat16 ||
            out_dtype.value() == c10::ScalarType::Half,
        "out_dtype must be Float32, BFloat16, or Float16, but got ",
        out_dtype.value(),
        OPS_ERROR(ErrCode::TYPE));
  }

  // Check sizes
  TORCH_CHECK(mat_a.dim() == 2, "mat_a must be a matrix, please check mat_a dim num.", OPS_ERROR(ErrCode::PARAM));
  TORCH_CHECK(mat_b.dim() == 2, "mat_b must be a matrix, please check mat_b dim num.", OPS_ERROR(ErrCode::PARAM));
  TORCH_CHECK(
      mat_a.sizes()[1] == mat_b.sizes()[0],
      "mat_a and mat_b shapes cannot be multiplied (",
      mat_a.sizes()[0],
      "x",
      mat_b.sizes()[1],
      " and ",
      mat_b.sizes()[0],
      "x",
      mat_b.sizes()[1],
      ")",
      OPS_ERROR(ErrCode::PARAM));

  //////////////blockwise MXFP8 path//////////////
  // _quantize_tensor with SWIZZLE_32_4_4 emits E8M0 block scales; per-token and
  // rowwise fp32 scales keep going through aclnnQuantMatmulV5 below. CANN has
  // no blockwise MX QuantMatmul yet, so reproduce the CUDA MX GEMM semantics:
  // dequantize both operands in fp32 (exact for MXFP8 data: a 3-bit-mantissa
  // fp8 value times a power-of-two scale), saturate to the bf16 finite range
  // and accumulate a bf16 GEMM (the CANN kernel accumulates in fp32, like
  // CUDA). bf16 represents every fp8-derived value exactly, so numerics match
  // the fp32 path; the result is rounded to bf16 (8-bit mantissa) once, which
  // sits ~30 dB below the fp8 quantization noise floor and leaves the >15 dB
  // SNR contract untouched.
  const auto e8m0_scalar_type = npu_preparation::convert_to_scalar_type(
      c10_npu::GetAclDataType(c10_npu::DType::FLOAT8_E8M0));
  const bool scale_a_e8m0 = scale_a.scalar_type() == e8m0_scalar_type;
  const bool scale_b_e8m0 = scale_b.scalar_type() == e8m0_scalar_type;
  TORCH_CHECK(
      scale_a_e8m0 == scale_b_e8m0,
      "Mixing scale types is not supported: scale_a is ",
      scale_a.scalar_type(),
      " and scale_b is ",
      scale_b.scalar_type(),
      OPS_ERROR(ErrCode::TYPE));
  if (scale_a_e8m0) {
    const int64_t m = mat_a.sizes()[0];
    const int64_t k = mat_a.sizes()[1];
    const int64_t n = mat_b.sizes()[1];
    TORCH_CHECK(
        k % MX_BLOCK_SIZE == 0,
        "blockwise _scaled_mm requires the inner dimension to be divisible by ",
        MX_BLOCK_SIZE,
        ", but got ",
        k,
        OPS_ERROR(ErrCode::PARAM));
    // CUDA's blockwise path supports fp16 / bf16 output only, fp16 by default.
    const at::ScalarType blockwise_out = out_dtype.value_or(at::ScalarType::Half);
    TORCH_CHECK(
        blockwise_out == at::ScalarType::Half || blockwise_out == at::ScalarType::BFloat16,
        "blockwise _scaled_mm supports only fp16 or bf16 output, but got ",
        blockwise_out,
        OPS_ERROR(ErrCode::TYPE));
    const int64_t blocks = k / MX_BLOCK_SIZE;
    // scale_a matches the rows of mat_a (M, K); scale_b matches the rows of
    // mat_b.t() (N, K), which is how _quantize_tensor(dim=(0, 1)) packs them.
    at::Tensor compact_a = unswizzle_e8m0_scale_bytes(scale_a, m, blocks);
    at::Tensor compact_b = unswizzle_e8m0_scale_bytes(scale_b, n, blocks);
    // bf16 finite max; saturation only fires on blocks whose values approach
    // the physical fp32/bf16 limit (where CUDA's MX GEMM is equally
    // unspecified) and keeps one extreme block from poisoning the whole GEMM
    // with inf inputs.
    const double kBF16Max = 3.3895313892515355e38;
    at::Tensor dequant_a = at::clamp(
        dequantize_e8m0_blockscaled(mat_a, compact_a), -kBF16Max, kBF16Max)
        .to(at::ScalarType::BFloat16);
    at::Tensor dequant_b = at::clamp(
        dequantize_e8m0_blockscaled(mat_b.t(), compact_b), -kBF16Max, kBF16Max)
        .to(at::ScalarType::BFloat16);
    at::Tensor out_bf16 = at::matmul(dequant_a, dequant_b.t());
    if (bias.has_value()) {
      out_bf16 = out_bf16.to(at::ScalarType::Float) + bias->to(at::ScalarType::Float);
    }
    return out_bf16.to(blockwise_out).contiguous();
  }

  //////////////rowwise transfer//////////////
  at::Tensor processed_scale_a = scale_a;
  at::Tensor processed_scale_b = scale_b;
  if (mat_a.scalar_type() == c10::ScalarType::Float8_e4m3fn && mat_b.scalar_type() == c10::ScalarType::Float8_e4m3fn &&
      scale_a.scalar_type() == c10::ScalarType::Float && scale_b.scalar_type() == c10::ScalarType::Float) {
    if (scale_a.dim() == 2 && scale_a.sizes()[1] == 1 && scale_b.dim() == 2 && scale_b.sizes()[0] == 1) {
      TORCH_CHECK(mat_a.stride(1) == 1, "mat_a must be contiguous in last dim");
      TORCH_CHECK(mat_b.stride(0) == 1, "mat_b must be contiguous in first dim");
      processed_scale_a = scale_a.squeeze(-1).contiguous();
      processed_scale_b = scale_b.squeeze(0);
    }
  }

  //////////////parameters transfer//////////////
  at::Tensor x1 = mat_a;
  at::Tensor x2 = mat_b;
  c10::optional<at::Tensor> pertoken_scale = processed_scale_a;
  at::Tensor scale = processed_scale_b;
  c10::optional<int64_t> scale_dtype = c10::nullopt; // scale_b.scalar_type()

  c10::optional<int64_t> output_dtype = ToIntType(out_dtype);
  c10::optional<at::Tensor> offset = c10::nullopt;
  c10::optional<int64_t> x1_dtype = c10::nullopt;
  c10::optional<int64_t> x2_dtype = c10::nullopt;
  c10::optional<int64_t> pertoken_scale_dtype = c10::nullopt;
  c10::OptionalIntArrayRef group_sizes = c10::nullopt;
  c10::optional<at::Tensor> y_scale = c10::nullopt;

  ///////////////////////////////////////////npu_quant_matmul//////////////////////////////////////
  if (is_nz_format(x2)) {
    static const bool is_quant_matmul_weight_nz_available = check_aclnn_kernel_available("aclnnQuantMatmulWeightNz");
    TORCH_CHECK(
        is_quant_matmul_weight_nz_available,
        "Get aclnnQuantMatmulWeightNz or aclnnQuantMatmulWeightNzGetWorkspaceSize failed, only "
        "aclnnQuantMatmulWeightNz support X2's format is nz, please upgrade CANN.",
        OPS_ERROR(ErrCode::PARAM));
  } else {
    static const bool is_quant_matmul_v5_available = check_aclnn_kernel_available("aclnnQuantMatmulV5");
    TORCH_CHECK(
        is_quant_matmul_v5_available,
        "Get aclnnQuantMatmulV5 or aclnnQuantMatmulV5 failed, only "
        "aclnnQuantMatmulV5 support A8W4, please upgrade CANN.",
        OPS_ERROR(ErrCode::TYPE));
  }
  bool is_a8W4_int = x1.dtype() == at::kChar && x2.dtype() == at::kInt;
  bool is_a8W4_float = x1.dtype() == at::kFloat8_e4m3fn && x2.dtype() == at::kFloat;
  at::IntArrayRef group_size_list = group_sizes.value_or(at::IntArrayRef{});
  int64_t group_size = check_and_get_groups(group_size_list);
  bool is_a4w4 = x1.dtype() == at::kInt && x2.dtype() == at::kInt;
  bool trans_x1 = is_transpose_last_two_dims(x1);
  bool trans_x2 = is_transpose_last_two_dims(x2);
  auto x1_dim_num = x1.dim();
  auto x2_dim_num = x2.dim();
  auto x2_n_dim = (is_a4w4 && !trans_x2) ? x2.size(x2_dim_num - 1) * INT4_NUMS_IN_INT32 : x2.size(x2_dim_num - 1);

#if VERSION_BETWEEN(V2R1, V2R7)
  bool mxfp4_valid = x1_dtype.has_value() && x2_dtype.has_value() &&
      x1_dtype.value() == static_cast<int64_t>(c10_npu::DType::FLOAT4_E2M1) &&
      x2_dtype.value() == static_cast<int64_t>(c10_npu::DType::FLOAT4_E2M1);
#endif
#if VERSION_BETWEEN(V2R8, VERSION_NEWEST)
  bool mxfp4_valid = false;
  if (x1_dtype.has_value()) {
    mxfp4_valid = x1_dtype.value() == static_cast<int64_t>(c10_npu::DType::FLOAT4_E2M1);
  } else {
    mxfp4_valid = x1.scalar_type() == at::ScalarType::Float4_e2m1fn_x2;
  }
  if (x2_dtype.has_value()) {
    mxfp4_valid = mxfp4_valid && x2_dtype.value() == static_cast<int64_t>(c10_npu::DType::FLOAT4_E2M1);
  } else {
    mxfp4_valid = mxfp4_valid && x2.scalar_type() == at::ScalarType::Float4_e2m1fn_x2;
  }
#endif

  c10::SmallVector<int64_t, SIZE> output_size;
  if (is_a8W4_int) {
    output_size = {x1.sizes()[0], x2.sizes()[1] * INT4_NUMS_IN_INT32};
  } else if (is_a8W4_float) {
    if (trans_x2) {
      output_size = {x1.sizes()[0], x2.sizes()[1]};
    } else {
      output_size = {x1.sizes()[0], x2.sizes()[1] * INT4_NUMS_IN_INT32};
    }
  } else {
    std::vector<uint64_t> batch_record;
    uint64_t batch_val = infer_out_batch_shape(x1, x2, batch_record);
    const at::Tensor long_tensor = x1_dim_num > x2_dim_num ? x1 : x2;
    output_size = op_infer::array_to_small_vector(long_tensor.sizes());
    if (mxfp4_valid) {
      TORCH_CHECK(
          x1.dim() >= 2 && x1.dim() <= 6,
          "x1 dim num should be 2 ~ 6, please check x1 dim num. Actual x1 dim = ",
          x1.dim(),
          OPS_ERROR(ErrCode::PARAM));
      TORCH_CHECK(
          x2.dim() >= 2 && x2.dim() <= 6,
          "x2 dim num should be 2 ~ 6, please check x2 dim num. Actual x2 dim = ",
          x2.dim(),
          OPS_ERROR(ErrCode::PARAM));
      int64_t x1_size_last_second = x1.sizes()[x1_dim_num - LAST_SECOND_DIM_INDEX];
      int64_t x2_size_last = x2.sizes()[x2_dim_num - 1];
      int64_t real_m = !trans_x1 ? x1_size_last_second : x1_size_last_second * FP4_IN_INT8;
      int64_t real_n = trans_x2 ? x2_size_last : x2_size_last * FP4_IN_INT8;
      output_size[long_tensor.dim() - LAST_SECOND_DIM_INDEX] = real_m;
      output_size[long_tensor.dim() - 1] = real_n;
    } else {
      output_size[long_tensor.dim() - LAST_SECOND_DIM_INDEX] = x1.size(x1_dim_num - LAST_SECOND_DIM_INDEX);
      output_size[long_tensor.dim() - 1] = x2_n_dim;
    }
    for (int64_t i = 0; i < long_tensor.dim() - LAST_SECOND_DIM_INDEX; i++) {
      output_size[i] = static_cast<int64_t>(batch_record[i]);
    }
  }
  c10::TensorOptions options;
  aclDataType output_acltype = ACL_INT8;
  if (!output_dtype.has_value()) {
    options = x1.options().dtype(at::kChar);
  } else {
    output_acltype = c10_npu::GetAclDataType(output_dtype.value());
    options = x1.options().dtype(npu_preparation::convert_to_scalar_type(output_acltype));
  }
  at::Tensor result = npu_preparation::apply_tensor_without_format(output_size, options);

  const at::Tensor& offset_real = offset.value_or(at::Tensor());
  const at::Tensor& pertoken_scale_real = pertoken_scale.value_or(at::Tensor());
  const at::Tensor& bias_real = bias.value_or(at::Tensor());
  // aclnnQuantMatmul requires a float32 bias, while torch._scaled_mm semantics
  // accept bf16/half bias (validated above). Convert non-fp32 bias to fp32
  // before calling aclnn; the bias participates in fp32 accumulation with no
  // precision loss, and the output is still truncated to out_dtype.
  at::Tensor bias_real_fp32;
  if (bias.has_value() && bias->scalar_type() != c10::ScalarType::Float) {
    bias_real_fp32 = bias->to(c10::ScalarType::Float);
  }
  const at::Tensor& bias_arg = bias_real_fp32.defined() ? bias_real_fp32 : bias_real;
  bool transpose1 = false;
  bool transpose2 = false;

  TensorWrapper x1_wrapper = make_wrapper(x1, x1_dtype);
  TensorWrapper x2_wrapper = make_wrapper(x2, x2_dtype);
  TensorWrapper result_wrapper = make_wrapper(result, output_dtype);
  at::Tensor x1_offset = at::empty({0}, options);
  at::Tensor x2_offset = at::Tensor();
  at::Tensor y_offset = at::empty({0}, options);
  if (is_a8W4_int) { // Only A8W4 int needs y_offset
    y_offset = offset_real;
  } else {
    x2_offset = offset_real;
  }

  bool use_aclnn_v5 =
      x1_dtype.has_value() || (x1.dtype() != at::kInt && x1.dtype() != at::kChar) || is_a8W4_float || is_a8W4_int;

  aclDataType pertoken_scale_dtype_real = pertoken_scale_dtype.has_value()
      ? c10_npu::GetAclDataType(pertoken_scale_dtype.value())
      : (pertoken_scale.has_value() ? c10_npu::GetAclDataType(static_cast<int64_t>(pertoken_scale_real.scalar_type()))
                                    : aclDataType::ACL_INT8);
  const bool is_mx = pertoken_scale_dtype_real == aclDataType::ACL_FLOAT8_E8M0;
  bool need_check_trans = pertoken_scale.has_value() &&
      (is_mx || (pertoken_scale_real.dim() == x1.dim() && scale.dim() == x2.dim())) &&
      pertoken_scale_real.dim() >= 2 && scale.dim() >= 2 &&
      !(is_a8W4_float || is_a8W4_int);
  if (need_check_trans) {
    int64_t dim_x1 = x1.dim() - 2; //  check the last 2 dim
    int64_t dim_x2 = x2.dim() - 2; //  check the last 2 dim
    int64_t dim_x1_scale = 0;
    int64_t dim_x2_scale = 0;
    if (!is_mx) {
      dim_x1_scale = pertoken_scale_real.dim() - 2; // check the last 2 dim in GB/BB
      dim_x2_scale = scale.dim() - 2; // check the last 2 dim in GB/BB
    }
    TORCH_CHECK(
        is_x_scale_same_transpose(x1, pertoken_scale_real, dim_x1, dim_x1_scale, is_mx),
        "Input x1 tensor and pertoken_scale tensor's transpose are not same, please check input.",
        OPS_ERROR(ErrCode::PARAM));
    TORCH_CHECK(
        is_x_scale_same_transpose(x2, scale, dim_x2, dim_x2_scale, is_mx),
        "Input x2 tensor and scale tensor's transpose are not same, please check input.",
        OPS_ERROR(ErrCode::PARAM));
  }

  at::Tensor backend_pertoken_scale = pertoken_scale_real;
  at::Tensor backend_scale = scale;
  if (is_mx) {
    backend_pertoken_scale = op_plugin::utils::normalize_mx_scale_stride(pertoken_scale_real, trans_x1);
    if (!is_nz_format(scale)) {
      backend_scale = op_plugin::utils::normalize_mx_scale_stride(scale, trans_x2);
    }
    // MX pairs contain two 32-element groups; an unused lane at K=32
    // must not make CANN infer a group size of 16 from tensor shapes.
    group_size = static_cast<int64_t>((uint64_t{1} << 32) | (uint64_t{1} << 16) | uint64_t{32});
  }
  TensorWrapper x1_scale_wrapper = make_wrapper(backend_pertoken_scale, pertoken_scale_dtype);
  TensorWrapper x2_scale_wrapper = make_wrapper(backend_scale, scale_dtype);

  bool use_trans_quant_param = scale.dtype() == at::kFloat && !pertoken_scale.has_value() &&
      (output_acltype != ACL_BF16 || use_aclnn_v5) && output_acltype != ACL_INT32;
  if (use_trans_quant_param) {
    const at::Tensor quant_param = op_api::npu_trans_quant_param(scale, offset);
    if (is_nz_format(x2)) {
      EXEC_NPU_CMD(
          aclnnQuantMatmulWeightNz,
          x1_wrapper,
          x2_wrapper,
          pertoken_scale_real,
          quant_param,
          y_scale,
          x1_offset,
          x2_offset,
          y_offset,
          bias_arg,
          transpose1,
          transpose2,
          group_size,
          result_wrapper);
    } else {
      EXEC_NPU_CMD(
          aclnnQuantMatmulV5,
          x1_wrapper,
          x2_wrapper,
          pertoken_scale_real,
          quant_param,
          y_scale,
          x1_offset,
          x2_offset,
          y_offset,
          bias_arg,
          transpose1,
          transpose2,
          group_size,
          result_wrapper);
    }
  } else {
    if (!is_a4w4 && is_nz_format(x2)) {
      EXEC_NPU_CMD(
          aclnnQuantMatmulWeightNz,
          x1_wrapper,
          x2_wrapper,
          x1_scale_wrapper,
          x2_scale_wrapper,
          y_scale,
          x1_offset,
          x2_offset,
          y_offset,
          bias_arg,
          transpose1,
          transpose2,
          group_size,
          result_wrapper);
    } else {
      EXEC_NPU_CMD(
          aclnnQuantMatmulV5,
          x1_wrapper,
          x2_wrapper,
          x1_scale_wrapper,
          x2_scale_wrapper,
          y_scale,
          x1_offset,
          x2_offset,
          y_offset,
          bias_arg,
          transpose1,
          transpose2,
          group_size,
          result_wrapper);
    }
  }

  return result;
}

} // namespace op_api
