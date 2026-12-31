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

#include <limits>
#include <tuple>
#include <vector>

#include "op_plugin/OpApiInterface.h"
#include "op_plugin/utils/op_api_common.h"

#if VERSION_BETWEEN(V2R2, VERSION_NEWEST)
#include <ATen/native/quantized/AffineQuantizer.h>
#endif

namespace op_api {
using npu_preparation = at_npu::native::OpPreparation;

#if VERSION_BETWEEN(V2R2, VERSION_NEWEST)
at::Tensor dequantize(const at::Tensor& self)
{
    return at::native::dequantize_quantized(self);
}
#endif

#if VERSION_BETWEEN(V2R16, VERSION_NEWEST)
namespace {
constexpr int64_t QUANT_BLOCK_SIZE = 32;                 // ScalingType::BlockWise1x32
constexpr int64_t MXFP8_SCALING_TYPE = 3;                // ScalingType::BlockWise1x32
constexpr int64_t MXFP8_SCALING_ALGORITHM = 0;           // ScalingAlgorithm::MXFP_E8M0_RU
// torch's MXFP_E8M0_RU is OCP's round-up block scale (amax / 448), which maps
// to aclnnDynamicMxQuant's scale_alg=1 (scenario 2); its default scale_alg=0
// (scenario 1) uses a floor(log2) - emax semantic that disagrees with the
// contract this op implements.
constexpr int64_t CANN_SCALE_ALG_E8M0_RU = 1;
constexpr int64_t SWIZZLE_NO_SWIZZLE = 0;                // SwizzleType::NO_SWIZZLE
constexpr int64_t SWIZZLE_32_4_4 = 1;                    // SwizzleType::SWIZZLE_32_4_4
constexpr int64_t SWIZZLE_TILE_ROWS = 128;               // rows per SWIZZLE_32_4_4 tile
constexpr int64_t SWIZZLE_TILE_COLS = 4;                 // blocks per SWIZZLE_32_4_4 tile
constexpr int64_t SWIZZLE_TILE_BYTES = 512;              // 128 rows x 4 blocks x 1 byte

int64_t wrap_dim(int64_t axis, int64_t ndim)
{
    return ((axis % ndim) + ndim) % ndim;
}

// Bytes of the packed d-block layout for one matrix: torch documents
// L = 512 * ceil(M / 128) * ceil(K / 128) with M the row size and K the
// quantized size.
int64_t swizzled_scale_bytes(int64_t row_size, int64_t blocks)
{
    const int64_t row_tiles = (row_size + SWIZZLE_TILE_ROWS - 1) / SWIZZLE_TILE_ROWS;
    const int64_t col_tiles = (blocks + SWIZZLE_TILE_COLS - 1) / SWIZZLE_TILE_COLS;
    return row_tiles * col_tiles * SWIZZLE_TILE_BYTES;
}

// Packs compact per-matrix scales (rows x blocks) into the torch
// SWIZZLE_32_4_4 d-block layout, mirroring
// torch.testing._internal.common_quantized.to_blocked. Inside a 512-byte tile a
// byte lives at (row % 32) * 16 + ((row / 32) % 4) * 4 + block. Every move stays on
// uint8 so the float8_e8m0fnu view is never copied (contiguous copies of that
// dtype fault in aicpu).
at::Tensor pack_swizzled_scale_bytes(const at::Tensor& scale2d, int64_t batch,
                                     int64_t row_size, int64_t blocks)
{
    const int64_t row_tiles = (row_size + SWIZZLE_TILE_ROWS - 1) / SWIZZLE_TILE_ROWS;
    const int64_t col_tiles = (blocks + SWIZZLE_TILE_COLS - 1) / SWIZZLE_TILE_COLS;
    const int64_t tiles = row_tiles * col_tiles;
    at::Tensor source = scale2d.view(at::ScalarType::Byte)
                            .reshape({batch, row_size, blocks});
    // Zero padding is part of the layout: skipped rows/blocks read as zero.
    at::Tensor padded = at::zeros(
        {batch, row_tiles * SWIZZLE_TILE_ROWS, col_tiles * SWIZZLE_TILE_COLS},
        source.options());
    padded.narrow(1, 0, row_size).narrow(2, 0, blocks).copy_(source);
    return padded.view({batch, row_tiles, SWIZZLE_TILE_ROWS, col_tiles, SWIZZLE_TILE_COLS})
        .permute({0, 1, 3, 2, 4})
        .reshape({batch * tiles, SWIZZLE_TILE_COLS, 32, SWIZZLE_TILE_COLS})
        .transpose(1, 2)
        .reshape({batch, tiles * SWIZZLE_TILE_BYTES});
}

// Canonical (*batch, row, quant) layout shared by the 1x32 and 32x32 paths.
struct CanonicalLayout {
    at::Tensor x2d;                    // (*batch, row, quant) reshaped to 2D
    std::vector<int64_t> x_sizes;       // canonical (*batch, row, quant) sizes
    std::vector<int64_t> inverse_perm; // undo the forward permutation
    std::vector<int64_t> batch_sizes;  // sizes of the batch axes (in original order)
    int64_t batch = 0;                  // product of batch sizes
    int64_t row_size = 0;
    int64_t quant_size = 0;
    int64_t blocks = 0;                // quant_size / QUANT_BLOCK_SIZE
};

CanonicalLayout canonicalize(const at::Tensor& input, int64_t row_axis, int64_t quant_axis)
{
    CanonicalLayout layout;
    const int64_t ndim = input.dim();
    layout.row_size = input.size(row_axis);
    layout.quant_size = input.size(quant_axis);
    layout.blocks = layout.quant_size / QUANT_BLOCK_SIZE;

    std::vector<int64_t> x_perm;
    for (int64_t axis = 0; axis < ndim; ++axis) {
        if (axis != row_axis && axis != quant_axis) {
            x_perm.push_back(axis);
            layout.batch_sizes.push_back(input.size(axis));
        }
    }
    x_perm.push_back(row_axis);
    x_perm.push_back(quant_axis);

    layout.inverse_perm.resize(ndim);
    for (int64_t position = 0; position < ndim; ++position) {
        layout.inverse_perm[x_perm[position]] = position;
    }
    layout.batch = 1;
    for (auto size : layout.batch_sizes) {
        layout.batch *= size;
    }

    at::Tensor x = input.permute(x_perm).contiguous();
    layout.x_sizes.assign(x.sizes().begin(), x.sizes().end());
    const int64_t rows = layout.batch * layout.row_size;
    layout.x2d = x.reshape({rows, layout.quant_size});
    return layout;
}

// Packs (rows, blocks) scale bytes into the final e8m0fnu output (swizzled or compact).
at::Tensor finalize_scale(at::Tensor scale2d, const CanonicalLayout& layout, bool swizzled)
{
    std::vector<int64_t> scale_sizes(layout.batch_sizes.begin(), layout.batch_sizes.end());
    if (swizzled) {
        at::Tensor packed = pack_swizzled_scale_bytes(scale2d, layout.batch, layout.row_size, layout.blocks);
        scale_sizes.push_back(1);
        scale_sizes.push_back(packed.size(1));
        scale2d = packed.reshape(at::IntArrayRef(scale_sizes));
    } else {
        scale_sizes.push_back(layout.row_size);
        scale_sizes.push_back(layout.blocks);
        scale2d = scale2d.view(at::ScalarType::Byte).reshape(at::IntArrayRef(scale_sizes));
    }
    return scale2d.permute(layout.inverse_perm).contiguous().view(at::ScalarType::Float8_e8m0fnu);
}

// One aclnnDynamicMxQuant pass along quant_axis; swizzled selects packed scale storage.
::std::vector<at::Tensor> quantize_mxfp8_axis(const at::Tensor& input, int64_t row_axis,
                                             int64_t quant_axis, bool swizzled)
{
    // aclnn requires the quant axis to be first/last; a 3D input with size 32
    // on the last axis triggers an aicpu exception, so we flatten to 2D first.
    CanonicalLayout layout = canonicalize(input, row_axis, quant_axis);
    const int64_t rows = layout.batch * layout.row_size;

    at::Tensor y;
    at::Tensor mxscale;
    std::tie(y, mxscale) = npu_dynamic_mx_quant(
        layout.x2d,
        1,
        "rint",
        static_cast<int64_t>(c10_npu::DType::FLOAT8_E4M3FN),
        QUANT_BLOCK_SIZE,
        CANN_SCALE_ALG_E8M0_RU,
        0.0,
        0.0);

    // aclnn returns (rows, ceil(blocks/2), 2); merge the trailing dims and drop padding.
    std::vector<int64_t> merged_sizes{rows, mxscale.size(1) * mxscale.size(2)};
    at::Tensor scale2d = mxscale.reshape(at::IntArrayRef(merged_sizes))
                             .narrow(1, 0, layout.blocks);

    // torch/OCP: a NaN/Inf block gets scale NaN (code 255) and all-NaN qdata
    // (e4m3fn 0x7F). aclnn emits zero for those blocks, so patch them here.
    at::Tensor nan_mask = scale2d.view(at::ScalarType::Char)
                              .eq(static_cast<int8_t>(-1))
                              .repeat_interleave(QUANT_BLOCK_SIZE, 1);
    y.view(at::ScalarType::Char).masked_fill_(nan_mask, static_cast<int8_t>(0x7F));

    at::Tensor qdata = y.reshape(at::IntArrayRef(layout.x_sizes))
                           .permute(layout.inverse_perm)
                           .contiguous();
    at::Tensor scale = finalize_scale(scale2d, layout, swizzled);
    return {qdata, scale};
}

// E8M0 round-up code per amax; bit-for-bit with torch's _f32_to_e8m0_rceil.
at::Tensor e8m0_round_up_code(const at::Tensor& amax)
{
    at::Tensor descale = amax * (1.0 / 448.0);
    at::Tensor bits = descale.view(at::ScalarType::Int);
    at::Tensor biased = bits.bitwise_right_shift(23).bitwise_and(0xFF);
    at::Tensor mantissa = bits.bitwise_and(0x7FFFFF);
    at::Tensor needs_round_up = at::where(
        biased.eq(0), mantissa.gt(0x400000), mantissa.ne(0));
    at::Tensor code = biased + needs_round_up.to(at::ScalarType::Int);
    return at::where(at::isfinite(descale), code,
                     at::scalar_tensor(255, at::ScalarType::Int));
}

// Reshapes canonical input so each 32x32 block is one contiguous row for amax.
at::Tensor reshape_to_32x32_blocks(const CanonicalLayout& layout, const at::Tensor& x)
{
    const int64_t row_blocks = layout.row_size / QUANT_BLOCK_SIZE;
    return x.reshape({layout.batch, row_blocks, QUANT_BLOCK_SIZE, layout.blocks, QUANT_BLOCK_SIZE})
        .transpose(-3, -2)
        .contiguous()
        .reshape({layout.batch, row_blocks, layout.blocks, QUANT_BLOCK_SIZE * QUANT_BLOCK_SIZE})
        .to(at::ScalarType::Float);
}

// Square 32x32 block scaling: one E8M0 scale per block, same d-block packing as 1x32.
::std::vector<at::Tensor> quantize_mxfp8_axis_square(const at::Tensor& input,
                                                     int64_t row_axis, int64_t quant_axis)
{
    CanonicalLayout layout = canonicalize(input, row_axis, quant_axis);
    const int64_t batch_rows = layout.batch * layout.row_size;

    at::Tensor x = layout.x2d.reshape(at::IntArrayRef(layout.x_sizes));
    at::Tensor block_rows = reshape_to_32x32_blocks(layout, x);
    at::Tensor amax = block_rows.abs().amax({-1}, true);

    // E8M0 round-up scale per block; code 255 marks a NaN/Inf block.
    at::Tensor code = e8m0_round_up_code(amax);
    // 1 / 2^(code - 127); code 255 is the NaN scale.
    at::Tensor reciprocal = at::exp2(127.0 - code.to(at::ScalarType::Float));
    reciprocal = at::where(code.eq(255),
                           at::scalar_tensor(std::numeric_limits<float>::quiet_NaN(),
                                             at::ScalarType::Float),
                           reciprocal);
    at::Tensor qdata_blocks =
        (block_rows * reciprocal).to(at::ScalarType::Float8_e4m3fn);
    // torch/OCP: a NaN/Inf block gets all-NaN qdata (e4m3fn 0x7F).
    at::Tensor nan_mask = code.to(at::ScalarType::Char)
                              .eq(static_cast<int8_t>(-1))
                              .repeat_interleave(QUANT_BLOCK_SIZE * QUANT_BLOCK_SIZE, -1);
    qdata_blocks.view(at::ScalarType::Char).masked_fill_(
        nan_mask, static_cast<int8_t>(0x7F));

    const int64_t row_blocks = layout.row_size / QUANT_BLOCK_SIZE;
    at::Tensor qdata3d =
        qdata_blocks.reshape({layout.batch, row_blocks, layout.blocks, QUANT_BLOCK_SIZE, QUANT_BLOCK_SIZE})
            .transpose(-3, -2)
            .contiguous()
            .reshape({batch_rows, layout.quant_size});
    at::Tensor qdata = qdata3d.reshape(at::IntArrayRef(layout.x_sizes))
                           .permute(layout.inverse_perm)
                           .contiguous();

    // Square scales repeat 32 times per row block, then reuse the 1x32 d-block
    // packing via finalize_scale (swizzled=true).
    at::Tensor square_scales = code.to(at::ScalarType::Byte)
                                   .squeeze(-1)
                                   .repeat_interleave(QUANT_BLOCK_SIZE, 1)
                                   .reshape({batch_rows, layout.blocks});
    at::Tensor scale = finalize_scale(square_scales, layout, true);
    return {qdata, scale};
}
} // namespace

// Common input validation for both _quantize_tensor and _quantize_tensor_dual.
// Semantic checks (swizzle, compact-square) run before divisibility checks,
// matching torch's _validate_mxfp8_inputs -> _validate_blockscaled_tma_input.
std::pair<int64_t, int64_t> validate_mxfp8_inputs(
    const at::Tensor& input, at::IntArrayRef dim, int64_t scaling_type,
    at::ScalarType qdata_dtype, int64_t scaling_algorithm,
    int64_t swizzle_type, bool scaling_type_use_square_block_size, bool dual)
{
    TORCH_CHECK(input.scalar_type() == at::kHalf || input.scalar_type() == at::kBFloat16 ||
                    input.scalar_type() == at::kFloat,
                "quantize_tensor supports only fp16, bf16, and fp32 input",
                OPS_ERROR(ErrCode::TYPE));
    TORCH_CHECK(qdata_dtype == at::ScalarType::Float8_e4m3fn &&
                    scaling_algorithm == MXFP8_SCALING_ALGORITHM &&
                    scaling_type == MXFP8_SCALING_TYPE,
                "unsupported quantization format", OPS_ERROR(ErrCode::VALUE));
    const int64_t ndim = input.dim();
    TORCH_CHECK(ndim >= 2 && dim.size() == 2 && dim[0] >= -ndim && dim[0] < ndim &&
                    dim[1] >= -ndim && dim[1] < ndim,
                "unsupported quantization dim: ", dim, " for ", ndim, "D input",
                OPS_ERROR(ErrCode::PARAM));
    const int64_t row_axis = wrap_dim(dim[0], ndim);
    const int64_t quant_axis = wrap_dim(dim[1], ndim);
    TORCH_CHECK(row_axis != quant_axis, "expected two distinct quantization axes, got ", dim,
                OPS_ERROR(ErrCode::PARAM));

    // Semantic checks (before divisibility, matching upstream order).
    if (dual) {
        TORCH_CHECK(swizzle_type == SWIZZLE_32_4_4,
                    "dual mxfp8 quantization currently requires SWIZZLE_32_4_4",
                    OPS_ERROR(ErrCode::VALUE));
        TORCH_CHECK(!scaling_type_use_square_block_size,
                    "dual mxfp8 quantization does not yet support 32x32 MXFP8 scaling",
                    OPS_ERROR(ErrCode::VALUE));
    } else {
        TORCH_CHECK(swizzle_type == SWIZZLE_NO_SWIZZLE || swizzle_type == SWIZZLE_32_4_4,
                    "unsupported swizzle type", OPS_ERROR(ErrCode::VALUE));
        TORCH_CHECK(swizzle_type != SWIZZLE_NO_SWIZZLE || !scaling_type_use_square_block_size,
                    "compact scales do not support square scaling", OPS_ERROR(ErrCode::VALUE));
    }

    // Divisibility checks. Upstream dual uses sorted axes (min = row, max = quant);
    // single uses caller order (dim[0] = row, dim[1] = quant). Only square and
    // dual require the row axis to be divisible; single does not.
    const int64_t div_row = dual ? (row_axis < quant_axis ? row_axis : quant_axis) : row_axis;
    const int64_t div_quant = dual ? (row_axis < quant_axis ? quant_axis : row_axis) : quant_axis;
    const int64_t row_size = input.size(div_row);
    const int64_t quant_size = input.size(div_quant);
    if (scaling_type_use_square_block_size) {
        TORCH_CHECK(row_size % QUANT_BLOCK_SIZE == 0,
                    "32x32 scaling requires input axis ", div_row, " to be divisible by ",
                    QUANT_BLOCK_SIZE, "; got size ", row_size, OPS_ERROR(ErrCode::PARAM));
    }
    if (dual) {
        TORCH_CHECK(row_size % QUANT_BLOCK_SIZE == 0,
                    "quantized axis ", div_row, " must be divisible by ", QUANT_BLOCK_SIZE,
                    "; got size ", row_size, OPS_ERROR(ErrCode::PARAM));
    }
    TORCH_CHECK(quant_size % QUANT_BLOCK_SIZE == 0,
                "quantized axis ", div_quant, " must be divisible by ", QUANT_BLOCK_SIZE,
                "; got size ", quant_size, OPS_ERROR(ErrCode::PARAM));
    return {row_axis, quant_axis};
}

::std::vector<at::Tensor> _quantize_tensor(
    const at::Tensor& input,
    at::IntArrayRef dim,
    int64_t scaling_type,
    at::ScalarType qdata_dtype,
    int64_t scaling_algorithm,
    int64_t swizzle_type,
    bool scaling_type_use_square_block_size)
{
    auto [row_axis, quant_axis] = validate_mxfp8_inputs(
        input, dim, scaling_type, qdata_dtype, scaling_algorithm,
        swizzle_type, scaling_type_use_square_block_size, false);

    const int64_t row_size = input.size(row_axis);
    const int64_t quant_size = input.size(quant_axis);
    const int64_t blocks = quant_size / QUANT_BLOCK_SIZE;
    const bool swizzled = swizzle_type == SWIZZLE_32_4_4;

    // Empty input: only shapes are produced (swizzled scale uses packed byte count L).
    std::vector<int64_t> scale_shape(input.sizes().begin(), input.sizes().end());
    if (swizzled) {
        scale_shape[row_axis] = 1;
        scale_shape[quant_axis] = swizzled_scale_bytes(row_size, blocks);
    } else {
        scale_shape[quant_axis] = blocks;
    }
    if (input.numel() == 0) {
        at::Tensor empty_qdata = npu_preparation::apply_tensor_without_format(
            input.sizes(), input.options().dtype(at::ScalarType::Float8_e4m3fn));
        at::Tensor empty_scale = npu_preparation::apply_tensor_without_format(
            scale_shape, input.options().dtype(at::ScalarType::Float8_e8m0fnu));
        return {empty_qdata, empty_scale};
    }

    if (scaling_type_use_square_block_size) {
        return quantize_mxfp8_axis_square(input, row_axis, quant_axis);
    }
    return quantize_mxfp8_axis(input, row_axis, quant_axis, swizzled);
}

::std::vector<at::Tensor> _quantize_tensor_dual(
    const at::Tensor& input,
    at::IntArrayRef dim,
    int64_t scaling_type,
    at::ScalarType qdata_dtype,
    int64_t scaling_algorithm,
    int64_t swizzle_type,
    bool scaling_type_use_square_block_size)
{
    auto [row_axis, quant_axis] = validate_mxfp8_inputs(
        input, dim, scaling_type, qdata_dtype, scaling_algorithm,
        swizzle_type, scaling_type_use_square_block_size, true);

    const int64_t row_size = input.size(row_axis);
    const int64_t quant_size = input.size(quant_axis);
    if (input.numel() == 0) {
        std::vector<int64_t> qdata_shape(input.sizes().begin(), input.sizes().end());
        std::vector<int64_t> scale_k_shape = qdata_shape;
        scale_k_shape[row_axis] = 1;
        scale_k_shape[quant_axis] = swizzled_scale_bytes(row_size, quant_size / QUANT_BLOCK_SIZE);
        std::vector<int64_t> scale_m_shape = qdata_shape;
        scale_m_shape[quant_axis] = 1;
        scale_m_shape[row_axis] = swizzled_scale_bytes(quant_size, row_size / QUANT_BLOCK_SIZE);
        at::Tensor empty_qdata = npu_preparation::apply_tensor_without_format(
            qdata_shape, input.options().dtype(at::ScalarType::Float8_e4m3fn));
        at::Tensor empty_scale_k = npu_preparation::apply_tensor_without_format(
            scale_k_shape, input.options().dtype(at::ScalarType::Float8_e8m0fnu));
        at::Tensor empty_qdata_m = npu_preparation::apply_tensor_without_format(
            qdata_shape, input.options().dtype(at::ScalarType::Float8_e4m3fn));
        at::Tensor empty_scale_m = npu_preparation::apply_tensor_without_format(
            scale_m_shape, input.options().dtype(at::ScalarType::Float8_e8m0fnu));
        return {empty_qdata, empty_scale_k, empty_qdata_m, empty_scale_m};
    }

    // torch's dual output order is (qdata_k, scale_k, qdata_m, scale_m), with k
    // quantized along dim[1] and m along dim[0]. CANN's dual-axis op returns an
    // mxscale2 shape that disagrees with the scale_m layout torch expects
    // (transposed), so the shared single-axis path is invoked twice instead.
    auto k = quantize_mxfp8_axis(input, row_axis, quant_axis, true);
    auto m = quantize_mxfp8_axis(input, quant_axis, row_axis, true);
    return {k[0], k[1], m[0], m[1]};
}
#endif

} // namespace op_api
