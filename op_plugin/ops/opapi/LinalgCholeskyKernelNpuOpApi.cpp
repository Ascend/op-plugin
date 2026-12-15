// Copyright (c) 2023 Huawei Technologies Co., Ltd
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
#include <ATen/native/Resize.h>

#include "op_plugin/AclOpsInterface.h"
#include "op_plugin/OpApiInterface.h"
#include "op_plugin/utils/op_api_common.h"

namespace op_api {
using npu_preparation = at_npu::native::OpPreparation;

const int DIM_2D = 2;

// Strides of a C-contiguous batch of F-contiguous matrices, exactly as
// at::native::batched_matrix_contiguous_strides(shape, /*f_contig=*/true)
// declares them: multipliers use max(size, 1), so a zero-size dim keeps
// stride 1 instead of collapsing it to 0 the way c10::contiguous_strides
// (or the transpose of a contiguous buffer) would.
static c10::DimVector declared_factor_strides(c10::IntArrayRef sizes)
{
    c10::DimVector strides(sizes.size());
    int64_t multiplier = 1;
    for (int64_t dim = static_cast<int64_t>(sizes.size()) - 1; dim >= 0; dim--) {
        strides[dim] = multiplier;
        multiplier *= std::max(sizes[dim], static_cast<int64_t>(1));
    }
    strides[sizes.size() - 1] = std::max(sizes[sizes.size() - DIM_2D], static_cast<int64_t>(1));
    strides[sizes.size() - DIM_2D] = 1;
    return strides;
}

at::Tensor& linalg_cholesky_out(const at::Tensor& self, bool upper, at::Tensor& out)
{
    static const bool is_linalg_cholesky_available = check_aclnn_kernel_available("aclnnLinalgCholesky");
    if (!is_linalg_cholesky_available) {
        auto info = at::empty({0}, self.options().dtype(at::kInt));
        at::linalg_cholesky_ex_out(out, info, self, upper, false);
        at::_linalg_check_errors(info, "linalg.cholesky", self.dim() == DIM_2D);
        return out;
    }
    auto output_size = self.sizes();
    auto output_dtype = self.scalar_type();
    // Validate before touching ``out``: the resize_output + as_strided_ below mutate the
    // caller's tensor in place, so any check that can throw has to run first. The dim
    // and square checks mirror upstream squareCheckInputs("linalg.cholesky"), which
    // TORCH_META_FUNC(linalg_cholesky_ex) also runs before any out resize. Passing
    // ``out.sizes()`` as the expected size keeps check_tensor's size branch a no-op here
    // (it would resize), leaving the overlap, device and dtype checks, which is exactly
    // what must precede the mutation. The full check_tensor against output_size still
    // runs after the layout is applied.
    TORCH_CHECK(self.dim() >= DIM_2D,
                "linalg.cholesky: The input tensor must have at least 2 dimensions.",
                OPS_ERROR(ErrCode::PARAM));
    TORCH_CHECK(self.size(-2) == self.size(-1),
                "linalg.cholesky: A must be batches of square matrices, but they are ",
                self.size(-2), " by ", self.size(-1), " matrices.",
                OPS_ERROR(ErrCode::PARAM));
    npu_preparation::check_tensor({self}, out, output_dtype, out.sizes());
    if (!out.sizes().equals(output_size)) {
        // Same contract as the structured out wrapper of linalg_cholesky_ex: an
        // out tensor that has to be resized takes the declared layout (a
        // C-contiguous batch of F-contiguous matrices); one that already has the
        // right shape keeps the caller's strides.
        at::native::resize_output(out, output_size);
        out.as_strided_(output_size, declared_factor_strides(output_size));
    }
    npu_preparation::check_tensor({self}, out, output_dtype, output_size);
    EXEC_NPU_CMD(aclnnLinalgCholesky, self, upper, out);
    return out;
}

at::Tensor linalg_cholesky(const at::Tensor& self, bool upper)
{
    static const bool is_linalg_cholesky_available = check_aclnn_kernel_available("aclnnLinalgCholesky");
    if (!is_linalg_cholesky_available) {
        auto [out, info] = at::linalg_cholesky_ex(self, upper, false);
        at::_linalg_check_errors(info, "linalg.cholesky", self.dim() == DIM_2D);
        return out;
    }
    auto output_size = self.sizes();
    auto output_dtype = self.scalar_type();
    // ATen declares the Cholesky factor as a C-contiguous batch of F-contiguous
    // matrices, device independently: TORCH_META_FUNC(linalg_cholesky_ex) in
    // aten/src/ATen/native/BatchLinearAlgebra.cpp sets the L strides with
    // batched_matrix_contiguous_strides(A_shape, /*f_contig=*/true), and
    // linalg_cholesky is composite over linalg_cholesky_ex upstream. Allocate a
    // transposed-contiguous buffer and return its transposed view so this native
    // override keeps the same declared layout instead of a row-major factor.
    // Same idiom as Vh in LinalgSvdKernelNpuOpApi.cpp.
    TORCH_CHECK(self.dim() >= DIM_2D,
                "linalg.cholesky: The input tensor must have at least 2 dimensions.",
                OPS_ERROR(ErrCode::PARAM));
    TORCH_CHECK(self.size(-2) == self.size(-1),
                "linalg.cholesky: A must be batches of square matrices, but they are ",
                self.size(-2), " by ", self.size(-1), " matrices.",
                OPS_ERROR(ErrCode::PARAM));
    auto buffer_size = output_size.vec();
    const auto rows = buffer_size[buffer_size.size() - DIM_2D];
    buffer_size[buffer_size.size() - DIM_2D] = buffer_size[buffer_size.size() - 1];
    buffer_size[buffer_size.size() - 1] = rows;
    at::Tensor out =
        npu_preparation::apply_tensor_without_format(buffer_size, self.options().dtype(output_dtype))
            .transpose(-2, -1);
    // For non-degenerate shapes the transposed buffer already carries the declared
    // F-contiguous strides; the re-stride only matters when a zero-size dim collapses
    // a batch stride to 0, which the ATen declaration keeps at max(1, size).
    out.as_strided_(output_size, declared_factor_strides(output_size));
    EXEC_NPU_CMD(aclnnLinalgCholesky, self, upper, out);
    return out;
}
}
