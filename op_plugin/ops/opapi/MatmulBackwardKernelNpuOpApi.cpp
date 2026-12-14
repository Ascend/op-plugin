// Copyright (c) 2023 Huawei Technologies Co., Ltd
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

#include "op_plugin/OpApiInterface.h"
#include "op_plugin/AclOpsInterface.h"
#include "op_plugin/utils/op_api_common.h"
#include "op_plugin/utils/KernelNpuOutputSize.h"
#include "op_plugin/utils/OpUtils.h"

namespace op_api {
using npu_preparation = at_npu::native::OpPreparation;

const int8_t ALLOW_FP32_DOWN_PRECISION = 1;
const int8_t KEEP_DTYPE = 0;

static inline void matmul_implement_npu(at::Tensor& out, const at::Tensor& self, const at::Tensor& mat2) {
  // allow dicrease precision
  int8_t cube_math_type = op_plugin::utils::get_cube_math_type_by_matmul(self, mat2);
  EXEC_NPU_CMD(aclnnMatmul, self, mat2, out, cube_math_type);
  FLOP_COUNT(FlopCounter::mm_flop, self, mat2);
  return;
}

static c10::SmallVector<int64_t, op_infer::SIZE> get_output_size(const at::Tensor& tensor1, const at::Tensor& tensor2) {
  c10::SmallVector<int64_t, op_infer::SIZE> output_size;
  auto dim_tensor1 = tensor1.dim();
  auto dim_tensor2 = tensor2.dim();

  TORCH_CHECK(
      dim_tensor1 > 0 && dim_tensor2 > 0,
      "matmul got error dimentions: ",
      "(",
      dim_tensor1,
      ", ",
      dim_tensor2,
      ")",
      OPS_ERROR(ErrCode::PARAM));

  if (dim_tensor1 == 1 && dim_tensor2 == 1) {
    output_size = {};
  } else if (dim_tensor1 == 2 && dim_tensor2 == 1) {
    output_size = {tensor1.size(0)};
  } else if (dim_tensor1 == 1 && dim_tensor2 == 2) {
    output_size = {tensor2.size(1)};
  } else if (dim_tensor1 == 2 && dim_tensor2 == 2) {
    output_size = {tensor1.size(0), tensor2.size(1)};
  } else if (dim_tensor1 >= 3 && (dim_tensor2 == 1 || dim_tensor2 == 2)) {
    // t1:(N, n, m) * t2:(m, p)
    auto size1 = tensor1.sizes();
    auto tmp = c10::SmallVector<int64_t, op_infer::SIZE>{tensor2.size(0), 1};
    auto size2 = dim_tensor2 == 1 ? tmp : tensor2.sizes();
    output_size.insert(output_size.end(), size1.begin(), size1.end() - 1);
    if (dim_tensor2 > 1) {
      output_size.push_back(size2[dim_tensor2 - 1]);
    }
  } else if ((dim_tensor1 == 1 || dim_tensor1 == 2) && dim_tensor2 >= 3) {
    auto tmp = c10::SmallVector<int64_t, op_infer::SIZE>{1, tensor1.size(0)};
    auto size1 = dim_tensor1 == 1 ? tmp : tensor1.sizes();
    auto size2 = tensor2.sizes();
    output_size.insert(output_size.end(), size2.begin(), size2.end() - 2);
    if (dim_tensor1 > 1) {
      output_size.push_back(size1[0]);
    }
    output_size.push_back(size2[dim_tensor2 - 1]);
  } else if (dim_tensor1 >= 3 && dim_tensor2 >= 3) {
    // t1:(b1, n, m1) * t2:(x2, m2, p)
    int64_t n = tensor1.size(-2);
    at::IntArrayRef batch_tensor1(tensor1.sizes().data(), dim_tensor1 - 2);
    int64_t p = tensor2.size(-1);
    at::IntArrayRef batch_tensor2(tensor2.sizes().data(), dim_tensor2 - 2);
    std::vector<int64_t> expand_batch_portion = at::infer_size(batch_tensor1, batch_tensor2);
    c10::SmallVector<int64_t, op_infer::SIZE> output_expand_size(expand_batch_portion);
    output_expand_size.insert(output_expand_size.end(), {n, p});
    output_size = output_expand_size;
  } else {
    TORCH_CHECK(false, "matmul got error sizes: ", "(", dim_tensor1, ", ", dim_tensor2, ")", OPS_ERROR(ErrCode::PARAM));
  }

  return output_size;
}

at::Tensor matmul_mat1_backward(const at::Tensor self, const at::Tensor other, const at::Tensor grad_output) {
  at::Tensor mat1 = self;
  at::Tensor mat2 = other;
  at::Tensor grad = grad_output;

  // strip mat: (1, 1, m, n)-> (m, n)
  while (mat1.dim() > 2 && mat1.size(0) == 1) {
    mat1 = mat1.squeeze(0);
  }
  // unsqueese: (5)*(5)^ -> (1*5)*(1,5)^
  if (mat2.dim() == 1) {
    mat2 = mat2.unsqueeze(-1);
    grad = grad.unsqueeze(-1);
  }
  if (mat1.dim() == 1) {
    mat1 = mat1.unsqueeze(0);
    grad = grad.unsqueeze(-2);
  }
  at::Tensor output;
  if (mat1.dim() == 2 && mat2.dim() > 2) { // mm
    output = at_npu::native::OpPreparation::apply_tensor_without_format(mat1.sizes(), grad.options());
    mat2 = mat2.transpose(-2, -1);
    mat2 = mat2.reshape({-1, mat2.size(-1)});

    int64_t dim = grad.dim(); // dim for length of grad dimention
    c10::SmallVector<int64_t, op_infer::SIZE> permute_order;
    permute_order.reserve(dim);
    permute_order.push_back(dim - 2); // 2 for matmul specific dimension
    for (int64_t i = 0; i < dim - 2; ++i) { // 2 for matmul specific dimension
      permute_order.push_back(i);
    }
    permute_order.push_back(dim - 1);
    grad = grad.permute(permute_order).contiguous().reshape({grad.size(-2), -1}); // 2 for matmul specific dimension
    matmul_implement_npu(output, grad, mat2);
    output = output.reshape(self.sizes());
  } else { // bmm
    mat2 = mat2.transpose(-2, -1);
    auto expend_sizes = get_output_size(grad, mat2);
    output = at_npu::native::OpPreparation::apply_tensor_without_format(expend_sizes, grad.options());
    matmul_implement_npu(output, grad, mat2);
  }
  return output;
}

at::Tensor matmul_mat2_backward(const at::Tensor self, const at::Tensor other, const at::Tensor grad_output) {
  at::Tensor mat1 = self;
  at::Tensor mat2 = other;
  at::Tensor grad = grad_output;
  // strip mat: (1, 1, m, n)-> (m, n)
  while (mat2.dim() > 2 && mat2.size(0) == 1) {
    mat2 = mat2.squeeze(0);
  }
  // unsqueese: (5)*(5)^ -> (1*5)*(1,5)^
  if (mat2.dim() == 1) {
    mat2 = mat2.unsqueeze(-1);
    grad = grad.unsqueeze(-1);
  }
  if (mat1.dim() == 1) {
    mat1 = mat1.unsqueeze(0);
    grad = grad.unsqueeze(-2);
  }
  // F.linear(x, w) without bias decomposes into aten::matmul(x, w.t()), so the weight gradient
  // reaches AccumulateGrad through aten::t. Producing that gradient in the [out, in] order of the
  // underlying operand, the way aten::mm already does, keeps the trailing transpose a view. The
  // general path below always allocates the [in, out] result in row major order, which turns
  // column major after aten::t and costs one extra physical transpose per step on large weights.
  // The rank is taken from the original mat1 (self), not from the lifted one: a 1D mat1 has
  // already been unsqueezed to (1, N) above, but upstream's composite returns a contiguous
  // mat2 gradient for that case, so the operand layout view is only valid for 2D+ inputs
  // (see Ascend/pytorch #6856).
  const bool mat2_is_nd_transposed_view = mat2.dim() == 2 && other.dim() == 2 && self.dim() >= 2 &&
      grad.dim() == mat1.dim() && mat2.numel() > 0 && !op_plugin::utils::is_nz_format(mat2) &&
      op_plugin::utils::is_transpose_last_two_dims(mat2);
  if (mat2_is_nd_transposed_view) {
    if (mat1.dim() > 2) {
      mat1 = mat1.reshape({-1, mat1.size(-1)});
      grad = grad.reshape({-1, grad.size(-1)});
    }
    c10::SmallVector<int64_t, op_infer::SIZE> in_layout_sizes{mat2.size(1), mat2.size(0)};
    auto in_layout_grad = at_npu::native::OpPreparation::apply_tensor_without_format(in_layout_sizes, mat1.options());
    matmul_implement_npu(in_layout_grad, grad.transpose(-2, -1), mat1);
    return in_layout_grad.transpose(-2, -1);
  }
  at::Tensor output;
  if (mat2.dim() == 2 && mat1.dim() > 2) { // mm
    output = at_npu::native::OpPreparation::apply_tensor_without_format(mat2.sizes(), mat1.options());
    mat1 = mat1.reshape({-1, mat1.size(-1)});
    grad = grad.reshape({-1, grad.size(-1)});
    mat1 = mat1.transpose(-2, -1);
    matmul_implement_npu(output, mat1, grad);
    output = output.reshape(other.sizes());
  } else { // bmm
    mat1 = mat1.transpose(-2, -1);
    auto expend_sizes = get_output_size(mat1, grad);
    output = at_npu::native::OpPreparation::apply_tensor_without_format(expend_sizes, mat1.options());
    matmul_implement_npu(output, mat1, grad);
  }
  return output;
}

std::tuple<at::Tensor, at::Tensor> matmul_backward(
    const at::Tensor& grad,
    const at::Tensor& self,
    const at::Tensor& other,
    std::array<bool, 2> grad_input_mask) {
  if (!grad.defined()) {
    return std::make_tuple(at::Tensor(), at::Tensor());
  }
  if (grad.numel() == 0 || self.numel() == 0 || other.numel() == 0) {
    return std::make_tuple(
        grad_input_mask[0] ? at::zeros_like(self) : at::Tensor(),
        grad_input_mask[1] ? at::zeros_like(other) : at::Tensor());
  }
  // backward mat1 and mat2 separately
  at::Tensor self_grad;
  at::Tensor other_grad;
  if (grad_input_mask[1]) {
    other_grad = matmul_mat2_backward(self, other, grad);
  }

  if (grad_input_mask[0]) {
    self_grad = matmul_mat1_backward(self, other, grad);
  }

  // strip added dim: (5,1)->(5)
  if (other.dim() == 1 && other_grad.size(-1) == 1 && other_grad.dim() != 1) {
    other_grad = other_grad.squeeze(-1);
  }
  return std::make_tuple(self_grad, other_grad);
}

} // namespace op_api
