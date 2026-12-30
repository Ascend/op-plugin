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

#include "op_plugin/OpApiInterface.h"
#include "op_plugin/utils/op_api_common.h"

namespace op_api {
using npu_preparation = at_npu::native::OpPreparation;

// aclnnHeaviside only supports float16/float32/bfloat16
static bool is_aclnn_heaviside_dtype(at::ScalarType dtype) {
  return dtype == at::kHalf || dtype == at::kFloat || dtype == at::kBFloat16;
}

static void heaviside_check_dtype(const at::Tensor& self, const at::Tensor& values) {
  TORCH_CHECK(
      self.scalar_type() == values.scalar_type(),
      "heaviside is not yet implemented for tensors with different dtypes.");
  TORCH_CHECK(!at::isComplexType(self.scalar_type()), "heaviside is not implemented for '", self.scalar_type(), "'");
}

// Integral/bool/double inputs are composed of where/eq/gt instead of a float32 round trip, so the magnitudes of
// values are preserved exactly (float32 can only represent integers up to 2^24).
static void heaviside_by_where(const at::Tensor& self, const at::Tensor& values, at::Tensor& out) {
  at::Tensor result = at::where(self > 0, at::ones_like(values), at::where(self == 0, values, at::zeros_like(values)));
  out.copy_(result);
}

static void heaviside_impl(const at::Tensor& self, const at::Tensor& values, at::Tensor& out) {
  if (is_aclnn_heaviside_dtype(out.scalar_type())) {
    EXEC_NPU_CMD(aclnnHeaviside, self, values, out);
    return;
  }
  heaviside_by_where(self, values, out);
}

at::Tensor& heaviside_out(const at::Tensor& self, const at::Tensor& values, at::Tensor& out) {
  auto [self_device, values_device] = prepare_binary_tensors(self, values);
  heaviside_check_dtype(self_device, values_device);
  auto output_size = op_infer::broadcast_ops_npu_output_size(self_device, values_device);
  npu_preparation::check_tensor({self_device, values_device}, out, self_device.scalar_type(), output_size);
  heaviside_impl(self_device, values_device, out);
  return out;
}

at::Tensor heaviside(const at::Tensor& self, const at::Tensor& values) {
  auto [self_device, values_device] = prepare_binary_tensors(self, values);
  heaviside_check_dtype(self_device, values_device);
  auto output_size = op_infer::broadcast_ops_npu_output_size(self_device, values_device);
  at::Tensor result = npu_preparation::apply_tensor_without_format(output_size, self_device.options());
  heaviside_impl(self_device, values_device, result);
  return result;
}

at::Tensor& heaviside_(at::Tensor& self, const at::Tensor& values) {
  auto [self_device, values_device] = prepare_binary_tensors(self, values);
  heaviside_check_dtype(self_device, values_device);
  heaviside_impl(self_device, values_device, self);
  return self;
}
} // namespace op_api
