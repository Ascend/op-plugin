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

#ifndef OP_PLUGIN_UTILS_TERNARY_MEMORY_OVERLAP_H
#define OP_PLUGIN_UTILS_TERNARY_MEMORY_OVERLAP_H

#include <ATen/MemoryOverlap.h>
#include <ATen/core/Tensor.h>

namespace op_plugin {
namespace utils {
// Match TensorIterator on the original views, before resizing or making the output contiguous.
inline void check_ternary_memory_overlap(
    const at::Tensor& output,
    const at::Tensor& self,
    const at::Tensor& tensor1,
    const at::Tensor& tensor2) {
  at::assert_no_internal_overlap(output);
  for (const auto* input : {&self, &tensor1, &tensor2}) {
    if (!output.is_same(*input)) {
      at::assert_no_partial_overlap(output, *input);
    }
  }
}
} // namespace utils
} // namespace op_plugin

#endif // OP_PLUGIN_UTILS_TERNARY_MEMORY_OVERLAP_H
