// Copyright (c) 2024 Huawei Technologies Co., Ltd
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

#include <ATen/native/SparseTensorUtils.h>
#include <torch/library.h>
#include <torch/torch.h>
#include <ATen/native/NonSymbolicBC.h>

#include "torch_npu/csrc/core/npu/DeviceUtils.h"
#include "op_plugin/SparseOpsInterface.h"
#include "op_plugin/OpApiInterface.h"
#include "op_plugin/utils/op_api_common.h"

#include "SparseTensorUtils.h"

namespace sparse {

using namespace at::sparse;

SparseTensor _coalesce_sparse(const SparseTensor& self) {
  int64_t nnz = self._nnz();
  TORCH_CHECK(!self.is_coalesced(), OPS_ERROR(ErrCode::VALUE));
  if (nnz < 2) {
    SparseTensor dst = self.clone();
    dst._coalesced_(true);
    return dst;
  }

  at::Tensor values = self._values();
  at::Tensor indices = self._indices();
  at::Tensor new_indices_t;
  at::Tensor new_values;
  const bool promote = values.scalar_type() == at::kHalf || values.scalar_type() == at::kBFloat16;
  {
    at::Tensor unique_len;
    at::Tensor unique_indices;
    {
      auto indices_1d = at::sparse::flatten_indices(indices, self.sizes(), true);
      auto unique_info = at::_unique2(indices_1d, true, true);
      unique_len = std::get<0>(unique_info).to(at::kInt);
      unique_indices = std::get<1>(unique_info).to(at::kInt);
    }
    auto new_nnz = unique_len.size(0);
    auto new_values_size = values.sizes().vec();
    new_values_size[0] = new_nnz;
    new_indices_t = at::zeros({new_nnz, indices.size(0)}, indices.options().dtype(at::kInt));
    auto indices_t = at_npu::native::NpuUtils::format_contiguous(indices.transpose(0, 1)).to(at::kInt);
    auto input_values = promote ? values.to(at::kFloat) : values;
    new_values = at::zeros(new_values_size, input_values.options());
    EXEC_NPU_CMD(aclnnCoalesceSparse, unique_len, unique_indices, indices_t, input_values, new_indices_t, new_values);
  }
  auto new_indices = new_indices_t.to(at::kLong).transpose(0, 1);
  if (promote) {
    new_values = new_values.to(values.scalar_type());
  }
  return ::at::native::_sparse_coo_tensor_unsafe(new_indices, new_values, self.sizes())._coalesced_(true);
}

} // namespace sparse
