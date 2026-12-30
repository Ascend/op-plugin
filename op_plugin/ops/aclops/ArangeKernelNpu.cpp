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

#include "op_plugin/AclOpsInterface.h"
#include "op_plugin/utils/ArangeUtils.h"
#include "op_plugin/utils/OpAdapter.h"

namespace acl_op {
using npu_preparation = at_npu::native::OpPreparation;
using npu_compile_type = at_npu::native::CompileType;
using npu_utils = at_npu::native::NpuUtils;

namespace {
at::Tensor& arange_out_npu_nocheck(
    at::Tensor& result,
    at::Scalar start,
    at::Scalar end,
    at::Scalar step) {
  at_npu::native::OpCommand cmd;
  cmd.Name("Range")
      .Input(
          start,
          result.scalar_type(),
          npu_compile_type::MEMORY_HOST_COMPILE_DEPENDENT)
      .Input(
          end,
          result.scalar_type(),
          npu_compile_type::MEMORY_HOST_COMPILE_DEPENDENT)
      .Input(
          step,
          result.scalar_type(),
          npu_compile_type::MEMORY_HOST_COMPILE_DEPENDENT)
      .Output(result)
      .Run();
  return result;
}

at::Tensor& fill_int64_sequence_npu(
    at::Tensor& tensor,
    int64_t xstart,
    int64_t xstep,
    int64_t size) {
  int64_t xend_adj = 0;
  if (op_plugin::utils::try_compute_adjusted_end(
          xstart, xstep, size, at::kLong, xend_adj)) {
    return arange_out_npu_nocheck(
        tensor, at::Scalar(xstart), at::Scalar(xend_adj), at::Scalar(xstep));
  }

  arange_out_npu_nocheck(
      tensor, at::Scalar(0), at::Scalar(size), at::Scalar(1));
  if (xstep != 1) {
    acl_op::mul_(tensor, at::Scalar(xstep));
  }
  if (xstart != 0) {
    acl_op::add_(tensor, at::Scalar(xstart), at::Scalar(1));
  }
  return tensor;
}

at::Tensor& arange_out_npu_impl(
    at::Tensor& result,
    const at::Scalar& start,
    const at::Scalar& end,
    const at::Scalar& step,
    int64_t size) {
  if (size == 0) {
    return result;
  }

  at::ScalarType out_type = result.scalar_type();
  if (at::isIntegralType(out_type, false)) {
    bool all_int =
        op_plugin::utils::arange_all_integral_no_bool(start, end, step);
    bool narrow_int = op_plugin::utils::is_narrow_integral_type(out_type);
    bool int64_span_overflow = all_int && out_type == at::kLong &&
        op_plugin::utils::arange_int64_span_overflows(start, end, step);

    if (narrow_int || !all_int || int64_span_overflow) {
      int64_t xstart = start.toLong();
      int64_t xstep = step.toLong();
      if (xstep == 0 || size == 1) {
        return acl_op::fill_(
            result, op_plugin::utils::truncate_integral_scalar(xstart, out_type));
      }

      if (out_type == at::kLong) {
        return fill_int64_sequence_npu(result, xstart, xstep, size);
      }

      if (!narrow_int) {
        int64_t xend_adj = 0;
        if (op_plugin::utils::try_compute_adjusted_end(
                xstart, xstep, size, out_type, xend_adj)) {
          return arange_out_npu_nocheck(
              result, at::Scalar(xstart), at::Scalar(xend_adj), at::Scalar(xstep));
        }
      }

      at::Tensor tmp = npu_preparation::apply_tensor_with_format(
          {size}, result.options().dtype(at::kLong), ACL_FORMAT_ND);
      fill_int64_sequence_npu(tmp, xstart, xstep, size);
      at::Tensor src = (result.dim() == 1 && result.size(0) == size)
          ? tmp
          : tmp.view(result.sizes());
      return acl_op::npu_dtype_cast_(result, src);
    }
  }

  return arange_out_npu_nocheck(result, start, end, step);
}
} // namespace

at::Tensor arange(
    const at::Scalar& start,
    const at::Scalar& end,
    const at::Scalar& step,
    c10::optional<at::ScalarType> dtype,
    c10::optional<at::Layout> layout,
    c10::optional<at::Device> device,
    c10::optional<bool> pin_memory) {
  c10::TensorOptions option = c10::TensorOptions()
                                  .dtype(dtype)
                                  .device(device)
                                  .layout(layout)
                                  .pinned_memory(pin_memory);
  bool set_to_integral_dtype =
      !option.has_dtype() && op_plugin::utils::arange_all_integral(start, end, step);
  if (set_to_integral_dtype) {
    option = option.dtype(at::kLong);
  }

  at::ScalarType out_type = c10::typeMetaToScalarType(option.dtype());
  AT_DISPATCH_ALL_TYPES_AND2(
      at::kHalf, at::kBFloat16, out_type, "arange_npu_ops", [&]() {});
  op_plugin::utils::arange_check_bounds(start, end, step, out_type);

  auto output_size = op_infer::infersize_arange(start, end, step, out_type);
  if (output_size[0] == 0) {
    at::Tensor result_empty =
        npu_preparation::apply_tensor_with_format({0}, option, ACL_FORMAT_ND);
    return result_empty;
  }

  bool is_half = option.dtype() == at::kHalf || option.dtype() == at::kBFloat16;
  at::Tensor result = is_half
      ? npu_preparation::apply_tensor_with_format(
            output_size, option.dtype(at::kFloat), ACL_FORMAT_ND)
      : npu_preparation::apply_tensor_with_format(
            output_size, option, ACL_FORMAT_ND);
  arange_out_npu_impl(result, start, end, step, output_size[0]);
  if (is_half) {
    result = result.to(option.dtype());
  }
  return result;
}

at::Tensor arange(
    const at::Scalar& start,
    const at::Scalar& end,
    c10::optional<at::ScalarType> dtype,
    c10::optional<at::Layout> layout,
    c10::optional<at::Device> device,
    c10::optional<bool> pin_memory) {
  const at::Scalar step = 1;
  return acl_op::arange(start, end, step, dtype, layout, device, pin_memory);
}

at::Tensor arange(
    const at::Scalar& end,
    c10::optional<at::ScalarType> dtype,
    c10::optional<at::Layout> layout,
    c10::optional<at::Device> device,
    c10::optional<bool> pin_memory) {
  const at::Scalar start = 0;
  return acl_op::arange(start, end, dtype, layout, device, pin_memory);
}

at::Tensor& arange_out(
    const at::Scalar& start,
    const at::Scalar& end,
    const at::Scalar& step,
    at::Tensor& out) {
  AT_DISPATCH_ALL_TYPES_AND2(
      at::kHalf, at::kBFloat16, out.scalar_type(), "arange_out_npu_ops", [&]() {});
  op_plugin::utils::arange_check_bounds(start, end, step, out.scalar_type());

  auto output_size =
      op_infer::infersize_arange(start, end, step, out.scalar_type());
  if (out.numel() != output_size[0]) {
    TORCH_NPU_WARN(
        "The out tensor size does not match the computed size, it will resize to computed size (",
        output_size[0],
        ",).");
    out.resize_(output_size);
  }
  if (output_size[0] == 0) {
    return out;
  }
  if (!npu_utils::check_match(&out)) {
    at::Tensor contiguous_result = npu_utils::format_contiguous(out);
    arange_out_npu_impl(contiguous_result, start, end, step, output_size[0]);
    npu_utils::format_fresh_view(out, contiguous_result);
  } else {
    arange_out_npu_impl(out, start, end, step, output_size[0]);
  }
  return out;
}

at::Tensor& arange_out(const at::Scalar& end, at::Tensor& out) {
  const at::Scalar start = 0;
  const at::Scalar step = 1;
  return acl_op::arange_out(start, end, step, out);
}

} // namespace acl_op
