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

#include "op_plugin/AclOpsInterface.h"
#include "op_plugin/OpApiInterface.h"
#include "op_plugin/utils/ArangeUtils.h"
#include "op_plugin/utils/op_api_common.h"

namespace op_api {
using npu_preparation = at_npu::native::OpPreparation;

static at::Tensor& arange_out_op_api(
    at::Scalar start,
    at::Scalar end,
    at::Scalar step,
    at::Tensor& result) {
  EXEC_NPU_CMD(aclnnArange, start, end, step, result);
  return result;
}

static at::Tensor& cast_long_to_out_op_api(
    at::Tensor& result,
    const at::Tensor& src) {
  DO_COMPATIBILITY(aclnnCast, acl_op::npu_dtype_cast_(result, src));
  at::ScalarType dst_dtype = result.scalar_type();
  EXEC_NPU_CMD(aclnnCast, src, dst_dtype, result);
  return result;
}

static at::Tensor& fill_int64_sequence_op_api(
    at::Tensor& tensor,
    int64_t xstart,
    int64_t xstep,
    int64_t size) {
  int64_t xend_adj = 0;
  if (op_plugin::utils::try_compute_adjusted_end(
          xstart, xstep, size, at::kLong, xend_adj)) {
    return arange_out_op_api(
        at::Scalar(xstart), at::Scalar(xend_adj), at::Scalar(xstep), tensor);
  }

  arange_out_op_api(at::Scalar(0), at::Scalar(size), at::Scalar(1), tensor);
  if (xstep != 1) {
    op_api::mul_(tensor, at::Scalar(xstep));
  }
  if (xstart != 0) {
    op_api::add_(tensor, at::Scalar(xstart), at::Scalar(1));
  }
  return tensor;
}

static at::Tensor& arange_out_op_api_impl(
    const at::Scalar& start,
    const at::Scalar& end,
    const at::Scalar& step,
    int64_t size,
    at::Tensor& result) {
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
        return op_api::fill_(
            result, op_plugin::utils::truncate_integral_scalar(xstart, out_type));
      }

      if (out_type == at::kLong) {
        return fill_int64_sequence_op_api(result, xstart, xstep, size);
      }

      if (!narrow_int) {
        int64_t xend_adj = 0;
        if (op_plugin::utils::try_compute_adjusted_end(
                xstart, xstep, size, out_type, xend_adj)) {
          return arange_out_op_api(
              at::Scalar(xstart), at::Scalar(xend_adj), at::Scalar(xstep), result);
        }
      }

      at::Tensor tmp = npu_preparation::apply_tensor_without_format(
          {size}, result.options().dtype(at::kLong));
      fill_int64_sequence_op_api(tmp, xstart, xstep, size);
      at::Tensor src = (result.dim() == 1 && result.size(0) == size)
          ? tmp
          : tmp.view(result.sizes());
      return cast_long_to_out_op_api(result, src);
    }
  }

  return arange_out_op_api(start, end, step, result);
}

at::Tensor arange(
    const at::Scalar& start,
    const at::Scalar& end,
    const at::Scalar& step,
    c10::optional<at::ScalarType> dtype,
    c10::optional<at::Layout> layout,
    c10::optional<at::Device> device,
    c10::optional<bool> pin_memory) {
  DO_COMPATIBILITY(
      aclnnArange,
      acl_op::arange(start, end, step, dtype, layout, device, pin_memory));
  c10::TensorOptions option = c10::TensorOptions()
                                  .dtype(dtype)
                                  .device(device)
                                  .layout(layout)
                                  .pinned_memory(pin_memory);

  bool set_to_integral_dtype =
      !option.has_dtype() && op_plugin::utils::arange_all_integral(start, end, step);
  if (set_to_integral_dtype) {
    option = option.dtype(at::ScalarType::Long);
  }

  at::ScalarType out_type = c10::typeMetaToScalarType(option.dtype());
  AT_DISPATCH_ALL_TYPES_AND2(
      at::kHalf, at::kBFloat16, out_type, "arange_npu_nn", [&]() {});
  op_plugin::utils::arange_check_bounds(start, end, step, out_type);

  auto output_size = op_infer::infersize_arange(start, end, step, out_type);
  at::Tensor result =
      npu_preparation::apply_tensor_without_format(output_size, option);
  arange_out_op_api_impl(start, end, step, output_size[0], result);

  return result;
}

at::Tensor arange(
    const at::Scalar& start,
    const at::Scalar& end,
    c10::optional<at::ScalarType> dtype,
    c10::optional<at::Layout> layout,
    c10::optional<at::Device> device,
    c10::optional<bool> pin_memory) {
  DO_COMPATIBILITY(
      aclnnArange,
      acl_op::arange(start, end, dtype, layout, device, pin_memory));
  return op_api::arange(start, end, 1, dtype, layout, device, pin_memory);
}

at::Tensor arange(
    const at::Scalar& end,
    c10::optional<at::ScalarType> dtype,
    c10::optional<at::Layout> layout,
    c10::optional<at::Device> device,
    c10::optional<bool> pin_memory) {
  DO_COMPATIBILITY(
      aclnnArange, acl_op::arange(end, dtype, layout, device, pin_memory));
  return op_api::arange(0, end, dtype, layout, device, pin_memory); // start = 0
}

at::Tensor& arange_out(
    const at::Scalar& start,
    const at::Scalar& end,
    const at::Scalar& step,
    at::Tensor& out) {
  DO_COMPATIBILITY(aclnnArange, acl_op::arange_out(start, end, step, out));

  AT_DISPATCH_ALL_TYPES_AND2(
      at::kHalf, at::kBFloat16, out.scalar_type(), "arange_out_npu_nn", [&]() {});
  op_plugin::utils::arange_check_bounds(start, end, step, out.scalar_type());

  auto output_size =
      op_infer::infersize_arange(start, end, step, out.scalar_type());
  int64_t size = output_size[0];
  int64_t numel = out.numel();
  if (numel != size) {
    if (numel > 0) {
      TORCH_WARN(
          "The number of elements in the out tensor of shape ",
          out.sizes(),
          " is ",
          numel,
          " which does not match the computed number of elements ",
          size,
          ". Note that this may occur as a result of rounding error. "
          "The out tensor will be resized to a tensor of shape (",
          size,
          ",).");
    }
    out.resize_(output_size);
  }
  arange_out_op_api_impl(start, end, step, size, out);
  return out;
}

static at::Tensor& arange_start_end_out(
    at::Scalar start,
    at::Scalar end,
    at::Tensor& result) {
  at::Scalar step = 1;
  return op_api::arange_out(start, end, step, result);
}

at::Tensor& arange_out(const at::Scalar& end, at::Tensor& out) {
  DO_COMPATIBILITY(aclnnArange, acl_op::arange_out(end, out));
  return arange_start_end_out(0, end, out);
}
} // namespace op_api
