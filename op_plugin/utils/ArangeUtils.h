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

#ifndef OP_PLUGIN_UTILS_ARANGE_UTILS_H_
#define OP_PLUGIN_UTILS_ARANGE_UTILS_H_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <c10/core/Scalar.h>
#include <c10/core/ScalarType.h>
#include "torch_npu/csrc/core/npu/NPUException.h"

namespace op_plugin {
namespace utils {

// bool inputs are considered integral for default dtype inference
inline bool arange_all_integral(
    const at::Scalar& start,
    const at::Scalar& end,
    const at::Scalar& step) {
  return start.isIntegral(true) && end.isIntegral(true) &&
      step.isIntegral(true);
}

inline bool arange_all_integral_no_bool(
    const at::Scalar& start,
    const at::Scalar& end,
    const at::Scalar& step) {
  return start.isIntegral(false) && end.isIntegral(false) &&
      step.isIntegral(false);
}

inline bool is_narrow_integral_type(at::ScalarType dtype) {
  return dtype == at::kByte || dtype == at::kChar || dtype == at::kShort;
}

inline bool arange_int64_span_overflows(
    const at::Scalar& start,
    const at::Scalar& end,
    const at::Scalar& step) {
  int64_t xstart = start.toLong();
  int64_t xend = end.toLong();
  int64_t xstep = step.toLong();
  uint64_t udiff = (xstep > 0)
      ? (static_cast<uint64_t>(xend) - static_cast<uint64_t>(xstart))
      : (static_cast<uint64_t>(xstart) - static_cast<uint64_t>(xend));
  return udiff > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
      xstep == std::numeric_limits<int64_t>::min();
}

inline void arange_check_bounds(
    const at::Scalar& start,
    const at::Scalar& end,
    const at::Scalar& step,
    at::ScalarType out_type) {
  if (out_type == at::kLong && arange_all_integral_no_bool(start, end, step)) {
    int64_t xstart = start.toLong();
    int64_t xend = end.toLong();
    int64_t xstep = step.toLong();
    TORCH_CHECK(
        xstep != 0,
        "step must be nonzero",
        OPS_ERROR(ErrCode::VALUE));
    TORCH_CHECK(
        ((xstep > 0) && (xend >= xstart)) || ((xstep < 0) && (xend <= xstart)),
        "upper bound and larger bound inconsistent with step sign",
        OPS_ERROR(ErrCode::VALUE));
    return;
  }

  double dstart = start.toDouble();
  double dend = end.toDouble();
  double dstep = step.toDouble();

  TORCH_CHECK(
      std::isfinite(dstep),
      "step must be finite but got ",
      dstep,
      OPS_ERROR(ErrCode::VALUE));
  TORCH_CHECK(
      dstep > 0 || dstep < 0,
      "step must be nonzero",
      OPS_ERROR(ErrCode::VALUE));
  TORCH_CHECK(
      std::isfinite(dstart) && std::isfinite(dend),
      "unsupported range: ",
      dstart,
      " -> ",
      dend,
      OPS_ERROR(ErrCode::VALUE));
  TORCH_CHECK(
      ((dstep > 0) && (dend >= dstart)) || ((dstep < 0) && (dend <= dstart)),
      "upper bound and larger bound inconsistent with step sign",
      OPS_ERROR(ErrCode::VALUE));
}

inline at::Scalar truncate_integral_scalar(
    int64_t value,
    at::ScalarType dtype) {
  switch (dtype) {
    case at::kByte:
      return at::Scalar(static_cast<uint8_t>(value));
    case at::kChar:
      return at::Scalar(static_cast<int8_t>(value));
    case at::kShort:
      return at::Scalar(static_cast<int16_t>(value));
    case at::kInt:
      return at::Scalar(static_cast<int32_t>(value));
    case at::kLong:
      return at::Scalar(value);
    default:
      return at::Scalar(value);
  }
}

// Compute adjusted integer end bound so backend Range/aclnnArange emits
// exactly `size` elements: xstart + k * xstep for k = 0 .. size - 1.
// Only at::kInt and at::kLong are supported directly by aclnnArange/Range;
// narrower integral types (uint8/int8/int16) return false so callers compute
// in int64 and cast to the output dtype.
inline bool try_compute_adjusted_end(
    int64_t xstart,
    int64_t xstep,
    int64_t size,
    at::ScalarType out_type,
    int64_t& xend_adj) {
  int64_t type_min = 0;
  int64_t type_max = 0;
  switch (out_type) {
    case at::kInt:
      type_min = std::numeric_limits<int32_t>::min();
      type_max = std::numeric_limits<int32_t>::max();
      break;
    case at::kLong:
      type_min = std::numeric_limits<int64_t>::min();
      type_max = std::numeric_limits<int64_t>::max();
      break;
    default:
      return false;
  }

  if (xstart < type_min || xstart > type_max ||
      xstep < type_min || xstep > type_max) {
    return false;
  }

  uint64_t ustep = (xstep > 0)
      ? static_cast<uint64_t>(xstep)
      : (uint64_t{0} - static_cast<uint64_t>(xstep));
  uint64_t steps_minus_1 = static_cast<uint64_t>(size - 1);
  uint64_t headroom = (xstep > 0)
      ? (static_cast<uint64_t>(type_max) - static_cast<uint64_t>(xstart))
      : (static_cast<uint64_t>(xstart) - static_cast<uint64_t>(type_min));
  uint64_t max_delta = std::min(headroom, static_cast<uint64_t>(type_max));

  if (max_delta < 1 || steps_minus_1 > (max_delta - 1) / ustep) {
    return false;
  }

  uint64_t delta = steps_minus_1 * ustep + 1;
  xend_adj = (xstep > 0)
      ? static_cast<int64_t>(static_cast<uint64_t>(xstart) + delta)
      : static_cast<int64_t>(static_cast<uint64_t>(xstart) - delta);
  return true;
}

} // namespace utils
} // namespace op_plugin

#endif // OP_PLUGIN_UTILS_ARANGE_UTILS_H_
