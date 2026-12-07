// Copyright (c) 2025 Huawei Technologies Co., Ltd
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

#include "op_plugin/utils/KernelNpuNewParams.h"
#include "op_plugin/utils/Version.h"
#include <limits>

namespace op_infer {

int64_t npu_gelu_approximate_mode(std::string_view approximate) {
  std::string approximate_str = std::string(approximate);
  TORCH_CHECK(
      approximate_str == "tanh" || approximate_str == "none",
      "NPU error, approximate argument must be either none or tanh.",
      OPS_ERROR(ErrCode::PARAM));
  int64_t approximate_mode = approximate_str == "tanh" ? 1 : 0;
  return approximate_mode;
}

std::string npu_gelu_approximate_str(std::string_view approximate) {
  std::string approximate_str = std::string(approximate);
  TORCH_CHECK(
      approximate_str == "tanh" || approximate_str == "none",
      "NPU error, approximate argument must be either none or tanh.",
      OPS_ERROR(ErrCode::PARAM));
  return approximate_str;
}

bool npu_add_rms_norm_quant_param_check(
    c10::optional<at::Tensor> scales2,
    c10::optional<at::Tensor> zero_points2,
    int64_t axis,
    bool div_mode) {
  TORCH_CHECK(!scales2.has_value(), "scales2 only support None.", OPS_ERROR(ErrCode::PARAM));
  TORCH_CHECK(!zero_points2.has_value(), "zero_points2 only support None.", OPS_ERROR(ErrCode::PARAM));
  TORCH_CHECK(axis == -1, "axis only support -1.", OPS_ERROR(ErrCode::PARAM));
  TORCH_CHECK(div_mode == true, "div_mode only support True.", OPS_ERROR(ErrCode::PARAM));
  return true;
}

namespace {
template <typename scalar_t>
at::Scalar integral_limit(ClampBoundSide side)
{
  const auto limit = side == ClampBoundSide::LOWER ? std::numeric_limits<scalar_t>::lowest()
                                                   : std::numeric_limits<scalar_t>::max();
  return at::Scalar(static_cast<int64_t>(limit));
}

// The scalar clamp kernels convert bounds with the operation math type (float for half and
// bfloat16), so a finite bound beyond float's range raises instead of turning into infinity.
void check_float_clamp_bound(const at::Scalar& bound, at::ScalarType result_dtype)
{
  switch (result_dtype) {
    case at::kHalf:
    case at::kBFloat16:
    case at::kFloat:
      (void)bound.toFloat();
      break;
    case at::kDouble:
      (void)bound.toDouble();
      break;
    default:
      break;
  }
}

template <typename scalar_t>
c10::optional<at::Scalar> prepare_integral_bound(
    const at::Scalar& bound, [[maybe_unused]] at::ScalarType result_dtype, [[maybe_unused]] ClampBoundSide side)
{
#if VERSION_BETWEEN(V2R15, VERSION_NEWEST)
  constexpr auto lowest = std::numeric_limits<scalar_t>::lowest();
  constexpr auto highest = std::numeric_limits<scalar_t>::max();
  bool below_range = false;
  bool above_range = false;
  if (bound.type() == at::ScalarType::UInt64) {
    // An unsigned bound is never below the limit; compare against the upper limit exactly,
    // as c10::greater_than_max does for unsigned sources.
    above_range = bound.toUInt64() > static_cast<uint64_t>(highest);
  } else {
    const int64_t value = bound.toLong();
    below_range = value < static_cast<int64_t>(lowest);
    above_range = value > static_cast<int64_t>(highest);
  }
  if (!below_range && !above_range) {
    return bound;
  }
  const bool is_lower = side == ClampBoundSide::LOWER;
  TORCH_CHECK(
      is_lower ? below_range : above_range,
      "Clamp ",
      is_lower ? "min" : "max",
      " value ",
      bound.toDouble(),
      " is outside the representable range of ",
      result_dtype,
      OPS_ERROR(ErrCode::VALUE));
  return integral_limit<scalar_t>(side);
#else
  // Older PyTorch kernels preserve Scalar's signed-to-unsigned wrapping behavior.
  return at::Scalar(static_cast<int64_t>(bound.to<scalar_t>()));
#endif
}
} // namespace

c10::optional<at::Scalar> prepare_clamp_bound(
    const c10::optional<at::Scalar>& bound, at::ScalarType result_dtype, ClampBoundSide side)
{
  if (!bound.has_value()) {
    return bound;
  }
  if (!at::isIntegralType(result_dtype, /*includeBool=*/false)) {
    check_float_clamp_bound(bound.value(), result_dtype);
    return bound;
  }
  switch (result_dtype) {
    case at::kByte:
      return prepare_integral_bound<uint8_t>(bound.value(), result_dtype, side);
    case at::kChar:
      return prepare_integral_bound<int8_t>(bound.value(), result_dtype, side);
    case at::kShort:
      return prepare_integral_bound<int16_t>(bound.value(), result_dtype, side);
    case at::kInt:
      return prepare_integral_bound<int32_t>(bound.value(), result_dtype, side);
    case at::kLong:
      return prepare_integral_bound<int64_t>(bound.value(), result_dtype, side);
    default:
      return bound;
  }
}

std::pair<at::Scalar, at::Scalar> prepare_hardtanh_bounds(
    const at::Scalar& min, const at::Scalar& max, at::ScalarType result_dtype,
    c10::optional<at::ScalarType> out_dtype)
{
  at::Scalar min_bound = min;
  at::Scalar max_bound = max;
  if (at::isIntegralType(result_dtype, /*includeBool=*/false)) {
    const int64_t min_value = min.toLong();
    const int64_t max_value = max.toLong();
#if VERSION_BETWEEN(V2R1, V2R14)
    TORCH_CHECK(
        result_dtype != at::kByte || (min_value >= 0 && max_value >= 0),
        "cannot do hardtanh on an unsigned type with negative limits",
        OPS_ERROR(ErrCode::VALUE));
#endif
    min_bound = min_value;
    max_bound = max_value;
  }
  if (out_dtype.has_value()) {
    TORCH_CHECK(
        out_dtype.value() == result_dtype,
        "Found dtype ",
        out_dtype.value(),
        " but expected ",
        result_dtype,
        OPS_ERROR(ErrCode::TYPE));
  }
  return {
      prepare_clamp_bound(min_bound, result_dtype, ClampBoundSide::LOWER).value(),
      prepare_clamp_bound(max_bound, result_dtype, ClampBoundSide::UPPER).value()};
}

} // namespace op_infer
