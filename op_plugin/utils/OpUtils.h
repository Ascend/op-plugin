// Copyright (c) 2024 Huawei Technologies Co., Ltd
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

#ifndef OP_PULGIN_UTILS_CALCULATE_OP_UTILS
#define OP_PULGIN_UTILS_CALCULATE_OP_UTILS

#include <ATen/ATen.h>
#include <acl/acl_base.h>
#include <string_view>
#include "op_plugin/utils/OpConstants.h"
#include "op_plugin/utils/Export.h"
#include "op_plugin/utils/Version.h"
#include "op_plugin/utils/NamedTensorCompat.h"

namespace op_plugin {
namespace utils {
// ABI values used by Lingqu. Older TorchNPU and ACL headers omit these enumerators.
constexpr int64_t kAscend960SocVersion = 270;
constexpr int64_t kHiFloat4ScaleDtype = 299;

enum ForeachTensorDtypeSupport {
  BASE_DTYPE = 0, // support fp, fp16, bf16
  TO_INT32 = 1, // support fp, fp16, bf16, int32
  TO_INT = 2 // support fp, fp16, bf16, int32, int8, int64
};

enum ForeachInputType {
  TYPE_TENSOR = 0, // only tensor type
  TYPE_SCALARLIST = 1, // inclue scalarlist type
  TYPE_SCALAR = 2 // inclue scalar type
};

enum ForeachMappingType {
  MAP_SCALAR_DEFAULT = 0, // mapping between foreach op tensor and scalar
  MAP_SCALARLIST_DEFAULT = 1, // mapping between foreach op tensor and scalar_list
  MAP_POW_SCALAR_AND_TENSOR = 2, // mapping between foreach op PowScalarAndTensor tensor and scalar
};

enum QuantMode {
  QUANT_MODE_NO_QUANT = 0,
  QUANT_MODE_STATIC = 1,
  QUANT_MODE_PERTOKEN = 2,
  QUANT_MODE_PERGROUP = 3,
  QUANT_MODE_MX = 4,
  QUANT_MODE_MX_CLIP = 5,
  QUANT_MODE_HIF4 = 6
};

using NameVector = c10::SmallVector<at::Dimname, at::kDimVectorStaticSize>;
OP_PLUGIN_HIDDEN std::string get_reduction_str(int64_t reduction);
OP_PLUGIN_HIDDEN std::string get_vector_str(const std::vector<int64_t>& vec);
OP_PLUGIN_HIDDEN int64_t make_warp_dim(int64_t dim, int64_t dim_post_expr);
OP_PLUGIN_HIDDEN bool is_transpose_last_two_dims(const at::Tensor& tensor);
OP_PLUGIN_HIDDEN bool is_two_tensor_base_format(const at::Tensor& self, const at::Tensor& mat2);
OP_PLUGIN_HIDDEN bool is_nz_format(const at::Tensor& mat2);
OP_PLUGIN_HIDDEN bool is_nd_nz_format(const at::Tensor& self, const at::Tensor& mat2);
OP_PLUGIN_HIDDEN bool is_nd_to_nz_on_fly(const at::Tensor& self, const at::Tensor& mat2);
OP_PLUGIN_HIDDEN bool is_scalar_one(const c10::Scalar& scalar);
OP_PLUGIN_HIDDEN float get_scalar_float_value(const c10::Scalar& scalar);
OP_PLUGIN_HIDDEN c10::SmallVector<int64_t, N> convert_array_to_vector(c10::IntArrayRef intArray);
OP_PLUGIN_HIDDEN c10::SmallVector<int64_t, N> get_dimlist_for_tensor(const at::Tensor& self);
OP_PLUGIN_HIDDEN int64_t complete_pad(int64_t s_size, int64_t p_size, int64_t k_size, int64_t stride);
OP_PLUGIN_HIDDEN c10::optional<double> get_scale_value(c10::optional<c10::ArrayRef<double>> scales, int idx);
OP_PLUGIN_HIDDEN at::ScalarType get_divide_result_type(const at::Tensor& self, const at::Tensor& other);
OP_PLUGIN_HIDDEN at::ScalarType get_divide_calculate_type(const at::Tensor& self, const at::Tensor& other);
OP_PLUGIN_HIDDEN at::Tensor get_cast_input(const at::Tensor& self, at::ScalarType calculate_type);
OP_PLUGIN_HIDDEN NameVector compute_names_npu(std::vector<at::Tensor> tensor_list);
OP_PLUGIN_HIDDEN double compute_scale(int64_t input_size, int64_t output_size, double scale);
OP_PLUGIN_HIDDEN bool check_foreach_tensor_dtype_spport_base(at::ScalarType tensorDtype);
OP_PLUGIN_HIDDEN bool check_foreach_tensor_dtype_spport_base_and_int(at::ScalarType tensorDtype);
OP_PLUGIN_HIDDEN bool check_foreach_scalar_dtype_spport(at::ScalarType scalarDtype);
OP_PLUGIN_HIDDEN bool check_foreach_tensor_dtype_spport(
    at::ScalarType tensorDtype,
    ForeachTensorDtypeSupport tensorDtypeCategory);
OP_PLUGIN_HIDDEN bool check_dtype_foreach(
    at::ScalarType tensorDtype,
    ForeachTensorDtypeSupport tensorDtypeCategory,
    ForeachInputType inputType,
    c10::optional<at::ScalarType> scalarDtype = c10::nullopt,
    c10::optional<ForeachMappingType> mapping = c10::nullopt);
OP_PLUGIN_HIDDEN bool check_mapping_between_tensor_and_scalar_list(
    at::ScalarType tensorDtype,
    at::ScalarType scalarDtype,
    ForeachMappingType mapping);
OP_PLUGIN_HIDDEN bool check_mapping_between_tensor_and_scalar(
    at::ScalarType tensorDtype,
    at::ScalarType scalarDtype,
    ForeachMappingType mapping);
OP_PLUGIN_HIDDEN void check_input_same_type_as_parameters(
    const at::Tensor& input,
    const at::Tensor& weight,
    const at::Tensor& bias);
OP_PLUGIN_HIDDEN void check_input_same_type_as_parameters(const at::Tensor& input, const at::Tensor& weight);
OP_PLUGIN_HIDDEN void check_packed_lstm_args(
    const at::Tensor& data, const at::Tensor& batch_sizes, at::TensorList hx,
    at::TensorList params, int64_t num_layers, bool bidirectional);
OP_PLUGIN_HIDDEN bool is_gte_soc_version_910b1();
OP_PLUGIN_HIDDEN bool is_lt_soc_version_910b1();
OP_PLUGIN_HIDDEN bool is_gte_soc_version_310p1();
OP_PLUGIN_HIDDEN bool is_lte_soc_version_310p7();
OP_PLUGIN_HIDDEN bool is_lt_soc_version_310b1();
OP_PLUGIN_HIDDEN bool is_gt_soc_version_310b4();
OP_PLUGIN_HIDDEN bool is_gte_soc_version_950();
OP_PLUGIN_HIDDEN bool is_lt_soc_version_950();
OP_PLUGIN_HIDDEN bool is_lte_soc_version_950();
OP_PLUGIN_HIDDEN bool is_ne_soc_version_950();
OP_PLUGIN_HIDDEN bool is_gt_soc_version_910_9362();
OP_PLUGIN_HIDDEN bool is_gte_cann_version_810rc1();
OP_PLUGIN_HIDDEN bool is_gte_cann_version_820rc1();
OP_PLUGIN_HIDDEN bool is_gte_cann_version_830rc1();
OP_PLUGIN_HIDDEN bool is_gte_cann_version_850();
OP_PLUGIN_HIDDEN bool is_gte_cann_version_850alpha003();
OP_PLUGIN_HIDDEN bool is_gte_cann_version_851();
OP_PLUGIN_HIDDEN bool is_gte_cann_version_900();
OP_PLUGIN_HIDDEN bool is_gte_cann_version_910();
OP_PLUGIN_HIDDEN bool is_gte_cann_version_920();
OP_PLUGIN_HIDDEN bool is_gte_cann_version_930();
OP_PLUGIN_HIDDEN int64_t get_rotary_mode(std::string_view mode);
OP_PLUGIN_HIDDEN const std::string DTypeToString(int64_t input_type);
OP_PLUGIN_HIDDEN aclDataType get_dynamic_scales_dtype(
    const at::Tensor& x,
    const c10::optional<at::Tensor>& scales,
    c10::optional<int64_t> scales_dtype,
    int64_t quant_mode);
OP_PLUGIN_HIDDEN std::vector<int64_t> get_dynamic_shape(
    const c10::optional<at::Tensor>& scales,
    int64_t quant_mode,
    int64_t a,
    int64_t h);
OP_PLUGIN_HIDDEN int64_t check_and_get_group_size(at::IntArrayRef group_size_list);
OP_PLUGIN_HIDDEN int8_t get_cube_math_type_with_passthrough();
OP_PLUGIN_HIDDEN int8_t get_cube_math_type_by_matmul(const at::Tensor& self, const at::Tensor& mat2);

} // namespace utils
} // namespace op_plugin
#endif // OP_PULGIN_UTILS_CALCULATE_OP_UTILS
