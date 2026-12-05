// Copyright (c) 2026 Huawei Technologies Co., Ltd
// All rights reserved.
//
// Licensed under the BSD 3-Clause License  (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// https://opensource.org/licenses/BSD-3-Clause

#ifndef OP_PLUGIN_UTILS_UPSAMPLE_SCALE_UTIL_H_
#define OP_PLUGIN_UTILS_UPSAMPLE_SCALE_UTIL_H_

#include <c10/util/Optional.h>

namespace op_plugin {

/// ATen treats non-positive scales as "derive from input/output size"; aclnn uses 0 for that case.
inline double upsample_scale_attr(const c10::optional<double>& scale) {
  return (scale.has_value() && *scale > 0) ? *scale : 0;
}

} // namespace op_plugin

#endif // OP_PLUGIN_UTILS_UPSAMPLE_SCALE_UTIL_H_
