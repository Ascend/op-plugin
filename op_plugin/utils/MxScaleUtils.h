// Copyright (c) 2026 Huawei Technologies Co., Ltd
// All rights reserved.
// Licensed under the BSD 3-Clause License (the "License");
// https://opensource.org/licenses/BSD-3-Clause

#pragma once

#include <ATen/ATen.h>

namespace op_plugin {
namespace utils {

// CANN also infers MX transpose from strides. Adjust only singleton axes:
// their strides do not affect element addresses, but contiguous() may retain
// values from a transposed view. Keep the caller's tensor and storage unchanged.
inline at::Tensor normalize_mx_scale_stride(const at::Tensor& scale, bool transposed)
{
    if (scale.dim() < 3 || scale.size(-1) != 2 || scale.stride(-1) != 1) {
        return scale;
    }
    const int64_t dim = scale.dim() - 3;
    if (scale.size(dim) != 1 && scale.size(dim + 1) != 1) {
        return scale;
    }
    auto strides = scale.strides().vec();
    if (scale.size(dim) == 1) {
        strides[dim] = transposed ? 2 : scale.size(dim + 1) * 2;
    }
    if (scale.size(dim + 1) == 1) {
        strides[dim + 1] = transposed ? scale.size(dim) * 2 : 2;
    }
    return scale.as_strided(scale.sizes(), strides);
}

} // namespace utils
} // namespace op_plugin
