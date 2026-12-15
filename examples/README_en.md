# Adaptation Description

## Overview

This chapter describes, through examples, how to use PyTorch's C++ extension mechanism to develop and adapt Ascend NPU custom operators, as well as how to build, install, and run the extension wheel package. For PyTorch's C++ extension mechanism, see the [official documentation](https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html).

## Directory Structure

This directory contains all samples for building custom operator libraries by using C++ extensions.

```text
├── cpp_extension_base                 // Basic sample
├── cpp_extension_full                 // Complete sample
│   ├── module                         // Forward and backward bindings implemented in Python
│   └── torch_lib_impl                 // Forward and backward bindings implemented in C++
├── cpp_extension_structured           // Structured adaptation
├── cpp_extension_asc                  // Ascend C-based operator implementation
└── cpp_extension_pybind               // Provides Python call interface through pybind11
```

## Adaptation Methods

Six adaptation samples are provided. You can choose the appropriate adaptation method as needed.

| Adaptation Method | Scenario|Supported Features|  More Information |
| ----------------- | :------: |  :------:  |:---------------------------------:|
|`cpp_extension_base` (basic sample)      |Basic features| Operator definition, operator adaptation, and ATen IR registration and binding| For details, see [Adaptation Development and Usage (Basic Sample)](./cpp_extension_base/README_en.md). |
|`cpp_extension_full` (complete module sample) |Full features| Operator definition, operator adaptation, ATen IR registration and binding, meta function registration, and forward/backward bindings| Forward and backward bindings are implemented using the Python class `forward` and `backward` methods.<br>For details, see [Adaptation Development and Usage (Complete Module Sample)](./cpp_extension_full/module/README_en.md).|
|`cpp_extension_full` (complete `TORCH_LIBRARY_IMPL` sample) |Full features| Operator definition, operator adaptation, ATen IR registration and binding, meta function registration, and forward/backward bindings| Forward and backward bindings are implemented through `TORCH_LIBRARY_IMPL`.<br>For details, see [Adaptation Development and Usage (Complete TORCH_LIBRARY_IMPL Sample)](./cpp_extension_full/torch_lib_impl/README_en.md).|
|`cpp_extension_structured` (structured) |Structured adaptation|  Operator definition, operator adaptation, and ATen IR registration and binding|  Adaptation is completed automatically through YAML configuration. For details, see [Adaptation Development and Usage (Structured)](./cpp_extension_structured/README_en.md).               |
|`cpp_extension_asc` (Ascend C) | Custom operator  | Operator definition, operator adaptation, and ATen IR registration and binding|  Operators are written using Ascend C. For details, see [Adaptation Development and Usage (Ascend C-based)](./cpp_extension_asc/README_en.md).   |
|cpp_extension_pybind (pybind11 binding) | Flexible interface | Operator definition, operator adaptation, pybind11 binding | For specific operations, see [Adaptation Development and Usage (pybind11 Binding)](./cpp_extension_pybind/README_en.md) |

> [!NOTE]
>
> Prerequisites for using `cpp_extension_structured` (structured): The ACLNN interface corresponding to `opapi` must be semantically consistent with the ATen IR, and the adaptation layer must contain no logic other than output tensor allocation.
