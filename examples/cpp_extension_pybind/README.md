# Adaptation Development and Usage (pybind11 Binding)

This sample demonstrates how to use the TorchNPU single-operator API to implement a custom operator, and bind C++ functions as interfaces callable from Python using pybind11.

## Operator Adaptation Development

### Prerequisites

Before getting started, ensure that you have completed the installation of the following environments:

1. Install the NPU driver, firmware, and CANN software (Toolkit, ops, and NNAL) by referring to [CANN Software Installation](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/920/softwareinst/instg/instg_0000.html?OS=openEuler&InstallType=netyum).
2. Install PyTorch and TorchNPU by referring to [Building from Source](https://gitcode.com/Ascend/pytorch/blob/v2.15.0-26.3.0/docs/en/installation_guide/references/building_from_source.md).

### Adaptation File Structure

```text
├── build_and_run.sh                // Script for compiling and installing the custom operator wheel package and executing the test case
├── csrc                            // Directory of the C++ code at the operator adaptation layer
│   └── add_custom.cpp              // Forward and backward adaptation code, ATen IR registration, and binding for the custom operator
├── cpp_extension_pybind            // Python-side code for the custom operator package
│   ├── __init__.py                 // Python initialization file
│   └── ops                         // Defines operator APIs
│       └── __init__.py             // Python initialization file
├── setup.py                        // Compilation file of the wheel package
└── test                            // Directory for test cases
    └── test_add_custom.py          // Script for executing operator test cases in eager mode
```

### Procedure

1. Implement the C++ operator code, adaptation layer, custom operator schema registration, and implementation binding in the `add_custom.cpp` file under the `csrc` directory. The code sample is as follows:

    > [!NOTE]
    >
    > The following is the code sample for single-device scenarios. In these scenarios, the `const c10::OptionalDeviceGuard device_guard(device_of(self));` statement is optional. In multi-device scenarios, this statement must be included in the adaptation code.

    ```cpp
    // Register forward implementation for NPU devices
    at::Tensor add_custom_impl_npu(const at::Tensor& self, const at::Tensor& other)
    {
        const c10::OptionalDeviceGuard device_guard(device_of(self));
        // Allocate output memory
        at::Tensor result = at::empty_like(self);

        at::Scalar alpha = 1.0;

        // Call the ACLNN API for computation
        EXEC_NPU_CMD_EXT(aclnnAdd, self, other, alpha, result);
        return result;
    }

    PYBIND11_MODULE(custom_ops_lib, m)
    {
        m.def("add_custom", &add_custom_impl_npu, "Add two tensors on the NPU and return the result.");
    }
    ```

2. In the `__init__.py` and `ops/__init__.py` files under the `cpp_extension_pybind` directory, add `ops` calls and `.so` loading.

    ```Python
    # __init__.py
    __all__ = ['ops', 'add_custom']
    from .ops import add_custom

    # ops/__init__.py
    __all__ = ["add_custom"]
    from cpp_extension_pybind.custom_ops_lib import add_custom
    ```

## Usage Example

After completing the operator adaptation development, you can call the custom operator through C++ extensions.

1. Complete the custom operator project creation, development, compilation, and deployment workflow. For details, see [CANN Ascend C Operator Development](https://gitcode.com/cann/asc-devkit/blob/9.3.0/docs/en/guide/getting_started/ascend_c_overview_and_learning_path.md).

2. Download the code sample.

    ```bash
    # Download the code sample
    git clone https://gitcode.com/Ascend/op-plugin
    # Go to the code directory
    cd op-plugin/examples/cpp_extension_pybind
    ```

3. Complete operator adaptation. For details, see [Operator Adaptation Development](#operator-adaptation-development).

4. Run the following command to compile, install, and execute the test script:

    ```bash
    bash build_and_run.sh
    ```

    The following output indicates successful execution:

    ```text
    Ran xx tests in xx s
    OK
    ```
