# Adaptation Development and Usage (Structured)

This sample demonstrates how to complete the structured adaptation of a custom NPU operator through YAML configuration. This method is suitable for scenarios where the aclnn interface is consistent with ATen IR semantics, and the adaptation layer only needs to allocate the output tensor.

## Operator Adaptation Development

### Prerequisites

Before getting started, ensure that you have completed the installation of the following environments:

1. Install the NPU driver, firmware, and CANN software (Toolkit, ops, and NNAL) by referring to [CANN Software Installation](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/920/softwareinst/instg/instg_0000.html?OS=openEuler&InstallType=netyum).
2. Install PyTorch and TorchNPU by referring to [Building from Source](https://gitcode.com/Ascend/pytorch/blob/v2.15.0-26.3.0/docs/en/installation_guide/references/building_from_source.md).

### Adaptation File Structure

```text
cpp_extension_structured/
├── cpp_extension_structured/
│   └── __init__.py                   # Build initialization file
├── build_and_run.sh                  # Script for quick building, installation, and testing
├── deprecated.yaml                   # Deprecated API configuration
├── gen.sh                            # Quick generation script: calls torchnpugen to generate operator adaptation code
├── setup.py                          # Project build script used to build the .whl package
├── npu_custom.yaml                   # Custom operator YAML (containing forward/backward ATen IR and ACLNN mapping)
├── npu_custom_derivatives.yaml       # Forward/backward binding configuration
├── test_native_functions.yaml        # NPU backend declarations (used during stub generation)
├── test/
│   └── test_npu_fast_gelu_custom.py  # Custom operator test script
└── README_en.md
```

### Procedure

> [!NOTE]
>
> Structured adaptation does not support forward and backward binding. You can bind the operator using Python by referring to [cpp_extension_full/module](../cpp_extension_full/module/README_en.md).

1. In the root directory of the sample project, complete the structured adaptation configuration in the `npu_custom.yaml` file.

    - `func`: Required string. Specifies the operator signature exposed on the PyTorch side in ATen IR format.

    - `gen_opapi`: Structured code generation configuration, represented as a mapping. The example uses `out` to describe the output; `size` and `dtype` specify the inputs that provide the shape and data type, respectively, such as `self` or `grad`.

    - `exec`: A string field in `gen_opapi` that specifies the actual ACLNN API to call.

    - `op_api`: Configures the PyTorch version range that enables this operator interface. `all_version` indicates all versions listed in the configuration.

    The code sample is as follows:

    ```yaml
    custom:
      - func: npu_fast_gelu_custom(Tensor self) -> Tensor
        op_api: all_version
        gen_opapi:
          out:
            size: self
            dtype: self
          exec: aclnnFastGelu
      - func: npu_fast_gelu_custom_backward(Tensor grad, Tensor self) -> Tensor
        op_api: all_version
        gen_opapi:
          out:
            size: grad
            dtype: grad
          exec: aclnnFastGeluBackward
    ```

2. Load the `.so` file in the `__init__.py` file under the `cpp_extension_structured` directory.

    ```Python
    import pathlib
    import torch
    # Load the custom operator library
    def _load_opextension_so():
        so_dir = pathlib.Path(__file__).parents[0]
        so_files = list(so_dir.glob('custom_cpp_extension_structured_lib*.so'))
        if not so_files:
            raise FileNotFoundError(f"not find custom_cpp_extension_structured_lib*.so in {so_dir}")
        so_path = str(so_files[0])
        torch.ops.load_library(so_path)
    _load_opextension_so()
    ```

## Usage Example

After completing the operator adaptation development, you can call the custom operator through C++ extensions.

1. Complete the custom operator project creation, development, compilation, and deployment workflow. For details, see [CANN Ascend C Operator Development](https://gitcode.com/cann/asc-devkit/blob/9.2.0/docs/en/guide/getting_started/ascend_c_overview_and_learning_path.md).

2. Download the code sample.

    ```bash
    # Download the code sample
    git clone https://gitcode.com/Ascend/op-plugin
    # Go to the code directory
    cd op-plugin/examples/cpp_extension_structured
    ```

3. Complete operator adaptation. For details, see [Operator Adaptation Development](#operator-adaptation-development).

4. Run the following command to compile, install, and execute the test script:

    ```bash
    bash build_and_run.sh
    ```

    The following output indicates successful execution:

    ```output
    Ran xx tests in xx s
    OK
    ```
