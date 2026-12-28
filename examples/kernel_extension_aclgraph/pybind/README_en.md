# Custom Operator Direct Call and ACLGraph Integration

## Overview

This sample wraps the Ascend C operator as a Python interface through pybind11, and then registers the operator using `torch.library`. The sample demonstrates how to call the addition operator and in-place trigonometric operators in ACLGraph.

## Supported Products

- Atlas A3 training products/Atlas A3 inference products
- Atlas A2 training products/Atlas A2 inference products

## Directory Structure

```text
├── README_en.md                   // Sample project description
├── setup.py                    // Build configuration file
├── csrc
│   ├── add_custom.asc          // Add operator implementation and custom operator registration
│   ├── pybind11.asc            // pybind11 wrapper code
│   └── trig_inplace_custom.asc // In-place Trig operator implementation and custom operator registration
├── op_extension
│   ├── __init__.py             // Python initialization file
└── test
    ├── add_aclgraph_test.py    // ACLGraph test case for the Add operator
    └── trig_aclgraph_test.py   // ACLGraph test case for the in-place Trig operator
```

## Operator Description

### `Add` Operator

- Function

  Adds two input tensors and returns the result. The corresponding operator prototype is as follows:

  ```python
  ascendc_add(Tensor a, Tensor b) -> Tensor
  ```

- Specifications

  <table>
   <tr><td rowspan="1" align="center">Kernel Function Name</td><td colspan="4" align="center">add_custom</td></tr>
  <tr><td rowspan="3" align="center">Operator input</td><td align="center">Name</td><td align="center">Shape</td><td align="center">Data Type</td><td align="center">Data Layout</td></tr>
  <tr><td align="center">a</td><td align="center">(8, 2048)</td><td align="center">int</td><td align="center">ND</td></tr>
  <tr><td align="center">b</td><td align="center">(8, 2048)</td><td align="center">int</td><td align="center">ND</td></tr>
  <tr><td rowspan="1" align="center">Operator output</td><td align="center">z</td><td align="center">(8, 2048)</td><td align="center">int</td><td align="center">ND</td></tr>
  </table>

### In-place `Trig` Operator

- Function

  The input parameters of this operator are `x`, `out_sin`, and `out_cos`. After the operator is called, `out_sin` is modified in place to store the result of `sin(x)`, `out_cos` is modified in place to store the result of `cos(x)`, and the result of `tan(x)` is returned. The corresponding operator prototype is as follows:

  ```python
  ascendc_trig(Tensor x, Tensor(a!) out_sin, Tensor(b!) out_cos) -> Tensor
  ```

- Specifications

  <table>
  <tr><td rowspan="1" align="center">Kernel Function Name</td><td colspan="4" align="center">trig_inplace_custom</td></tr>
  <tr><td rowspan="4" align="center">Operator input</td><td align="center">Name</td><td align="center">Shape</td><td align="center">Data Type</td><td align="center">Data Layout</td></tr>
  <tr><td align="center">x</td><td align="center">(8, 2048)</td><td align="center">float</td><td align="center">ND</td></tr>
  <tr><td align="center">out_sin</td><td align="center">(8, 2048)</td><td align="center">float</td><td align="center">ND</td></tr>
  <tr><td align="center">out_cos</td><td align="center">(8, 2048)</td><td align="center">float</td><td align="center">ND</td></tr>
  <tr><td rowspan="3" align="center">Operator output</td><td align="center">out_sin</td><td align="center">(8, 2048)</td><td align="center">float</td><td align="center">ND</td></tr>
  <tr><td align="center">out_cos</td><td align="center">(8, 2048)</td><td align="center">float</td><td align="center">ND</td></tr>
  <tr><td align="center">out_tan</td><td align="center">(8, 2048)</td><td align="center">float</td><td align="center">ND</td></tr>
  </table>

## Code Implementation

- Using the `Add` operator as an example, this sample defines a namespace named `ascendc_ops` in the `*.asc` file and registers the `ascendc_add` function within the namespace. Within the `ascendc_add` function, the current NPU stream is obtained through `c10_npu::getCurrentNPUStream()`, and the custom kernel function `add_custom` is launched by using the kernel launch syntax `<<<>>>` to execute the operator on the NPU.

    ```c++
      add_custom<<<blockDim, nullptr, aclStream>>>(xGm, yGm, zGm, totalLength);
    ```

- The `pybind11.asc` file uses the `pybind11` library to encapsulate C++ code into a Python module, which can be imported and used on the Python side by using an `import` statement. For example:

  ```c++
  PYBIND11_MODULE(custom_ops, m)
  {
      // Returns the element-wise sum of the two input tensors.
      m.def("run_add_custom", &ascendc_ops::run_add_custom, "");
      // Writes the sin and cos results to out_sin and out_cos, respectively, and returns the tan result.
      m.def("run_trig_custom", &ascendc_ops::run_trig_custom, "");
  }
  ```

- On the Python side, the operator logic is bound to a specific `DispatchKey` (the PyTorch device dispatch identifier) using `torch.library`. For NPU devices, the operator implementation must be registered to the dedicated `PrivateUse1` dispatch key. For example:

  ```python
  ascendc_ops = library.Library("ascendc_ops", "DEF")

  ascendc_ops.define("ascendc_add(Tensor a, Tensor b) -> Tensor")

  @library.impl(ascendc_ops, "ascendc_add", "PrivateUse1")
  def add_custom_ops(a, b):
      return custom_ops.run_add_custom(a, b)
  ```

- Register the meta function.
  Registering a meta function enables the `FakeTensor` pipeline, which is required for features such as `fx` and `compile`. In this sample, the registration code at the beginning of `add_aclgraph_test.py` is as follows:

  ```python
  @library.impl(ascendc_ops, "ascendc_add", "Meta")
  def ascendc_add_meta(a, b):
      return torch.empty_like(a)
  ```

- Call `aclgraph`.
  The [code sample](./test/add_aclgraph_test.py) demonstrates three ways to enable `aclgraph`. The numerical correctness of the custom operator is validated by comparing NPU outputs with the CPU standard addition results.

1. torch.npu.NPUGraph()
2. torch.npu.make_graphed_callables
3. backend="npugraph_ex"

## Build and Execution

Perform the following steps in the root directory of this sample to build and run the operator.

- Set up the environment.

1. For detailed installation steps for PyTorch and TorchNPU, refer to the [TorchNPU
   Software Installation Guide](https://www.hiascend.com/document/detail/en/Pytorch/720/configandinstg/instg/insg_0001.html), which provides detailed installation steps for PyTorch and TorchNPU.

   This sample requires PyTorch 2.6.0 or later, and support for `backend="npugraph_ex"` requires TorchNPU 7.3.0 or later.
2. Install the CANN Toolkit package based on the actual environment. This sample requires version 8.5.0 or later. For installation details, see the [CANN Software Installation Guide](https://www.hiascend.com/document/redirect/CannCommunityInstSoftware).
3. Install the CANN OPS package based on the actual environment. Download the appropriate package based on your hardware model and system architecture by using the [Download Link](https://ascend.devcloud.huaweicloud.com/cann/run/software/8.5.0-beta.1), and run the following commands:

   ```bash
   # Ensure the installer has execute permission
   chmod +x Ascend-cann-${soc_name}-ops_${cann_version}_linux-${arch}.run
   # Installation command
   ./Ascend-cann-${soc_name}-ops_${cann_version}_linux-${arch}.run  --install --quiet --install-path=${install_path}
   ```

   - After downloading the corresponding series of CANN ops packages, replace `${soc_name}` with the part of the actual file name between `Ascend-cann-` and `-ops_`, for example, `910b`, `A3`, or `950`.
   - `${install_path}`: Installation path, which must be the same as the Toolkit installation path. The default path is `/usr/local/Ascend`.

- Configure environment variables.

  Configure the environment variables based on the installation path of the CANN development toolkit on your system.

    ```bash
    source ${install_path}/ascend-toolkit/set_env.sh
    ```

- Execute the code sample.

  Refer to the [Common compilation options](https://www.hiascend.com/document/detail/en/canncommercial/850/opdevg/BishengCompiler/atlas_bisheng_10_0010.html) table to modify the `--npu-arch` option in [setup.py](./setup.py) according to the actual Ascend AI processor architecture. Then, run the following commands:

  ```bash
  python setup.py bdist_wheel
  pip install dist/*.whl --force-reinstall
  cd test
  python ./add_aclgraph_test.py
  ```

Output similar to the following indicates that the precision comparison is successful:

```output
Ran * test in **s.
OK
```
