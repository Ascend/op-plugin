# 算子适配开发及调用（结构化）

本样例演示如何通过YAML配置完成自定义NPU算子的结构化适配。该方式适用于aclnn接口与ATen IR语义一致，且适配层只需分配输出张量的场景。

## 算子适配开发

### 前提条件

在开始之前，请确保已完成以下环境的安装。

1. 请参考《[CANN 软件安装](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920/softwareinst/instg/instg_0000.html?OS=openEuler&InstallType=netyum)》，安装NPU驱动固件和CANN软件（Toolkit、ops和NNAL）。
2. 请参考[源码编译](https://gitcode.com/Ascend/pytorch/blob/master/docs/zh/installation_guide/building_from_source.md)完成PyTorch和TorchNPU的安装。

### 适配文件结构

```text
cpp_extension_structured/
├── cpp_extension_structured/
│   └── __init__.py                  # 构建用init文件
├── build_and_run.sh                  # 编译、安装及测试一键执行脚本
├── deprecated.yaml                   # 废弃API配置
├── gen.sh                            # 一键生成脚本：调用 torchnpugen 生成算子适配代码
├── setup.py                          # 项目构建脚本，用于编译生成 whl 包
├── npu_custom.yaml                   # 自定义算子 YAML（含前向/反向 ATen IR 与 aclnn 映射）
├── npu_custom_derivatives.yaml       # 前向/反向绑定配置
├── test_native_functions.yaml        # NPU backend 声明（生成 stub 等时会使用）
├── test/
│   └── test_npu_fast_gelu_custom.py  # 自定义算子测试脚本
└── README.zh-CN.md
```

### 操作步骤

> [!NOTE]
>
> 结构化适配暂未支持前反向绑定，用户可参考[cpp_extension_full/module](../cpp_extension_full/module/README.zh-CN.md)章节通过Python绑定。

1. 在示例工程根目录的`npu_custom.yaml`文件中完成结构化适配配置。

    - `func`：必填字符串，填写PyTorch侧暴露的算子签名，使用ATen IR格式。

    - `gen_opapi`：结构化代码生成配置，类型为映射。示例用`out`描述输出，`size`和`dtype`分别指定提供形状和数据类型的输入，如`self`或`grad`。

    - `exec`：`gen_opapi`中的字符串字段，指定实际调用的ACLNN接口名称。

    - `op_api`：配置接口启用的PyTorch版本。`all_version`表示配置中列出的所有版本。

    具体示例如下：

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

2. 在`cpp_extension_structured`目录下的`__init__.py`文件中，读取so文件。

    ```python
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

## 调用示例

完成了算子适配开发后，即可通过C++ extensions的方式调用自定义算子。

1. 完成自定义算子工程创建、算子开发及编译部署流程，具体可参考《[CANN Ascend C算子开发](https://gitcode.com/cann/asc-devkit/blob/9.2.0/docs/zh/guide/getting_started/ascend_c_overview_and_learning_path.md)》。

2. 下载示例代码。

    ```bash
    # 下载示例代码
    git clone https://gitcode.com/Ascend/op-plugin
    # 进入代码目录
    cd op-plugin/examples/cpp_extension_structured
    ```

3. 完成算子适配，具体可参考[适配开发](#算子适配开发)。

4. 执行如下命令，完成编译、安装、测试。

    ```bash
    bash build_and_run.sh
    ```

    得到结果如下即为执行成功。

    ```output
    Ran xx tests in xx s
    OK
    ```
