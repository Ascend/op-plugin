# 适配开发及调用

本文档介绍通过PyTorch的C++扩展实现自定义算子适配开发及调用的方法，说明算子注册与在eager、torch.compile模式下的调用步骤，适用于需要进行自定义算子适配开发的用户。

## 概述

本样例演示如何通过PyTorch的C++扩展注册自定义算子，并在eager和`torch.compile`模式下调用。图编译接口请参见[`torch.compile`文档](https://docs.pytorch.org/docs/stable/generated/torch.compile.html)。

## 目录结构介绍

```text
├── build_and_run.sh                // 自定义算子wheel包编译安装并执行用例的脚本
├── csrc                            // 算子适配层c++代码目录
│   ├── add_custom.cpp              // 自定义算子正反向适配代码以及绑定
│   ├── function.h                  // 正反向接口头文件
│   ├── pytorch_npu_helper.hpp      // 自定义算子调用和下发框架
│   └── registration.cpp            // 自定义算子aten ir注册文件
├── custom_ops                      // 自定义算子包python侧代码
│   ├── add_custom.py               // 提供自定义算子python调用接口
│   └── __init__.py                 // python初始化文件
├── setup.py                        // wheel包编译文件
└── test                            // 测试用例目录
    ├── test_add_custom_graph.py    // 执行torch.compile模式下用例脚本
    └── test_add_custom.py          // 执行eager模式下算子用例脚本
```

## 样例脚本build_and_run.sh关键步骤解析

  - 编译适配层代码并生成wheel包

    ```bash
    python3 setup.py build bdist_wheel
    ```

  - 安装编译生成的wheel包

    ```bash
    cd ${BASE_DIR}
    pip3 install dist/*.whl
    ```

## 自定义算子入图关键步骤解析

  可以在test_add_custom_graph.py文件查看相关注册实现。

  - 根据Ascend C工程产生的REG_OP算子原型填充torchair.ge.custom_op的参数。

    AddCustom的REG_OP原型为：

    ```cpp
    REG_OP(AddCustom)
        .INPUT(x, ge::TensorType::ALL())
        .INPUT(y, ge::TensorType::ALL())
        .OUTPUT(z, ge::TensorType::ALL())
        .OP_END_FACTORY_REG(AddCustom);
    ```

  - 注册自定义算子converter

    ```python
    from typing import Any
    from torchair import register_fx_node_ge_converter
    from torchair.ge import Tensor
    @register_fx_node_ge_converter(torch.ops.myops.add_custom.default)
    def convert_npu_add_custom(x: Tensor, y: Tensor, z: Tensor = None, meta_outputs: Any = None):
        return torchair.ge.custom_op(
            "AddCustom",
            inputs={"x": x, "y": y,},
            outputs=['z']
        )
    ```

## 运行样例算子

该样例脚本基于PyTorch 2.1、Python 3.9运行。

### 1.编译算子工程

运行此样例前，请参考[编译算子工程](https://gitee.com/ascend/samples/blob/master/operator/ascendc/0_introduction/1_add_frameworklaunch/README.md#operatorcompile)完成前期准备。

### 2.PyTorch调用的方式运行样例

  - 进入到样例目录

    以命令行方式下载样例代码，master分支为例。

    ```bash
    cd ${git_clone_path}/samples/operator/ascendc/0_introduction/1_add_frameworklaunch/CppExtensionInvocation
    ```

  - 样例执行

    样例执行过程中会自动生成测试数据，然后运行PyTorch样例，最后检验运行结果。具体过程可参见build_and_run.sh脚本。
    
    ```bash
    bash build_and_run.sh
    ```

#### 其他样例运行说明

  - 环境安装完成后，样例支持单独执行：eager模式与compile模式的测试用例

    - 执行PyTorch eager模式的自定义算子测试文件

      ```bash
      python3 test_add_custom.py
      ```

    - 执行PyTorch torch.compile模式的自定义算子测试文件

      ```bash
      python3 test_add_custom_graph.py
      ```

### 其他说明

    更加详细的PyTorch适配算子开发指导可以参考[op-plugin仓库Wiki](https://gitee.com/ascend/op-plugin/wikis)中的“算子适配开发指南”。

## 更新说明

| 时间       | 更新事项     |
| ---------- | ------------ |
| 2025/01/17 | 新增本readme |
