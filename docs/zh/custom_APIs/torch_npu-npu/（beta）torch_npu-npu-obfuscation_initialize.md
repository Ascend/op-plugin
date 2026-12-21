# （beta）torch_npu.npu.obfuscation_initialize

## 产品支持情况

<!-- npu="910b" id1 -->
- <term>Atlas A2系列产品</term>：支持
<!-- end id1 -->
<!-- npu="310p" id2 -->
- <term>Atlas推理系列产品</term>：支持
<!-- end id2 -->

## 功能说明

该接口用于完成PMCC（Privacy and Model Confidential Computing）模型混淆引擎的资源初始化，即与PMCC混淆引擎CA（普通OS中的Client Application）建立socket连接，对CA、TA（TEE OS中的Trusted Application）进行初始化，并返回socket连接符。
该接口针对PMCC业务，如下两种结果均符合预期：

* 如果部署PMCC特性，该接口返回响应结果。
* 未部署PMCC特性时，执行用例会返回错误码507018。

PMCC特性的部署流程如下：

1. 环境中存在NPU驱动和固件。
2. 安装AI混淆SDK，执行一键式部署脚本，该脚本会自动完成以下任务：
   * 配置kmsAgent。
   * 下发NPU证书。
   * 生成obf_sdk客户端证书。
   * 生成混淆因子绑定的PSK私钥。
3. 执行混淆因子注册脚本。

PMCC特性的详细部署流程请参考对应的部署指导手册。

## 函数原型

```python
torch_npu.npu.obfuscation_initialize(hidden_size, tp_rank, cmd, *, data_type=None, model_obf_seed_id=0, data_obf_seed_id=0, thread_num=4, obf_coefficient=1.0) -> Tensor
```

## 参数说明

- **hidden_size**（`int`）：必选参数，隐藏层的维度，数据类型为`int32`，支持输入范围为1-10000。
- **tp_rank**（`int`）：必选参数，张量并行TP Rank，数据类型为`int32`，支持输入范围为0-1024。
- **cmd**（`int`）：必选参数，资源初始化的指令编号，数据类型为`int32`。1表示普通模式初始化，2表示高精度模式初始化。
- **data_type**（`torch.dtype`）：关键字参数，指定Tensor的数据类型。初始化时需显式传入以下类型之一。
    <!-- npu="310p" id3 -->
    * <term>Atlas推理系列产品</term>：Tensor数据类型支持`torch.float16`、`torch.float32`、`torch.int8`。
    <!-- end id3 -->
    <!-- npu="910b" id4 -->
    * <term>Atlas A2系列产品</term>：Tensor数据类型支持`torch.float16`、`torch.float32`、`torch.bfloat16`、`torch.int8`。
    <!-- end id4 -->
- **model_obf_seed_id**（`int`）：可选参数，模型混淆因子id，用于`TA`从`TEE KMC`查询模型混淆因子，数据类型为`int32`，初始化时需填写已注册的有效混淆因子id。
- **data_obf_seed_id**（`int`）：可选参数，数据混淆因子id，用于`TA`从`TEE KMC`查询数据混淆因子，数据类型为`int32`，初始化时需填写已注册的有效混淆因子id。
- **thread_num**（`int`）：可选参数，`CA`/`TA`进行混淆处理使用的线程数，数据类型为`int32`，取值范围为{1, 2, 3, 4, 5, 6}，默认值为4。
- **obf_coefficient**（`float`）：可选参数，混淆系数，指定对输入数据进行混淆处理的比例。初始化时取值范围为`(0.0, 1.0]`，默认值为`1.0`，表示对全部输入数据进行混淆处理。

## 返回值说明

`Tensor`

返回shape为`(1,)`、数据类型为`torch.int32`的1D Tensor，表示socket连接符，供后续的模型混淆计算使用。释放资源时，将该返回值传给[torch_npu.npu.obfuscation_finalize](（beta）torch_npu-npu-obfuscation_finalize.md)。

## 调用示例

```python
import torch
import torch_npu


def initialize_example(model_obf_seed_id, data_obf_seed_id):
    # 由调用方传入已注册的两个混淆因子ID。
    torch.npu.set_device(0)
    hidden_size = 3584
    tp_rank = 0
    cmd = 1  # 普通模式初始化。
    return torch_npu.npu.obfuscation_initialize(
        hidden_size, tp_rank, cmd, data_type=torch.float16,
        model_obf_seed_id=model_obf_seed_id, data_obf_seed_id=data_obf_seed_id,
        thread_num=4, obf_coefficient=1.0,
    )
```
