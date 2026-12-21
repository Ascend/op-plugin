
# （beta）torch_npu.npu.obfuscation_calculate

## 产品支持情况

<!-- npu="910b" id1 -->
- <term>Atlas A2系列产品</term>：支持
<!-- end id1 -->
<!-- npu="310p" id2 -->
- <term>Atlas推理系列产品</term>：支持
<!-- end id2 -->

## 功能说明

该接口用于将张量`x`和配置参数（如`param`）发送至PMCC（Privacy and Model Confidential Computing）混淆引擎。引擎的CA（普通OS中的Client Application）模块调用TA（TEE OS中的Trusted Application）模块，进行张量混淆处理，最终返回混淆结果。
该接口针对PMCC业务，如下两种结果均符合预期：

* 如果部署PMCC特性，该接口返回响应结果。
* 未部署PMCC特性时，执行用例会返回错误码507018。

PMCC特性的部署流程如下：

1. 环境中存在NPU驱动和固件。
2. 安装AI混淆SDK，执行一键式部署脚本，该脚本会自动完成以下任务：
   * 配置kmsAgent。
   * 下发NPU证书。
   * 生成obf_sdk客户端证书。
   * 生成混淆因子绑定的psk私钥。
3. 执行混淆因子注册脚本。

PMCC特性的详细部署流程请参考对应的部署指导手册。

## 函数原型

```python
torch_npu.npu.obfuscation_calculate(fd, x, param, obf_coefficient) -> Tensor
```

## 参数说明

- **fd**（`Tensor`）：必选参数，必须取[obfuscation_initialize](（beta）torch_npu-npu-obfuscation_initialize.md)接口返回的连接符（1D、shape为(1)、数据类型为`torch.int32`的`Tensor`），仅在资源初始化完成后可用，执行资源释放（cmd=3）后该连接符失效不可继续使用。
- **x**（`Tensor`）：必选参数，待混淆处理的`Tensor`输入，对`Tensor`维度不作限制，shape为(*, ..., hiddenSize)，即最后一维的size是[obfuscation_initialize](（beta）torch_npu-npu-obfuscation_initialize.md)的入参`hidden_size`。数据格式支持ND。
    <!-- npu="310p" id3 -->
    * <term>Atlas推理系列产品</term>：数据类型支持`torch.float16`、`torch.float32`、`torch.int8`。
    <!-- end id3 -->
    <!-- npu="910b" id4 -->
    * <term>Atlas A2系列产品</term>：数据类型支持`torch.float16`、`torch.float32`、`torch.bfloat16`、`torch.int8`。
    <!-- end id4 -->
- **param**（`Tensor`）：必选参数，张量`x`的最后一维的维度，需传入1D、shape为(1)、数据类型为`torch.int32`的`Tensor`，取值必须等于`x`最后一维的size，device与`x`保持一致。
- **obf_coefficient**（`float`）：可选参数，混淆系数，支持输入范围为(0.0, 1.0]，默认值1.0。

## 返回值说明

`Tensor`

代表`obfuscation_calculate`的计算结果，输出数据类型及shape与`x`相同。

## 调用示例

```python
import torch
import torch_npu


def calculate_example(model_obf_seed_id, data_obf_seed_id):
    # 在已部署PMCC的环境中，传入已注册的模型和数据混淆因子ID。
    device = "npu:0"
    torch.npu.set_device(device)
    hidden_size = 3584
    num_tokens = 1024
    tp_rank = 0
    cmd = 1  # 浮点推理模式初始化。
    data_type = torch.bfloat16
    obf_coefficient = 1.0
    hidden_states = torch.randn(num_tokens, hidden_size, dtype=data_type, device=device)
    # param提供随后混淆计算所用的隐藏维度。
    param = torch.tensor([hidden_size], dtype=torch.int32, device=device)
    fd = torch_npu.npu.obfuscation_initialize(
        hidden_size, tp_rank, cmd, data_type=data_type,
        model_obf_seed_id=model_obf_seed_id, data_obf_seed_id=data_obf_seed_id,
        thread_num=4, obf_coefficient=obf_coefficient,
    )
    try:
        # 返回与hidden_states形状、数据类型相同的混淆结果。
        return torch_npu.npu.obfuscation_calculate(
            fd, hidden_states, param, obf_coefficient=obf_coefficient,
        )
    finally:
        torch_npu.npu.obfuscation_finalize(fd)
```
