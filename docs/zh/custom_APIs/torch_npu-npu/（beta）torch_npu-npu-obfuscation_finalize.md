# （beta）torch_npu.npu.obfuscation_finalize

## 产品支持情况

<!-- npu="910b" id1 -->
- <term>Atlas A2系列产品</term>：支持
<!-- end id1 -->
<!-- npu="310p" id2 -->
- <term>Atlas推理系列产品 </term>：支持
<!-- end id2 -->

## 功能说明

该接口用于完成PMCC（Privacy and Model Confidential Computing）模型混淆引擎的资源释放，即与PMCC混淆引擎CA（普通OS中的Client Application）断开socket连接。
该接口针对PMCC业务，如下两种结果均符合预期：

* 如果部署PMCC特性，该接口返回响应结果。
* 未部署PMCC特性时，执行该接口会返回错误码507018。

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
torch_npu.npu.obfuscation_finalize(fd_to_close) -> Tensor
```

## 参数说明

**fd_to_close**（`Tensor`）：必选参数，填写调用[obfuscation_initialize](（beta）torch_npu-npu-obfuscation_initialize.md)接口返回的socket连接符，数据类型为`torch.int32`，仅支持该接口的返回值，不支持自定义数值。

## 返回值说明

`Tensor`

代表关闭socket连接后的结果，1D、shape为(1)、数据类型为`torch.int32`。

## 调用示例

```python
import torch
import torch_npu


def finalize_example(model_obf_seed_id, data_obf_seed_id):
    # 浮点推理模式初始化使用已注册的模型和数据混淆因子ID。
    torch.npu.set_device(0)
    hidden_size = 3584
    tp_rank = 0
    cmd = 1
    fd = torch_npu.npu.obfuscation_initialize(
        hidden_size, tp_rank, cmd, data_type=torch.bfloat16,
        model_obf_seed_id=model_obf_seed_id, data_obf_seed_id=data_obf_seed_id,
        thread_num=4, obf_coefficient=1.0,
    )
    # 用初始化返回的socket连接符释放连接资源。
    return torch_npu.npu.obfuscation_finalize(fd)
```
