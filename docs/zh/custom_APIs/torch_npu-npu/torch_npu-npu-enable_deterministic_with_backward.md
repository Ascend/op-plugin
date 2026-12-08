# torch_npu.npu.enable_deterministic_with_backward

## 产品支持情况

<!-- npu="A3" id1 -->
- <term>Atlas A3系列产品</term>：支持
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2系列产品</term>：支持
<!-- end id2 -->
<!-- npu="310p" id3 -->
- <term>Atlas推理系列产品</term>：支持
<!-- end id3 -->
<!-- npu="910" id4 -->
- <term>Atlas训练系列产品</term>：支持
<!-- end id4 -->
<!-- npu="310b" id5 -->
- <term>Atlas 200I/500 A2推理产品</term>：支持
<!-- end id5 -->

## 功能说明

- 开启“确定性”功能。确定性算法是指在模型的前向传播过程中，每次输入相同，输出也相同。
- 确定性算法可以避免模型在每次前向传播时产生的小随机误差累积，在需要重复测试或比较模型性能时非常有用。

## 函数原型

```python
torch_npu.npu.enable_deterministic_with_backward(tensor) -> Tensor
```

## 参数说明

**tensor** (`Tensor`)：必选参数，待插入确定性标记的张量，需为训练网络中可传递且与整网`output`有关联的变量。该接口为透明传输接口，不做数据处理，支持的数据类型和数据格式为PyTorch在各芯片上可支持的数据类型和数据格式，无接口级别的约束。

## 返回值说明

`Tensor`

代表`enable_deterministic_with_backward`的计算结果。

## 约束说明

- 入参`tensor`需要是训练网络中可以传递下去且与整网的`output`有关联的`tensor`变量，否则无法进行反向设置确定性能力。
- 不支持图模式。

## 调用示例

单算子模式调用：

```python
import unittest
import torch
import torch.nn as nn
import torch_npu



# 在NPU模型的前向传播中插入确定性标记。
class DeterministicBackwardTest(unittest.TestCase):
    def test_enable_to_disable_deterministic_algorithms(self):
        target_dtype = torch.float16

        class DeterministicModel(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x, y):
                x = x + 1
                # 前向传递张量，这个标记用于在反向传播到此处时开启确定性。
                x = torch_npu.npu.enable_deterministic_with_backward(x)
                add4 = x + y
                add1 = sum(add4)
                # 反向传播到此处后关闭确定性，恢复默认的全局开关状态。
                add1 = torch_npu.npu.disable_deterministic_with_backward(add1)
                add6 = add1 + add1
                return add6

        device = torch.device("npu:0")
        model = DeterministicModel()
        npu_mode = model.to(device)

        ins1 = torch.ones((2, 2), requires_grad=True).to(target_dtype).npu()
        ins2 = torch.ones((2, 2), requires_grad=True).to(target_dtype).npu()
        output_data = npu_mode(ins1, ins2)
        self.assertEqual(False, torch.are_deterministic_algorithms_enabled())

        loss_fn = nn.MSELoss()
        target_data = torch.randn_like(output_data)
        loss = loss_fn(output_data, target_data)
        loss.backward()
        self.assertEqual(False, torch.are_deterministic_algorithms_enabled())


if __name__ == "__main__":
    unittest.main()

```

输出示例如下：

```text
----------------------------------------------------------------------
Ran 1 test in 4.636s

OK
```
