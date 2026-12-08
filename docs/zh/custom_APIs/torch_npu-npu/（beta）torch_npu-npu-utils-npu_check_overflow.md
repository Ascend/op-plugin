# （beta）torch_npu.npu.utils.npu_check_overflow

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id3 -->
<!-- npu="310p" id4 -->
- <term>Atlas推理系列产品</term>：支持
<!-- end id4 -->
<!-- npu="910" id5 -->
- <term>Atlas训练系列产品</term>：支持
<!-- end id5 -->

## 功能说明

检测梯度是否溢出。在INF_NAN模式下，检测输入`grad`是否溢出；在饱和模式下，通过检查硬件溢出标志位判断是否溢出。

## 函数原型

```python
torch_npu.npu.utils.npu_check_overflow(grad) -> bool
```

## 参数说明

**grad**（`Tensor`或`float`）：必选参数，待检测的输入，支持任意形状的`Tensor`或`float`标量。INF_NAN模式下判断输入中是否有`inf`或`nan`；饱和模式下忽略该输入，检查硬件溢出标志位。

## 返回值说明

`bool`

True表示溢出，False表示未溢出。

## 调用示例

```python
import torch
import torch_npu
import torch_npu.npu.utils as utils
from torch_npu.testing.testcase import TestCase, run_tests


class TestCheckOverFlow(TestCase):

    def test_check_over_flow(self):
        # 从float16最大的有限值开始，下一次加法将超出float16的表示范围。
        a = torch.full((1,), torch.finfo(torch.float16).max, dtype=torch.float16, device="npu")
        a = a + a
        ret = utils.npu_check_overflow(a)
        self.assertTrue(ret)
 
 
if __name__ == "__main__":
    run_tests()
```
