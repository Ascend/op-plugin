# (beta) torch_npu.npu.utils.npu_check_overflow

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id3 -->
<!-- npu="310p" id4 -->
- <term>Atlas inference products</term>: Supported
<!-- end id4 -->
<!-- npu="910" id5 -->
- <term>Atlas training products</term>: Supported
<!-- end id5 -->

## Function

Checks whether the gradient has overflowed. In `INF_NAN` mode, it checks whether the input `grad` has overflowed. In saturation mode, it determines overflow by checking the hardware overflow flag.

## Prototype

```python
torch_npu.npu.utils.npu_check_overflow(grad) -> bool
```

## Parameters

**`grad`** (`Tensor` or `float`): Determines whether there is an `inf` or `nan` in the input in `INF_NAN` mode; in saturation mode, ignores the input and checks the hardware overflow flag.

## Return Values

`bool`

`True` indicates overflow, `False` indicates no overflow.

## Example

```python
import torch
import torch_npu
import torch_npu.npu.utils as utils
from torch_npu.testing.testcase import TestCase, run_tests


class TestCheckOverFlow(TestCase):

    def test_check_over_flow(self):
        # Starting from the largest finite value of float16, the next addition will exceed the representable range of float16.
        a = torch.full((1,), torch.finfo(torch.float16).max, dtype=torch.float16, device="npu")
        a = a + a
        ret = utils.npu_check_overflow(a)
        self.assertTrue(ret)


if __name__ == "__main__":
    run_tests()
```
