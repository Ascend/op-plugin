import torch
import torch_npu
from torch_npu.testing.common_utils import SupportedDevices
from torch_npu.testing.testcase import TestCase, run_tests


class TestMulScalarOverlap(TestCase):
    @SupportedDevices(['Ascend910B', 'Ascend910_93', 'Ascend950'])
    def test_mul_scalar_internal_overlap(self):
        for device in ("cpu", "npu"):
            for dtype in (torch.float16, torch.float32, torch.int32):
                with self.subTest(device=device, dtype=dtype):
                    base = torch.ones((7, 19), dtype=dtype, device=device)
                    with self.assertRaisesRegex(RuntimeError, "single memory location"):
                        base.expand(2, 7, 19).mul_(2)
                    self.assertEqual(base.cpu(), torch.ones((7, 19), dtype=dtype))

    @SupportedDevices(['Ascend910B', 'Ascend910_93', 'Ascend950'])
    def test_foreach_mul_internal_overlap_order(self):
        for device in ("cpu", "npu"):
            for scalarlist in (False, True):
                for include_base in (False, True):
                    with self.subTest(device=device, scalarlist=scalarlist, include_base=include_base):
                        base = torch.ones((7, 19), device=device)
                        tensors = [base] if include_base else []
                        tensors.append(base.expand(2, 7, 19))
                        with self.assertRaisesRegex(RuntimeError, "single memory location"):
                            if scalarlist:
                                torch.ops.aten._foreach_mul_.ScalarList(tensors, [2.0] * len(tensors))
                            else:
                                torch.ops.aten._foreach_mul_.Scalar(tensors, 2.0)
                        expected = torch.full((7, 19), 2.0 if include_base else 1.0)
                        self.assertEqual(base.cpu(), expected)

    @SupportedDevices(['Ascend910B', 'Ascend910_93', 'Ascend950'])
    def test_mul_scalar_legal_layouts(self):
        for device in ("cpu", "npu"):
            tensors = (
                torch.ones((7, 19), device=device).t(),
                torch.ones((1, 19), device=device).as_strided((1, 19), (0, 1)),
                torch.ones((0, 19), device=device),
            )
            for tensor in tensors:
                expected = tensor.cpu() * 2
                tensor.mul_(2.0)
                self.assertEqual(tensor.cpu(), expected)
            base = torch.ones((7, 19), device=device)
            result = base.expand(2, 7, 19) * 2
            self.assertEqual(result.cpu(), torch.full((2, 7, 19), 2.0))
            torch.ops.aten._foreach_mul_.Scalar([base, base], 2.0)


if __name__ == "__main__":
    run_tests()
