import torch
import torch_npu
from torch_npu.testing.common_utils import SupportedDevices
from torch_npu.testing.testcase import TestCase, run_tests


class TestTernaryMemoryOverlap(TestCase):
    ops = (torch.addcmul, torch.addcdiv, torch.lerp)

    @staticmethod
    def _write(op, inputs, dst, inplace):
        if inplace:
            return getattr(dst, op.__name__ + "_")(*inputs[1:])
        return op(*inputs, out=dst)

    @SupportedDevices(['Ascend910B', 'Ascend910_93', 'Ascend950'])
    def test_neg_expanded_write(self):
        for op in self.ops:
            for inplace in (True, False):
                with self.subTest(op=op.__name__, inplace=inplace):
                    base = torch.ones(1, dtype=torch.float64, device="npu")
                    dst = base.expand(3, 3)
                    inputs = [torch.full_like(dst, value) for value in (1, 2, 0.5)]
                    with self.assertRaisesRegex(RuntimeError, "single memory location"):
                        self._write(op, inputs, dst, inplace)
                    self.assertEqual(base.cpu(), torch.ones(1, dtype=torch.float64))

    def _check_alias(self, layout):
        for op in self.ops:
            for inplace in (True, False):
                for index in range(1 if inplace else 0, 3):
                    with self.subTest(op=op.__name__, inplace=inplace, index=index, layout=layout):
                        before = torch.arange(1, 19, dtype=torch.float32)
                        base = before.npu()
                        dst = base[:9]
                        if layout == "transpose":
                            src = dst.view(3, 3)
                            dst = src.t()
                        elif layout == "shift":
                            src = base[1:10]
                        elif layout == "exact":
                            src = base[:9]
                        else:
                            src = base[9:]
                        inputs = [torch.full_like(dst, value) for value in (1, 2, 0.5)]
                        inputs[index] = src
                        if inplace:
                            inputs[0] = dst
                        if layout in ("shift", "transpose"):
                            with self.assertRaisesRegex(RuntimeError, "unsupported operation"):
                                self._write(op, inputs, dst, inplace)
                            self.assertEqual(base.cpu(), before)
                        else:
                            self._check_result(op, inputs, dst, inplace)
                            self.assertEqual(base[9:].cpu(), before[9:])

    def _check_result(self, op, inputs, dst, inplace):
        expected = op(*(tensor.cpu() for tensor in inputs))
        stride = dst.stride()
        result = self._write(op, inputs, dst, inplace)
        self.assertIs(result, dst)
        self.assertEqual(dst.stride(), stride)
        self.assertEqual(dst.dtype, expected.dtype)
        self.assertEqual(dst.cpu(), expected)

    @SupportedDevices(['Ascend910B', 'Ascend910_93', 'Ascend950'])
    def test_neg_partial_alias(self):
        self._check_alias("shift")
        self._check_alias("transpose")

    @SupportedDevices(['Ascend910B', 'Ascend910_93', 'Ascend950'])
    def test_legal_alias(self):
        self._check_alias("exact")
        self._check_alias("disjoint")

    @SupportedDevices(['Ascend910B', 'Ascend910_93', 'Ascend950'])
    def test_legal_layouts(self):
        for op in self.ops:
            for inplace in (True, False):
                targets = (
                    torch.ones((3, 3), device="npu").t(),
                    torch.ones(9, device="npu").as_strided((1, 9), (0, 1)),
                    torch.empty(0, device="npu"),
                )
                for dst in targets:
                    with self.subTest(op=op.__name__, inplace=inplace, size=dst.size()):
                        src = torch.full((1,), 2.0, device="npu").expand_as(dst)
                        inputs = [dst if inplace else torch.ones_like(dst), src, torch.full_like(dst, 0.5)]
                        self._check_result(op, inputs, dst, inplace)


if __name__ == "__main__":
    run_tests()
