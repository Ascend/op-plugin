import unittest
import warnings

import torch
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests


def torch_version_ge(major, minor):
    parts = torch.__version__.split("+")[0].split(".")[:2]
    nums = []
    for part in parts:
        digits = ""
        for ch in part:
            if not ch.isdigit():
                break
            digits += ch
        nums.append(int(digits) if digits else 0)
    return tuple(nums) >= (major, minor)


class TestTopkZeroDim(TestCase):
    dtypes = (torch.float32, torch.float16, torch.bfloat16, torch.int64)

    def _scalar(self, dtype, device="npu", value=5):
        if dtype.is_floating_point:
            return torch.tensor(float(value), dtype=dtype, device=device)
        return torch.tensor(value, dtype=dtype, device=device)

    def test_scalar_k0_k1_matches_cpu(self):
        for dtype in self.dtypes:
            for k in (0, 1):
                for dim in (0, -1):
                    for largest in (True, False):
                        for sorted_ in (True, False):
                            cpu_x = self._scalar(dtype, "cpu")
                            npu_x = cpu_x.npu()
                            cpu_v, cpu_i = torch.topk(cpu_x, k, dim=dim, largest=largest, sorted=sorted_)
                            npu_v, npu_i = torch.topk(npu_x, k, dim=dim, largest=largest, sorted=sorted_)
                            self.assertEqual(npu_v.shape, cpu_v.shape)
                            self.assertEqual(npu_v.dtype, cpu_v.dtype)
                            self.assertEqual(npu_i.shape, cpu_i.shape)
                            self.assertEqual(npu_i.dtype, torch.long)
                            self.assertEqual(npu_v.cpu(), cpu_v)
                            self.assertEqual(npu_i.cpu(), cpu_i)

    def test_scalar_out_matches_cpu(self):
        cpu_x = torch.tensor(5.0)
        npu_x = cpu_x.npu()
        values = torch.empty((), dtype=torch.float32, device="npu")
        indices = torch.empty((), dtype=torch.long, device="npu")
        out_v, out_i = torch.topk(npu_x, 1, out=(values, indices))
        cpu_v, cpu_i = torch.topk(cpu_x, 1, out=(torch.empty(()), torch.empty((), dtype=torch.long)))
        self.assertIs(out_v, values)
        self.assertIs(out_i, indices)
        self.assertEqual(out_v.shape, torch.Size([]))
        self.assertEqual(out_i.shape, torch.Size([]))
        self.assertEqual(out_v.cpu(), cpu_v)
        self.assertEqual(out_i.cpu(), cpu_i)

    def test_scalar_out_resize_warns(self):
        npu_x = torch.tensor(5.0, device="npu")
        values = torch.empty((1,), dtype=torch.float32, device="npu")
        indices = torch.empty((1,), dtype=torch.long, device="npu")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out_v, out_i = torch.topk(npu_x, 1, out=(values, indices))
        resize_warnings = [
            str(w.message) for w in caught if "was resized since it had shape" in str(w.message)
        ]
        self.assertEqual(len(resize_warnings), 2)
        self.assertEqual(out_v.shape, torch.Size([]))
        self.assertEqual(out_i.shape, torch.Size([]))
        self.assertEqual(out_v.cpu(), torch.tensor(5.0))
        self.assertEqual(out_i.cpu(), torch.tensor(0))

    def test_scalar_out_dtype_mismatch(self):
        npu_x = torch.tensor(5.0, device="npu")
        with self.assertRaisesRegex(
            RuntimeError, r"Expected out tensor to have dtype float, but got double instead"
        ):
            torch.topk(
                npu_x,
                1,
                out=(
                    torch.empty((), dtype=torch.float64, device="npu"),
                    torch.empty((), dtype=torch.long, device="npu"),
                ),
            )
        with self.assertRaisesRegex(
            RuntimeError, r"Expected out tensor to have dtype long int, but got int instead"
        ):
            torch.topk(
                npu_x,
                1,
                out=(
                    torch.empty((), dtype=torch.float32, device="npu"),
                    torch.empty((), dtype=torch.int32, device="npu"),
                ),
            )

    def test_scalar_out_device_mismatch(self):
        npu_x = torch.tensor(5.0, device="npu")
        with self.assertRaisesRegex(RuntimeError, r"Expected all tensors to be on the same device"):
            torch.topk(
                npu_x,
                1,
                out=(
                    torch.empty(()),
                    torch.empty((), dtype=torch.long, device="npu"),
                ),
            )

    def test_scalar_dim_out_of_range(self):
        npu_x = torch.tensor(5.0, device="npu")
        with self.assertRaisesRegex(
            IndexError, r"Dimension out of range \(expected to be in range of \[-1, 0\], but got 1\)"
        ):
            torch.topk(npu_x, 1, dim=1)
        with self.assertRaisesRegex(
            IndexError, r"Dimension out of range \(expected to be in range of \[-1, 0\], but got -2\)"
        ):
            torch.topk(npu_x, 1, dim=-2)

    def test_k_out_of_range(self):
        for npu_x in (torch.tensor(5.0, device="npu"), torch.tensor([5.0], device="npu")):
            for k in (-1, 2):
                with self.assertRaisesRegex(RuntimeError, r"selected index k out of range"):
                    torch.topk(npu_x, k)
        y = torch.tensor([1.0, 3.0, 2.0], device="npu")
        for k in (-1, 4):
            with self.assertRaisesRegex(RuntimeError, r"selected index k out of range"):
                torch.topk(y, k)

    @unittest.skipIf(
        not torch_version_ge(2, 9),
        "topk rejects complex/bool dtypes in meta only from PyTorch 2.9",
    )
    def test_unsupported_dtypes(self):
        if torch_version_ge(2, 16):
            complex_err, complex_msg = TypeError, r"topk does not support complex dtypes(?! on CPU)"
            bool_err, bool_msg = NotImplementedError, r"topk does not support bool dtypes(?! on CPU)"
        elif torch_version_ge(2, 15):
            complex_err, complex_msg = TypeError, r" topk does not support complex dtypes on CPU"
            bool_err, bool_msg = NotImplementedError, r"topk does not support bool dtypes on CPU"
        else:
            complex_err, complex_msg = RuntimeError, r" topk does not support complex dtypes on CPU"
            bool_err, bool_msg = RuntimeError, r"topk does not support bool dtypes on CPU"
        for x in (
            torch.tensor(1 + 2j, dtype=torch.complex64, device="npu"),
            torch.tensor([1 + 2j], dtype=torch.complex64, device="npu"),
        ):
            with self.assertRaisesRegex(complex_err, complex_msg):
                torch.topk(x, 1)
        for x in (
            torch.tensor(True, dtype=torch.bool, device="npu"),
            torch.tensor([True, False], dtype=torch.bool, device="npu"),
        ):
            with self.assertRaisesRegex(bool_err, bool_msg):
                torch.topk(x, 1)

    def test_non_scalar_matches_cpu(self):
        cpu_x = torch.tensor([[3.0, 1.0, 2.0], [0.5, 4.0, -1.0]])
        npu_x = cpu_x.npu()
        for dim in (0, 1, -1):
            cpu_v, cpu_i = torch.topk(cpu_x, 2, dim=dim)
            npu_v, npu_i = torch.topk(npu_x, 2, dim=dim)
            self.assertEqual(npu_v.cpu(), cpu_v)
            self.assertEqual(npu_i.cpu(), cpu_i)

    def test_scalar_backward(self):
        x = torch.tensor(5.0, device="npu", requires_grad=True)
        values, indices = torch.topk(x, 1)
        self.assertTrue(values.requires_grad)
        self.assertFalse(indices.requires_grad)
        values.sum().backward()
        self.assertEqual(x.grad.cpu(), torch.tensor(1.0))


if __name__ == "__main__":
    run_tests()
