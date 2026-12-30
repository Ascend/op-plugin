import unittest

import torch
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests


@unittest.skipUnless(torch.npu.is_available(), "requires NPU")
class TestNansumIntegral(TestCase):

    def _make_input(self, dtype):
        if dtype == torch.bool:
            return torch.tensor([[True, False, True], [False, True, True]])
        values = [[1, 2, 3], [4, 5, 6]] if dtype == torch.uint8 else [[1, -2, 3], [-4, 5, 6]]
        return torch.tensor(values, dtype=dtype)

    def test_nansum_integral_functional(self):
        for dtype in (torch.bool, torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64):
            cpu_input = self._make_input(dtype)
            npu_input = cpu_input.npu()
            for dim in (None, 0, 1, (0, 1), []):
                for keepdim in (False, True):
                    cpu_output = torch.nansum(cpu_input, dim=dim, keepdim=keepdim)
                    npu_output = torch.nansum(npu_input, dim=dim, keepdim=keepdim)
                    self.assertEqual(cpu_output.dtype, npu_output.dtype)
                    self.assertEqual(cpu_output, npu_output.cpu())

    def test_nansum_integral_out(self):
        for dtype in (torch.bool, torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64):
            cpu_input = self._make_input(dtype)
            npu_input = cpu_input.npu()
            for dim in (None, 0, 1, (0, 1), []):
                for keepdim in (False, True):
                    expected = torch.nansum(cpu_input, dim=dim, keepdim=keepdim)
                    cpu_out = torch.empty_like(expected)
                    torch.nansum(cpu_input, dim=dim, keepdim=keepdim, out=cpu_out)
                    npu_out = torch.empty_like(expected).npu()
                    torch.nansum(npu_input, dim=dim, keepdim=keepdim, out=npu_out)
                    self.assertEqual(cpu_out.dtype, npu_out.dtype)
                    self.assertEqual(cpu_out, npu_out.cpu())

    def test_nansum_explicit_dtype_and_out_layout(self):
        cpu = self._make_input(torch.int16).repeat(2, 1, 1)
        npu = cpu.npu()
        for dtype in (torch.int32, torch.float32):
            expected = torch.nansum(cpu, dim=0, dtype=dtype)
            self.assertEqual(expected, torch.nansum(npu, dim=0, dtype=dtype).cpu())
            out = torch.empty((4, 2), dtype=dtype, device="npu")[1:].transpose(0, 1)
            def state(t):
                return (t.data_ptr(), t.stride(), t.storage_offset(), t.untyped_storage().nbytes())
            self.assertFalse(out.is_contiguous())
            before = state(out)
            self.assertIs(torch.nansum(npu, dim=0, dtype=dtype, out=out), out)
            self.assertEqual(state(out), before)
            self.assertEqual(expected, out.cpu())
            resized = torch.empty(0, dtype=dtype, device="npu")
            self.assertIs(torch.nansum(npu, dim=0, dtype=dtype, out=resized), resized)
            self.assertEqual(expected, resized.cpu())
            self.assertEqual(resized.stride(), expected.stride())
            self.assertEqual(resized.storage_offset(), 0)
            self.assertEqual(resized.untyped_storage().nbytes(), resized.numel() * resized.element_size())

    def test_nansum_empty_and_scalar(self):
        for cpu in (torch.empty((0, 3), dtype=torch.int32), torch.tensor(7, dtype=torch.int16)):
            for dim in (None, 0, []):
                expected = torch.nansum(cpu, dim=dim)
                npu = cpu.npu()
                self.assertEqual(expected, torch.nansum(npu, dim=dim).cpu())
                out = torch.full_like(expected, 99).npu()
                self.assertIs(torch.nansum(npu, dim=dim, out=out), out)
                self.assertEqual(expected, out.cpu())

    def test_nansum_float_nan(self):
        for dtype in (torch.float16, torch.float32):
            cpu = torch.tensor([[float("nan"), 2], [3, float("nan")]], dtype=dtype)
            expected = torch.nansum(cpu, dim=0)
            npu = cpu.npu()
            self.assertEqual(expected, torch.nansum(npu, dim=0).cpu())
            out = torch.empty_like(expected).npu()
            self.assertIs(torch.nansum(npu, dim=0, out=out), out)
            self.assertEqual(expected, out.cpu())


if __name__ == "__main__":
    run_tests()
