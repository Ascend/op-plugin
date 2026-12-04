import unittest

import torch

import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests


class TestClampBoundOverflow(TestCase):
    # An integral bound outside the representable range must behave like no bound at all when
    # applying it cannot change any element, and must raise in the opposite case. Float bounds
    # promote the result and are not reconciled.
    dtypes = [torch.uint8, torch.int8, torch.int16, torch.int32]

    def _make_tensors(self, dtype):
        info = torch.iinfo(dtype)
        x_cpu = torch.tensor([info.min, 0, info.max], dtype=dtype)
        return info, x_cpu, x_cpu.npu()

    def _assert_equal(self, expected, actual):
        self.assertRtolEqual(expected.numpy(), actual.cpu().numpy())

    def test_clamp_noop_direction(self):
        for dtype in self.dtypes:
            info, x_cpu, x_npu = self._make_tensors(dtype)
            min_below_range = info.min - 1
            max_above_range = info.max + 1

            self._assert_equal(x_cpu, torch.clamp(x_npu, min=min_below_range))
            self._assert_equal(x_cpu, torch.clamp(x_npu, max=max_above_range))
            self._assert_equal(x_cpu, torch.clamp_min(x_npu, min_below_range))
            self._assert_equal(x_cpu, torch.clamp_max(x_npu, max_above_range))
            self._assert_equal(
                x_cpu, torch.nn.functional.hardtanh(x_npu, min_below_range, max_above_range))

            out = torch.empty_like(x_npu)
            torch.clamp(x_npu, min=min_below_range, max=max_above_range, out=out)
            self._assert_equal(x_cpu, out)
            torch.clamp_min(x_npu, min_below_range, out=out)
            self._assert_equal(x_cpu, out)
            torch.clamp_max(x_npu, max_above_range, out=out)
            self._assert_equal(x_cpu, out)

            inplace = x_npu.clone()
            inplace.clamp_(min=min_below_range, max=max_above_range)
            self._assert_equal(x_cpu, inplace)
            inplace = x_npu.clone()
            inplace.clamp_min_(min_below_range)
            self._assert_equal(x_cpu, inplace)
            inplace = x_npu.clone()
            inplace.clamp_max_(max_above_range)
            self._assert_equal(x_cpu, inplace)
            inplace = x_npu.clone()
            torch.nn.functional.hardtanh_(inplace, min_below_range, max_above_range)
            self._assert_equal(x_cpu, inplace)

    def test_clamp_out_of_range_direction_raises(self):
        for dtype in self.dtypes:
            info, _, x_npu = self._make_tensors(dtype)
            min_below_range = info.min - 1
            max_above_range = info.max + 1
            out = torch.empty_like(x_npu)

            with self.assertRaisesRegex(RuntimeError, "outside the representable range"):
                torch.clamp(x_npu, min=max_above_range)
            with self.assertRaisesRegex(RuntimeError, "outside the representable range"):
                torch.clamp(x_npu, max=min_below_range)
            with self.assertRaisesRegex(RuntimeError, "outside the representable range"):
                torch.clamp_min(x_npu, max_above_range)
            with self.assertRaisesRegex(RuntimeError, "outside the representable range"):
                torch.clamp_max(x_npu, min_below_range)
            with self.assertRaisesRegex(RuntimeError, "outside the representable range"):
                torch.clamp(x_npu, min=max_above_range, out=out)
            with self.assertRaisesRegex(RuntimeError, "outside the representable range"):
                torch.clamp_max(x_npu, min_below_range, out=out)
            with self.assertRaisesRegex(RuntimeError, "outside the representable range"):
                torch.nn.functional.hardtanh(x_npu, min_below_range, min_below_range)
            inplace = x_npu.clone()
            with self.assertRaisesRegex(RuntimeError, "outside the representable range"):
                inplace.clamp_min_(max_above_range)

    def test_clamp_int64_bounds(self):
        info = torch.iinfo(torch.int64)
        x_cpu = torch.tensor([info.min, 0, info.max], dtype=torch.int64)
        x_npu = x_cpu.npu()

        # In-range bounds also exercise single-sided clamp.
        self._assert_equal(torch.clamp_min(x_cpu, 0), torch.clamp_min(x_npu, 0))
        self._assert_equal(torch.clamp_max(x_cpu, 0), torch.clamp_max(x_npu, 0))
        self._assert_equal(torch.clamp_min(x_cpu, info.min), torch.clamp_min(x_npu, info.min))
        self._assert_equal(torch.clamp_max(x_cpu, info.min), torch.clamp_max(x_npu, info.min))

        # Python integers above INT64_MAX arrive as UInt64 bounds.
        self._assert_equal(x_cpu, torch.clamp(x_npu, max=2 ** 63))
        self._assert_equal(x_cpu, torch.clamp_max(x_npu, 2 ** 63))
        with self.assertRaisesRegex(RuntimeError, "outside the representable range"):
            torch.clamp_min(x_npu, 2 ** 63)

    def test_inplace_promotion_raises(self):
        x_npu = torch.tensor([-128, 0, 100], dtype=torch.int8).npu()
        with self.assertRaisesRegex(RuntimeError, "can't be cast to the desired output type"):
            x_npu.clamp_(min=1.5)
        with self.assertRaisesRegex(RuntimeError, "can't be cast to the desired output type"):
            x_npu.clamp_min_(1.5)
        with self.assertRaisesRegex(RuntimeError, "can't be cast to the desired output type"):
            x_npu.clamp_max_(1.5)
        with self.assertRaisesRegex(RuntimeError, "can't be cast to the desired output type"):
            torch.clamp(x_npu, min=1.5, out=x_npu)

    def test_out_dtype_mismatch_raises(self):
        x_npu = torch.tensor([-128, 0, 100], dtype=torch.int8).npu()
        out = torch.empty_like(x_npu)
        with self.assertRaisesRegex(RuntimeError, "Found dtype"):
            torch.clamp(x_npu, min=1.5, out=out)
        with self.assertRaisesRegex(RuntimeError, "Found dtype"):
            torch.clamp_min(x_npu, 1.5, out=out)

    def test_float_bound_beyond_float_range_raises(self):
        # Scalar kernels convert bounds with the operation math type (float for half and
        # bfloat16), so only finite bounds beyond float's range raise.
        x32 = torch.tensor([0.0, 1.0], dtype=torch.float32).npu()
        with self.assertRaisesRegex(RuntimeError, "without overflow"):
            torch.clamp(x32, min=1e300)
        with self.assertRaisesRegex(RuntimeError, "without overflow"):
            torch.clamp_max(x32, -1e300)

        x16 = torch.tensor([0.0, 1.0], dtype=torch.float16).npu()
        with self.assertRaisesRegex(RuntimeError, "without overflow"):
            torch.clamp(x16, min=1e300)
        with self.assertRaisesRegex(RuntimeError, "without overflow"):
            torch.nn.functional.hardtanh(x16, -1e300, 1e300)

        x_bf16 = torch.tensor([0.0, 1.0], dtype=torch.bfloat16).npu()
        with self.assertRaisesRegex(RuntimeError, "without overflow"):
            torch.clamp(x_bf16, min=1e300)

    def test_float_bound_half_overflow_matches_cuda(self):
        x_cpu = torch.tensor([0.0, 1.0], dtype=torch.float16)
        x_npu = x_cpu.npu()
        self._assert_equal(x_cpu, torch.clamp(x_npu, min=float("-inf"), max=float("inf")))
        self._assert_equal(x_cpu, torch.clamp(x_npu, min=-1e6))
        # A finite bound inside float's range but beyond half's lands as half infinity, as on CUDA.
        self.assertTrue(torch.isinf(torch.clamp(x_npu, min=1e6)).all().item())

    def test_clamp_in_range_unchanged(self):
        x_cpu = torch.tensor([-128, -1, 0, 100, 127], dtype=torch.int8)
        x_npu = x_cpu.npu()
        self._assert_equal(torch.clamp(x_cpu, -100, 100), torch.clamp(x_npu, -100, 100))
        self._assert_equal(torch.clamp_min(x_cpu, 0), torch.clamp_min(x_npu, 0))
        self._assert_equal(torch.clamp_max(x_cpu, 50), torch.clamp_max(x_npu, 50))
        self._assert_equal(
            torch.nn.functional.hardtanh(x_cpu, -50, 50),
            torch.nn.functional.hardtanh(x_npu, -50, 50))

    def test_float_tensor_unchanged(self):
        x_cpu = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0], dtype=torch.float32)
        x_npu = x_cpu.npu()
        self._assert_equal(torch.clamp(x_cpu, -1.0, 1.0), torch.clamp(x_npu, -1.0, 1.0))
        self._assert_equal(torch.clamp_min(x_cpu, 0.25), torch.clamp_min(x_npu, 0.25))

    def test_clamp_float_bound_promotes(self):
        x_cpu = torch.tensor([-128, 0, 100], dtype=torch.int8)
        x_npu = x_cpu.npu()
        cpu_out = torch.clamp(x_cpu, min=-200.5)
        npu_out = torch.clamp(x_npu, min=-200.5)
        self.assertEqual(npu_out.dtype, torch.float32)
        self._assert_equal(cpu_out, npu_out)


if __name__ == "__main__":
    run_tests()
