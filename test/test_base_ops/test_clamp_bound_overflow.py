import unittest
import re

import torch

import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests


class TestClampBoundOverflow(TestCase):
    dtypes = [torch.uint8, torch.int8, torch.int16, torch.int32]

    def _make_tensors(self, dtype):
        info = torch.iinfo(dtype)
        x_cpu = torch.tensor(
            [info.min, info.min + 1, 0, 1, info.max - 1, info.max], dtype=dtype).reshape(2, 3)
        return info, x_cpu, x_cpu.npu()

    def _assert_equal(self, expected, actual):
        self.assertEqual(expected.dtype, actual.dtype)
        self.assertEqual(expected.shape, actual.shape)
        actual_cpu = actual.cpu()
        if expected.is_floating_point():
            self.assertRtolEqual(expected.numpy(), actual_cpu.numpy())
        else:
            self.assertTrue(torch.equal(expected, actual_cpu))

    def _call_bound_op(self, op, variant, x, bounds, out_dtype=None):
        if op == "hardtanh":
            # Use ATen so reversed bounds reach the kernel, not Python's min/max check.
            if variant == "inplace":
                torch.ops.aten.hardtanh_.default(x, **bounds)
                return x
            fn = torch.ops.aten.hardtanh.out if variant == "out" else torch.ops.aten.hardtanh.default
        else:
            if variant == "inplace":
                getattr(x, op + "_")(**bounds)
                return x
            fn = getattr(torch, op)
        if variant == "out":
            out = torch.empty_like(x, dtype=x.dtype if out_dtype is None else out_dtype)
            fn(x, **bounds, out=out)
            return out
        return fn(x, **bounds)

    def _assert_matches_cpu(self, op, x_cpu, x_npu, out_dtype=None, **bounds):
        variants = ("functional", "out", "inplace") if out_dtype is None else ("out",)
        for variant in variants:
            with self.subTest(dtype=x_cpu.dtype, op=op, variant=variant, bounds=bounds, out_dtype=out_dtype):
                cpu_input, npu_input = x_cpu.clone(), x_npu.clone()
                try:
                    expected = self._call_bound_op(op, variant, cpu_input, bounds, out_dtype)
                except (RuntimeError, ValueError, OverflowError) as cpu_error:
                    with self.assertRaises(type(cpu_error)) as npu_error:
                        self._call_bound_op(op, variant, npu_input, bounds, out_dtype)
                    self.assertIs(type(npu_error.exception), type(cpu_error))
                    self.assertIn(
                        self._canonical_error(str(cpu_error).splitlines()[0]),
                        self._canonical_error(str(npu_error.exception)))
                else:
                    actual = self._call_bound_op(op, variant, npu_input, bounds, out_dtype)
                    self._assert_equal(expected, actual)

    @staticmethod
    def _canonical_error(message):
        # The promotion error names its two operands in the order they were folded, which
        # differs between the ATen meta function and the op_api dtype helper.
        match = re.search(r"attempted to promote (\S+) and (\S+)", message)
        if match is None:
            return message
        return message[:match.start()] + "attempted to promote " + " and ".join(sorted(match.groups()))

    def _check_bounds(self, dtype, min_value, max_value):
        _, x_cpu, x_npu = self._make_tensors(dtype)
        for op, bounds in (
            ("clamp", {"min": min_value}),
            ("clamp", {"max": max_value}),
            ("clamp", {"min": min_value, "max": max_value}),
            ("clamp_min", {"min": min_value}),
            ("clamp_max", {"max": max_value}),
            ("hardtanh", {"min_val": min_value, "max_val": max_value}),
        ):
            self._assert_matches_cpu(op, x_cpu, x_npu, **bounds)

    def test_integer_bounds_match_cpu(self):
        for dtype in self.dtypes:
            info = torch.iinfo(dtype)
            for lower, upper in (
                (info.min, info.max),
                (info.min - 1, info.max),
                (info.min, info.max + 1),
                (info.max + 1, info.max),
                (info.min, info.min - 1),
                (info.min - 1, info.max + 1),
            ):
                self._check_bounds(dtype, lower, upper)

    def test_int8_issue_bounds_match_cpu(self):
        for lower, upper in ((-200, 127), (-128, 200), (200, 127), (-128, -200), (-200, 200)):
            self._check_bounds(torch.int8, lower, upper)

    def test_uint8_bounds_match_cpu(self):
        # Older torch wraps -1 to 255 and -255 to 1 for clamp, but rejects -256.
        for bound in (-1, -255, -256, 256):
            self._check_bounds(torch.uint8, bound, 255)
            self._check_bounds(torch.uint8, 0, bound)

    def test_int64_bounds_match_cpu(self):
        info = torch.iinfo(torch.int64)
        self._check_bounds(torch.int64, info.min, info.max)
        for bound in (info.min, 0, info.max):
            self._check_bounds(torch.int64, bound, bound)

    def test_uint64_scalar_bounds_match_cpu(self):
        # These Python integers become UInt64 Scalars, not UInt64 tensors.
        for dtype in self.dtypes + [torch.int64]:
            info = torch.iinfo(dtype)
            for bound in (2 ** 63, 2 ** 64 - 1):
                self._check_bounds(dtype, bound, info.max)
                self._check_bounds(dtype, info.min, bound)

    def test_hardtanh_uint8_truncation_and_check_order(self):
        _, x_cpu, x_npu = self._make_tensors(torch.uint8)
        for lower, upper in (
            (-0.5, 255), (0, -0.5), (-0.5, -0.5),
            (-0.5, 256), (256, -0.5),
            (-1, 256), (256, -1), (-256, 256), (256, -256),
            (-1, 2 ** 63), (2 ** 63, -1),
        ):
            self._assert_matches_cpu("hardtanh", x_cpu, x_npu, min_val=lower, max_val=upper)

    def test_hardtanh_out_error_order_matches_cpu(self):
        for dtype, lower, upper in (
            (torch.int8, 200, 127),
            (torch.int8, -128, -200),
            (torch.uint8, -1, 256),
            (torch.uint8, 256, -1),
            (torch.uint8, 256, 255),
            (torch.uint8, -1, 2 ** 63),
            (torch.int64, 2 ** 63, 2 ** 63 - 1),
        ):
            _, x_cpu, x_npu = self._make_tensors(dtype)
            self._assert_matches_cpu(
                "hardtanh", x_cpu, x_npu, out_dtype=torch.int16, min_val=lower, max_val=upper)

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
