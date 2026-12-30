import math
import torch
import numpy as np
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import create_common_tensor


def _torch_version_ge(major, minor):
    parts = torch.__version__.split("+")[0].split(".")[:2]
    return tuple(int(p) for p in parts) >= (major, minor)


def _expected_integral_arange(start, end, step, dtype):
    # Upstream PyTorch 2.14+ computes arange size in double when any arg is
    # non-integral (including bool) even for int64, then steps with truncated
    # int64 start/step. PyTorch <= 2.13 CPU truncated int64 args before sizing.
    size = math.ceil((float(end) - float(start)) / float(step))
    xstart = int(start)
    xstep = int(step)
    vals = [xstart + xstep * i for i in range(size)]
    return torch.tensor(vals, dtype=dtype)


class TestArange(TestCase):
    def test_arange_default(self):
        shape_format = [
            [0, 100, 2],
            [1, 100, 1],
            [5, 100, 3],
        ]

        for item in shape_format:
            cpu_output_default = torch.arange(
                item[0], item[1], item[2], device="cpu"
            ).numpy()
            npu_output_default = (
                torch.arange(item[0], item[1], item[2], device="npu").cpu().numpy()
            )
            self.assertRtolEqual(cpu_output_default, npu_output_default)

    def test_arange(self):
        shape_format = [
            [0, 100, 2, torch.float32],
            [1, 100, 1, torch.int32],
            [5, 100, 3, torch.int64],
        ]

        for item in shape_format:
            cpu_output = torch.arange(
                item[0], item[1], item[2], dtype=item[3], device="cpu"
            ).numpy()
            npu_output = (
                torch.arange(item[0], item[1], item[2], dtype=item[3], device="npu")
                .cpu()
                .numpy()
            )
            self.assertRtolEqual(cpu_output, npu_output)

    def test_arange_out(self):
        shape_format = [
            [0, 100, 1, torch.float32, [np.float32, 0, [10]]],
            [1, 100, 2, torch.int32, [np.int32, 0, [20]]],
            [5, 100, 3, torch.int64, [np.int64, 0, [30]]],
        ]

        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item[4], 0, 10)
            cpu_output = torch.arange(
                item[0], item[1], item[2], dtype=item[3], device="cpu"
            ).numpy()
            npu_output = (
                torch.arange(
                    item[0],
                    item[1],
                    item[2],
                    out=npu_input1,
                    dtype=item[3],
                    device="npu",
                )
                .cpu()
                .numpy()
            )
            self.assertRtolEqual(cpu_output, npu_output)

    def test_arange_integral_dtype_with_float_args(self):
        cases = [
            (0, 64, 0.5),
            (5, 0, -0.5),
            (0.0, -8.000001, -4.0),
            (1.0, 5.000001, 2.0),
            (-0.9, 2.1, 2.0),
            (2.1, -2.9, -1.0),
            (0, 0.5, 1),
            (0, 1.5, 1),
            (0.5, 5, 1),
            (1.1, 1.1, 1.0),
            (1.1, 1.1, -1.0),
            (0.8, 0.2, -0.5),
            (-2.9, -0.1, 0.5),
            (0, 64, 1.5),
            (False, True, True),
        ]
        for dtype in (torch.int32, torch.int64):
            for start, end, step in cases:
                if dtype == torch.int64 and not _torch_version_ge(2, 14):
                    expected = _expected_integral_arange(start, end, step, dtype)
                else:
                    expected = torch.arange(
                        start, end, step, dtype=dtype, device="cpu"
                    )
                npu_output = torch.arange(
                    start, end, step, dtype=dtype, device="npu"
                ).cpu()
                self.assertEqual(expected.shape, npu_output.shape)
                self.assertEqual(expected.dtype, npu_output.dtype)
                self.assertRtolEqual(expected.numpy(), npu_output.numpy())

    def test_arange_out_integral_dtype_with_float_args(self):
        cases = [
            (0, 64, 0.5, torch.int32, 10),
            (5, 0, -0.5, torch.int32, 10),
            (0.0, -8.000001, -4.0, torch.int64, 3),
            (0.0, -8.000001, -4.0, torch.int64, 10),
            (-0.9, 2.1, 2.0, torch.int64, 0),
            (1.1, 1.1, 1.0, torch.int64, 4),
        ]
        for start, end, step, dtype, init_len in cases:
            if dtype == torch.int64 and not _torch_version_ge(2, 14):
                expected = _expected_integral_arange(start, end, step, dtype)
            else:
                expected = torch.empty(init_len, dtype=dtype, device="cpu")
                torch.arange(start, end, step, out=expected)
            npu_out = torch.empty(init_len, dtype=dtype, device="npu")
            torch.arange(start, end, step, out=npu_out)
            self.assertEqual(expected.shape, npu_out.shape)
            self.assertRtolEqual(expected.numpy(), npu_out.cpu().numpy())

        # Non-contiguous out tensor with matching length
        for start, end, step, dtype, expected_len in [
            (0.0, -8.000001, -4.0, torch.int64, 3),
            (0, 4, 0.5, torch.int32, 8),
            (0, 127.5, 1.0, torch.int8, 128),
            (5.0, -0.5, -1.0, torch.uint8, 6),
        ]:
            fill_val = -99 if dtype != torch.uint8 else 99
            expected_base = torch.full((expected_len * 2,), fill_val, dtype=dtype, device="cpu")
            npu_base = torch.full((expected_len * 2,), fill_val, dtype=dtype, device="npu")
            if dtype == torch.int64 and not _torch_version_ge(2, 14):
                expected_base[::2] = _expected_integral_arange(start, end, step, dtype)
            else:
                torch.arange(start, end, step, out=expected_base[::2])
            torch.arange(start, end, step, out=npu_base[::2])
            self.assertRtolEqual(expected_base.numpy(), npu_base.cpu().numpy())

    def test_arange_integral_dtype_boundary_and_fallback(self):
        boundary_cases = [
            # Narrow integral safe ranges (float args and pure-int args)
            (0, 10.5, 1.0, torch.int8),
            (-10.0, 10.5, 2.0, torch.int8),
            (10.0, -0.5, -1.0, torch.int8),
            (0, 10, 1, torch.int8),
            (-10, 10, 2, torch.int8),
            (0, 10.5, 1.0, torch.uint8),
            (10.0, -0.5, -1.0, torch.uint8),
            (0, 10, 1, torch.uint8),
            (0, 10.5, 1.0, torch.int16),
            (-10.0, 10.5, 2.0, torch.int16),
            (10.0, -0.5, -1.0, torch.int16),
            (0, 10, 1, torch.int16),
            # Narrow integral and int32/int64 boundary cases
            (0, 127.5, 1.0, torch.int8),
            (-128.0, 127.5, 1.0, torch.int8),
            (-100.0, 50.5, 1.0, torch.int8),
            (0, 255.5, 1.0, torch.uint8),
            (5.0, -0.5, -1.0, torch.uint8),
            (0, 32767.5, 1.0, torch.int16),
            (2147483640, 2147483647.5, 1.0, torch.int32),
            (-2147483640.0, -2147483648.5, -1.0, torch.int32),
            (2**63 - 1024, float(2**63), 1023.5, torch.int64),
        ]
        for start, end, step, dtype in boundary_cases:
            if dtype == torch.int64 and not _torch_version_ge(2, 14):
                expected = _expected_integral_arange(start, end, step, dtype)
            else:
                expected = torch.arange(
                    start, end, step, dtype=dtype, device="cpu"
                )
            npu_output = torch.arange(
                start, end, step, dtype=dtype, device="npu"
            ).cpu()
            self.assertEqual(expected.shape, npu_output.shape)
            self.assertEqual(expected.dtype, npu_output.dtype)
            self.assertRtolEqual(expected.numpy(), npu_output.numpy())

        # Pure int64 span > INT64_MAX (upstream CPU overflows signed subtraction)
        int64_span_cases = [
            (
                -5 * 10**18,
                5 * 10**18 + 1,
                5 * 10**18,
                [-5 * 10**18, 0, 5 * 10**18],
            ),
            (
                5 * 10**18,
                -5 * 10**18 - 1,
                -5 * 10**18,
                [5 * 10**18, 0, -5 * 10**18],
            ),
        ]
        for start, end, step, expected_vals in int64_span_cases:
            expected = torch.tensor(expected_vals, dtype=torch.int64)
            npu_output = torch.arange(
                start, end, step, dtype=torch.int64, device="npu"
            ).cpu()
            self.assertEqual(expected.shape, npu_output.shape)
            self.assertEqual(expected.dtype, npu_output.dtype)
            self.assertRtolEqual(expected.numpy(), npu_output.numpy())

    def test_arange_out_2d_integral(self):
        cases = [
            (0, 6.0, 1.0, torch.int8),
            (5.0, -0.5, -1.0, torch.uint8),
            (0, 6, 1, torch.int16),
            (2147483642, 2147483647.5, 1.0, torch.int32),
            (0.0, -20.000001, -4.0, torch.int64),
        ]
        for start, end, step, dtype in cases:
            # 2D contiguous out
            if dtype == torch.int64 and not _torch_version_ge(2, 14):
                expected = _expected_integral_arange(start, end, step, dtype).view(2, 3)
            else:
                expected = torch.empty((2, 3), dtype=dtype, device="cpu")
                torch.arange(start, end, step, out=expected)
            npu_out = torch.empty((2, 3), dtype=dtype, device="npu")
            torch.arange(start, end, step, out=npu_out)
            self.assertEqual(expected.shape, npu_out.shape)
            self.assertRtolEqual(expected.numpy(), npu_out.cpu().numpy())

            # 2D non-contiguous out
            fill_val = -99 if dtype != torch.uint8 else 99
            expected_base = torch.full((4, 6), fill_val, dtype=dtype, device="cpu")
            npu_base = torch.full((4, 6), fill_val, dtype=dtype, device="npu")
            if dtype == torch.int64 and not _torch_version_ge(2, 14):
                expected_base[::2, ::2] = _expected_integral_arange(
                    start, end, step, dtype
                ).view(2, 3)
            else:
                torch.arange(start, end, step, out=expected_base[::2, ::2])
            torch.arange(start, end, step, out=npu_base[::2, ::2])
            self.assertRtolEqual(expected_base.numpy(), npu_base.cpu().numpy())

    def test_arange_invalid_args(self):
        invalid_cases = [
            (0, 10, 0, torch.int32),
            (0, 10, 0.0, torch.int64),
            (0.2, 0.8, -1.0, torch.int64),
            (0.8, 0.2, 1.0, torch.int32),
            (0, 10, float("nan"), torch.int32),
            (0, float("inf"), 1, torch.int64),
            (0.0, float(2**63), 1.0, torch.int64),
        ]
        for start, end, step, dtype in invalid_cases:
            with self.assertRaises(RuntimeError):
                torch.arange(start, end, step, dtype=dtype, device="npu")


if __name__ == "__main__":
    run_tests()
