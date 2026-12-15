import unittest

import torch

import torch_npu  # noqa: F401
from torch_npu.testing.testcase import TestCase, run_tests


@unittest.skipUnless(torch.npu.is_available(), "NPU is not available")
class TestSlowConv2d(TestCase):
    def _inputs(self, dtype):
        torch.manual_seed(20261127)
        self_in = torch.randn(1, 2, 8, 8, dtype=dtype)
        weight = torch.randn(3, 2, 2, 2, dtype=dtype)
        bias = torch.randn(3, dtype=dtype)
        grad = torch.randn(1, 3, 7, 7, dtype=dtype)
        return self_in, weight, bias, grad

    def _assert_close(self, actual, expected, dtype):
        tol = 1e-2 if dtype == torch.float32 else 1e-1
        self.assertEqual(actual.shape, expected.shape)
        torch.testing.assert_close(actual.cpu(), expected, rtol=tol, atol=tol)

    def test_forward(self):
        for dtype in (torch.float32, torch.float16):
            self_in, weight, bias, _ = self._inputs(dtype)
            npu_in, npu_weight, npu_bias = self_in.npu(), weight.npu(), bias.npu()
            for use_bias in (False, True):
                cpu_bias = bias if use_bias else None
                npu_bias_arg = npu_bias if use_bias else None
                expected = torch.ops.aten._slow_conv2d_forward(
                    self_in, weight, (2, 2), cpu_bias, (1, 1), (0, 0))
                actual = torch.ops.aten._slow_conv2d_forward(
                    npu_in, npu_weight, (2, 2), npu_bias_arg, (1, 1), (0, 0))
                self._assert_close(actual, expected, dtype)

    def test_forward_out(self):
        self_in, weight, _, _ = self._inputs(torch.float32)
        expected_out = torch.empty(0)
        expected = torch.ops.aten._slow_conv2d_forward.output(
            self_in, weight, (2, 2), None, (1, 1), (0, 0), output=expected_out)
        actual_out = torch.empty(0, device="npu")
        actual = torch.ops.aten._slow_conv2d_forward.output(
            self_in.npu(), weight.npu(), (2, 2), None, (1, 1), (0, 0), output=actual_out)
        self._assert_close(actual, expected, torch.float32)
        self._assert_close(actual_out, expected_out, torch.float32)

    def test_backward_output_mask(self):
        for dtype in (torch.float32, torch.float16):
            self_in, weight, _, grad = self._inputs(dtype)
            for mask in (
                [True, True, True],
                [True, False, False],
                [False, True, False],
                [False, False, True],
            ):
                expected = torch.ops.aten._slow_conv2d_backward.output_mask(
                    grad, self_in, weight, (2, 2), (1, 1), (0, 0), mask)
                actual = torch.ops.aten._slow_conv2d_backward.output_mask(
                    grad.npu(), self_in.npu(), weight.npu(), (2, 2), (1, 1), (0, 0), mask)
                for index, selected in enumerate(mask):
                    if selected:
                        self._assert_close(actual[index], expected[index], dtype)

    # The 2D weight below is deliberate: (3, 8) is not the shape the kernel
    # wants, so the implementation has to turn it into (3, 2, 2, 2). A 4D
    # weight would already be in the target shape and the in-place resize
    # this guards against would leave the caller's tensor untouched, making
    # the assertion pass either way.
    def _expanded_weight_cases(self):
        return (
            (torch.float32, torch.randn(3, 8, dtype=torch.float32)),
            (torch.float16, torch.randn(3, 8, dtype=torch.float16)),
        )

    def test_forward_keeps_caller_weight_shape(self):
        for dtype, weight in self._expanded_weight_cases():
            self_in = torch.randn(1, 2, 4, 4, dtype=dtype)
            bias = torch.randn(3, dtype=dtype)
            expected = torch.ops.aten._slow_conv2d_forward(
                self_in, weight, (2, 2), bias, (1, 1), (0, 0))

            npu_in, npu_weight, npu_bias = self_in.npu(), weight.npu(), bias.npu()
            original_shape = npu_weight.shape
            actual = torch.ops.aten._slow_conv2d_forward(
                npu_in, npu_weight, (2, 2), npu_bias, (1, 1), (0, 0))
            self.assertEqual(npu_weight.shape, original_shape)
            self._assert_close(actual, expected, dtype)

    def test_forward_out_keeps_caller_weight_shape(self):
        for dtype, weight in self._expanded_weight_cases():
            self_in = torch.randn(1, 2, 4, 4, dtype=dtype)
            bias = torch.randn(3, dtype=dtype)
            expected = torch.ops.aten._slow_conv2d_forward(
                self_in, weight, (2, 2), bias, (1, 1), (0, 0))

            npu_in, npu_weight, npu_bias = self_in.npu(), weight.npu(), bias.npu()
            original_shape = npu_weight.shape
            actual_out = torch.empty(expected.shape, device="npu", dtype=dtype)
            actual = torch.ops.aten._slow_conv2d_forward.output(
                npu_in, npu_weight, (2, 2), npu_bias, (1, 1), (0, 0), output=actual_out)
            self.assertEqual(npu_weight.shape, original_shape)
            self._assert_close(actual, expected, dtype)

    def test_backward_keeps_caller_weight_shape(self):
        for dtype, weight in self._expanded_weight_cases():
            self_in = torch.randn(1, 2, 4, 4, dtype=dtype)
            grad = torch.randn(1, 3, 3, 3, dtype=dtype)
            mask = [True, True, True]
            expected = torch.ops.aten._slow_conv2d_backward.output_mask(
                grad, self_in, weight, (2, 2), (1, 1), (0, 0), mask)

            npu_grad, npu_in, npu_weight = grad.npu(), self_in.npu(), weight.npu()
            original_shape = npu_weight.shape
            actual = torch.ops.aten._slow_conv2d_backward.output_mask(
                npu_grad, npu_in, npu_weight, (2, 2), (1, 1), (0, 0), mask)
            self.assertEqual(npu_weight.shape, original_shape)
            for index, selected in enumerate(mask):
                if selected:
                    self._assert_close(actual[index], expected[index], dtype)


if __name__ == "__main__":
    run_tests()
