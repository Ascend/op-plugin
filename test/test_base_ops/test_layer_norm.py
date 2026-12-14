import unittest

import torch
import torch.nn as nn
import numpy as np
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import create_common_tensor
from torch_npu.testing.common_utils import SkipIfNotGteCANNVersion


# Class-level NPU guard: TestCase.setUpClass (torch_npu.testing.testcase) calls
# set_npu_device() -> torch.npu.set_device("npu:0"), which raises when no NPU is
# visible, so every method would error at setup before an in-method skipTest
# could run. The class-level skip keeps the suite "skipped" (not "error") on
# CPU-only hosts.
@unittest.skipIf(not torch.npu.is_available(), "requires NPU")
class TestLayerNorm(TestCase):
    @SkipIfNotGteCANNVersion("9.0.0")
    def test_c10_layer_norm(self):
        # test that we can call c10 ops and they return a reasonable result
        X = torch.rand(5, 5, dtype=torch.float, device="cpu")
        X = X.to("npu")
        weight = torch.rand(*X.size()[1:], dtype=torch.float, device="cpu")
        weight = weight.to("npu")
        bias = torch.rand(*X.size()[1:], dtype=torch.float, device="cpu")
        bias = bias.to("npu")
        epsilon = 1e-4

        expected_norm = torch.nn.functional.layer_norm(
            X, X.size()[1:], weight=weight, bias=bias, eps=epsilon)
        expected_norm_cpu = torch.nn.functional.layer_norm(
            X.cpu(), X.size()[1:], weight=weight.cpu(), bias=bias.cpu(), eps=epsilon)
        self.assertRtolEqual(expected_norm.cpu().numpy(), expected_norm_cpu.numpy())

    def cpu_op_exec(self, input1):
        m = nn.LayerNorm(input1.size()[1:])
        output = m(input1)
        return output

    def npu_op_exec(self, input1):
        m = nn.LayerNorm(input1.size()[1:]).npu()
        output = m(input1)
        output = output.to("cpu")
        return output

    @SkipIfNotGteCANNVersion("9.0.0")
    def test_layer_norm_shape_format(self):
        shape_format = [
            [np.float32, 0, (64, 10)],
            [np.float32, 0, (256, 2048, 7, 7)],
            [np.float32, 0, (32, 1, 3, 3)],
            [np.float32, 0, (10, 128)],
            [np.float32, 2, (46, 16)],
            [np.float32, 3, (2, 2, 2)],
            [np.float32, 29, (3, 4, 5, 6)]
        ]
        for item in shape_format:
            # Ascend950 does not support FORMAT_NC1HWC0 (3) and FORMAT_FRACTAL_NZ (29)
            device_name = torch_npu.npu.get_device_name()
            if "Ascend950" in device_name and item[1] in (3, 29):
                continue
            cpu_input, npu_input = create_common_tensor(item, 1, 100)
            cpu_output = self.cpu_op_exec(cpu_input)
            npu_output = self.npu_op_exec(npu_input)
            self.assertRtolEqual(cpu_output.detach().numpy(), npu_output.detach().numpy())

    @SkipIfNotGteCANNVersion("9.0.0")
    def test_layer_norm_float16_format(self):
        shape_format = [
            [np.float16, 0, (64, 10)],
            [np.float16, 0, (256, 2048, 7, 7)],
            [np.float16, 0, (32, 1, 3, 3)],
            [np.float16, 0, (10, 128)],
            [np.float16, 2, (46, 16)],
            [np.float16, 3, (2, 2, 2)],
            [np.float16, 29, (3, 4, 5, 6)]
        ]
        for item in shape_format:
            # Ascend950 does not support FORMAT_NC1HWC0 (3) and FORMAT_FRACTAL_NZ (29)
            device_name = torch_npu.npu.get_device_name()
            if "Ascend950" in device_name and item[1] in (3, 29):
                continue
            cpu_input, npu_input = create_common_tensor(item, 1, 10)
            cpu_input = cpu_input.to(torch.float32)
            cpu_output = self.cpu_op_exec(cpu_input)
            npu_output = self.npu_op_exec(npu_input)
            cpu_output = cpu_output.to(torch.float16)
            self.assertRtolEqual(cpu_output.detach().numpy(), npu_output.detach().numpy())

    @SkipIfNotGteCANNVersion("9.0.0")
    def test_layer_norm_case_in_trocr(self):
        cpu_input = torch.rand(10, 1, 1024).uniform_(-22., 66.).half()
        cpu_weight = torch.rand(1024).uniform_(0.5, 1.1).half()
        cpu_bias = torch.rand(1024).uniform_(-0.1, 0.1).half()
        npu_input = cpu_input.npu()
        npu_weight = cpu_weight.npu()
        npu_bias = cpu_bias.npu()
        normalized_shape = (1024,)
        eps = 1e-05

        cpu_out1 = torch.layer_norm(cpu_input.float(), normalized_shape, cpu_weight.float(), cpu_bias.float(),
                                    eps, torch.backends.cudnn.enabled).half()
        npu_out1 = torch.layer_norm(npu_input, normalized_shape, npu_weight, npu_bias,
                                    eps, torch.backends.cudnn.enabled)
        self.assertRtolEqual(cpu_out1, npu_out1.cpu())

        cpu_out2 = torch.layer_norm(cpu_input.float(), normalized_shape, cpu_weight.float(), cpu_bias.float(),
                                    eps, torch.backends.cudnn.enabled).half()
        npu_out2 = torch.layer_norm(npu_input, normalized_shape, npu_weight, npu_bias,
                                    eps, torch.backends.cudnn.enabled)
        self.assertRtolEqual(cpu_out2, npu_out2.cpu())

    @SkipIfNotGteCANNVersion("9.0.0")
    def test_layer_norm_abnormal_input(self):
        npu_input = torch.randn(10, 5).npu()
        with self.assertRaises(RuntimeError) as cm:
            output = nn.functional.layer_norm(npu_input, [2, 3, 3])
        exception = cm.exception
        self.assertTrue("Given normalized_shape=[2, 3, 3], expected input with shape [*, 2, 3, 3], but got input of size[10, 5]" in str(exception))


    @SkipIfNotGteCANNVersion("9.0.0")
    def test_layer_norm_compatible_impl_switch(self):
        shape_format = [
            [np.float32, 0, (64, 10)],
            [np.float32, 0, (256, 2048, 7, 7)],
            [np.float16, 0, (10, 128)],
            [np.float16, 0, (46, 16)],
        ]

        try:
            for item in shape_format:
                cpu_input, npu_input = create_common_tensor(item, 1, 100)
                normalized_shape = cpu_input.size()[1:]

                cpu_output = torch.nn.functional.layer_norm(
                    cpu_input.float(), normalized_shape)
                if item[0] == np.float16:
                    cpu_output = cpu_output.to(torch.float16)

                torch_npu.npu.use_compatible_impl(False)
                npu_out_no_compat = torch.nn.functional.layer_norm(
                    npu_input, normalized_shape)
                self.assertRtolEqual(

                    cpu_output.detach().numpy(),
                    npu_out_no_compat.cpu().detach().numpy())

                torch_npu.npu.use_compatible_impl(True)
                npu_out_with_compat = torch.nn.functional.layer_norm(
                    npu_input, normalized_shape)
                self.assertRtolEqual(
                    cpu_output.detach().numpy(),
                    npu_out_with_compat.cpu().detach().numpy())
        finally:
            torch_npu.npu.use_compatible_impl(True)


    def test_layer_norm_empty_input_stat_shape(self):
        if not torch.npu.is_available():
            self.skipTest("requires NPU")
        from torch._subclasses.fake_tensor import FakeTensorMode

        # at::native::layer_norm_with_mean_rstd_out shapes mean/rstd as the input
        # prefix dims plus one per normalized axis, for an empty input as well.
        #
        # Both compatible-impl settings are walked here the same way
        # test_layer_norm_compatible_impl_switch does, so the case does not depend
        # on whatever the module's __main__ happens to select. Note that
        # LayerNormKernelNpuOpApi.cpp caches the choice in a function-local
        # `static auto layer_sc`, so within one process the aclnnLayerNorm /
        # aclnnFastLayerNorm branch is pinned by the first native_layer_norm call;
        # covering both kernels for real needs two processes, i.e. running this
        # file once with TORCH_NPU_USE_COMPATIBLE_IMPL=0 and once with =1. The stat
        # shape under test is computed before that branch and is identical on both.
        cases = (((0, 1), (1,)), ((2, 0, 3, 4), (3, 4)),
                 ((0, 0), (0,)), ((2, 0), (0,)))
        try:
            for compatible_impl in (False, True):
                torch_npu.npu.use_compatible_impl(compatible_impl)
                for dtype in (torch.float32, torch.float16):
                    for shape, normalized_shape in cases:
                        for has_weight, has_bias in ((True, True), (True, False),
                                                     (False, True), (False, False)):
                            with self.subTest(compatible_impl=compatible_impl, dtype=dtype,
                                              shape=shape, weight=has_weight, bias=has_bias):
                                cpu_input = torch.empty(shape, dtype=dtype)
                                weight = torch.ones(normalized_shape, dtype=dtype) if has_weight else None
                                bias = torch.zeros(normalized_shape, dtype=dtype) if has_bias else None
                                cpu = torch.ops.aten.native_layer_norm(
                                    cpu_input, normalized_shape, weight, bias, 1e-5)
                                args = (cpu_input.npu(), normalized_shape,
                                        weight.npu() if weight is not None else None,
                                        bias.npu() if bias is not None else None, 1e-5)
                                actual = torch.ops.aten.native_layer_norm(*args)
                                with FakeTensorMode() as mode:
                                    fake_args = tuple(mode.from_tensor(arg) if isinstance(arg, torch.Tensor) else arg
                                                      for arg in args)
                                    fake = torch.ops.aten.native_layer_norm(*fake_args)
                                for expected, result, meta in zip(cpu, actual, fake):
                                    self.assertEqual(result.shape, expected.shape)
                                    self.assertEqual(result.shape, meta.shape)
                                    self.assertEqual(result.dtype, meta.dtype)
                                    self.assertEqual(result.stride(), meta.stride())
        finally:
            torch_npu.npu.use_compatible_impl(True)

    def test_layer_norm_empty_input_backward_stat_shape(self):
        if not torch.npu.is_available():
            self.skipTest("requires NPU")

        # LayerNormBackwardKernelNpuOpApi.cpp reshapes mean/rstd to mean_shape
        # unconditionally, so the backward only accepts the statistics the forward
        # is now documented to return. Feeding the forward's own mean/rstd straight
        # back in is what pins the two contracts together: with the old {M}-shaped
        # empty statistics this call is what used to break.
        cases = (((0, 1), (1,)), ((2, 0, 3, 4), (3, 4)),
                 ((0, 0), (0,)), ((2, 0), (0,)))
        try:
            for compatible_impl in (False, True):
                torch_npu.npu.use_compatible_impl(compatible_impl)
                for dtype in (torch.float32, torch.float16):
                    for shape, normalized_shape in cases:
                        with self.subTest(compatible_impl=compatible_impl, dtype=dtype, shape=shape):
                            cpu_input = torch.empty(shape, dtype=dtype)
                            cpu_weight = torch.ones(normalized_shape, dtype=dtype)
                            cpu_bias = torch.zeros(normalized_shape, dtype=dtype)
                            npu_input, npu_weight, npu_bias = (
                                cpu_input.npu(), cpu_weight.npu(), cpu_bias.npu())

                            cpu_out, cpu_mean, cpu_rstd = torch.ops.aten.native_layer_norm(
                                cpu_input, normalized_shape, cpu_weight, cpu_bias, 1e-5)
                            npu_out, npu_mean, npu_rstd = torch.ops.aten.native_layer_norm(
                                npu_input, normalized_shape, npu_weight, npu_bias, 1e-5)

                            cpu_grads = torch.ops.aten.native_layer_norm_backward(
                                torch.empty_like(cpu_out), cpu_input, normalized_shape,
                                cpu_mean, cpu_rstd, cpu_weight, cpu_bias, [True, True, True])
                            npu_grads = torch.ops.aten.native_layer_norm_backward(
                                torch.empty_like(npu_out), npu_input, normalized_shape,
                                npu_mean, npu_rstd, npu_weight, npu_bias, [True, True, True])
                            for expected, result in zip(cpu_grads, npu_grads):
                                self.assertEqual(result.shape, expected.shape)
                                self.assertEqual(result.stride(), expected.stride())
                            # grad_input keeps the input dtype on both devices.
                            self.assertEqual(npu_grads[0].dtype, cpu_grads[0].dtype)
                            # grad_weight / grad_bias come back in the accumulation
                            # dtype op-plugin picks for the statistics
                            # (acc_type == kFloat for every non-double input), so for
                            # a half input they are float32 while CPU returns half.
                            # That divergence is independent of the empty-input stat
                            # shape fixed here: it reproduces identically on
                            # non-empty inputs and on the pre-fix build, so it is
                            # recorded separately rather than asserted either way.
                            if dtype == torch.float32:
                                for expected, result in zip(cpu_grads[1:], npu_grads[1:]):
                                    self.assertEqual(result.dtype, expected.dtype)
                            # Values: reductions over an empty input are defined
                            # (zeros) rather than empty, so they are compared.
                            for expected, result in zip(cpu_grads[1:], npu_grads[1:]):
                                self.assertRtolEqual(expected.float().numpy(),
                                                     result.float().cpu().numpy())
        finally:
            torch_npu.npu.use_compatible_impl(True)


if __name__ == "__main__":
    torch_npu.npu.use_compatible_impl(True)
    run_tests()
