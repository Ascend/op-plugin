import unittest
import numpy as np
import torch_npu
import torch
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import get_npu_device, SupportedDevices
torch.npu.set_compile_mode(jit_compile=False)


class AddLayerNormOutputParams:
    def __init__(self, y, mean, rstd, x):
        self.y = y
        self.mean = mean
        self.rstd = rstd
        self.x = x


class TestNPUAddLayerNorm(TestCase):
    def supported_op_exec(self, x1, x2, gamma, beta):
        if x1.dtype is not torch.float and x2.dtype is torch.float:
            x1_tensor = x1.to(torch.float)
        else:
            x1_tensor = x1
        if x1.dtype is torch.float and x2.dtype is not torch.float:
            x2_tensor = x2.to(torch.float)
        else:
            x2_tensor = x2

        epsilon = 1e-5
        x = x1_tensor + x2_tensor
        mean = np.mean(x, axis=-1, keepdims=True)
        variance = np.var(x, axis=-1, keepdims=True)
        try:
            rstd = 1 / np.sqrt(variance + epsilon)
        except ZeroDivisionError as err:
            raise err
        y = ((x - mean) * rstd) * gamma + beta
        return AddLayerNormOutputParams(y, mean, rstd, x)

    def custom_op_exec(self, x1, x2, gamma, beta):
        y, mean, rstd, x = torch_npu.npu_add_layer_norm(x1, x2, gamma, beta, 1e-5, True)
        return AddLayerNormOutputParams(y.cpu().numpy(), mean.cpu().numpy(), rstd.cpu().numpy(), x.cpu().numpy())

    @SupportedDevices(['Ascend910B'])
    def test_add_layer_norm(self, device="npu"):
        if device is None:
            device = get_npu_device()
        cpu_input_x1 = np.random.uniform(0, 100, [1, 1024, 8192]).astype(np.float32)
        cpu_input_x2 = np.random.uniform(0, 100, [1, 1024, 8192]).astype(np.float32)
        cpu_input_gamma = np.random.uniform(0, 1, [8192]).astype(np.float32)
        cpu_input_beta = np.random.uniform(0, 1, [8192]).astype(np.float32)

        npu_input_x1 = torch.from_numpy(cpu_input_x1).to(device)
        npu_input_x2 = torch.from_numpy(cpu_input_x2).to(device)
        npu_input_gamma = torch.from_numpy(cpu_input_gamma).to(device)
        npu_input_beta = torch.from_numpy(cpu_input_beta).to(device)

        supported_output = self.supported_op_exec(cpu_input_x1, cpu_input_x2, cpu_input_gamma, cpu_input_beta)
        custom_output = self.custom_op_exec(npu_input_x1, npu_input_x2, npu_input_gamma, npu_input_beta)

        self.assertRtolEqual(supported_output.y, custom_output.y)
        self.assertRtolEqual(supported_output.mean, custom_output.mean)
        self.assertRtolEqual(supported_output.rstd, custom_output.rstd)
        self.assertRtolEqual(supported_output.x, custom_output.x)

    @SupportedDevices(['Ascend910B'])
    def test_add_layer_norm_x1x2_different_dtype(self, device="npu"):
        if device is None:
            device = get_npu_device()
        cpu_input_x1 = np.random.uniform(0, 100, [1, 1024, 8192]).astype(np.float16)
        cpu_input_x2 = np.random.uniform(0, 100, [1, 1024, 8192]).astype(np.float32)
        cpu_input_gamma = np.random.uniform(0, 1, [8192]).astype(np.float32)
        cpu_input_beta = np.random.uniform(0, 1, [8192]).astype(np.float32)

        npu_input_x1 = torch.from_numpy(cpu_input_x1).to(device)
        npu_input_x2 = torch.from_numpy(cpu_input_x2).to(device)
        npu_input_gamma = torch.from_numpy(cpu_input_gamma).to(device)
        npu_input_beta = torch.from_numpy(cpu_input_beta).to(device)

        supported_output = self.supported_op_exec(cpu_input_x1, cpu_input_x2, cpu_input_gamma, cpu_input_beta)
        custom_output = self.custom_op_exec(npu_input_x1, npu_input_x2, npu_input_gamma, npu_input_beta)

        self.assertEqual(supported_output.y.dtype, "float32")
        self.assertRtolEqual(supported_output.y, custom_output.y)
        self.assertRtolEqual(supported_output.mean, custom_output.mean)
        self.assertRtolEqual(supported_output.rstd, custom_output.rstd)
        self.assertRtolEqual(supported_output.x, custom_output.x)

    def test_add_layer_norm_without_additional_output(self, device="npu"):
        # With the flag off the residual is not produced: the op must not
        # allocate an input sized buffer for it, and the produced outputs must
        # match the flag-on run bit for bit.
        x1 = torch.randn(4, 8, 8, dtype=torch.float16, device=device)
        x2 = torch.randn(4, 8, 8, dtype=torch.float16, device=device)
        gamma = torch.ones(8, dtype=torch.float16, device=device)
        beta = torch.zeros(8, dtype=torch.float16, device=device)
        y_off, mean_off, rstd_off, x_off = torch_npu.npu_add_layer_norm(
            x1, x2, gamma, beta, 1e-5, False)
        self.assertEqual(x_off.numel(), 0)
        self.assertEqual(x_off.untyped_storage().nbytes(), 0)
        # the flag on still returns the full residual
        y_on, mean_on, rstd_on, x_on = torch_npu.npu_add_layer_norm(
            x1, x2, gamma, beta, 1e-5, True)
        self.assertEqual(tuple(x_on.shape), tuple(x1.shape))
        self.assertRtolEqual(y_on.cpu().numpy(), y_off.cpu().numpy())
        self.assertRtolEqual(mean_on.cpu().numpy(), mean_off.cpu().numpy())
        self.assertRtolEqual(rstd_on.cpu().numpy(), rstd_off.cpu().numpy())

    def test_add_layer_norm_without_additional_output_autograd(self, device="npu"):
        # The empty placeholder must stay a distinct tensor: autograd assigns
        # one output_nr per returned tensor, and an alias of y would silently
        # route y's gradient through the dsum slot.
        def run(flag):
            torch.manual_seed(0)
            x1 = torch.randn(4, 8, 8, dtype=torch.float16, device=device, requires_grad=True)
            x2 = torch.randn(4, 8, 8, dtype=torch.float16, device=device, requires_grad=True)
            gamma = torch.randn(8, dtype=torch.float16, device=device, requires_grad=True)
            beta = torch.randn(8, dtype=torch.float16, device=device, requires_grad=True)
            y, mean, rstd, x = torch_npu.npu_add_layer_norm(x1, x2, gamma, beta, 1e-5, flag)
            y.float().sum().backward()
            return (x1.grad, x2.grad, gamma.grad, beta.grad, x)

        ref = run(True)
        got = run(False)
        for ref_grad, got_grad in zip(ref[:4], got[:4]):
            self.assertRtolEqual(ref_grad.cpu().float(), got_grad.cpu().float())
        self.assertEqual(got[4].numel(), 0)
        self.assertEqual(got[4].untyped_storage().nbytes(), 0)

if __name__ == "__main__":
    run_tests()
