import unittest

import numpy as np
import torch
import torch_npu
from torch_npu.testing.common_utils import create_common_tensor
from torch_npu.testing.testcase import TestCase, run_tests

IS_ASCEND_950 = torch_npu.npu.is_available() and torch_npu.npu.get_device_name(0).startswith("Ascend950")


class TestGroupNormBackward(TestCase):
    def cpu_op_exec(self, input1, num_groups):
        input1.requires_grad = True
        output = torch.nn.functional.group_norm(input1, num_groups)
        output.backward(torch.ones_like(output))
        input_grad = input1.grad

        output = output.detach().numpy()
        input_grad = input_grad.detach().numpy()

        return output, input_grad

    def cpu_op_fp16_exec(self, input1, num_groups):
        input1 = input1.to(torch.float32)
        input1.requires_grad = True
        output = torch.nn.functional.group_norm(input1, num_groups)
        output.backward(torch.ones_like(output))
        input_grad = input1.grad

        output = output.detach().numpy().astype(np.float16)
        input_grad = input_grad.detach().numpy().astype(np.float16)

        return output, input_grad

    def npu_op_exec(self, input1, num_groups):
        input1.requires_grad = True
        output = torch.nn.functional.group_norm(input1, num_groups).to("npu")
        output.backward(torch.ones_like(output))
        input_grad = input1.grad

        output = output.detach().cpu().numpy()
        input_grad = input_grad.detach().cpu().numpy()

        return output, input_grad

    @unittest.skipIf(IS_ASCEND_950, "NC1HWC0 (format 3) is not supported on Ascend950")
    def test_GroupNorm_Backward_default_fp32(self):
        # create inputs and params
        shape_format = [
            [[np.float32, 0, [20, 6, 10, 10]], 2],
            [[np.float32, 3, [20, 6, 10, 10]], 2],
            [[np.float32, 0, [20, 2, 10, 10]], 2],
            [[np.float32, 3, [20, 2, 10, 10]], 2],
        ]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item[0], -100, 100)

            # run exec
            cpu_output, cpu_input_grad = self.cpu_op_exec(cpu_input1, item[1])
            npu_output, npu_input_grad = self.npu_op_exec(npu_input1, item[1])

            # results comparison
            # Please remove this specified fp32 threshold if precision problem got fixed.
            self.assertRtolEqual(cpu_output, npu_output, prec=1e-2)
            self.assertRtolEqual(cpu_input_grad, npu_input_grad, prec=1e-2)

    @unittest.skipIf(IS_ASCEND_950, "NC1HWC0 (format 3) is not supported on Ascend950")
    def test_GroupNorm_Backward_default_fp16(self):
        # create inputs and params
        shape_format = [
            [[np.float16, 0, [20, 6, 10, 10]], 2],
            [[np.float16, 3, [20, 6, 10, 10]], 2],
            [[np.float16, 0, [20, 2, 10, 10]], 2],
            [[np.float16, 3, [20, 2, 10, 10]], 2],
        ]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item[0], -100, 100)

            # run exec
            cpu_output, cpu_input_grad = self.cpu_op_fp16_exec(cpu_input1, item[1])
            npu_output, npu_input_grad = self.npu_op_exec(npu_input1, item[1])

            # results comparison
            # Please remove this specified fp32 threshold if precision problem got fixed.
            self.assertRtolEqual(cpu_output, npu_output, prec16=1e-2)
            self.assertRtolEqual(cpu_input_grad, npu_input_grad, prec16=1e-2)

    def test_group_norm_backward_bias_only(self):
        x = torch.randn(2, 6, 4, 4, requires_grad=True)
        bias = torch.randn(6, requires_grad=True)
        dy = torch.randn_like(x)
        x_npu = x.detach().npu().requires_grad_()
        bias_npu = bias.detach().npu().requires_grad_()

        # A fixed unit weight also works on older CPU kernels without bias-only support.
        ref = torch.nn.functional.group_norm(x, 3, torch.ones_like(bias), bias)
        out = torch.nn.functional.group_norm(x_npu, 3, weight=None, bias=bias_npu)
        ref.backward(dy)
        out.backward(dy.npu())
        self.assertRtolEqual(x.grad, x_npu.grad)
        self.assertRtolEqual(bias.grad, bias_npu.grad)

    def test_native_group_norm_backward_without_weight(self):
        # Autograd cannot request a weight gradient for an absent weight.
        x = torch.randn(2, 6, 4, 4)
        dy = torch.randn_like(x)
        weight = torch.ones(6)
        dims = (2, 6, 16, 3)  # N, C, HxW, groups
        _, mean, rstd = torch.native_group_norm(x, weight, None, *dims, 1e-5)
        npu_args = (dy.npu(), x.npu(), mean.npu(), rstd.npu())
        backward = torch.ops.aten.native_group_norm_backward.default
        for mask in ((True, True, False), (True, True, True)):
            with self.subTest(mask=mask):
                expected = backward(dy, x, mean, rstd, weight, *dims, mask)
                actual = backward(*npu_args, None, *dims, mask)
                for requested, cpu_grad, npu_grad in zip(mask, expected, actual):
                    if requested:
                        self.assertRtolEqual(cpu_grad, npu_grad)
                    else:
                        self.assertIsNone(npu_grad)

    def test_GroupNorm_Backward_case1(self):
        # create inputs and params
        shape_format = [
            [[np.float32, 0, [48, 32, 320, 320]], 32],
            [[np.float32, 0, [48, 64, 160, 160]], 32],
            [[np.float32, 0, [48, 32, 160, 160]], 32],
            [[np.float32, 0, [48, 128, 80, 80]], 32],
            [[np.float32, 0, [48, 64, 80, 80]], 32],
            [[np.float32, 0, [48, 256, 40, 40]], 32],
            [[np.float32, 0, [48, 128, 40, 40]], 32],
            [[np.float32, 0, [48, 512, 20, 20]], 32],
            [[np.float32, 0, [48, 256, 20, 20]], 32],
            [[np.float32, 0, [48, 512, 20, 20]], 32],
        ]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item[0], -100, 100)

            # run exec
            cpu_output, cpu_input_grad = self.cpu_op_exec(cpu_input1, item[1])
            npu_output, npu_input_grad = self.npu_op_exec(npu_input1, item[1])

            # results comparison
            self.assertRtolEqual(cpu_output, npu_output)
            self.assertRtolEqual(cpu_input_grad, npu_input_grad)

    def test_GroupNorm_Backward_case2(self):
        # create inputs and params
        shape_format = [
            [[np.float32, 0, [4, 128, 384, 384]], 32],
            [[np.float32, 0, [4, 128, 768, 768]], 32],
            [[np.float32, 0, [4, 1280, 12, 12]], 32],
            [[np.float32, 0, [4, 1280, 24, 24]], 32],
            [[np.float32, 0, [4, 1280, 48, 48]], 32],
            [[np.float32, 0, [4, 1920, 24, 24]], 32],
            [[np.float32, 0, [4, 1920, 48, 48]], 32],
            [[np.float32, 0, [4, 256, 192, 192]], 32],
            [[np.float32, 0, [4, 256, 384, 384]], 32],
            [[np.float32, 0, [4, 2560, 12, 12]], 32],
            [[np.float32, 0, [4, 2560, 24, 24]], 32],
            [[np.float32, 0, [4, 320, 48, 48]], 32],
            [[np.float32, 0, [4, 320, 96, 96]], 32],
            [[np.float32, 0, [4, 512, 192, 96]], 32],
            [[np.float32, 0, [4, 512, 9216]], 32],
            [[np.float32, 0, [4, 512, 96, 96]], 32],
            [[np.float32, 0, [4, 640, 24, 24]], 32],
            [[np.float32, 0, [4, 640, 48, 48]], 32],
            [[np.float32, 0, [4, 640, 96, 96]], 32],
            [[np.float32, 0, [4, 960, 48, 48]], 32],
        ]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item[0], -100, 100)

            # run exec
            cpu_output, cpu_input_grad = self.cpu_op_exec(cpu_input1, item[1])
            npu_output, npu_input_grad = self.npu_op_exec(npu_input1, item[1])

            # results comparison
            self.assertRtolEqual(cpu_output, npu_output)
            self.assertRtolEqual(cpu_input_grad, npu_input_grad)

    def test_GroupNorm_Backward_case3(self):
        # create inputs and params
        shape_format = [
            [[np.float32, 0, [1, 256, 100, 152]], 32],
        ]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item[0], -100, 100)

            # run exec
            cpu_output, cpu_input_grad = self.cpu_op_exec(cpu_input1, item[1])
            npu_output, npu_input_grad = self.npu_op_exec(npu_input1, item[1])

            # results comparison
            self.assertRtolEqual(cpu_output, npu_output)
            self.assertRtolEqual(cpu_input_grad, npu_input_grad)


if __name__ == "__main__":
    run_tests()
