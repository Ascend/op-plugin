import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import create_common_tensor


class TestAdaptiveAvgPool2d(TestCase):
    def cpu_op_exec(self, input1, output_size):
        m = nn.AdaptiveAvgPool2d(output_size)
        output = m(input1)
        return output.numpy()

    def npu_op_exec(self, input1, output_size):
        m = nn.AdaptiveAvgPool2d(output_size)
        output = m(input1).cpu()
        return output.numpy()

    def test_adaptive_avg_pool2d_shape_format_fp16(self, device="npu"):
        shape_format = [
            [np.float16, -1, (64, 10, 16, 32)],
            [np.float16, -1, (2, 16, 4, 32)],
            [np.float16, -1, (4, 16, 8, 4)],
            [np.float16, -1, (16, 8, 4)],
        ]
        output_list = [(1, 1), (2, 2)]
        for item in shape_format:
            cpu_input, npu_input = create_common_tensor(item, 1, 10)
            cpu_input = cpu_input.to(torch.float32)
            for output_size in output_list:
                cpu_output = self.cpu_op_exec(cpu_input, output_size)
                npu_output = self.npu_op_exec(npu_input, output_size)
                cpu_output = cpu_output.astype(npu_output.dtype)
                self.assertRtolEqual(cpu_output, npu_output)

    def test_adaptive_avg_pool2d_shape_format_fp32(self, device="npu"):
        shape_format = [
            [np.float32, -1, (64, 10, 16, 32)],
            [np.float32, -1, (2, 16, 4, 32)],
            [np.float32, -1, (4, 16, 8, 4)],
            [np.float32, -1, (16, 8, 4)],
        ]
        output_list = [(1, 1), (2, 2)]
        for item in shape_format:
            cpu_input, npu_input = create_common_tensor(item, 1, 10)
            for output_size in output_list:
                cpu_output = self.cpu_op_exec(cpu_input, output_size)
                npu_output = self.npu_op_exec(npu_input, output_size)
                self.assertRtolEqual(cpu_output, npu_output)

    def test_adaptive_avg_pool2d_input_dim_err(self, device="npu"):
        cpu_input = torch.ones(0)
        npu_input = cpu_input.npu()
        output_size = 2

        with self.assertRaises(RuntimeError) as cpu_err:
            self.cpu_op_exec(cpu_input, output_size)
        self.assertTrue("adaptive_avg_pool2d(): Expected 3D or 4D tensor, but got [0]" in str(cpu_err.exception))

        with self.assertRaises(ValueError) as npu_err:
            self.npu_op_exec(npu_input, output_size)
        self.assertTrue("adaptive_avg_pool2d(): Expected 3D or 4D tensor, but got [0]" in str(npu_err.exception))

    def test_adaptive_avg_pool2d_input_dim_zero_err(self, device="npu"):
        cpu_input = torch.randn(2, 3, 0, 4)
        npu_input = cpu_input.npu()
        output_size = 2

        with self.assertRaises(RuntimeError) as cpu_err:
            self.cpu_op_exec(cpu_input, output_size)
        self.assertTrue("adaptive_avg_pool2d(): Expected input to have non-zero size for non-batch dimensions"
                        in str(cpu_err.exception))

        with self.assertRaises(ValueError) as npu_err:
            self.npu_op_exec(npu_input, output_size)
        self.assertTrue("adaptive_avg_pool2d(): Expected input to have non-zero size for non-batch dimensions"
                        in str(npu_err.exception))

    def test_adaptive_avg_pool2d_output_size_err(self, device="npu"):
        cpu_input = torch.randn(1, 2, 4, 4)
        npu_input = cpu_input.npu()
        output_size = (2, 2, 2)
        msg = "adaptive_avg_pool2d: output_size must be 2"

        with self.assertRaisesRegex(RuntimeError, msg):
            F.adaptive_avg_pool2d(cpu_input, output_size)
        with self.assertRaisesRegex(ValueError, msg):
            F.adaptive_avg_pool2d(npu_input, output_size)

    def test_adaptive_avg_pool2d_out_dtype_err(self, device="npu"):
        npu_input = torch.randn(1, 2, 4, 4, dtype=torch.float32).npu()
        npu_output = torch.empty(1, 2, 2, 2, dtype=torch.float64).npu()
        with self.assertRaisesRegex(ValueError, "Expected dtype"):
            torch.ops.aten.adaptive_avg_pool2d.out(npu_input, (2, 2), out=npu_output)


if __name__ == "__main__":
    run_tests()
