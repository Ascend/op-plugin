import torch
import numpy as np
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import create_common_tensor


class TestFmod(TestCase):
    def cpu_op_exec(self, input1, input2):
        output = torch.fmod(input1, input2)
        output = output.numpy()
        return output

    def npu_op_exec(self, input1, input2):
        output = torch.fmod(input1, input2)
        output = output.to("cpu")
        output = output.numpy()
        return output

    def npu_op_exec_out(self, input1, input2, input3):
        torch.fmod(input1, input2, out=input3)
        output = input3.to("cpu")
        output = output.numpy()
        return output

    def case_exec_tensor(self, shape):
        for item in shape:
            cpu_input1, npu_input1 = create_common_tensor(item[0], 1, 100)
            cpu_input2, npu_input2 = create_common_tensor(item[1], 1, 100)
            npu_input3 = torch.empty(0).npu().to(cpu_input1.dtype)
            cpu_output = self.cpu_op_exec(cpu_input1, cpu_input2)
            npu_output = self.npu_op_exec(npu_input1, npu_input2)
            npu_output_out = self.npu_op_exec_out(npu_input1, npu_input2, npu_input3)
            self.assertEqual(cpu_output, npu_output)
            self.assertEqual(npu_output_out, npu_output)

    def case_exec_scalar(self, shape):
        for item in shape:
            cpu_input1, npu_input1 = create_common_tensor(item[0], 1, 100)
            npu_input3 = torch.empty(0).npu().to(cpu_input1.dtype)
            cpu_output = self.cpu_op_exec(cpu_input1, item[1])
            npu_output = self.npu_op_exec(npu_input1, item[1])
            npu_output_out = self.npu_op_exec_out(npu_input1, item[1], npu_input3)
            self.assertEqual(cpu_output, npu_output)
            self.assertEqual(npu_output_out, npu_output)

    def case_exec_tensor_fp16(self, shape):
        for item in shape:
            cpu_input1, npu_input1 = create_common_tensor(item[0], 1, 100)
            cpu_input2, npu_input2 = create_common_tensor(item[1], 1, 100)
            npu_input3 = torch.empty(0).npu().to(cpu_input1.dtype)
            cpu_input1 = cpu_input1.to(torch.float32)
            cpu_input2 = cpu_input2.to(torch.float32)
            cpu_output = self.cpu_op_exec(cpu_input1, cpu_input2)
            npu_output = self.npu_op_exec(npu_input1, npu_input2)
            npu_output_out = self.npu_op_exec_out(npu_input1, npu_input2, npu_input3)
            cpu_output = cpu_output.astype(np.float16)
            self.assertEqual(cpu_output, npu_output)
            self.assertEqual(npu_output_out, npu_output)

    def case_exec_scalar_fp32(self, shape):
        for item in shape:
            cpu_input1, npu_input1 = create_common_tensor(item[0], 1, 100)
            npu_input3 = torch.empty(0).npu().to(cpu_input1.dtype)
            cpu_input1 = cpu_input1.to(torch.float32)
            cpu_output = self.cpu_op_exec(cpu_input1, item[1])
            npu_output = self.npu_op_exec(npu_input1, item[1])
            npu_output_out = self.npu_op_exec_out(npu_input1, item[1], npu_input3)
            cpu_output = cpu_output.astype(np.float16)
            self.assertEqual(cpu_output, npu_output)
            self.assertEqual(npu_output_out, npu_output)

    def test_fmod_shape_format_fp32(self):
        format_list = [0, 3]
        shape_list = [[5, 6], [3, 4, 5]]
        shape_format_tensor = [[[np.float32, i, j], [np.float32, i, j]]
                               for i in format_list for j in shape_list]
        shape_format_scalar_tensor = [
            [[np.float32, i, j], 5] for i in format_list for j in shape_list
        ]
        self.case_exec_tensor(shape_format_tensor)
        self.case_exec_scalar(shape_format_scalar_tensor)

    def test_fmod_shape_format_fp16(self):
        format_list = [0, 3]
        shape_list = [[5, 6], [3, 4, 5]]
        shape_format_tensor = [[[np.float16, i, j], [np.float16, i, j]]
                               for i in format_list for j in shape_list]
        shape_format_scalar_tensor = [
            [[np.float16, i, j], 5] for i in format_list for j in shape_list
        ]
        self.case_exec_tensor_fp16(shape_format_tensor)
        self.case_exec_scalar_fp32(shape_format_scalar_tensor)

    def test_fmod_mix_dtype(self):
        npu_input1, npu_input2 = create_common_tensor([np.float32, 0, (2, 3)], 1, 100)
        npu_input3, npu_input4 = create_common_tensor([np.float16, 0, (2, 3)], 1, 100)
        cpu_output = self.cpu_op_exec(npu_input1, npu_input3)
        npu_output = self.npu_op_exec(npu_input2, npu_input4)
        self.assertRtolEqual(cpu_output, npu_output)

    def test_fmod_int_dtype(self):
        cpu_input1, npu_input1 = create_common_tensor([np.uint8, 0, (2, 3)], 1, 100)
        cpu_input2, npu_input2 = create_common_tensor([np.float16, 0, (2, 3)], 1, 100)
        cpu_output = self.cpu_op_exec(cpu_input1, cpu_input2)
        npu_output = self.npu_op_exec(npu_input1, npu_input2)
        self.assertRtolEqual(cpu_output, npu_output)

    def test_int_zero_divisor_raises(self):
        cpu_input1 = torch.tensor([1, 2, 3], dtype=torch.int64)
        cpu_input2 = torch.tensor([1, 0, 3], dtype=torch.int64)
        npu_input1 = cpu_input1.npu()
        npu_input2 = cpu_input2.npu()
        with self.assertRaisesRegex(RuntimeError, "ZeroDivisionError"):
            torch.fmod(cpu_input1, cpu_input2)
        with self.assertRaisesRegex(RuntimeError, "ZeroDivisionError"):
            torch.fmod(npu_input1, npu_input2)

    def test_promoted_float_no_raise(self):
        cpu_input1 = torch.tensor([1.0, 2.0, 3.0, 4.0])
        cpu_input2 = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
        npu_input1 = cpu_input1.npu()
        npu_input2 = cpu_input2.npu()
        cpu_output = torch.fmod(cpu_input1, cpu_input2)
        npu_output = torch.fmod(npu_input1, npu_input2).cpu()
        self.assertEqual(cpu_output.dtype, npu_output.dtype)
        self.assertRtolEqual(cpu_output[1:].numpy(), npu_output[1:].numpy())

    def test_empty_dividend_zero_divisor_no_raise(self):
        # Same contract as floor_divide: an empty dividend performs no
        # computation, so the zero divisor must not raise.
        cpu_input1 = torch.empty(0, dtype=torch.int64)
        cpu_input2 = torch.tensor(0, dtype=torch.int64)
        npu_input1 = cpu_input1.npu()
        npu_input2 = cpu_input2.npu()
        cpu_output = torch.fmod(cpu_input1, cpu_input2)
        npu_output = torch.fmod(npu_input1, npu_input2).cpu()
        self.assertEqual(list(cpu_output.shape), list(npu_output.shape))
        self.assertEqual(cpu_output.dtype, npu_output.dtype)
        self.assertEqual(0, npu_output.numel())


if __name__ == "__main__":
    run_tests()
