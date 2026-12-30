import torch
import numpy as np
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import create_common_tensor


class TestHeaviside(TestCase):
    def cpu_op_exec(self, input1, values):
        output = torch.heaviside(input1, values)
        output = output.numpy()
        return output

    def npu_op_exec(self, input1, values):
        output = torch.heaviside(input1, values)
        output = output.to("cpu")
        output = output.numpy()
        return output

    def npu_op_exec_out(self, input1, values, out):
        torch.heaviside(input1, values, out=out)
        output = out.to("cpu")
        output = output.numpy()
        return output

    def npu_op_exec_inplace(self, input1, values):
        input1.heaviside_(values)
        output = input1.to("cpu")
        output = output.numpy()
        return output

    def test_heaviside_common_shape_format(self):
        shape_format = [
            [[np.float16, 0, (4, 12, 12, 128)], [np.float16, 0, (4, 12, 12, 128)]],
            [[np.float16, 0, (4, 12, 12, 128)], [np.float16, 0, (12, 128)]],
            [[np.float16, 0, (4, 128)], [np.float16, 0, (256, 4, 128)]],
            [[np.float32, 0, (4, 12, 12, 128)], [np.float32, 0, (4, 12, 12, 128)]],
            [[np.float32, 0, (4, 12, 12, 128)], [np.float32, 0, (12, 128)]],
            [[np.float32, 0, (4, 128)], [np.float32, 0, (256, 4, 128)]],
            [[np.float16, 2, (4, 12, 12, 128)], [np.float16, 0, (12, 128)]],
            [[np.float32, 2, (4, 12, 12, 128)], [np.float32, 0, (12, 128)]],
            [[np.float16, 2, (256, 4, 128)], [np.float16, 0, (4, 128)]],
            [[np.float32, 2, (256, 4, 128)], [np.float32, 0, (4, 128)]],
        ]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item[0], -1, 1)
            cpu_values, npu_values = create_common_tensor(item[1], -1, 1)
            cpu_output = self.cpu_op_exec(cpu_input1, cpu_values)
            npu_output = self.npu_op_exec(npu_input1, npu_values)
            self.assertRtolEqual(cpu_output, npu_output)

    def test_heaviside_out(self):
        shape_format = [
            [[np.float16, 0, (4, 12, 12, 128)], [np.float16, 0, (12, 128)]],
            [[np.float32, 0, (4, 12, 12, 128)], [np.float32, 0, (12, 128)]],
            [[np.float16, 0, (4, 128)], [np.float16, 0, (256, 4, 128)]],
            [[np.float32, 0, (4, 128)], [np.float32, 0, (256, 4, 128)]],
        ]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item[0], -1, 1)
            cpu_values, npu_values = create_common_tensor(item[1], -1, 1)
            broadcast_shape = np.broadcast(np.empty(cpu_input1.shape), np.empty(cpu_values.shape)).shape
            out_item = [item[0][0], 0, broadcast_shape]
            cpu_out, npu_out = create_common_tensor(out_item, -1, 1)
            torch.heaviside(cpu_input1, cpu_values, out=cpu_out)
            npu_output = self.npu_op_exec_out(npu_input1, npu_values, npu_out)
            self.assertRtolEqual(cpu_out.numpy(), npu_output)

    def test_heaviside_inplace(self):
        shape_format = [
            [[np.float16, 0, (4, 12, 12, 128)], [np.float16, 0, (12, 128)]],
            [[np.float32, 0, (4, 12, 12, 128)], [np.float32, 0, (4, 1, 1, 128)]],
            [[np.float32, 0, (4, 128)], [np.float32, 0, (128,)]],
        ]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item[0], -1, 1)
            cpu_values, npu_values = create_common_tensor(item[1], -1, 1)
            cpu_input1.heaviside_(cpu_values)
            npu_output = self.npu_op_exec_inplace(npu_input1, npu_values)
            self.assertRtolEqual(cpu_input1.numpy(), npu_output)

    def test_heaviside_special_values(self):
        input1 = torch.tensor([-1.5, -0.0, 0.0, 2.0, 3.0], dtype=torch.float32)
        values = torch.tensor([0.5, 0.5, 0.5, 0.5, 0.5], dtype=torch.float32)
        expected = torch.tensor([0.0, 0.5, 0.5, 1.0, 1.0], dtype=torch.float32)
        npu_output = self.npu_op_exec(input1.npu(), values.npu())
        self.assertRtolEqual(expected.numpy(), npu_output)

        values_scalar = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0], dtype=torch.float32)
        npu_output = self.npu_op_exec(input1.npu(), values_scalar.npu())
        self.assertRtolEqual(torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0]).numpy(), npu_output)

    def test_heaviside_second_arg_0d_cpu_tensor(self):
        cpu_a = torch.tensor([-1.0, 0.0, 1.0, 2.0])
        cpu_b = torch.tensor(0.5)
        npu_a = cpu_a.npu()
        cpu_output = torch.heaviside(cpu_a, cpu_b)
        npu_output = torch.heaviside(npu_a, cpu_b)
        self.assertRtolEqual(cpu_output, npu_output.cpu())

        npu_a_inplace = cpu_a.npu()
        cpu_a_inplace = cpu_a.clone()
        cpu_a_inplace.heaviside_(cpu_b)
        npu_a_inplace.heaviside_(cpu_b)
        self.assertRtolEqual(cpu_a_inplace, npu_a_inplace.cpu())

    def test_heaviside_int_and_bool(self):
        # values far beyond the exact integer range of float32 must be returned unchanged
        int_input = torch.tensor([-2, -1, 0, 1, 2], dtype=torch.int32)
        int_values = torch.tensor(2 ** 31 - 1, dtype=torch.int32)
        cpu_output = self.cpu_op_exec(int_input, int_values)
        npu_output = self.npu_op_exec(int_input.npu(), int_values.npu())
        self.assertTrue(npu_output.dtype == np.int32)
        self.assertTrue(np.array_equal(cpu_output, npu_output))

        long_input = torch.tensor([-2, -1, 0, 1, 2], dtype=torch.int64)
        long_values = torch.tensor([-(2 ** 40 + 1), 2 ** 40 + 1, 2 ** 53 + 1, -(2 ** 53 + 1), 2 ** 62], dtype=torch.int64)
        cpu_output = self.cpu_op_exec(long_input, long_values)
        npu_output = self.npu_op_exec(long_input.npu(), long_values.npu())
        self.assertTrue(npu_output.dtype == np.int64)
        self.assertTrue(np.array_equal(cpu_output, npu_output))

        bool_input = torch.tensor([True, False, True, False])
        bool_values = torch.tensor(True)
        cpu_output = self.cpu_op_exec(bool_input, bool_values)
        npu_output = self.npu_op_exec(bool_input.npu(), bool_values.npu())
        self.assertTrue(npu_output.dtype == np.bool_)
        self.assertTrue(np.array_equal(cpu_output, npu_output))

    def test_heaviside_double(self):
        input1 = torch.tensor([-1.5, -0.0, 0.0, 2.0, float("nan")], dtype=torch.float64)
        values = torch.tensor([0.5, 0.5, 0.5, 0.5, 0.5], dtype=torch.float64)
        cpu_output = self.cpu_op_exec(input1, values)
        npu_output = self.npu_op_exec(input1.npu(), values.npu())
        self.assertTrue(npu_output.dtype == np.float64)
        self.assertTrue(np.array_equal(cpu_output, npu_output, equal_nan=True))

    def test_heaviside_first_arg_0d_cpu_tensor(self):
        cpu_a = torch.tensor(0.0)
        cpu_b = torch.tensor([-1.0, 0.0, 1.0, 2.0])
        npu_b = cpu_b.npu()
        cpu_output = torch.heaviside(cpu_a, cpu_b)
        npu_output = torch.heaviside(cpu_a, npu_b)
        self.assertEqual(npu_output.device.type, "npu")
        self.assertRtolEqual(cpu_output, npu_output.cpu())


if __name__ == "__main__":
    run_tests()
