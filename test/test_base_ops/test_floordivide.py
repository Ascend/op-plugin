import copy
import torch
import numpy as np
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import create_common_tensor


class TestFloorDivide(TestCase):

    def generate_data(self, min1, max1, shape, dtype):
        input1 = np.random.uniform(min1, max1, shape).astype(dtype)
        input2 = np.random.uniform(min1, max1, shape).astype(dtype)

        # modify from numpy.ndarray to torch.tensor
        npu_input1 = torch.from_numpy(input1)
        npu_input2 = torch.from_numpy(input2)

        return npu_input1, npu_input2

    def generate_three_data(self, min1, max1, shape, dtype):
        input1 = np.random.uniform(min1, max1, shape).astype(dtype)
        input2 = np.random.uniform(min1, max1, shape).astype(dtype)
        input3 = np.random.uniform(min1, max1, shape).astype(dtype)

        # modify from numpy.ndarray to torch.tensor
        npu_input1 = torch.from_numpy(input1)
        npu_input2 = torch.from_numpy(input2)
        npu_input3 = torch.from_numpy(input3)

        return npu_input1, npu_input2, npu_input3

    def cpu_op_exec(self, input1, input2):
        output = torch.floor_divide(input1, input2)
        output = output.numpy()
        return output

    def npu_op_exec(self, input1, input2):
        input1 = input1.to("npu")
        input2 = input2.to("npu")
        output = torch.floor_divide(input1, input2)
        output = output.to("cpu")
        output = output.numpy()
        return output

    def npu_op_exec_scalar(self, input1, input2):
        input1 = input1.to("npu")
        output = torch.floor_divide(input1, input2)
        output = output.to("cpu")
        output = output.numpy()
        return output

    def npu_op_exec_out(self, input1, input2, input3):
        input1 = input1.to("npu")
        input2 = input2.to("npu")
        output = input3.to("npu")
        torch.floor_divide(input1, input2, out=output)
        output = output.to("cpu")
        output = output.numpy()
        return output

    def test_floor_divide_float32(self):
        npu_input1, npu_input2 = self.generate_data(1, 100, (1, 2), np.float32)
        cpu_output = self.cpu_op_exec(npu_input1, npu_input2)
        npu_output = self.npu_op_exec(npu_input1, npu_input2)
        self.assertRtolEqual(cpu_output, npu_output)

    def test_floor_divide_float32_out(self):
        npu_input1, npu_input2, npu_input3 = self.generate_three_data(1, 100, (1, 2), np.float32)
        cpu_output = self.cpu_op_exec(npu_input1, npu_input2)
        npu_output = self.npu_op_exec_out(npu_input1, npu_input2, npu_input3)
        self.assertRtolEqual(cpu_output, npu_output)

    def test_floor_divide_int32(self):
        npu_input1, npu_input2 = self.generate_data(1, 100, (1, 2), np.int32)
        cpu_output = self.cpu_op_exec(npu_input1, npu_input2)
        npu_output = self.npu_op_exec(npu_input1, npu_input2)
        self.assertRtolEqual(cpu_output, npu_output)

    def test_floor_divide_int8(self):
        npu_input1, npu_input2 = self.generate_data(1, 100, (1, 2), np.int8)
        cpu_output = self.cpu_op_exec(npu_input1, npu_input2)
        npu_output = self.npu_op_exec(npu_input1, npu_input2)
        self.assertRtolEqual(cpu_output, npu_output)

    def test_floor_divide_uint8(self):
        npu_input1, npu_input2 = self.generate_data(1, 100, (1, 3), np.uint8)
        cpu_output = self.cpu_op_exec(npu_input1, npu_input2)
        npu_output = self.npu_op_exec(npu_input1, npu_input2)
        self.assertRtolEqual(cpu_output, npu_output)

    def test_floor_divide_scalar_float32(self):
        npu_input1, _ = self.generate_data(1, 100, (1, 3), np.float32)
        cpu_output = self.cpu_op_exec(npu_input1, 1)
        npu_output = self.npu_op_exec_scalar(npu_input1, 1)
        self.assertRtolEqual(cpu_output, npu_output)

    def test_floor_divide_scalar_bool(self):
        npu_input1, _ = self.generate_data(1, 10, (2, 5), np.float32)
        cpu_output = self.cpu_op_exec(npu_input1 > 5, 1.0)
        npu_output = self.npu_op_exec_scalar(npu_input1 > 5, 1.0)
        self.assertRtolEqual(cpu_output, npu_output)

    def test_floor_divide_scalar_int32(self):
        npu_input1, _ = self.generate_data(1, 10, (4, 6), np.int32)
        cpu_output = self.cpu_op_exec(npu_input1, 1.5)
        npu_output = self.npu_op_exec_scalar(npu_input1, 1.5)
        self.assertRtolEqual(cpu_output, npu_output)

    def npu_uncontiguous_op_exec_scalar(self, input1, input2):
        input1 = input1.to("npu")
        input1 = input1.as_strided([2, 2], [1, 2], 1)
        output = torch.floor_divide(input1, input2)
        output = output.to("cpu")
        output = output.numpy()
        return output

    def cpu_uncontiguous_op_exec_scalar(self, input1, input2):
        input1 = input1.as_strided([2, 2], [1, 2], 1)
        output = torch.floor_divide(input1, input2)
        output = output.numpy()
        return output

    def test_floor_divide_uncontiguous_float32_scalar(self):
        npu_input1, npu_input2 = self.generate_data(1, 100, (4, 3), np.float32)
        cpu_input1 = copy.deepcopy(npu_input1)
        cpu_output = self.cpu_uncontiguous_op_exec_scalar(cpu_input1, 2)
        npu_output = self.npu_uncontiguous_op_exec_scalar(npu_input1, 2)
        self.assertRtolEqual(cpu_output, npu_output)

    def test_int_zero_divisor_raises(self):
        cpu_input1 = torch.tensor([1, 2, 3], dtype=torch.int64)
        cpu_input2 = torch.tensor([1, 0, 3], dtype=torch.int64)
        npu_input1 = cpu_input1.npu()
        npu_input2 = cpu_input2.npu()
        with self.assertRaisesRegex(RuntimeError, "ZeroDivisionError"):
            torch.floor_divide(cpu_input1, cpu_input2)
        with self.assertRaisesRegex(RuntimeError, "ZeroDivisionError"):
            torch.floor_divide(npu_input1, npu_input2)

    def test_promoted_float_no_raise(self):
        cpu_input1 = torch.tensor([1.0, 2.0, 3.0, 4.0])
        cpu_input2 = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
        npu_input1 = cpu_input1.npu()
        npu_input2 = cpu_input2.npu()
        cpu_output = torch.floor_divide(cpu_input1, cpu_input2)
        npu_output = torch.floor_divide(npu_input1, npu_input2).cpu()
        self.assertEqual(cpu_output.dtype, npu_output.dtype)
        self.assertRtolEqual(cpu_output[1:].numpy(), npu_output[1:].numpy())

    def test_empty_dividend_zero_divisor_no_raise(self):
        # An empty dividend has no element to divide, so CPU returns an empty
        # result instead of raising; NPU must keep the same contract because
        # refs decompositions (tril_indices(0, 0), triu_indices(0, 0)) divide an
        # empty tensor by a zero scalar.
        cpu_input1 = torch.empty(0, dtype=torch.int64)
        cpu_input2 = torch.tensor(0, dtype=torch.int64)
        npu_input1 = cpu_input1.npu()
        npu_input2 = cpu_input2.npu()
        cpu_output = torch.floor_divide(cpu_input1, cpu_input2)
        npu_output = torch.floor_divide(npu_input1, npu_input2).cpu()
        self.assertEqual(list(cpu_output.shape), list(npu_output.shape))
        self.assertEqual(cpu_output.dtype, npu_output.dtype)
        self.assertEqual(0, npu_output.numel())


if __name__ == '__main__':
    run_tests()
