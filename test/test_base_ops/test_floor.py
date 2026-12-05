import torch
import numpy as np
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import create_common_tensor


class TestFloor(TestCase):
    def cpu_op_exec(self, input1):
        output = torch.floor(input1)
        output = output.numpy()
        return output

    def npu_op_exec(self, input1):
        output = torch.floor(input1)
        output = output.to("cpu")
        output = output.numpy()
        return output

    def cpu_op_inter_exec(self, input1):
        torch.floor_(input1)
        output = input1.numpy()
        return output

    def npu_op_inter_exec(self, input1):
        torch.floor_(input1)
        output = input1.to("cpu")
        output = output.numpy()
        return output

    def cpu_op_out_exec(self, input1, output):
        torch.floor(input1, out=output)
        output = output.numpy()
        return output

    def npu_op_out_exec(self, input1, output):
        torch.floor(input1, out=output)
        output = output.to("cpu")
        output = output.numpy()
        return output

    def test_floor_float32_shape_format(self):
        format_list = [0, 3]
        shape_list = [[256, 1, 1, 1], [1024, 32, 7, 7], [1024, 32, 7], [1024, 32], [1024]]
        shape_format = [
            [np.float32, i, j] for i in format_list for j in shape_list
        ]
        for item in shape_format:
            cpu_input, npu_input = create_common_tensor(item, 1, 100)
            cpu_output = self.cpu_op_exec(cpu_input)
            npu_output = self.npu_op_exec(npu_input)
            self.assertRtolEqual(cpu_output, npu_output)

    def test_floor_inter_float32_shape_format(self):
        format_list = [0, 3]
        shape_list = [[256, 1, 1, 1], [1024, 32, 7, 7], [1024, 32, 7], [1024, 32], [1024]]
        shape_format = [
            [np.float32, i, j] for i in format_list for j in shape_list
        ]
        for item in shape_format:
            cpu_input, npu_input = create_common_tensor(item, 1, 100)
            cpu_output = self.cpu_op_inter_exec(cpu_input)
            npu_output = self.npu_op_inter_exec(npu_input)
            self.assertRtolEqual(cpu_output, npu_output)

    def test_floor_out_float32_shape_format(self):
        shape_format = [
            [[np.float32, 0, [1024, 32, 7, 7]], [np.float32, 0, [1024, 32, 7, 7]]],
            [[np.float32, 0, [1024, 32, 7]], [np.float32, 0, [1024, 32]]],
            [[np.float32, 0, [1024, 32]], [np.float32, 0, [1024, 32]]],
            [[np.float32, 0, [1024]], [np.float32, 0, [1024, 1]]],
            [[np.float32, 3, [1024, 32, 7, 7]], [np.float32, 3, [1024, 32, 7, 7]]],
            [[np.float32, 3, [1024, 32, 7]], [np.float32, 3, [1024, 32]]],
            [[np.float32, 3, [1024, 32]], [np.float32, 3, [1024, 20]]],
            [[np.float32, 3, [1024]], [np.float32, 3, [1024]]],
        ]
        for item in shape_format:
            cpu_input, npu_input = create_common_tensor(item[0], 1, 100)
            cpu_output, npu_output = create_common_tensor(item[1], 1, 100)
            cpu_output = self.cpu_op_exec(cpu_input)
            npu_output = self.npu_op_out_exec(npu_input, npu_output)
            self.assertRtolEqual(cpu_output, npu_output)

    def test_floor_float16_shape_format(self):
        format_list = [0, 3]
        shape_list = [[256, 1, 1, 1], [1024, 32, 7, 7], [1024, 32, 7], [1024, 32], [1024]]
        shape_format = [
            [np.float16, i, j] for i in format_list for j in shape_list
        ]
        for item in shape_format:
            cpu_input, npu_input = create_common_tensor(item, 1, 100)
            if item[0] == np.float16:
                cpu_input = cpu_input.to(torch.float32)
            cpu_output = self.cpu_op_exec(cpu_input)
            npu_output = self.npu_op_exec(npu_input)
            if item[0] == np.float16:
                cpu_output = cpu_output.astype(np.float16)
            self.assertRtolEqual(cpu_output, npu_output)

    def test_floor_inter_float16_shape_format(self):
        format_list = [0, 3]
        shape_list = [[256, 1, 1, 1], [1024, 32, 7, 7], [1024, 32, 7], [1024, 32], [1024]]
        shape_format = [
            [np.float16, i, j] for i in format_list for j in shape_list
        ]
        for item in shape_format:
            cpu_input, npu_input = create_common_tensor(item, 1, 100)
            if item[0] == np.float16:
                cpu_input = cpu_input.to(torch.float32)
            cpu_output = self.cpu_op_inter_exec(cpu_input)
            npu_output = self.npu_op_inter_exec(npu_input)
            if item[0] == np.float16:
                cpu_output = cpu_output.astype(np.float16)
            self.assertRtolEqual(cpu_output, npu_output)

    def test_floor_out_float16_shape_format(self):
        shape_format = [
            [[np.float16, 0, [1024, 32, 7, 7]], [np.float16, 0, [1024, 32, 7, 7]]],
            [[np.float16, 0, [1024, 32, 7]], [np.float16, 0, [1024, 32]]],
            [[np.float16, 0, [1024, 32]], [np.float16, 0, [1024, 32]]],
            [[np.float16, 0, [1024]], [np.float16, 0, [1024, 1]]],
            [[np.float16, 3, [1024, 32, 7, 7]], [np.float16, 3, [1024, 32, 7, 7]]],
            [[np.float16, 3, [1024, 32, 7]], [np.float16, 3, [1024, 32]]],
            [[np.float16, 3, [1024, 32]], [np.float16, 3, [1024, 20]]],
            [[np.float16, 3, [1024]], [np.float16, 3, [1024]]],
        ]
        for item in shape_format:
            cpu_input, npu_input = create_common_tensor(item[0], 1, 100)
            cpu_output, npu_output = create_common_tensor(item[1], 1, 100)
            if item[0][0] == np.float16:
                cpu_input = cpu_input.to(torch.float32)
                cpu_output = cpu_output.to(torch.float32)
            cpu_output = self.cpu_op_exec(cpu_input)
            npu_output = self.npu_op_out_exec(npu_input, npu_output)
            if item[0][0] == np.float16:
                cpu_output = cpu_output.astype(np.float16)
            self.assertRtolEqual(cpu_output, npu_output)

    def test_floor_integer_identity_npu(self):
        """Integer floor/floor_ is identity on NPU (see the integral identity guard in the codegen templates)."""
        dtypes = [
            torch.int8,
            torch.uint8,
            torch.int16,
            torch.int32,
            torch.int64,
        ]
        for dt in dtypes:
            cpu_x = torch.tensor([[1, -2, 7], [-3, 0, 42]], dtype=dt)
            npu_x = cpu_x.npu()

            self.assertEqual(torch.floor(cpu_x), cpu_x)
            self.assertEqual(torch.floor(npu_x).cpu(), cpu_x)

            npu_inplace = cpu_x.clone().npu()
            npu_inplace.floor_()
            self.assertEqual(npu_inplace.cpu(), cpu_x)

    def test_floor_integer_out_npu(self):
        """Integer floor with out= matches CPU: resize an empty or mismatched out, dtype mismatch must raise."""
        dtypes = [
            torch.int8,
            torch.uint8,
            torch.int16,
            torch.int32,
            torch.int64,
        ]
        for dt in dtypes:
            cpu_x = torch.tensor([[1, -2, 7], [-3, 0, 42]], dtype=dt)
            npu_x = cpu_x.npu()

            for shape in [(0,), (3,), (5, 2)]:
                cpu_out = torch.empty(shape, dtype=dt)
                npu_out = torch.empty(shape, dtype=dt, device="npu")
                torch.floor(cpu_x, out=cpu_out)
                torch.floor(npu_x, out=npu_out)
                self.assertEqual(npu_out.cpu(), cpu_out)
                self.assertEqual(npu_out.shape, cpu_x.shape)

            bad_out = torch.empty(2, 2, dtype=torch.float32, device="npu")
            with self.assertRaises(RuntimeError):
                torch.floor(npu_x, out=bad_out)

    def test_floor_bool_rejected_npu(self):
        """Bool must stay rejected on NPU as in CPU eager (the aten integer no-op uses includeBool=false)."""
        cpu_x = torch.tensor([True, False, True])
        npu_x = cpu_x.npu()

        with self.assertRaises(NotImplementedError):
            torch.floor(cpu_x)
        with self.assertRaises(RuntimeError):
            torch.floor(npu_x)
        with self.assertRaises(RuntimeError):
            npu_x.floor_()


if __name__ == "__main__":
    run_tests()
