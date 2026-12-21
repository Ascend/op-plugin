import numpy as np

import torch
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import create_common_tensor


class TestFillDiagonal(TestCase):
    def test_fill_diagonal_eager_gradient(self):
        for device in ("cpu", "npu"):
            with self.subTest(device=device):
                x = torch.ones((4, 4), device=device, requires_grad=True)
                y = x * 2
                self.assertIs(y.fill_diagonal_(0), y)
                y.sum().backward()
                expected = torch.full((4, 4), 2.).fill_diagonal_(0)
                torch.testing.assert_close(y.detach().cpu(), expected)
                torch.testing.assert_close(x.grad.cpu(), expected)

    def test_fill_diagonal_detects_modified_saved_tensor(self):
        for no_grad in (False, True):
            for strided in (False, True):
                with self.subTest(no_grad=no_grad, strided=strided):
                    x = torch.ones((4, 8) if strided else (4, 4), device="npu")
                    if strided:
                        x = x[:, ::2]
                    w = torch.ones((4, 4), device="npu", requires_grad=True)
                    loss = (w * x).sum()
                    version = x._version
                    with torch.set_grad_enabled(not no_grad):
                        self.assertIs(x.fill_diagonal_(0), x)
                    torch.testing.assert_close(x.diagonal().cpu(), torch.zeros(4))
                    self.assertGreater(x._version, version)
                    with self.assertRaisesRegex(RuntimeError, "modified by an inplace operation"):
                        loss.backward()

    def test_fill_diagonal_rejects_leaf_and_view(self):
        x = torch.ones((4, 4), device="npu", requires_grad=True)
        for target in (x, x.view(4, 4)):
            with self.assertRaisesRegex(RuntimeError, "leaf Variable"):
                target.fill_diagonal_(0)
        torch.testing.assert_close(x.detach().cpu(), torch.ones(4, 4))

    def test_fill_diagonal_precision_and_strided_gradient(self):
        dtypes = [torch.float16, torch.float32]
        if torch.npu.is_bf16_supported():
            dtypes.append(torch.bfloat16)

        def run_strided(x):
            y = x * 2
            view = y[:, 1:7:2]
            self.assertIs(view.fill_diagonal_(1.5, wrap=True), view)
            y.sum().backward()
            return y.detach().cpu(), x.grad.cpu()

        def run_3d(x):
            y = x * 2
            self.assertIs(y.fill_diagonal_(-1.25), y)
            y.sum().backward()
            return y.detach().cpu(), x.grad.cpu()

        for dtype in dtypes:
            with self.subTest(dtype=dtype, case="strided_wrap"):
                data = torch.linspace(-2, 2, 56, dtype=dtype).reshape(7, 8)
                expected, expected_grad = run_strided(data.clone().requires_grad_())
                actual, actual_grad = run_strided(data.npu().requires_grad_())
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)
            with self.subTest(dtype=dtype, case="3d"):
                data_3d = torch.linspace(-2, 2, 27, dtype=dtype).reshape(3, 3, 3)
                expected, expected_grad = run_3d(data_3d.clone().requires_grad_())
                actual, actual_grad = run_3d(data_3d.npu().requires_grad_())
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)

    def test_fill_diagonal_forward_ad(self):
        from torch.autograd import forward_ad

        for device in ("cpu", "npu"):
            for no_grad in (False, True):
                with self.subTest(device=device, no_grad=no_grad), forward_ad.dual_level():
                    x = torch.tensor([[1., 2.], [3., 4.]], device=device)
                    direction = torch.tensor([[10., 20.], [30., 40.]], device=device)
                    dual = forward_ad.make_dual(x, direction)
                    with torch.set_grad_enabled(not no_grad):
                        self.assertIs(dual.fill_diagonal_(0), dual)
                    value, tangent = forward_ad.unpack_dual(dual)
                    self.assertIsNotNone(tangent)
                    torch.testing.assert_close(value.cpu(), torch.tensor([[0., 2.], [3., 0.]]))
                    torch.testing.assert_close(tangent.cpu(), torch.tensor([[0., 20.], [30., 0.]]))

    def test_fill_diagonal_no_grad_leaf(self):
        x = torch.ones((2, 2), device="npu", requires_grad=True)
        version = x._version
        with torch.no_grad():
            self.assertIs(x.fill_diagonal_(7), x)
        self.assertEqual(x._version, version + 1)
        self.assertTrue(x.requires_grad)
        torch.testing.assert_close(x.detach().cpu(), torch.tensor([[7., 1.], [1., 7.]]))

    def test_fill_diagonal_inference_mode(self):
        with torch.inference_mode():
            x = torch.ones((2, 2), device="npu")
            self.assertIs(x.fill_diagonal_(7), x)
        expected = torch.tensor([[7., 1.], [1., 7.]])
        torch.testing.assert_close(x.cpu(), expected)
        with self.assertRaisesRegex(RuntimeError, "inference tensor outside"):
            x.fill_diagonal_(0)
        torch.testing.assert_close(x.cpu(), expected)

    def npu_op_exec(self, input1):
        input1 = input1.npu()
        input1.fill_diagonal_(1)
        output = input1.to("cpu")
        output = output.numpy()
        return output

    def cpu_op_exec(self, input1):
        input1.fill_diagonal_(1)
        output = input1.numpy()
        return output

    def npu_op_wrap_exec(self, input1):
        input1 = input1.npu()
        input1.fill_diagonal_(1, wrap=True)
        output = input1.to("cpu")
        output = output.numpy()
        return output

    def cpu_op_wrap_exec(self, input1):
        input1.fill_diagonal_(1, wrap=True)
        output = input1.numpy()
        return output

    def npu_op_wrap_false_exec(self, input1):
        input1 = input1.npu()
        input1.fill_diagonal_(1, wrap=False)
        output = input1.to("cpu")
        output = output.numpy()
        return output

    def cpu_op_wrap_false_exec(self, input1):
        input1.fill_diagonal_(1, wrap=False)
        output = input1.numpy()
        return output

    def test_fill_diagonal_shape_format_fp32(self):
        format_list = [0, 3]
        shape_list = ([7, 3], [3, 3, 3])
        shape_format = [
            [np.float32, i, j] for i in format_list for j in shape_list
        ]
        for item1 in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item1, 0, 100)
            cpu_input2 = cpu_input1.clone()
            npu_input2 = npu_input1.clone()
            cpu_output2 = self.cpu_op_exec(cpu_input1)
            npu_output2 = self.npu_op_exec(npu_input1)
            cpu_output3 = self.cpu_op_wrap_exec(cpu_input2)
            npu_output3 = self.npu_op_wrap_exec(npu_input2)
            self.assertRtolEqual(cpu_output2, npu_output2)
            self.assertRtolEqual(cpu_output3, npu_output3)

    def test_fill_diagonal_shape_format_fp16(self):
        format_list = [0, 3]
        shape_list = ([7, 3], [3, 3, 3])
        shape_format = [
            [np.float16, i, j] for i in format_list for j in shape_list
        ]
        for item in shape_format:
            cpu_input, npu_input = create_common_tensor(item, 0, 100)
            cpu_input1 = cpu_input.clone()
            npu_input1 = npu_input.clone()
            cpu_output1 = self.cpu_op_exec(cpu_input)
            npu_output1 = self.npu_op_exec(npu_input)
            cpu_output2 = self.cpu_op_wrap_exec(cpu_input1)
            npu_output2 = self.npu_op_wrap_exec(npu_input1)
            self.assertRtolEqual(cpu_output1, npu_output1)
            self.assertRtolEqual(cpu_output2, npu_output2)

    def test_fill_diagonal_false_shape_format_fp32(self):
        format_list1 = [0, 3]
        shape_list1 = ([7, 3], [3, 3, 3])
        shape_format = [
            [np.float32, i, j] for i in format_list1 for j in shape_list1
        ]
        for item1 in shape_format:
            cpu_input2, npu_input2 = create_common_tensor(item1, 0, 100)
            cpu_input3 = cpu_input2.clone()
            npu_input3 = npu_input2.clone()
            cpu_output3 = self.cpu_op_exec(cpu_input2)
            npu_output3 = self.npu_op_exec(npu_input2)
            cpu_output4 = self.cpu_op_wrap_false_exec(cpu_input3)
            npu_output4 = self.npu_op_wrap_false_exec(npu_input3)
            self.assertRtolEqual(cpu_output3, npu_output3)
            self.assertRtolEqual(cpu_output4, npu_output4)

    def test_fill_diagonal_false_shape_format_fp16(self):
        format_list1 = [0, 3]
        shape_list1 = ([7, 3], [3, 3, 3])
        shape_format = [
            [np.float16, i, j] for i in format_list1 for j in shape_list1
        ]
        for item in shape_format:
            cpu_input3, npu_input3 = create_common_tensor(item, 0, 100)
            cpu_input4 = cpu_input3.clone()
            npu_input4 = npu_input3.clone()
            cpu_output4 = self.cpu_op_exec(cpu_input3)
            npu_output4 = self.npu_op_exec(npu_input3)
            cpu_output5 = self.cpu_op_wrap_false_exec(cpu_input4)
            npu_output5 = self.npu_op_wrap_false_exec(npu_input4)
            self.assertRtolEqual(cpu_output4, npu_output4)
            self.assertRtolEqual(cpu_output5, npu_output5)


if __name__ == "__main__":
    run_tests()
