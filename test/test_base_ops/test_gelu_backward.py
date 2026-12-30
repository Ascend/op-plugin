import copy

import numpy as np
import torch
import torch_npu
from torch_npu.testing.common_utils import SkipIfNotGteCANNVersion
from torch_npu.testing.testcase import TestCase, run_tests


class TestGeluBackward(TestCase):
    def generate_single_data(self, min_val, max_val, shape, dtype):
        input1 = np.random.uniform(min_val, max_val, shape).astype(dtype)
        npu_input1 = torch.from_numpy(input1)
        return npu_input1

    def cpu_op_exec(self, input1):
        input1.requires_grad_(True)
        output = torch.nn.functional.gelu(input1)
        z = output.sum()
        z.backward()
        res = input1.grad
        return res.detach().numpy()

    def npu_op_exec(self, input1):
        input1 = input1.to("npu")
        input1.requires_grad = True
        output = torch.nn.functional.gelu(input1)
        z = output.sum()
        z.backward()
        res = input1.grad.to("cpu")
        return res.detach().numpy()

    @SkipIfNotGteCANNVersion("9.0.0")
    def test_gelu_backward_float32_1(self):
        input1 = self.generate_single_data(0, 100, (4, 3, 1, 1), np.float32)
        cpu_input1 = copy.deepcopy(input1)
        cpu_output = self.cpu_op_exec(cpu_input1)
        npu_output = self.npu_op_exec(input1)
        self.assertRtolEqual(cpu_output, npu_output)

    @SkipIfNotGteCANNVersion("9.0.0")
    def test_gelu_backward_float32_2(self):
        input1 = self.generate_single_data(0, 100, (15, 3, 1), np.float32)
        cpu_input1 = copy.deepcopy(input1)
        cpu_output = self.cpu_op_exec(cpu_input1)
        npu_output = self.npu_op_exec(input1)
        self.assertRtolEqual(cpu_output, npu_output)

    @SkipIfNotGteCANNVersion("9.0.0")
    def test_gelu_backward_float32_3(self):
        input1 = self.generate_single_data(0, 100, (4, 4), np.float32)
        cpu_input1 = copy.deepcopy(input1)
        cpu_output = self.cpu_op_exec(cpu_input1)
        npu_output = self.npu_op_exec(input1)
        self.assertRtolEqual(cpu_output, npu_output)

    @SkipIfNotGteCANNVersion("9.0.0")
    def test_gelu_backward_float16(self):
        input1 = self.generate_single_data(0, 100, (5, 10, 100), np.float16)
        cpu_input1 = input1.to(torch.float32)
        cpu_output = self.cpu_op_exec(cpu_input1)
        cpu_output = cpu_output.astype(np.float16)
        npu_output = self.npu_op_exec(input1)
        self.assertRtolEqual(cpu_output, npu_output)

    def get_golden(self, grad_tensor, input_self_tensor, approximate="none"):
        output = torch.ops.aten.gelu_backward(grad_tensor, input_self_tensor, approximate=approximate)
        return output

    @SkipIfNotGteCANNVersion("9.0.0")
    def test_gelu_backward_float32_none(self):
        shape = [100, 400]
        mode = "none"
        input_self_tensor = torch.rand(shape, dtype=torch.float32).npu()
        grad_tensor = torch.rand(shape, dtype=torch.float32).npu()
        output = torch.ops.aten.gelu_backward(grad_tensor, input_self_tensor, approximate=mode)
        golden = self.get_golden(grad_tensor.cpu(), input_self_tensor.cpu(), mode)
        self.assertRtolEqual(output, golden)

    @SkipIfNotGteCANNVersion("9.0.0")
    def test_gelu_backward_float32_tanh(self):
        shape = [5, 10, 100]
        mode = "none"
        input_self_tensor = torch.rand(shape, dtype=torch.float32).npu()
        grad_tensor = torch.rand(shape, dtype=torch.float32).npu()
        output = torch.ops.aten.gelu_backward(grad_tensor, input_self_tensor, approximate=mode)
        golden = self.get_golden(grad_tensor.cpu(), input_self_tensor.cpu(), mode)
        self.assertRtolEqual(output, golden)

    @SkipIfNotGteCANNVersion("9.0.0")
    def test_gelu_backward_float16_none(self):
        shape = [4, 4]
        mode = "none"
        input_self_tensor = torch.rand(shape, dtype=torch.float16).npu()
        grad_tensor = torch.rand(shape, dtype=torch.float16).npu()
        output = torch.ops.aten.gelu_backward(grad_tensor, input_self_tensor, approximate=mode)
        golden = self.get_golden(grad_tensor.cpu(), input_self_tensor.cpu(), mode)
        self.assertRtolEqual(output, golden)

    @SkipIfNotGteCANNVersion("9.0.0")
    def test_gelu_backward_float16_tanh(self):
        shape = [4, 3, 1, 1]
        mode = "tanh"
        input_self_tensor = torch.rand(shape, dtype=torch.float16).npu()
        grad_tensor = torch.rand(shape, dtype=torch.float16).npu()
        output = torch.ops.aten.gelu_backward(grad_tensor, input_self_tensor, approximate=mode)
        golden = self.get_golden(grad_tensor.cpu(), input_self_tensor.cpu(), mode)
        self.assertRtolEqual(output, golden)

    @SkipIfNotGteCANNVersion("9.0.0")
    def _grad_input_op(self):
        self.assertTrue(torch._C._dispatch_has_kernel_for_dispatch_key(
            "aten::gelu_backward.grad_input", "PrivateUse1"))
        return torch.ops.aten.gelu_backward.grad_input

    def test_gelu_backward_grad_input_out(self):
        op = self._grad_input_op()
        x = torch.tensor([-4.0, -3.0, -1.0, 0.0, 0.7, 3.0, 4.0], dtype=torch.float32)
        g = torch.arange(1.0, 8.0, dtype=torch.float32)
        for approx in ("none", "tanh"):
            expected = op(g, x, approximate=approx, grad_input=torch.empty_like(x))
            backing = torch.full((x.numel(), 2), 99.0, dtype=torch.float32, device="npu")
            out = backing[:, 0]
            res = op(g.npu(), x.npu(), approximate=approx, grad_input=out)
            self.assertIs(res, out)
            self.assertRtolEqual(out.cpu(), expected)
            self.assertEqual(backing[:, 1].cpu(), torch.full((x.numel(),), 99.0))
            empty_out = torch.empty(0, dtype=x.dtype, device="npu")
            self.assertIs(op(g.npu(), x.npu(), approximate=approx, grad_input=empty_out), empty_out)
            self.assertEqual(empty_out.shape, expected.shape)
            self.assertRtolEqual(empty_out.cpu(), expected)

        out_fp16 = torch.empty(x.shape, dtype=torch.float16, device="npu")
        expected_fp16 = op(g, x, approximate="none", grad_input=torch.empty(x.shape, dtype=torch.float16))
        res_fp16 = op(g.npu(), x.npu(), approximate="none", grad_input=out_fp16)
        self.assertIs(res_fp16, out_fp16)
        self.assertRtolEqual(out_fp16.cpu(), expected_fp16)

        bool_out = torch.empty(0, dtype=torch.bool, device="npu")
        with self.assertRaisesRegex(RuntimeError, "can't be cast"):
            op(g.npu(), x.npu(), grad_input=bool_out)
        self.assertEqual(bool_out.shape, (0,))

        out = torch.full_like(x, 99.0, device="npu")
        with self.assertRaisesRegex(RuntimeError, "approximate"):
            op(g.npu(), x.npu(), approximate="linear", grad_input=out)
        self.assertEqual(out.cpu(), torch.full_like(x, 99.0))

    def test_gelu_backward_grad_input_same_tensor(self):
        op = self._grad_input_op()
        for approx in ("none", "tanh"):
            with self.subTest(out="grad_output", approximate=approx):
                g = torch.randn(3, 4, dtype=torch.float32, device="npu")
                x = torch.randn(3, 4, dtype=torch.float32, device="npu")
                expected = torch.ops.aten.gelu_backward(g.cpu(), x.cpu(), approximate=approx)
                res = op(g, x, approximate=approx, grad_input=g)
                self.assertIs(res, g)
                self.assertRtolEqual(g.cpu(), expected)
            with self.subTest(out="self", approximate=approx):
                g = torch.randn(3, 4, dtype=torch.float32, device="npu")
                x = torch.randn(3, 4, dtype=torch.float32, device="npu")
                expected = torch.ops.aten.gelu_backward(g.cpu(), x.cpu(), approximate=approx)
                res = op(g, x, approximate=approx, grad_input=x)
                self.assertIs(res, x)
                self.assertRtolEqual(x.cpu(), expected)

        base = torch.randn(8, 4, dtype=torch.float32, device="npu")
        g = base[:, 0]
        x = torch.randn(8, dtype=torch.float32, device="npu")
        expected = torch.ops.aten.gelu_backward(g.cpu(), x.cpu(), approximate="none")
        res = op(g, x, approximate="none", grad_input=g)
        self.assertIs(res, g)
        self.assertRtolEqual(g.cpu(), expected)

        g = torch.randn(3, 4, dtype=torch.float32, device="npu")
        x = torch.randn(3, 4, dtype=torch.float32, device="npu")
        expected = torch.ops.aten.gelu_backward(
            g.cpu(), x[:1].cpu().expand(3, 4).contiguous(), approximate="none")
        res = op(g, x[:1], approximate="none", grad_input=g)
        self.assertIs(res, g)
        self.assertRtolEqual(g.cpu(), expected)

    def test_gelu_backward_grad_input_disjoint_alias(self):
        op = self._grad_input_op()
        base = torch.arange(14, dtype=torch.float32, device="npu")
        before = base.cpu().clone()
        out = base[:7]
        ptr = out.data_ptr()
        g = base[7:]
        x = torch.linspace(-2.0, 2.0, 7, dtype=torch.float32, device="npu")
        expected = torch.ops.aten.gelu_backward(before[7:], x.cpu(), approximate="none")
        res = op(g, x, approximate="none", grad_input=out)
        self.assertIs(res, out)
        self.assertEqual(out.data_ptr(), ptr)
        self.assertRtolEqual(base[:7].cpu(), expected)
        self.assertEqual(base[7:].cpu(), before[7:])

    def test_gelu_backward_grad_input_rejects_overlap(self):
        op = self._grad_input_op()
        base = torch.ones(1, dtype=torch.float32, device="npu")
        g = torch.randn(3, 3, dtype=torch.float32, device="npu")
        x = torch.randn(3, 3, dtype=torch.float32, device="npu")
        with self.assertRaisesRegex(RuntimeError, "single memory location"):
            op(g, x, approximate="none", grad_input=base.expand(3, 3))
        self.assertEqual(base.cpu(), torch.ones(1))

        base = torch.arange(16, dtype=torch.float32, device="npu")
        before = base.cpu().clone()
        g = base[1:8]
        x = torch.randn(7, dtype=torch.float32, device="npu")
        with self.assertRaisesRegex(RuntimeError, "unsupported operation"):
            op(g, x, approximate="none", grad_input=base[:7])
        self.assertEqual(base.cpu(), before)

        g = torch.randn(3, 3, dtype=torch.float32, device="npu")
        x = torch.randn(3, 3, dtype=torch.float32, device="npu")
        before = g.cpu().clone()
        with self.assertRaisesRegex(RuntimeError, "unsupported operation"):
            op(g, x, approximate="none", grad_input=g.t())
        self.assertEqual(g.cpu(), before)

        g = torch.randn(3, 3, dtype=torch.float32, device="npu")
        x = torch.randn(3, 3, dtype=torch.float32, device="npu")
        before = x.cpu().clone()
        with self.assertRaisesRegex(RuntimeError, "unsupported operation"):
            op(g, x, approximate="none", grad_input=x.t())
        self.assertEqual(x.cpu(), before)


if __name__ == "__main__":
    np.random.seed(20)
    torch_npu.npu.use_compatible_impl(True)
    run_tests()
