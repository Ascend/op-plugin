import numpy as np
import torch
from torch_npu.testing.testcase import TestCase, run_tests

cpu_input_grad = None
npu_input_grad = None


def cpu_input_grad_hook(grad):
    global cpu_input_grad
    cpu_input_grad = grad


def npu_input_grad_hook(grad):
    global npu_input_grad
    npu_input_grad = grad.cpu()


class TestHardSigmoidBackward(TestCase):
    def generate_data(self, min_d, max_d, shape, dtype):
        input_grad = np.random.uniform(min_d, max_d, shape).astype(dtype)
        input_x = np.random.uniform(min_d, max_d, shape).astype(dtype)
        input_grad = torch.from_numpy(input_grad)
        input_x = torch.from_numpy(input_x)
        return input_grad, input_x

    def cpu_op_exec(self, input_x, input_grad):
        input_x.requires_grad_(True)
        input_x.register_hook(cpu_input_grad_hook)
        h = torch.nn.Hardsigmoid()
        output = h(input_x)
        output.backward(input_grad)

    def npu_op_exec(self, input_x, input_grad):
        input_x = input_x.to("npu")
        input_grad = input_grad.to("npu")
        input_x.requires_grad_(True)
        input_x.register_hook(npu_input_grad_hook)
        h = torch.nn.Hardsigmoid()
        output = h(input_x)
        output.backward(input_grad)

    def test_hardsigmoidbackward_6_6_float32(self):
        input_grad, input_x = self.generate_data(-6, 6, (6, 6), np.float32)
        self.cpu_op_exec(input_x, input_grad)
        self.npu_op_exec(input_x, input_grad)
        self.assertRtolEqual(cpu_input_grad, npu_input_grad)

    def test_hardsigmoidbackward_10_10_float32(self):
        input_grad, input_x = self.generate_data(-6, 6, (10, 10), np.float32)
        self.cpu_op_exec(input_x, input_grad)
        self.npu_op_exec(input_x, input_grad)
        self.assertRtolEqual(cpu_input_grad, npu_input_grad)

    def test_hardsigmoidbackward_100_100_float32(self):
        input_grad, input_x = self.generate_data(-6, 6, (100, 100), np.float32)
        self.cpu_op_exec(input_x, input_grad)
        self.npu_op_exec(input_x, input_grad)
        self.assertRtolEqual(cpu_input_grad, npu_input_grad)

    def test_hardsigmoidbackward_10_10_10_10_float32(self):
        input_grad, input_x = self.generate_data(-6, 6, (10, 10, 10, 10), np.float32)
        self.cpu_op_exec(input_x, input_grad)
        self.npu_op_exec(input_x, input_grad)
        self.assertRtolEqual(cpu_input_grad, npu_input_grad)

    def test_hardsigmoidbackward_6_6_float16(self):
        input_grad1, input_x1 = self.generate_data(-6, 6, (6, 6), np.float16)
        input_grad1 = input_grad1.to(torch.float32)
        input_x1 = input_x1.to(torch.float32)
        self.cpu_op_exec(input_x1, input_grad1)
        self.npu_op_exec(input_x1, input_grad1)
        self.assertRtolEqual(cpu_input_grad.detach().numpy().astype(npu_input_grad.detach().numpy().dtype),
                             npu_input_grad.detach().numpy())

    def test_hardsigmoidbackward_10_10_float16(self):
        input_grad1, input_x1 = self.generate_data(-6, 6, (10, 10), np.float16)
        input_grad1 = input_grad1.to(torch.float32)
        input_x1 = input_x1.to(torch.float32)
        self.cpu_op_exec(input_x1, input_grad1)
        self.npu_op_exec(input_x1, input_grad1)
        self.assertRtolEqual(cpu_input_grad.detach().numpy().astype(npu_input_grad.detach().numpy().dtype),
                             npu_input_grad.detach().numpy())

    def test_hardsigmoidbackward_100_100_float16(self):
        input_grad1, input_x1 = self.generate_data(-6, 6, (100, 100), np.float16)
        input_grad1 = input_grad1.to(torch.float32)
        input_x1 = input_x1.to(torch.float32)
        self.cpu_op_exec(input_x1, input_grad1)
        self.npu_op_exec(input_x1, input_grad1)
        self.assertRtolEqual(cpu_input_grad.detach().numpy().astype(npu_input_grad.detach().numpy().dtype),
                             npu_input_grad.detach().numpy())

    def test_hardsigmoidbackward_10_10_10_10_float16(self):
        input_grad1, input_x1 = self.generate_data(-6, 6, (10, 10, 10, 10), np.float16)
        input_grad1 = input_grad1.to(torch.float32)
        input_x1 = input_x1.to(torch.float32)
        self.cpu_op_exec(input_x1, input_grad1)
        self.npu_op_exec(input_x1, input_grad1)
        self.assertRtolEqual(cpu_input_grad.detach().numpy().astype(npu_input_grad.detach().numpy().dtype),
                             npu_input_grad.detach().numpy())

    def _grad_input_op(self):
        self.assertTrue(torch._C._dispatch_has_kernel_for_dispatch_key(
            "aten::hardsigmoid_backward.grad_input", "PrivateUse1"))
        return torch.ops.aten.hardsigmoid_backward.grad_input

    def test_hardsigmoid_backward_grad_input_out(self):
        op = self._grad_input_op()
        x = torch.tensor([-4.0, -3.0, -2.99, 0.0, 2.99, 3.0, 4.0], dtype=torch.float32)
        g = torch.arange(1.0, 8.0, dtype=torch.float32)
        expected = op(g, x, grad_input=torch.empty_like(x))
        backing = torch.full((x.numel(), 2), 99.0, dtype=torch.float32, device="npu")
        out = backing[:, 0]
        res = op(g.npu(), x.npu(), grad_input=out)
        self.assertIs(res, out)
        self.assertRtolEqual(out.cpu(), expected)
        self.assertEqual(backing[:, 1].cpu(), torch.full((x.numel(),), 99.0))
        out_fp16 = torch.empty(x.shape, dtype=torch.float16, device="npu")
        expected_fp16 = op(g, x, grad_input=torch.empty(x.shape, dtype=torch.float16))
        res_fp16 = op(g.npu(), x.npu(), grad_input=out_fp16)
        self.assertIs(res_fp16, out_fp16)
        self.assertRtolEqual(out_fp16.cpu(), expected_fp16)

        empty_out = torch.empty(0, dtype=x.dtype, device="npu")
        self.assertIs(op(g.npu(), x.npu(), grad_input=empty_out), empty_out)
        self.assertEqual(empty_out.shape, expected.shape)
        self.assertRtolEqual(empty_out.cpu(), expected)
        bool_out = torch.empty(0, dtype=torch.bool, device="npu")
        with self.assertRaisesRegex(RuntimeError, "can't be cast"):
            op(g.npu(), x.npu(), grad_input=bool_out)
        self.assertEqual(bool_out.shape, (0,))

    def test_hardsigmoid_backward_grad_input_broadcast(self):
        op = self._grad_input_op()
        g = torch.arange(1, 13, dtype=torch.float32).reshape(3, 4)
        x = torch.arange(-4, 8, dtype=torch.float32).reshape(3, 4)
        for grad, data in ((g, x[:1]), (g[:1], x), (g[:, :1], x[:1])):
            expected = torch.ops.aten.hardsigmoid_backward.default(grad, data)
            actual = torch.ops.aten.hardsigmoid_backward.default(grad.npu(), data.npu())
            self.assertEqual(actual.shape, expected.shape)
            self.assertRtolEqual(actual.cpu(), expected)
            for dtype in (torch.float32, torch.float16):
                with self.subTest(grad=grad.shape, data=data.shape, dtype=dtype):
                    out = torch.empty(0, dtype=dtype, device="npu")
                    self.assertIs(op(grad.npu(), data.npu(), grad_input=out), out)
                    self.assertEqual(out.shape, expected.shape)
                    self.assertRtolEqual(out.cpu(), expected.to(dtype))

        alias = g.npu()
        self.assertIs(op(alias, x[:1].npu(), grad_input=alias), alias)
        self.assertRtolEqual(alias.cpu(), torch.ops.aten.hardsigmoid_backward.default(g, x[:1]))

        small = x[:1].npu()
        with self.assertRaisesRegex(RuntimeError, "broadcast shape"):
            op(g.npu(), small, grad_input=small)
        self.assertEqual(small.cpu(), x[:1])

        out = torch.empty(0, dtype=x.dtype, device="npu")
        with self.assertRaises(RuntimeError):
            op(g[:2].npu(), x.npu(), grad_input=out)
        self.assertEqual(out.shape, (0,))

    def test_hardsigmoid_backward_grad_input_compile_broadcast(self):
        op = self._grad_input_op()

        def fn(grad, data, out):
            return op(grad, data, grad_input=out)

        compiled = torch.compile(fn, backend="aot_eager", fullgraph=True)
        g = torch.arange(1, 13, dtype=torch.float32).reshape(3, 4)
        x = torch.tensor([[-3.0, -1.0, 1.0, 3.0]], dtype=torch.float32)
        expected = torch.ops.aten.hardsigmoid_backward.default(g, x)
        for dtype in (torch.float32, torch.float16):
            out = torch.full_like(g, float("nan"), dtype=dtype, device="npu")
            self.assertIs(compiled(g.npu(), x.npu(), out), out)
            self.assertRtolEqual(out.cpu(), expected.to(dtype))

    def test_hardsigmoid_backward_grad_input_same_tensor(self):
        op = self._grad_input_op()
        g = torch.randn(3, 4, dtype=torch.float32, device="npu")
        x = torch.randn(3, 4, dtype=torch.float32, device="npu")
        expected = torch.ops.aten.hardsigmoid_backward.default(g.cpu(), x.cpu())
        res = op(g, x, grad_input=g)
        self.assertIs(res, g)
        self.assertRtolEqual(g.cpu(), expected)

        g = torch.randn(3, 4, dtype=torch.float32, device="npu")
        x = torch.randn(3, 4, dtype=torch.float32, device="npu")
        expected = torch.ops.aten.hardsigmoid_backward.default(g.cpu(), x.cpu())
        res = op(g, x, grad_input=x)
        self.assertIs(res, x)
        self.assertRtolEqual(x.cpu(), expected)

        base = torch.randn(8, 4, dtype=torch.float32, device="npu")
        g = base[:, 0]
        x = torch.randn(8, dtype=torch.float32, device="npu")
        expected = torch.ops.aten.hardsigmoid_backward.default(g.cpu(), x.cpu())
        res = op(g, x, grad_input=g)
        self.assertIs(res, g)
        self.assertRtolEqual(g.cpu(), expected)

    def test_hardsigmoid_backward_grad_input_disjoint_alias(self):
        op = self._grad_input_op()
        base = torch.arange(14, dtype=torch.float32, device="npu")
        before = base.cpu().clone()
        out = base[:7]
        ptr = out.data_ptr()
        g = base[7:]
        x = torch.linspace(-4.0, 4.0, 7, dtype=torch.float32, device="npu")
        expected = torch.ops.aten.hardsigmoid_backward.default(before[7:], x.cpu())
        res = op(g, x, grad_input=out)
        self.assertIs(res, out)
        self.assertEqual(out.data_ptr(), ptr)
        self.assertRtolEqual(base[:7].cpu(), expected)
        self.assertEqual(base[7:].cpu(), before[7:])

    def test_hardsigmoid_backward_grad_input_rejects_overlap(self):
        op = self._grad_input_op()
        base = torch.ones(1, dtype=torch.float32, device="npu")
        g = torch.randn(3, 3, dtype=torch.float32, device="npu")
        x = torch.randn(3, 3, dtype=torch.float32, device="npu")
        with self.assertRaisesRegex(RuntimeError, "single memory location"):
            op(g, x, grad_input=base.expand(3, 3))
        self.assertEqual(base.cpu(), torch.ones(1))

        base = torch.arange(16, dtype=torch.float32, device="npu")
        before = base.cpu().clone()
        g = base[1:8]
        x = torch.randn(7, dtype=torch.float32, device="npu")
        with self.assertRaisesRegex(RuntimeError, "unsupported operation"):
            op(g, x, grad_input=base[:7])
        self.assertEqual(base.cpu(), before)

        g = torch.randn(3, 3, dtype=torch.float32, device="npu")
        x = torch.randn(3, 3, dtype=torch.float32, device="npu")
        before = g.cpu().clone()
        with self.assertRaisesRegex(RuntimeError, "unsupported operation"):
            op(g, x, grad_input=g.t())
        self.assertEqual(g.cpu(), before)

        g = torch.randn(3, 3, dtype=torch.float32, device="npu")
        x = torch.randn(3, 3, dtype=torch.float32, device="npu")
        before = x.cpu().clone()
        with self.assertRaisesRegex(RuntimeError, "unsupported operation"):
            op(g, x, grad_input=x.t())
        self.assertEqual(x.cpu(), before)


if __name__ == '__main__':
    run_tests()
