import unittest

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests


def random_pd_matrix(n, batch, dtype=torch.float32, device="cpu", ridge=0.5):
    """Build a strictly positive-definite symmetric matrix: B @ B^T + ridge * I (0/1/2-dim batch)."""
    b = torch.randn(*batch, n, n, dtype=torch.float32)
    eye = torch.eye(n, dtype=torch.float32)
    return (b @ b.transpose(-2, -1) + ridge * eye).to(dtype).to(device)


# torch.linalg.matrix_sqrth was introduced in torch 2.14; this repo also maintains the
# v2.1~v2.16 branches where the API does not exist, so skip at class level via hasattr
# (more robust than comparing version numbers).
# The NPU guard must also be class level: TestCase.setUpClass (torch_npu.testing.testcase)
# calls set_npu_device() -> torch.npu.set_device("npu:0"), which raises when no NPU is
# visible, so every method would error at setup before an in-method skipTest could run.
# The class-level skip keeps the whole suite "skipped" (not "error") on CPU-only hosts.
@unittest.skipIf(not torch.npu.is_available(), "requires NPU")
@unittest.skipIf(not hasattr(torch.linalg, "matrix_sqrth"), "requires torch>=2.14")
class TestLinalgMatrixSqrth(TestCase):
    def _assert_symmetric(self, tensor):
        self.assertTrue(torch.equal(tensor.cpu(), tensor.transpose(-2, -1).cpu()))

    def test_linalg_matrix_sqrth(self):
        for n in (1, 5):
            for batch in ((), (3,), (2, 2)):
                a_cpu = random_pd_matrix(n, batch)
                a_npu = a_cpu.npu()
                x_cpu = torch.linalg.matrix_sqrth(a_cpu)
                x_npu = torch.linalg.matrix_sqrth(a_npu)
                # Exactly symmetric output (the kernel symmetrizes at the end, bitwise equal)
                self._assert_symmetric(x_npu)
                # Compare with the CPU reference implementation (eigh path)
                self.assertRtolEqual(x_cpu.numpy(), x_npu.cpu().numpy(), prec=2e-4)
                # Defining property: X @ X == A
                self.assertRtolEqual(
                    (x_cpu @ x_cpu).numpy(), (x_npu @ x_npu).cpu().numpy(), prec=2e-4)

    def test_linalg_matrix_sqrth_psd_boundary(self):
        # Aligned with upstream semantics: singular PSD input is accepted and zero/negative
        # eigenvalues are clamped to 0.
        # The diag(-1e-6, 1, 4) case pins down "restore the sign of the SVD negative eigenvalue
        # before clamping": taking sqrt of the non-negative sigma directly would produce a -1e-3
        # component, off by 1e-3 from CPU, which this case catches.
        torch.manual_seed(0)
        q, _ = torch.linalg.qr(torch.randn(4, 4))
        repeated = (q * torch.tensor([2.0, 2.0, 5.0, 5.0])) @ q.transpose(-2, -1)
        # Indefinite, full rank and with distinct |lambda|: only summing along dim=-2
        # (diag(U^T V)) recovers the signs, while the diagonal sample below cannot tell the two
        # axes apart (row and column sums match). Keeping it full rank avoids the null-space noise
        # of a rank-deficient case, whose sqrt(eps) contribution is comparable to the 2e-4
        # cross-backend tolerance.
        indefinite = (q * torch.tensor([3.0, -1.0, 0.5, 2.0])) @ q.transpose(-2, -1)
        indefinite = 0.5 * (indefinite + indefinite.transpose(-2, -1))
        cases = (
            torch.diag(torch.tensor([0.0, 4.0, 9.0])),
            0.5 * (repeated + repeated.transpose(-2, -1)),
            torch.diag(torch.tensor([-1e-6, 1.0, 4.0])),
            indefinite,
        )
        for item in cases:
            a_npu = item.npu()
            x_npu = torch.linalg.matrix_sqrth(a_npu)
            self.assertTrue(torch.isfinite(x_npu).all().item())
            self._assert_symmetric(x_npu)
            self.assertRtolEqual(
                torch.linalg.matrix_sqrth(item).numpy(), x_npu.cpu().numpy(), prec=2e-4)

    def test_linalg_matrix_sqrth_empty(self):
        for shape in ((2, 0, 0), (0, 3, 3)):
            a_npu = torch.empty(shape, device="npu", dtype=torch.float32)
            x_npu = torch.linalg.matrix_sqrth(a_npu)
            self.assertEqual(x_npu.shape, a_npu.shape)
            self.assertEqual(x_npu.numel(), 0)

    def test_linalg_matrix_sqrth_out(self):
        # Upstream uses an autogen out (native_functions.yaml: `autogen: linalg_matrix_sqrth.out`),
        # so no out= argument is generated on the Python side and the .out variant has to be
        # called at the aten level.
        a_cpu = random_pd_matrix(4, (2,))
        a_npu = a_cpu.npu()
        out_npu = torch.empty_like(a_npu)
        torch.ops.aten.linalg_matrix_sqrth.out(a_npu, out=out_npu)
        self.assertRtolEqual(
            torch.linalg.matrix_sqrth(a_cpu).numpy(), out_npu.cpu().numpy(), prec=2e-4)

    def test_linalg_matrix_sqrth_dtype(self):
        # Build the low/high precision tensors on CPU and move them to NPU to avoid dtype
        # conversions on NPU (some SoC/CANN versions do not support fp64 tensors, which would make
        # the case fail during construction with a different error).
        # Half precision: same as CPU/CUDA, identical error message.
        with self.assertRaisesRegex(RuntimeError, "Low precision dtypes not supported. Got Half"):
            torch.linalg.matrix_sqrth(torch.randn(3, 3).half().npu())
        # float64: supported upstream, but the NPU reconstruction goes through matmul and
        # aclnnMatmul only supports fp16/bf16/fp32, so fail explicitly instead of silently falling
        # back to the CPU.
        with self.assertRaisesRegex(RuntimeError, "not supported on the NPU backend yet"):
            torch.linalg.matrix_sqrth(torch.randn(3, 3).double().npu())

    def test_linalg_matrix_sqrth_not_square(self):
        with self.assertRaisesRegex(RuntimeError, "must be batches of square matrices"):
            torch.linalg.matrix_sqrth(torch.randn(2, 3, device="npu"))

    def test_linalg_matrix_sqrth_too_many_dims(self):
        # aclnnSvd accepts only 2-8 dims; report it here instead of letting aclnn fail later.
        # The 9-dim input is built with a view: creating it directly on NPU (torch.randn) goes
        # through aclnnInplaceNormal, which itself rejects tensors with more than 8 dims.
        a_npu = torch.randn(4, 4, device="npu").view(1, 1, 1, 1, 1, 1, 1, 4, 4)
        with self.assertRaisesRegex(RuntimeError, "at most 8 dimensions"):
            torch.linalg.matrix_sqrth(a_npu)

    def test_linalg_matrix_sqrth_backward(self):
        # The backward is bound by op-plugin's derivatives.yaml to the custom op
        # npu_linalg_matrix_sqrth_backward (SVD + Loewner formula, no eigh dependency).
        # Note: an asymmetric upstream gradient is required here to cover the
        # grad_sym = 0.5 * (grad + grad^T) step in the formula (ones would bypass it).
        torch.manual_seed(0)
        for batch in ((), (2,)):
            a_cpu = random_pd_matrix(4, batch).requires_grad_(True)
            a_npu = a_cpu.detach().clone().npu().requires_grad_(True)
            g = torch.randn(*batch, 4, 4)
            torch.linalg.matrix_sqrth(a_cpu).backward(g)
            torch.linalg.matrix_sqrth(a_npu).backward(g.npu())
            self.assertTrue(torch.isfinite(a_npu.grad).all().item())
            self.assertRtolEqual(a_cpu.grad.numpy(), a_npu.grad.cpu().numpy(), prec=1e-3)

    def test_linalg_matrix_sqrth_backward_meta_layout(self):
        if not torch.npu.is_available():
            self.skipTest("requires NPU")
        op = torch.ops.npu.npu_linalg_matrix_sqrth_backward.default
        for shape in ((4, 4), (2, 4, 4), (0, 4, 4), (2, 0, 0), (2, 1, 1)):
            with self.subTest(shape=shape):
                if 0 in shape:
                    matrix = torch.empty(shape, device="npu")
                else:
                    matrix = random_pd_matrix(shape[-1], shape[:-2], device="npu").transpose(-2, -1)
                grad = torch.ones(shape, device="npu").transpose(-2, -1)
                eager = op(grad, matrix)
                with FakeTensorMode() as mode:
                    fake = op(mode.from_tensor(grad), mode.from_tensor(matrix))
                self.assertEqual(fake.shape, eager.shape)
                self.assertEqual(fake.dtype, eager.dtype)
                self.assertEqual(fake.stride(), eager.stride())

        # The early return clones grad; its dtype need not be self's dtype.
        for dtype in (torch.float32, torch.int32, torch.bool):
            with self.subTest(empty_grad_dtype=dtype):
                matrix = torch.empty((0, 4, 4), device="npu", dtype=torch.float32)
                grad = torch.empty((0, 8, 8), device="npu", dtype=dtype).transpose(-2, -1)[:, ::2, ::2]
                eager = op(grad, matrix)
                with FakeTensorMode() as mode:
                    fake = op(mode.from_tensor(grad), mode.from_tensor(matrix))
                self.assertEqual(fake.shape, eager.shape)
                self.assertEqual(fake.dtype, eager.dtype)
                self.assertEqual(fake.stride(), eager.stride())

    def test_linalg_matrix_sqrth_backward_meta_symint(self):
        # SymInt coverage for the same Meta: under dynamic shapes the sizes that
        # reach the registration are symbolic, so `self.new_empty(self.shape)`
        # must stay symbolic-correct instead of specializing on a hint.
        if not torch.npu.is_available():
            self.skipTest("requires NPU")
        from torch.fx.experimental.symbolic_shapes import (
            DimDynamic, ShapeEnv, StatelessSymbolicContext)

        op = torch.ops.npu.npu_linalg_matrix_sqrth_backward.default
        for shape in ((4, 4), (2, 4, 4)):
            with self.subTest(symint_shape=shape):
                matrix = random_pd_matrix(shape[-1], shape[:-2], device="npu")
                grad = torch.randn(shape, device="npu")
                eager = op(grad, matrix)
                with FakeTensorMode(shape_env=ShapeEnv()) as mode:
                    def dyn(tensor):
                        return mode.from_tensor(
                            tensor,
                            symbolic_context=StatelessSymbolicContext(
                                dynamic_sizes=[DimDynamic.DYNAMIC] * tensor.dim()))
                    fake = op(dyn(grad), dyn(matrix))
                    # The sizes really are symbolic here, otherwise this case would
                    # silently degrade into the static one above.
                    self.assertTrue(
                        any(isinstance(size, torch.SymInt) for size in fake.shape))
                    self.assertEqual([int(size) for size in fake.shape], list(eager.shape))
                    self.assertEqual([int(step) for step in fake.stride()], list(eager.stride()))
                    self.assertEqual(fake.dtype, eager.dtype)

        # End to end: two matrix sizes through one dynamic=True compile, so the
        # backward graph is traced once with symbolic sizes and reused.
        torch._dynamo.reset()
        try:
            compiled = torch.compile(
                torch.linalg.matrix_sqrth, backend="aot_eager", dynamic=True)
            torch.manual_seed(0)
            for n in (4, 5):
                with self.subTest(dynamic_n=n):
                    a_ref = random_pd_matrix(n, (2,)).requires_grad_(True)
                    a_npu = a_ref.detach().clone().npu().requires_grad_(True)
                    g = torch.randn(2, n, n)
                    torch.linalg.matrix_sqrth(a_ref).backward(g)
                    compiled(a_npu).backward(g.npu())
                    self.assertEqual(a_npu.grad.shape, a_ref.grad.shape)
                    self.assertEqual(a_npu.grad.stride(), a_ref.grad.stride())
                    self.assertRtolEqual(
                        a_ref.grad.numpy(), a_npu.grad.cpu().numpy(), prec=1e-3)
        finally:
            torch._dynamo.reset()

    def test_linalg_matrix_sqrth_backward_meta_unbacked_symint(self):
        # Unbacked SymInt coverage: data-dependent shapes (such as boolean mask
        # indexing) must not trigger GuardOnDataDependentSymNode in the empty-input
        # check during Meta tracing.
        if not torch.npu.is_available():
            self.skipTest("requires NPU")
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        op = torch.ops.npu.npu_linalg_matrix_sqrth_backward.default
        with FakeTensorMode(shape_env=ShapeEnv()) as mode:
            u0 = mode.shape_env.create_unbacked_symint()
            # Data-dependent leading dim: numel == 16 * u0 is unbacked, so the
            # Meta must fall through to the dense new_empty branch without guarding.
            matrix = torch.empty((u0, 4, 4), device="npu", dtype=torch.float32).transpose(-2, -1)
            grad = torch.empty((u0, 4, 4), device="npu", dtype=torch.float32).transpose(-2, -1)
            fake = op(grad, matrix)
            self.assertEqual(fake.shape, (u0, 4, 4))
            self.assertEqual(fake.stride(), (16, 4, 1))
            self.assertEqual(fake.dtype, matrix.dtype)

            # Statically empty inner dims with an unbacked leading dim still take
            # the grad.clone() branch and preserve grad's dtype and strides.
            matrix_empty = torch.empty((u0, 0, 0), device="npu", dtype=torch.float32)
            grad_empty = torch.empty((u0, 0, 0), device="npu", dtype=torch.int32).transpose(-2, -1)
            fake_empty = op(grad_empty, matrix_empty)
            self.assertEqual(fake_empty.shape, (u0, 0, 0))
            self.assertEqual(fake_empty.stride(), grad_empty.stride())
            self.assertEqual(fake_empty.dtype, torch.int32)

        def masked_loss(batch, keep):
            return torch.linalg.matrix_sqrth(batch[keep]).sum()

        torch._dynamo.reset()
        try:
            with torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True):
                compiled = torch.compile(
                    masked_loss, backend="aot_eager", fullgraph=True)
                torch.manual_seed(0)
                for keep_vals in ([True, False, True], [False, False, False]):
                    with self.subTest(keep=keep_vals):
                        batch_ref = random_pd_matrix(4, (3,)).requires_grad_(True)
                        keep_ref = torch.tensor(keep_vals)
                        masked_loss(batch_ref, keep_ref).backward()

                        batch_npu = batch_ref.detach().clone().npu().requires_grad_(True)
                        keep_npu = keep_ref.npu()
                        compiled(batch_npu, keep_npu).backward()

                        self.assertEqual(batch_npu.grad.shape, batch_ref.grad.shape)
                        self.assertEqual(batch_npu.grad.stride(), batch_ref.grad.stride())
                        self.assertRtolEqual(
                            batch_ref.grad.numpy(), batch_npu.grad.cpu().numpy(), prec=1e-3)
        finally:
            torch._dynamo.reset()

    def test_linalg_matrix_sqrth_jvp(self):
        # derivatives.yaml also binds a `result:` formula and upstream OpInfo declares
        # supports_forward_ad=True, so forward-mode AD has to work as well. The Loewner operator is
        # self-adjoint, hence one kernel serves both VJP and JVP; a broken forward-grad redispatch
        # would only surface here. The tangent is asymmetric on purpose to cover grad_sym.
        torch.manual_seed(0)
        for batch in ((), (2,)):
            a_cpu = random_pd_matrix(4, batch)
            t_cpu = torch.randn(*batch, 4, 4)
            primal_cpu, tangent_cpu = torch.func.jvp(
                torch.linalg.matrix_sqrth, (a_cpu,), (t_cpu,))
            primal_npu, tangent_npu = torch.func.jvp(
                torch.linalg.matrix_sqrth, (a_cpu.npu(),), (t_cpu.npu(),))
            self.assertTrue(torch.isfinite(tangent_npu).all().item())
            self.assertRtolEqual(primal_cpu.numpy(), primal_npu.cpu().numpy(), prec=2e-4)
            self.assertRtolEqual(tangent_cpu.numpy(), tangent_npu.cpu().numpy(), prec=1e-3)


if __name__ == "__main__":
    run_tests()
