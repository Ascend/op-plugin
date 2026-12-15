import unittest

import torch
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests


def column_major_strides(shape):
    # Mirrors at::native::batched_matrix_contiguous_strides(shape, f_contig=true),
    # the layout TORCH_META_FUNC(linalg_cholesky_ex) declares for the factor.
    strides = [1] * len(shape)
    multiplier = 1
    for dim in range(len(shape) - 1, -1, -1):
        strides[dim] = multiplier
        multiplier *= max(shape[dim], 1)
    strides[-1] = max(shape[-2], 1)
    strides[-2] = 1
    return tuple(strides)


def symmetric_positive_definite(shape, dtype=torch.float32):
    generator = torch.Generator().manual_seed(1234)
    x = torch.randn(*shape, dtype=torch.float32, generator=generator)
    a = x @ x.transpose(-2, -1)
    a = (a + a.transpose(-2, -1)) / 2
    a = a + shape[-1] * torch.eye(shape[-1], dtype=torch.float32)
    return a.to(dtype)


@unittest.skipIf(not torch.npu.is_available(), "requires NPU")
class TestLinalgCholesky(TestCase):
    shapes = [(4, 4), (2, 3, 3)]

    def test_linalg_cholesky_declared_layout(self):
        for shape in self.shapes:
            for upper in [False, True]:
                cpu_input = symmetric_positive_definite(shape)
                npu_input = cpu_input.npu()

                cpu_out = torch.linalg.cholesky(cpu_input, upper=upper)
                npu_out = torch.linalg.cholesky(npu_input, upper=upper)

                self.assertEqual(npu_out.shape, cpu_out.shape)
                self.assertEqual(tuple(npu_out.stride()), tuple(cpu_out.stride()))
                self.assertEqual(tuple(npu_out.stride()), column_major_strides(shape))
                self.assertRtolEqual(cpu_out, npu_out.cpu())

    def test_linalg_cholesky_matches_cholesky_ex_layout(self):
        for shape in self.shapes:
            for upper in [False, True]:
                npu_input = symmetric_positive_definite(shape).npu()

                factor = torch.linalg.cholesky(npu_input, upper=upper)
                factor_ex = torch.linalg.cholesky_ex(npu_input, upper=upper)[0]

                self.assertEqual(tuple(factor.stride()), tuple(factor_ex.stride()))
                self.assertRtolEqual(factor_ex.cpu(), factor.cpu())

    def test_linalg_cholesky_out_keeps_caller_layout(self):
        for shape in self.shapes:
            for upper in [False, True]:
                cpu_input = symmetric_positive_definite(shape)
                npu_input = cpu_input.npu()
                expected = torch.linalg.cholesky(cpu_input, upper=upper)

                contiguous_out = torch.empty(shape, dtype=torch.float32).npu()
                pointer = contiguous_out.data_ptr()
                capacity = contiguous_out.untyped_storage().nbytes()
                result = torch.linalg.cholesky(npu_input, upper=upper, out=contiguous_out)
                self.assertIs(result, contiguous_out)
                self.assertEqual(contiguous_out.data_ptr(), pointer)
                self.assertEqual(contiguous_out.untyped_storage().nbytes(), capacity)
                self.assertEqual(
                    tuple(contiguous_out.stride()),
                    tuple(torch.empty(shape).stride()),
                )
                self.assertRtolEqual(expected, contiguous_out.cpu())

                column_major_out = torch.empty_strided(
                    shape, column_major_strides(shape), dtype=torch.float32, device="npu"
                )
                pointer = column_major_out.data_ptr()
                capacity = column_major_out.untyped_storage().nbytes()
                result = torch.linalg.cholesky(npu_input, upper=upper, out=column_major_out)
                self.assertIs(result, column_major_out)
                self.assertEqual(column_major_out.data_ptr(), pointer)
                self.assertEqual(column_major_out.untyped_storage().nbytes(), capacity)
                self.assertEqual(
                    tuple(column_major_out.stride()), column_major_strides(shape)
                )
                self.assertRtolEqual(expected, column_major_out.cpu())

    def test_linalg_cholesky_resized_out_takes_declared_layout(self):
        for shape in self.shapes:
            for upper in [False, True]:
                cpu_input = symmetric_positive_definite(shape)
                cpu_out = torch.empty(0)
                torch.linalg.cholesky(cpu_input, upper=upper, out=cpu_out)

                npu_out = torch.empty(0).npu()
                result = torch.linalg.cholesky(cpu_input.npu(), upper=upper, out=npu_out)
                self.assertIs(result, npu_out)
                self.assertEqual(npu_out.shape, cpu_out.shape)
                self.assertEqual(tuple(npu_out.stride()), tuple(cpu_out.stride()))
                self.assertEqual(tuple(npu_out.stride()), column_major_strides(shape))
                self.assertRtolEqual(cpu_out, npu_out.cpu())

    def test_linalg_cholesky_out_rejects_invalid_args_without_touching_out(self):
        # The out variant resizes and re-strides the caller's tensor. Every check that
        # can throw has to run first, otherwise a rejected call still leaves the
        # caller's out reshaped. Capture shape/stride/storage offset/pointer/capacity
        # before the call and compare after the exception. Each out is a view with a
        # non-zero storage offset so an as_strided_/set_ rewrite cannot pass unnoticed.
        shape = (4, 4)
        spd = symmetric_positive_definite(shape).npu()

        cases = [
            # (case, input, out, accepted error patterns)
            ("bad out dtype", spd,
             torch.empty(8, dtype=torch.float64, device="npu")[4:], r"dtype|[Dd]ouble"),
            ("bad out device", spd,
             torch.empty(8)[4:], r"[Dd]evice"),
            ("1-D input", torch.randn(4, device="npu"),
             torch.empty(4, device="npu")[2:], r"dimension|square|2D"),
            ("non-square 2-D input", torch.randn(3, 4, device="npu"),
             torch.empty(6, device="npu")[3:], r"square"),
        ]
        for case, npu_input, out, message in cases:
            with self.subTest(case=case):
                before = (
                    tuple(out.shape),
                    tuple(out.stride()),
                    out.storage_offset(),
                    out.data_ptr(),
                    out.untyped_storage().nbytes(),
                )
                with self.assertRaises(RuntimeError) as context:
                    torch.linalg.cholesky(npu_input, out=out)
                self.assertRegex(str(context.exception), message)
                after = (
                    tuple(out.shape),
                    tuple(out.stride()),
                    out.storage_offset(),
                    out.data_ptr(),
                    out.untyped_storage().nbytes(),
                )
                self.assertEqual(before, after)

    def test_linalg_cholesky_empty_input_result_contract(self):
        if not torch.npu.is_available():
            self.skipTest("requires NPU")
        # Zero-size inputs are legal Cholesky inputs: both CPU and the aclnn
        # kernel return an empty factor with the declared shape, and the out
        # variant leaves an already-shaped empty out untouched. Probed on
        # CANN 9.3.0-beta.1 / 910B4 (torch_npu 2.16.0.dev20261107): (0,3,3)
        # and (2,0,0) pass on both the plain and out variants, as do all 2D
        # inputs. On that same stack aclnnLinalgCholesky rejects every
        # *non-empty* 3D input with error 561103 (EZ0018
        # Invalid_Argument_Tensor_Format) regardless of the output layout,
        # while cholesky_ex (CPU fallback) passes everywhere -- an
        # environment-specific behavior, distinct from this PR's layout
        # contract. Batched single-element shapes such as (2,1,1) are
        # therefore not asserted here: CI environments accept non-empty 3D
        # inputs but have not exercised batched n=1, so that case stays
        # unverified rather than asserted.
        empty_shapes = [(0, 3, 3), (2, 0, 0)]
        for shape in empty_shapes:
            for upper in [False, True]:
                with self.subTest(shape=shape, upper=upper):
                    cpu_input = torch.empty(shape, dtype=torch.float32)
                    npu_input = cpu_input.npu()

                    cpu_out = torch.linalg.cholesky(cpu_input, upper=upper)
                    npu_out = torch.linalg.cholesky(npu_input, upper=upper)
                    self.assertEqual(tuple(npu_out.shape), tuple(cpu_out.shape))
                    # ATen's declaration keeps max(1, size) multipliers for
                    # zero-size dims (e.g. (2,0,0) -> strides (1,1,1)); the CPU
                    # factor is that declaration, so compare against it directly.
                    self.assertEqual(tuple(npu_out.stride()), tuple(cpu_out.stride()))
                    self.assertEqual(npu_out.numel(), 0)

                    out = torch.empty(shape, dtype=torch.float32).npu()
                    before = (
                        tuple(out.shape),
                        tuple(out.stride()),
                        out.data_ptr(),
                        out.untyped_storage().nbytes(),
                    )
                    result = torch.linalg.cholesky(npu_input, upper=upper, out=out)
                    self.assertIs(result, out)
                    after = (
                        tuple(out.shape),
                        tuple(out.stride()),
                        out.data_ptr(),
                        out.untyped_storage().nbytes(),
                    )
                    self.assertEqual(before, after)
                    self.assertEqual(result.numel(), 0)

                    # A caller's out that has to be resized to the empty result
                    # shape takes the declared layout, same contract as the
                    # non-empty resized-out case, with the CPU factor's strides
                    # (which carry the max(1, size) multipliers) as the reference.
                    resized_out = torch.empty(0, dtype=torch.float32).npu()
                    result = torch.linalg.cholesky(npu_input, upper=upper, out=resized_out)
                    self.assertIs(result, resized_out)
                    self.assertEqual(tuple(resized_out.shape), tuple(cpu_out.shape))
                    self.assertEqual(tuple(resized_out.stride()), tuple(cpu_out.stride()))
                    self.assertEqual(result.numel(), 0)

    def test_linalg_cholesky_reconstructs_input(self):
        for shape in self.shapes:
            for upper in [False, True]:
                cpu_input = symmetric_positive_definite(shape)
                npu_out = torch.linalg.cholesky(cpu_input.npu(), upper=upper)

                factor = npu_out.cpu()
                if upper:
                    reconstructed = factor.transpose(-2, -1) @ factor
                else:
                    reconstructed = factor @ factor.transpose(-2, -1)
                self.assertRtolEqual(cpu_input, reconstructed)


if __name__ == "__main__":
    run_tests()
