import torch
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests


class TestAmaxAminEmpty(TestCase):
    def test_empty_full_reduce_raises(self):
        for op in (torch.amax, torch.amin):
            cpu_input = torch.empty(0)
            npu_input = cpu_input.npu()
            with self.assertRaisesRegex(
                RuntimeError, "Expected reduction dim to be specified"
            ):
                op(cpu_input)
            with self.assertRaisesRegex(
                RuntimeError, "Expected reduction dim to be specified"
            ):
                op(npu_input)

    def test_empty_full_reduce_out_raises(self):
        for op in (torch.amax, torch.amin):
            cpu_input = torch.empty(0)
            npu_input = cpu_input.npu()
            cpu_out = torch.empty(())
            npu_out = cpu_out.npu()
            with self.assertRaisesRegex(
                RuntimeError, "Expected reduction dim to be specified"
            ):
                op(cpu_input, out=cpu_out)
            with self.assertRaisesRegex(
                RuntimeError, "Expected reduction dim to be specified"
            ):
                op(npu_input, out=npu_out)

    def test_empty_reduce_axis_raises_index_error(self):
        for op in (torch.amax, torch.amin):
            cpu_input = torch.empty(0)
            npu_input = cpu_input.npu()
            for dim in ([0], [-1]):
                with self.assertRaisesRegex(
                    IndexError, "to have non-zero size"
                ):
                    op(cpu_input, dim=dim)
                with self.assertRaisesRegex(
                    IndexError, "to have non-zero size"
                ):
                    op(npu_input, dim=dim)

    def test_empty_leading_dim_exec(self):
        for op in (torch.amax, torch.amin):
            cpu_input = torch.ones(0, 32)
            npu_input = cpu_input.npu()
            cpu_out = op(cpu_input, dim=[-1])
            npu_out = op(npu_input, dim=[-1]).cpu()
            self.assertEqual(cpu_out.shape, torch.Size([0]))
            self.assertRtolEqual(cpu_out, npu_out)
            cpu_out = op(cpu_input, dim=[-1], keepdim=True)
            npu_out = op(npu_input, dim=[-1], keepdim=True).cpu()
            self.assertEqual(cpu_out.shape, torch.Size([0, 1]))
            self.assertRtolEqual(cpu_out, npu_out)

    def test_scalar_exec(self):
        for op in (torch.amax, torch.amin):
            cpu_input = torch.tensor(2.0)
            npu_input = cpu_input.npu()
            self.assertRtolEqual(op(cpu_input), op(npu_input).cpu())
            self.assertRtolEqual(
                op(cpu_input, dim=[0]), op(npu_input, dim=[0]).cpu()
            )

    def test_regular_exec(self):
        for dtype in (torch.float32, torch.float16):
            cpu_input = torch.randn(4, 8, dtype=dtype)
            npu_input = cpu_input.npu()
            for op in (torch.amax, torch.amin):
                self.assertRtolEqual(op(cpu_input), op(npu_input).cpu())
                self.assertRtolEqual(
                    op(cpu_input, dim=[1]), op(npu_input, dim=[1]).cpu()
                )
                self.assertRtolEqual(
                    op(cpu_input, dim=[0, 1]), op(npu_input, dim=[0, 1]).cpu()
                )


if __name__ == "__main__":
    run_tests()
