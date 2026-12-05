import torch
import numpy as np
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import create_common_tensor


class TestUpsampleBilinear2d(TestCase):

    def cpu_op_exec(self, inputs, shapes):
        output = torch._C._nn.upsample_bilinear2d(inputs, shapes, True, 0, 0)
        output = output.numpy()
        return output

    def npu_op_exec(self, inputs, shapes):
        output = torch._C._nn.upsample_bilinear2d(inputs, shapes, True, 0, 0)
        output = output.to("cpu")
        output = output.numpy()
        return output

    def cpu_op_scale_exec(self, inputs, scale_factor):
        output = torch.nn.functional.interpolate(inputs, scale_factor=scale_factor, mode="bilinear")
        output = output.numpy()
        return output

    def npu_op_scale_exec(self, inputs, scale_factor):
        output = torch.nn.functional.interpolate(inputs, scale_factor=scale_factor, mode="bilinear")
        output = output.to("cpu")
        output = output.numpy()
        return output

    def test_UpsampleBilinear2d_common_shape_format(self):
        shape_format = [
            [[np.float32, -1, (1, 1, 3000, 3000)], (2500, 2500)],
            [[np.float32, -1, (4, 3, 1, 5)], (2, 2)],
            [[np.float32, -1, (2, 3, 2, 1)], (3, 3)],
            [[np.float32, -1, (1, 4, 2, 2)], (4, 4)],
            [[np.float16, -1, (4, 10, 16, 14)], (5, 5)],
            [[np.float16, -1, (8, 8, 8, 8)], (1, 2)],
            [[np.float16, -1, (10, 4, 3, 2)], (2, 4)]
        ]
        for item in shape_format:
            cpu_inputs, npu_inputs = create_common_tensor(item[0], 1, 100)
            if cpu_inputs.dtype == torch.float16:
                cpu_inputs = cpu_inputs.to(torch.float32)
            cpu_output = self.cpu_op_exec(cpu_inputs, item[1])
            npu_output = self.npu_op_exec(npu_inputs, item[1])
            cpu_output = cpu_output.astype(npu_output.dtype)
            self.assertRtolEqual(cpu_output, npu_output)

    def test_UpsampleBilinear2d_scale_common_shape_format(self):
        shape_format = [
            [[np.float32, -1, (1, 1, 3000, 3000)], [2, 2]],
            [[np.float32, 0, (4, 3, 1, 5)], [2, 2]],
            [[np.float32, -1, (2, 3, 2, 1)], [3, 3]],
            [[np.float32, 3, (1, 4, 2, 2)], [4, 4]],
            [[np.float16, 4, (4, 10, 16, 14)], [5, 5]],
            [[np.float16, 0, (8, 8, 8, 8)], [1, 2]],
            [[np.float16, 4, (10, 4, 3, 2)], [2, 4]],
            [[np.float16, 2, (10, 4, 3, 2)], [2, 2]]
        ]
        for item in shape_format:
            cpu_inputs, npu_inputs = create_common_tensor(item[0], 1, 100)
            if cpu_inputs.dtype == torch.float16:
                cpu_inputs = cpu_inputs.to(torch.float32)
            cpu_output = self.cpu_op_scale_exec(cpu_inputs, item[1])
            npu_output = self.npu_op_scale_exec(npu_inputs, item[1])
            cpu_output = cpu_output.astype(npu_output.dtype)
            self.assertRtolEqual(cpu_output, npu_output)

    def test_UpsampleBilinear2d_negative_scale(self):
        shape_format = [
            [[np.float32, -1, (1, 2, 4, 4)], (8, 8)],
            [[np.float32, -1, (2, 3, 5, 7)], (3, 10)],
            [[np.float16, -1, (4, 10, 16, 14)], (8, 8)]
        ]
        for item in shape_format:
            cpu_inputs, npu_inputs = create_common_tensor(item[0], 1, 100)
            if cpu_inputs.dtype == torch.float16:
                cpu_inputs = cpu_inputs.to(torch.float32)
            cpu_output = torch.ops.aten.upsample_bilinear2d(
                cpu_inputs, list(item[1]), False, -1.0, -1.0)
            npu_output = torch.ops.aten.upsample_bilinear2d(
                npu_inputs, list(item[1]), False, -1.0, -1.0).cpu()
            cpu_output = cpu_output.numpy().astype(npu_output.numpy().dtype)
            self.assertRtolEqual(cpu_output, npu_output.numpy())

    def test_UpsampleBilinear2d_negative_scale_out(self):
        cpu_inputs, npu_inputs = create_common_tensor([np.float32, -1, (1, 2, 4, 4)], 1, 100)
        cpu_output = torch.empty((1, 2, 8, 8), dtype=cpu_inputs.dtype)
        npu_output = torch.empty((1, 2, 8, 8), dtype=npu_inputs.dtype, device=npu_inputs.device)
        torch.ops.aten.upsample_bilinear2d.out(
            cpu_inputs, [8, 8], False, -1.0, -1.0, out=cpu_output)
        torch.ops.aten.upsample_bilinear2d.out(
            npu_inputs, [8, 8], False, -1.0, -1.0, out=npu_output)
        self.assertRtolEqual(cpu_output.numpy(), npu_output.cpu().numpy())

    def test_UpsampleBilinear2d_negative_scale_backward(self):
        cpu_inputs, npu_inputs = create_common_tensor([np.float32, -1, (1, 2, 4, 4)], 1, 100)
        cpu_inputs.requires_grad_(True)
        npu_inputs.requires_grad_(True)
        cpu_output = torch.ops.aten.upsample_bilinear2d(
            cpu_inputs, [8, 8], False, -1.0, -1.0)
        npu_output = torch.ops.aten.upsample_bilinear2d(
            npu_inputs, [8, 8], False, -1.0, -1.0)
        cpu_output.sum().backward()
        npu_output.sum().backward()
        self.assertRtolEqual(cpu_inputs.grad.numpy(), npu_inputs.grad.cpu().numpy())

    def test_UpsampleBilinear2d_legacy_negative_sentinel(self):
        try:
            legacy_upsample = getattr(torch.ops.aten, "__upsample_bilinear")
        except Exception:
            self.skipTest("aten::__upsample_bilinear is not available")
        # Legacy operator passes -1.0 as the "derive from output_size" sentinel.
        cpu_inputs, npu_inputs = create_common_tensor([np.float32, -1, (1, 2, 4, 4)], 1, 100)
        size_scale_format = [
            (8, None),
            ([8, 8], None),
            (None, 2),
            (None, [2, 2]),
            ([8, 8], [2, 2])
        ]
        for size, scale_factor in size_scale_format:
            cpu_output = legacy_upsample(cpu_inputs, size, scale_factor)
            npu_output = legacy_upsample(npu_inputs, size, scale_factor).cpu()
            self.assertRtolEqual(cpu_output.numpy(), npu_output.numpy())

    def test_UpsampleBilinear2d_aa_negative_scale(self):
        shape_format = [
            [[np.float32, -1, (1, 2, 4, 4)], (8, 8)],
            [[np.float32, -1, (2, 3, 5, 7)], (3, 10)],
            [[np.float32, -1, (1, 1, 8, 8)], (4, 4)]
        ]
        for item in shape_format:
            cpu_inputs, npu_inputs = create_common_tensor(item[0], 1, 100)
            cpu_output = torch.ops.aten._upsample_bilinear2d_aa(
                cpu_inputs, list(item[1]), False, -1.0, -1.0)
            npu_output = torch.ops.aten._upsample_bilinear2d_aa(
                npu_inputs, list(item[1]), False, -1.0, -1.0).cpu()
            self.assertRtolEqual(cpu_output.numpy(), npu_output.numpy())

    def test_UpsampleBilinear2d_aa_negative_scale_backward(self):
        cpu_inputs, npu_inputs = create_common_tensor([np.float32, -1, (1, 2, 4, 4)], 1, 100)
        cpu_inputs.requires_grad_(True)
        npu_inputs.requires_grad_(True)
        cpu_output = torch.ops.aten._upsample_bilinear2d_aa(
            cpu_inputs, [8, 8], False, -1.0, -1.0)
        npu_output = torch.ops.aten._upsample_bilinear2d_aa(
            npu_inputs, [8, 8], False, -1.0, -1.0)
        cpu_output.sum().backward()
        npu_output.sum().backward()
        self.assertRtolEqual(cpu_inputs.grad.numpy(), npu_inputs.grad.cpu().numpy())


if __name__ == "__main__":
    run_tests()
