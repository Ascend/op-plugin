import torch
import numpy as np

import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import create_common_tensor


class TestAdd(TestCase):
    def test_bool_add_alpha_and_validation(self):
        for alpha in (0, 1, -2, False, True):
            cpu = torch.tensor([True, False])
            other = torch.tensor([True, True])
            expected = torch.add(cpu, other, alpha=alpha)
            self.assertEqual(cpu.npu().add(other.npu(), alpha=alpha).cpu(), expected)
            self.assertEqual(cpu.npu().add_(other.npu(), alpha=alpha).cpu(), expected)
            result = torch.empty_like(cpu, device="npu")
            torch.add(cpu.npu(), other.npu(), alpha=alpha, out=result)
            self.assertEqual(result.cpu(), expected)
            self.assertEqual(cpu.npu().add_(True, alpha=alpha).cpu(), expected)
        for dtype in (torch.float32, torch.int32):
            for alpha in (0, 1):
                cpu = torch.tensor([True, False])
                expected = torch.empty(2, dtype=dtype)
                torch.add(cpu, cpu, alpha=alpha, out=expected)
                result = torch.empty(2, dtype=dtype, device="npu")
                torch.add(cpu.npu(), cpu.npu(), alpha=alpha, out=result)
                self.assertEqual(result.cpu(), expected)
        for scalar in (1, 2.5):
            with self.assertRaisesRegex(RuntimeError, "can't be cast to"):
                torch.tensor([True], device="npu").add_(scalar, alpha=0)
        for alpha in (0.5, 1.0):
            for kind in ("add", "out", "inplace", "scalar"):
                with self.assertRaises(RuntimeError):
                    self._bool_add_validation(kind, alpha=alpha)
        for kind in ("add", "out", "inplace"):
            with self.assertRaises(RuntimeError):
                self._bool_add_validation(kind, cpu_other=True)
        for kind in ("out", "inplace"):
            with self.assertRaises(RuntimeError):
                self._bool_add_validation(
                    kind, other=torch.ones(3, dtype=torch.bool, device="npu"))
            with self.assertRaisesRegex(RuntimeError, "can't be cast to"):
                self._bool_add_validation(
                    kind, other=torch.ones(2, dtype=torch.int32, device="npu"))

    def test_bool_add_cast_error_matches_cpu(self):
        def assert_cast_error_matches_cpu(cpu_call, npu_call):
            with self.assertRaises(RuntimeError) as cpu_err:
                cpu_call()
            with self.assertRaises(RuntimeError) as npu_err:
                npu_call()
            self.assertIn(str(cpu_err.exception), str(npu_err.exception))

        cpu_bool = torch.ones(3, dtype=torch.bool)
        npu_bool = cpu_bool.npu()
        for other_dtype in (torch.uint8, torch.int32, torch.float32):
            cpu_other = torch.ones(3, dtype=other_dtype)
            npu_other = cpu_other.npu()
            assert_cast_error_matches_cpu(
                lambda: cpu_bool.add_(cpu_other),
                lambda: npu_bool.add_(npu_other))
            cpu_out = torch.empty(3, dtype=torch.bool)
            npu_out = torch.empty(3, dtype=torch.bool, device="npu")
            assert_cast_error_matches_cpu(
                lambda: torch.add(cpu_bool, cpu_other, out=cpu_out),
                lambda: torch.add(npu_bool, npu_other, out=npu_out))

        for scalar in (1, 2.5):
            for alpha in (0, 1):
                assert_cast_error_matches_cpu(
                    lambda: cpu_bool.add_(scalar, alpha=alpha),
                    lambda: npu_bool.add_(scalar, alpha=alpha))

        cpu_zero_dim = torch.tensor(1.0, dtype=torch.float64)
        assert_cast_error_matches_cpu(
            lambda: cpu_bool.add_(cpu_zero_dim),
            lambda: npu_bool.add_(cpu_zero_dim))

        cpu_self = torch.ones(3, dtype=torch.int32)
        cpu_other = torch.ones(3, dtype=torch.bool)
        cpu_out = torch.empty(3, dtype=torch.bool)
        npu_out = torch.empty(3, dtype=torch.bool, device="npu")
        assert_cast_error_matches_cpu(
            lambda: torch.add(cpu_self, cpu_other, out=cpu_out),
            lambda: torch.add(cpu_self.npu(), cpu_other.npu(), out=npu_out))

    def test_bool_add_alpha_zero_broadcast(self):
        left = torch.tensor([[True], [False]])
        right = torch.tensor([[True, False, True]])
        for alpha in (0, False):
            for a, b in ((left, right), (right, left)):
                expected = torch.add(a, b, alpha=alpha)
                self.assertEqual(expected.shape, torch.Size([2, 3]))
                self.assertEqual(torch.add(a.npu(), b.npu(), alpha=alpha).cpu(), expected)
                self.assertEqual(a.npu().add(b.npu(), alpha=alpha).cpu(), expected)
                result = torch.empty(expected.shape, dtype=torch.bool, device="npu")
                torch.add(a.npu(), b.npu(), alpha=alpha, out=result)
                self.assertEqual(result.cpu(), expected)

        for dtype in (torch.bool, torch.float32, torch.int32):
            expected = torch.empty((2, 3), dtype=dtype)
            torch.add(left, right, alpha=0, out=expected)
            result = torch.empty((2, 3), dtype=dtype, device="npu")
            torch.add(left.npu(), right.npu(), alpha=0, out=result)
            self.assertEqual(result.shape, expected.shape)
            self.assertEqual(result.cpu(), expected)

        for a, b in ((left, right), (right, left)):
            with self.assertRaises(RuntimeError):
                a.clone().add_(b, alpha=0)
            with self.assertRaises(RuntimeError):
                a.npu().add_(b.npu(), alpha=0)
        broadcast_self = torch.ones(2, 3, dtype=torch.bool, device="npu")
        self.assertEqual(broadcast_self.add_(right.npu(), alpha=0).cpu(),
                         torch.ones(2, 3, dtype=torch.bool))

        for kind in ("add", "out", "inplace"):
            with self.assertRaises(RuntimeError):
                self._bool_add_validation(
                    kind, alpha=0, other=torch.ones(3, dtype=torch.bool, device="npu"))
            with self.assertRaises(RuntimeError):
                self._bool_add_validation(kind, alpha=0, cpu_other=True)

    def _bool_add_validation(self, kind, alpha=0, other=None, cpu_other=False):
        value = torch.tensor([True, False], device="npu")
        if other is None:
            other = torch.ones(2, dtype=torch.bool, device="cpu" if cpu_other else "npu")
        if kind == "scalar":
            return value.add_(True, alpha=alpha)
        if kind == "inplace":
            return value.add_(other, alpha=alpha)
        if kind == "out":
            return torch.add(value, other, alpha=alpha, out=torch.empty_like(value))
        return torch.add(value, other, alpha=alpha)

    def cpu_op_out_exec(self, input1, input2, output):
        torch.add(input1, input2, alpha=1, out=output)
        output = output.numpy()
        return output

    def npu_op_out_exec_new(self, input1, input2, output):
        torch.add(input1, input2, alpha=1, out=output)
        output = output.to("cpu")
        output = output.numpy()
        return output

    def cpu_op_exec(self, input1, input2):
        output = torch.add(input1, input2, alpha=1)
        output = output.numpy()
        return output

    def cpu_tensor_op_exec(self, input1, input2):
        output = input1.add(input2, alpha=1)
        output = output.numpy()
        return output

    def npu_tensor_op_exec(self, input1, input2):
        output = input1.add(input2, alpha=1)
        output = output.to("cpu")
        output = output.numpy()
        return output

    def npu_op_exec_new(self, input1, input2):
        output = torch.add(input1, input2, alpha=1)
        output = output.to("cpu")
        output = output.numpy()
        return output

    def cpu_op_exec_alpha(self, input1, input2):
        output = torch.add(input1, input2, alpha=3)
        output = output.numpy()
        return output

    def npu_op_exec_new_alpha(self, input1, input2):
        output = torch.add(input1, input2, alpha=3)
        output = output.to("cpu")
        output = output.numpy()
        return output

    def cpu_op_scalar_exec(self, input1, scalar):
        output = torch.add(input1, scalar, alpha=1)
        output = output.numpy()
        return output

    def npu_op_scalar_exec_new(self, input1, scalar):
        output = torch.add(input1, scalar, alpha=1)
        output = output.to("cpu")
        output = output.numpy()
        return output

    def cpu_op_scalar_exec_alpha(self, input1, scalar):
        output = torch.add(input1, scalar, alpha=3)
        output = output.numpy()
        return output

    def npu_op_scalar_exec_new_alpha(self, input1, scalar):
        output = torch.add(input1, scalar, alpha=3)
        output = output.to("cpu")
        output = output.numpy()
        return output

    def add_scalar_result(self, shape_format):
        for item in shape_format:
            cpu_input, npu_input = create_common_tensor(item[0], 0, 100)
            if cpu_input.dtype == torch.float16:
                cpu_input = cpu_input.to(torch.float32)
            cpu_output = self.cpu_op_scalar_exec(cpu_input, item[1])
            npu_output = self.npu_op_exec_new(npu_input, item[1])
            cpu_output = cpu_output.astype(npu_output.dtype)

            self.assertRtolEqual(cpu_output, npu_output)

    def add_scalar_alpha_result(self, shape_format):
        for item in shape_format:
            cpu_input, npu_input = create_common_tensor(item[0], 0, 100)
            if cpu_input.dtype == torch.float16:
                cpu_input = cpu_input.to(torch.float32)
            cpu_output = self.cpu_op_scalar_exec_alpha(cpu_input, item[1])
            npu_output = self.npu_op_scalar_exec_new_alpha(npu_input, item[1])
            cpu_output = cpu_output.astype(npu_output.dtype)

            self.assertRtolEqual(cpu_output, npu_output)

    def add_result(self, shape_format):
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item, 0, 100)
            cpu_input2, npu_input2 = create_common_tensor(item, 0, 100)
            if cpu_input1.dtype == torch.float16:
                cpu_input1 = cpu_input1.to(torch.float32)
                cpu_input2 = cpu_input2.to(torch.float32)

            cpu_output = self.cpu_op_exec(cpu_input1, cpu_input2)
            npu_output = self.npu_op_exec_new(npu_input1, npu_input2)
            cpu_output = cpu_output.astype(npu_output.dtype)

            self.assertRtolEqual(cpu_output, npu_output)

    def add_out_result(self, shape_format):
        for item in shape_format:
            cpuout = torch.randn(3)
            npuout = torch.randn(3).to("npu")
            cpu_input1, npu_input1 = create_common_tensor(item, 0, 100)
            cpu_input2, npu_input2 = create_common_tensor(item, 0, 100)
            if cpu_input1.dtype == torch.float16:
                cpu_input1 = cpu_input1.to(torch.float32)
                cpu_input2 = cpu_input2.to(torch.float32)

            cpu_output = self.cpu_op_out_exec(cpu_input1, cpu_input2, cpuout)
            npu_output = self.npu_op_out_exec_new(npu_input1, npu_input2, npuout)
            cpu_output = cpu_output.astype(npu_output.dtype)

            self.assertRtolEqual(cpu_output, npu_output)

    def add_alpha_result(self, shape_format):
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item, 0, 100)
            cpu_input2, npu_input2 = create_common_tensor(item, 0, 100)
            if cpu_input1.dtype == torch.float16:
                cpu_input1 = cpu_input1.to(torch.float32)
                cpu_input2 = cpu_input2.to(torch.float32)

            cpu_output = self.cpu_op_exec_alpha(cpu_input1, cpu_input2)
            npu_output = self.npu_op_exec_new_alpha(npu_input1, npu_input2)
            cpu_output = cpu_output.astype(npu_output.dtype)

            self.assertRtolEqual(cpu_output, npu_output)

    def test_add_scalar_shape_format_fp16_1d(self):
        format_list = [0, 3]
        scalar_list = [0, 1]
        shape_format = [
            [[np.float16, i, [18]], k] for i in format_list for k in scalar_list
        ]
        self.add_scalar_result(shape_format)

    def test_add_scalar_shape_format_fp32_1d(self):
        format_list = [0, 3]
        scalar_list = [0, 1]
        shape_format = [
            [[np.float32, i, [18]], k] for i in format_list for k in scalar_list
        ]
        self.add_scalar_result(shape_format)

    def test_add_scalar_shape_format_fp16_2d(self):
        format_list = [0, 3, 29]
        scalar_list = [0, 1]
        shape_format = [
            [[np.float16, i, [5, 256]], k] for i in format_list for k in scalar_list
        ]
        self.add_scalar_result(shape_format)

    def test_add_scalar_shape_format_fp32_2d(self):
        format_list = [0, 3, 29]
        scalar_list = [0, 1]
        shape_format = [
            [[np.float32, i, [5, 256]], k] for i in format_list for k in scalar_list
        ]
        self.add_scalar_result(shape_format)

    def test_add_scalar_shape_format_fp16_3d(self):
        format_list = [0, 3, 29]
        scalar_list = [0, 1]
        shape_format = [
            [[np.float16, i, [32, 3, 3]], k] for i in format_list for k in scalar_list
        ]
        self.add_scalar_result(shape_format)

    def test_add_scalar_shape_format_fp32_3d(self):
        format_list = [0, 3, 29]
        scalar_list = [0, 1]
        shape_format = [
            [[np.float32, i, [32, 3, 3]], k] for i in format_list for k in scalar_list
        ]
        self.add_scalar_result(shape_format)

    def test_add_scalar_shape_format_fp16_4d(self):
        format_list = [0, 3, 29]
        scalar_list = [0, 1]
        shape_format = [
            [[np.float16, i, [64, 112, 7, 7]], k]
            for i in format_list
            for k in scalar_list
        ]
        self.add_scalar_result(shape_format)

    def test_add_scalar_shape_format_fp32_4d(self):
        format_list = [0, 3, 29]
        scalar_list = [0, 1]
        shape_format = [
            [[np.float32, i, [64, 112, 7, 7]], k]
            for i in format_list
            for k in scalar_list
        ]
        self.add_scalar_result(shape_format)

    def test_add_scalar_shape_format_fp16_1d(self):
        format_list = [0, 3]
        scalar_list = [0, 1]
        shape_format = [
            [[np.float16, i, [18]], k] for i in format_list for k in scalar_list
        ]
        self.add_scalar_alpha_result(shape_format)

    def test_add_scalar_shape_format_fp32_1d(self):
        format_list = [0, 3]
        scalar_list = [0, 1]
        shape_format = [
            [[np.float32, i, [18]], k] for i in format_list for k in scalar_list
        ]
        self.add_scalar_alpha_result(shape_format)

    def test_add_scalar_shape_format_fp16_2d(self):
        format_list = [0, 3, 29]
        scalar_list = [0, 1]
        shape_format = [
            [[np.float16, i, [5, 256]], k] for i in format_list for k in scalar_list
        ]
        self.add_scalar_alpha_result(shape_format)

    def test_add_scalar_shape_format_fp32_2d(self):
        format_list = [0, 3, 29]
        scalar_list = [0, 1]
        shape_format = [
            [[np.float32, i, [5, 256]], k] for i in format_list for k in scalar_list
        ]
        self.add_scalar_alpha_result(shape_format)

    def test_add_scalar_shape_format_fp16_3d(self):
        format_list = [0, 3, 29]
        scalar_list = [0, 1]
        shape_format = [
            [[np.float16, i, [32, 3, 3]], k] for i in format_list for k in scalar_list
        ]
        self.add_scalar_alpha_result(shape_format)

    def test_add_scalar_shape_format_fp32_3d(self):
        format_list = [0, 3, 29]
        scalar_list = [0, 1]
        shape_format = [
            [[np.float32, i, [32, 3, 3]], k] for i in format_list for k in scalar_list
        ]
        self.add_scalar_alpha_result(shape_format)

    def test_add_scalar_shape_format_fp16_4d(self):
        format_list = [0, 3, 29]
        scalar_list = [0, 1]
        shape_format = [
            [[np.float16, i, [64, 112, 7, 7]], k]
            for i in format_list
            for k in scalar_list
        ]
        self.add_scalar_alpha_result(shape_format)

    def test_add_scalar_shape_format_fp32_4d(self):
        format_list = [0, 3, 29]
        scalar_list = [0, 1]
        shape_format = [
            [[np.float32, i, [64, 112, 7, 7]], k]
            for i in format_list
            for k in scalar_list
        ]
        self.add_scalar_alpha_result(shape_format)

    def test_add_shape_format_fp16_1d(self):
        format_list = [0, 3]
        shape_format = [[np.float16, i, [64]] for i in format_list]
        self.add_result(shape_format)

    def test_add_shape_format_fp32_1d(self):
        format_list = [0, 3]
        shape_format = [[np.float32, i, [64]] for i in format_list]
        self.add_result(shape_format)

    def test_add_shape_format_fp16_2d(self):
        format_list = [0, 3, 29]
        shape_format = [[np.float16, i, [5, 256]] for i in format_list]
        self.add_result(shape_format)

    def test_add_shape_format_fp32_2d(self):
        format_list = [0, 3, 29]
        shape_format = [[np.float32, i, [5, 256]] for i in format_list]
        self.add_result(shape_format)

    def test_add_shape_format_fp16_3d(self):
        format_list = [0, 3, 29]
        shape_format = [[np.float16, i, [32, 3, 3]] for i in format_list]
        self.add_result(shape_format)

    def test_add_shape_format_fp32_3d(self):
        format_list = [0, 3, 29]
        shape_format = [[np.float32, i, [32, 3, 3]] for i in format_list]
        self.add_result(shape_format)

    def test_add_shape_format_fp16_4d(self):
        format_list = [0, 3, 29]
        shape_format = [[np.float16, i, [64, 112, 7, 7]] for i in format_list]
        self.add_result(shape_format)

    def test_add_shape_format_fp32_4d(self):
        format_list = [0, 3, 29]
        shape_format = [[np.float32, i, [64, 112, 7, 7]] for i in format_list]
        self.add_result(shape_format)

    def test_add_shape_format_fp16_1d(self):
        format_list = [0, 3]
        shape_format = [[np.float16, i, [64]] for i in format_list]
        self.add_alpha_result(shape_format)

    def test_add_shape_format_fp32_1d(self):
        format_list = [0, 3]
        shape_format = [[np.float32, i, [64]] for i in format_list]
        self.add_alpha_result(shape_format)

    def test_add_shape_format_fp16_2d(self):
        format_list = [0, 3, 29]
        shape_format = [[np.float16, i, [5, 256]] for i in format_list]
        self.add_alpha_result(shape_format)

    def test_add_shape_format_fp32_2d(self):
        format_list = [0, 3, 29]
        shape_format = [[np.float32, i, [5, 256]] for i in format_list]
        self.add_alpha_result(shape_format)

    def test_add_shape_format_fp16_3d(self):
        format_list = [0, 3, 29]
        shape_format = [[np.float16, i, [32, 3, 3]] for i in format_list]
        self.add_alpha_result(shape_format)

    def test_add_shape_format_fp32_3d(self):
        format_list = [0, 3, 29]
        shape_format = [[np.float32, i, [32, 3, 3]] for i in format_list]
        self.add_alpha_result(shape_format)

    def test_add_shape_format_fp16_4d(self):
        format_list = [0, 3, 29]
        shape_format = [[np.float16, i, [64, 112, 7, 7]] for i in format_list]
        self.add_alpha_result(shape_format)

    def test_add_shape_format_fp32_4d(self):
        format_list = [0, 3, 29]
        shape_format = [[np.float32, i, [64, 112, 7, 7]] for i in format_list]
        self.add_alpha_result(shape_format)

    def test_add_mix_dtype(self):
        cpu_input1, npu_input1 = create_common_tensor([np.int32, 0, (2, 3)], 1, 100)
        cpu_input2, npu_input2 = create_common_tensor([np.float32, 0, (2, 3)], 1, 100)
        cpu_output = torch.add(cpu_input1, cpu_input2)
        npu_output = torch.add(npu_input1, npu_input2)
        npu_output = npu_output.to("cpu")
        self.assertRtolEqual(cpu_output, npu_output)

    def test_add_scalar_check_5d_5d_match(self):
        ca = torch.randn(4)
        cb = ca.view(2, 2).transpose(1, 0)
        na = ca.npu()
        nb = cb.npu()
        caout = torch.add(ca, 1)
        cbout = torch.add(cb, 1)
        naout = torch.add(na, 1)
        nbout = torch.add(nb, 1)
        naout = naout.to("cpu")
        nbout = nbout.to("cpu")
        self.assertRtolEqual(caout, naout)
        self.assertRtolEqual(cbout, nbout)

    def test_add_different_dtype(self):
        cpu_x1 = torch.rand(2, 3, 4)
        cpu_other1 = torch.rand(2, 3, 4).uniform_(1, 10).long()
        npu_x1 = cpu_x1.npu()
        npu_other1 = cpu_other1.npu()
        cpu_out1 = cpu_x1 + cpu_other1
        npu_out1 = npu_x1 + npu_other1

        cpu_x2 = 1.5
        cpu_other2 = torch.rand(2, 3, 4).uniform_(1, 10).long()
        npu_x2 = 1.5
        npu_other2 = cpu_other2.npu()
        cpu_out2 = cpu_x2 + cpu_other2
        npu_out2 = npu_x2 + npu_other2

        cpu_x3 = torch.rand(2, 3, 4).int()
        cpu_other3 = 3
        npu_x3 = cpu_x3.npu()
        npu_other3 = 3
        cpu_out3 = cpu_x3 + cpu_other3
        npu_out3 = npu_x3 + npu_other3

        self.assertRtolEqual(cpu_out1, npu_out1.cpu())
        self.assertRtolEqual(cpu_out2, npu_out2.cpu())
        self.assertRtolEqual(cpu_out3, npu_out3.cpu())

    def test_add_scalar_tensor_unsupported_addv3_dtype(self):
        # Python scalars arrive as wrapped numbers and exercise the aclnnAddV3
        # admission check; unsupported tensor dtypes must fall back to aclnnAdd.
        for scalar, other_dtype in (
            (1.0, torch.float64),
            (1, torch.int16),
            (1, torch.uint8),
            (1.0, torch.uint8),
        ):
            cpu_other = torch.arange(1, 7).to(other_dtype).reshape(2, 3)
            npu_other = cpu_other.npu()
            cpu_output = torch.add(scalar, cpu_other)
            npu_output = torch.add(scalar, npu_other)
            self.assertRtolEqual(cpu_output, npu_output.cpu())
            self.assertEqual(cpu_output.dtype, npu_output.dtype)

        # Real 0-dim tensors keep their dtype and take the tensor promotion path.
        for self_dtype, other_dtype in (
            (torch.float64, torch.float64),
            (torch.int16, torch.int16),
            (torch.uint8, torch.uint8),
            (torch.float32, torch.uint8),
        ):
            cpu_self = torch.tensor(1, dtype=self_dtype)
            cpu_other = torch.arange(1, 7).to(other_dtype).reshape(2, 3)
            cpu_output = torch.add(cpu_self, cpu_other)
            npu_output = torch.add(cpu_self, cpu_other.npu())
            self.assertRtolEqual(cpu_output, npu_output.cpu())
            self.assertEqual(cpu_output.dtype, npu_output.dtype)

        # The fallback has to compute in the promoted dtype, not the out dtype.
        cpu_other = torch.tensor(
            [[1e8, -1e8, 3e7], [2e7, -2e7, 1.5e8]], dtype=torch.float32)
        cpu_out = torch.empty(2, 3, dtype=torch.float64)
        npu_out = torch.empty(2, 3, dtype=torch.float64, device="npu")
        torch.add(1.5, cpu_other, out=cpu_out)
        torch.add(1.5, cpu_other.npu(), out=npu_out)
        self.assertEqual(cpu_out.tolist(), npu_out.cpu().tolist())
        self.assertEqual(cpu_out.dtype, npu_out.dtype)

    def test_add_wrapped_number_and_zero_dim_tensor(self):
        # A wrapped number carries no dtype and is promoted as the default dtype,
        # while a real 0-dim tensor keeps its own dtype through promotion.
        cpu_int32 = torch.tensor([4093, 4095, 4097, 4099], dtype=torch.int32).reshape(2, 2)
        npu_int32 = cpu_int32.npu()
        zero_dim_cases = (
            (torch.tensor(1.5, dtype=torch.float16), torch.float16),
            (torch.tensor(1.5, dtype=torch.float64), torch.float64),
            (torch.tensor(2, dtype=torch.int64), torch.int32),
        )
        for cpu_zero_dim, expected_dtype in zero_dim_cases:
            cpu_output = torch.add(cpu_zero_dim, cpu_int32)
            npu_output = torch.add(cpu_zero_dim, npu_int32)
            self.assertEqual(npu_output.dtype, expected_dtype)
            self.assertEqual(cpu_output.tolist(), npu_output.cpu().tolist())

            cpu_output = torch.add(cpu_int32, cpu_zero_dim)
            npu_output = torch.add(npu_int32, cpu_zero_dim)
            self.assertEqual(npu_output.dtype, expected_dtype)
            self.assertEqual(cpu_output.tolist(), npu_output.cpu().tolist())

        # a python scalar is a wrapped number, so the default dtype wins.
        cpu_output = torch.add(1.5, cpu_int32)
        npu_output = torch.add(1.5, npu_int32)
        self.assertEqual(npu_output.dtype, torch.float32)
        self.assertEqual(cpu_output.tolist(), npu_output.cpu().tolist())

        # the inplace variant computes in the promoted dtype and rejects a result
        # the destination cannot hold, as it does on cpu.
        cpu_inplace = torch.arange(1, 7, dtype=torch.float32).reshape(2, 3)
        npu_inplace = cpu_inplace.npu()
        cpu_inplace.add_(torch.tensor(2.5, dtype=torch.float64))
        npu_inplace.add_(torch.tensor(2.5, dtype=torch.float64))
        self.assertEqual(npu_inplace.dtype, torch.float32)
        self.assertEqual(cpu_inplace.tolist(), npu_inplace.cpu().tolist())

        cpu_int = torch.tensor([1, 2], dtype=torch.int32)
        with self.assertRaises(RuntimeError) as cpu_err:
            cpu_int.add_(torch.tensor(1.5, dtype=torch.float16))
        with self.assertRaises(RuntimeError) as npu_err:
            cpu_int.npu().add_(torch.tensor(1.5, dtype=torch.float16))
        self.assertIn(str(cpu_err.exception), str(npu_err.exception))

        # the out variant computes in the promoted dtype as well.
        cpu_out = torch.empty(2, 2, dtype=torch.float16)
        npu_out = cpu_out.npu()
        torch.add(torch.tensor(1.5, dtype=torch.float16), cpu_int32, out=cpu_out)
        torch.add(torch.tensor(1.5, dtype=torch.float16), npu_int32, out=npu_out)
        self.assertEqual(cpu_out.tolist(), npu_out.cpu().tolist())

    def test_add_scalar_and_out_cast_error_matches_cpu(self):
        cpu_self = torch.tensor([1, 2], dtype=torch.int64)
        npu_self = cpu_self.npu()
        cpu_other = torch.tensor([0.5, 1.5], dtype=torch.float32)

        with self.assertRaises(RuntimeError) as cpu_err:
            cpu_self.add_(1.5)
        with self.assertRaises(RuntimeError) as npu_err:
            npu_self.add_(1.5)
        self.assertIn(str(cpu_err.exception), str(npu_err.exception))

        cpu_out = torch.empty_like(cpu_self)
        npu_out = torch.empty_like(npu_self)
        with self.assertRaises(RuntimeError) as cpu_err:
            torch.add(cpu_self, cpu_other, out=cpu_out)
        with self.assertRaises(RuntimeError) as npu_err:
            torch.add(npu_self, cpu_other.npu(), out=npu_out)
        self.assertIn(str(cpu_err.exception), str(npu_err.exception))

        with self.assertRaises(RuntimeError) as cpu_err:
            cpu_self.add_(1, alpha=0.5)
        with self.assertRaises(RuntimeError) as npu_err:
            npu_self.add_(1, alpha=0.5)
        self.assertIn(str(cpu_err.exception), str(npu_err.exception))

    def test_add_inplace_and_out_mix_dtype(self):
        dtype_list = [
            [np.int32, np.int64, np.int64],
            [np.int64, np.int32, np.int64],
            [np.float32, np.float16, np.float32],
            [np.float16, np.float32, np.float32],
            [np.int64, np.float32, np.float32],
        ]
        for item in dtype_list:
            cpu_input1, npu_input1 = create_common_tensor(
                [item[0], 0, (2, 3, 4)], -100, 100
            )
            cpu_input2, npu_input2 = create_common_tensor(
                [item[1], 0, (2, 3, 4)], -100, 100
            )
            _, npu_output = create_common_tensor([item[2], 0, (2, 3, 4)], 1, 100)

            if item[0] == np.int64 and item[1] == np.float32:
                with self.assertRaises(RuntimeError) as cpu_err:
                    cpu_input1.add_(cpu_input2)
                with self.assertRaises(RuntimeError) as npu_err:
                    npu_input1.add_(npu_input2)
                self.assertIn(str(cpu_err.exception), str(npu_err.exception))
            else:
                cpu_input1.add_(cpu_input2)
                npu_input1.add_(npu_input2)
                self.assertRtolEqual(cpu_input1, npu_input1.cpu())

            cpu_output = torch.add(cpu_input1, cpu_input2)
            torch.add(npu_input1, npu_input2, out=npu_output)
            self.assertRtolEqual(cpu_output, npu_output.cpu())

    def test_tensor_add_fp16(self):
        format_list = [0, 3, 29]
        shape_format = [[np.float16, i, [5, 256]] for i in format_list]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item, 0, 100)
            cpu_input2, npu_input2 = create_common_tensor(item, 0, 100)
            if cpu_input1.dtype == torch.float16:
                cpu_input1 = cpu_input1.to(torch.float32)
                cpu_input2 = cpu_input2.to(torch.float32)

            cpu_output = self.cpu_tensor_op_exec(cpu_input1, cpu_input2)
            npu_output = self.npu_tensor_op_exec(npu_input1, npu_input2)
            cpu_output = cpu_output.astype(npu_output.dtype)

            self.assertRtolEqual(cpu_output, npu_output)

    def test_tensor_add_fp32(self):
        format_list = [0, 3, 29]
        shape_format = [[np.float32, i, [5, 256]] for i in format_list]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item, 0, 100)
            cpu_input2, npu_input2 = create_common_tensor(item, 0, 100)

            cpu_output = self.cpu_tensor_op_exec(cpu_input1, cpu_input2)
            npu_output = self.npu_tensor_op_exec(npu_input1, npu_input2)
            cpu_output = cpu_output.astype(npu_output.dtype)

            self.assertRtolEqual(cpu_output, npu_output)

    def test_add_dtype_check(self):
        tensor_cpu = torch.tensor([1.0, 2.0, 3.0, 4.0])
        result_ge = tensor_cpu.ge(tensor_cpu)

        result_add = result_ge.add(tensor_cpu, alpha=2.0)
        result_mul = result_add.mul(tensor_cpu)
        result_cpu = result_mul.sub(tensor_cpu)

        tensor_npu = torch.tensor([1.0, 2.0, 3.0, 4.0]).npu()
        result_ge = tensor_npu.ge(tensor_npu)

        result_add = result_ge.add(tensor_npu, alpha=2.0)
        result_mul = result_add.mul(tensor_npu)
        result_npu = result_mul.sub(tensor_npu)

        self.assertRtolEqual(result_cpu, result_npu)


if __name__ == "__main__":
    run_tests()
