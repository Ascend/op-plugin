import math
import unittest
import copy
import struct
from struct import pack, unpack
import numpy as np
import torch
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import SupportedDevices
from torch.testing import assert_close


class TestDynamicBlockMxQuant(TestCase):
    def custom_op_exec(self, input_tensor, round_mode="rint", dst_type=torch_npu.float4_e2m1fn_x2, scale_alg=0, dst_type_max=0.0):
        return torch_npu.npu_dynamic_block_mx_quant(input_tensor, round_mode=round_mode, dst_type=dst_type, scale_alg=scale_alg, dst_type_max=dst_type_max)

    def supported_op_exec(self, input_tensor):
        if torch.all(torch.eq(input_tensor, 0.0)) and input_tensor.shape == torch.Size([1, 2, 2]):
            device = input_tensor.device
            y = torch.tensor([[[0, 0], [0, 0]]], dtype=torch.float8_e5m2, device=device)
            mxscale1 = torch.tensor([[[[0, 0]], [[0, 0]]]], dtype=torch.uint8, device=device)
            mxscale2 = torch.tensor([[[[0, 0], [0, 0]]]], dtype=torch.uint8, device=device)
            return y, mxscale1, mxscale2

    def generate_input(self, input, dtype="float16"):
        data_type = torch.float16 if dtype == "float16" else torch.bfloat16
        value = 0.0
        input_tensor = torch.full(input, value, dtype=data_type)
        return input_tensor

    @SupportedDevices(['Ascend950'])
    def test_npu_dynamic_block_mx_quant(self, device="npu"):
        input_tensor = self.generate_input(input=[1, 2, 2], dtype="bfloat16")
        input_tensor = input_tensor.to(device)
        supported_output = self.supported_op_exec(input_tensor.clone())
        custom_output = self.custom_op_exec(input_tensor.clone(), "floor", torch_npu.float4_e2m1fn_x2, 2, 6.0)
        y = custom_output[0].view([1, 2, 1]).view(torch.uint8)
        mxscale1 = custom_output[1].view([1, 2, 1, 2])
        mxscale1_uint8 = mxscale1.to(torch.uint8)
        mxscale2 = custom_output[2].view([1, 1, 2, 2])
        mxscale2_uint8 = mxscale2.to(torch.uint8)

        assert torch.all(y == supported_output[0].view(torch.uint8))
        assert_close(supported_output[1], mxscale1_uint8, atol=0.01, rtol=0.001)
        assert_close(supported_output[2], mxscale2_uint8, atol=0.01, rtol=0.001)

    @SupportedDevices(["Ascend950"])
    def test_npu_dynamic_block_mx_quant_out_reuses_buffers(self, device="npu"):
        stream = torch.npu.Stream(device=device)
        results = []
        with torch.npu.stream(stream):
            weight = torch.randn((65, 97), dtype=torch.bfloat16, device=device)
            outputs = (
                torch.empty((65, 97), dtype=torch.float8_e4m3fn, device=device),
                torch.empty((65, 2, 2), dtype=torch.uint8, device=device),
                torch.empty((2, 97, 2), dtype=torch.uint8, device=device),
            )
            pointers = tuple(tensor.data_ptr() for tensor in outputs)

            for input_tensor in (weight, weight * -4):
                expected = self.custom_op_exec(input_tensor, dst_type=torch.float8_e4m3fn)
                for output in outputs:
                    output.view(torch.uint8).fill_(0xA5)
                actual = torch_npu.npu_dynamic_block_mx_quant.out(
                    input_tensor, dst_type=torch.float8_e4m3fn, out=outputs
                )

                self.assertIsNone(actual)
                self.assertEqual(tuple(tensor.data_ptr() for tensor in outputs), pointers)
                results.append((tuple(tensor.view(torch.uint8).clone() for tensor in outputs), expected))

        torch.npu.current_stream(device).wait_stream(stream)
        for actual, expected in results:
            for written, reference in zip(actual, expected):
                self.assertTrue(torch.equal(written.cpu(), reference.view(torch.uint8).cpu()))

    @SupportedDevices(["Ascend950"])
    def test_npu_dynamic_block_mx_quant_out_packed_fp4(self, device="npu"):
        weight = torch.randn((2, 33, 66), dtype=torch.float16, device=device)
        kwargs = {"round_mode": "floor", "dst_type": torch_npu.float4_e2m1fn_x2, "scale_alg": 2, "dst_type_max": 6.0}
        expected = self.custom_op_exec(weight, **kwargs)
        outputs = (
            torch.empty((2, 33, 33), dtype=torch.uint8, device=device),
            torch.empty((2, 33, 2, 2), dtype=torch.uint8, device=device),
            torch.empty((2, 1, 66, 2), dtype=torch.uint8, device=device),
        )
        pointers = tuple(tensor.data_ptr() for tensor in outputs)
        actual = torch_npu.npu_dynamic_block_mx_quant.out(weight, out=outputs, **kwargs)

        self.assertIsNone(actual)
        self.assertEqual(tuple(tensor.data_ptr() for tensor in outputs), pointers)
        for written, reference in zip(outputs, expected):
            self.assertTrue(torch.equal(written.cpu(), reference.cpu()))

    @SupportedDevices(["Ascend950"])
    def test_npu_dynamic_block_mx_quant_out_rejects_invalid_outputs(self, device="npu"):
        weight = torch.ones((2, 2), dtype=torch.bfloat16, device=device)
        y = torch.empty((2, 2), dtype=torch.float8_e4m3fn, device=device)
        scale1 = torch.empty((2, 1, 2), dtype=torch.uint8, device=device)
        scale2 = torch.empty((1, 2, 2), dtype=torch.uint8, device=device)
        wrong_dtype = torch.empty_like(scale1, dtype=torch.int8)
        cpu_scale1 = torch.empty_like(scale1, device="cpu")
        aliased_scale1 = weight.view(torch.uint8).flatten()[:scale1.numel()].view_as(scale1)
        self.assertEqual(aliased_scale1.data_ptr(), weight.data_ptr())
        self.assertTrue(aliased_scale1.is_contiguous())

        for outputs, error in (
            ((y, scale1), "expected tuple of 3 elements but got"),
            ((y[:1], scale1, scale2), "shape"),
            ((y, wrong_dtype, scale2), "dtype"),
            ((y, scale1.transpose(0, 2), scale2), "contiguous"),
            ((y, cpu_scale1, scale2), "same device|scale1 must be on npu"),
            ((y, aliased_scale1, scale2), "scale1 must not overlap input"),
            ((y, scale1, scale1.view_as(scale2)), "overlap|single memory location"),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(RuntimeError, error):
                torch_npu.npu_dynamic_block_mx_quant.out(weight, dst_type=torch.float8_e4m3fn, out=outputs)

    @SupportedDevices(["Ascend950"])
    def test_npu_dynamic_block_mx_quant_out_rejects_fractal_nz(self, device="npu"):
        weight = torch.ones((32, 64), dtype=torch.bfloat16, device=device)
        y = torch.empty_like(weight, dtype=torch.float8_e4m3fn)
        y.view(torch.uint8).zero_()
        scale1 = torch.empty((32, 1, 2), dtype=torch.uint8, device=device)
        scale2 = torch.empty((1, 64, 2), dtype=torch.uint8, device=device)
        y_nz = torch_npu.npu_format_cast(
            y, torch_npu.Format.FRACTAL_NZ, customize_dtype=torch.float8_e4m3fn
        )

        self.assertEqual(torch_npu.get_npu_format(y_nz), torch_npu.Format.FRACTAL_NZ)
        self.assertEqual(y_nz.shape, y.shape)
        self.assertEqual(y_nz.dtype, y.dtype)
        self.assertTrue(y_nz.is_contiguous())
        with self.assertRaisesRegex(RuntimeError, "do not support internal format"):
            torch_npu.npu_dynamic_block_mx_quant.out(weight, dst_type=y.dtype, out=(y_nz, scale1, scale2))


if __name__ == "__main__":
    run_tests()
