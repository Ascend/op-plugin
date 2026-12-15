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


def quantize_w_per_group_asymmetric(w_fp32: torch.Tensor, group_size: int = 256):
    K, N = w_fp32.shape
    q_min, q_max = -7, 7  # int4
    w_fp32_grouped = w_fp32.view(-1, group_size, N)
    min_vals = torch.min(w_fp32_grouped, dim=1, keepdim=True)[0]
    max_vals = torch.max(w_fp32_grouped, dim=1, keepdim=True)[0]
    range_vals = max_vals - min_vals
    range_vals[range_vals == 0] = 1e-5
    w_scales = range_vals / (q_max - q_min)
    w_zeros_fp = torch.round(q_min - min_vals / w_scales)
    w_quant_fp = torch.round(w_fp32_grouped / w_scales) + w_zeros_fp
    w_quant_grouped = torch.clamp(w_quant_fp, q_min, q_max).to(torch.int8)
    w_quant = w_quant_grouped.view(K, N)
    w_scales = w_scales.squeeze(1) / 15.0
    w_zeros = w_zeros_fp.squeeze(1).to(torch.int8)
    return w_quant, w_scales, w_zeros

def unpack_int4_lsb_first_signed(w_packed: torch.Tensor) -> torch.Tensor:
    assert w_packed.dtype == torch.int32, "Input tensor must be of dtype torch.int32"
    N, M = w_packed.shape
    shifts = torch.arange(0, 32, 4, device=w_packed.device).view(1, 1, 8)
    unpacked = (w_packed.unsqueeze(-1).cpu() >> shifts.cpu()) & 0xF
    unpacked = unpacked.to(torch.int8)
    unpacked_unsigned = unpacked.view(N, -1).to(w_packed.device)
    unpacked_signed = torch.where(unpacked_unsigned > 7, unpacked_unsigned - 16, unpacked_unsigned)
    return unpacked_signed.to(torch.int8)

def cpu_quant_matmul_a4w4_pergroup(x, weight, x1scale, x2scale, x2offset, groupsize=256):
    x = unpack_int4_lsb_first_signed(x).to(torch.int32)
    weight = unpack_int4_lsb_first_signed(weight).T.to(torch.int32)
    m, k = x.shape
    k, n = weight.shape
    golden_tensor = torch.zeros((m, n), dtype=torch.float32, device=x.device)
    for kstart in range(0, k, groupsize):
        # y = x1_scale[m, 1] * x2_scale[1, n] * (x1[m, groupsize] @ x2[groupsize, n]  +  rowsum(x1)[m, 1] * x2offset[1, n])
        kend = kstart + groupsize if kstart + groupsize < k else k
        subBlockX = x[:, kstart:kend]
        subBlockWeight = weight[kstart:kend, :]
        subBlockWeight = subBlockWeight - x2offset[int(kstart//groupsize)].int()
        mm_result = torch.matmul(subBlockX.cpu(), subBlockWeight.cpu()).float().npu()
        mm_result *= x2scale[int(kstart//groupsize)]
        golden_tensor += mm_result
    return golden_tensor.float() * x1scale

class TestQuantMatmul(TestCase):

    @SupportedDevices(['Ascend910B', 'Ascend950'])
    def test_npu_quant_matmul_a8w8(self):
        torch.manual_seed(0)
        x1 = torch.randint(-5, 5, (8192, 320), dtype=torch.int8)
        x2 = torch.randint(-5, 5, (320, 2560), dtype=torch.int8)
        x1_clone = x1.clone()
        x2_clone = x2.clone()
        scale = torch.randn(1, dtype=torch.float32)
        scale_quant = torch_npu.npu_trans_quant_param(scale.npu(), None)
        supported_output = torch.matmul(x1.to(torch.int32), x2.to(torch.int32)) * scale
        custom_output = torch_npu.npu_quant_matmul(x1_clone.npu(), x2_clone.npu(), scale_quant.npu(), output_dtype=torch.float16)
        self.assertRtolEqual(supported_output.float().cpu().numpy(), custom_output.float().cpu().numpy(), 0.01)

    @SupportedDevices(['Ascend910B'])
    def test_npu_quant_matmul_a4w4(self):
        torch.manual_seed(0)
        x1 = torch.randint(-5, 5, (8192, 320), dtype=torch.int32)
        x2 = torch.randint(-5, 5, (320, 2560), dtype=torch.int32)
        x1_clone = x1.clone().float().npu()
        x2_clone = x2.clone().float().npu()
        scale = torch.randn(1, dtype=torch.float32)
        scale_clone = scale.clone().npu()
        scale_quant = torch_npu.npu_trans_quant_param(scale_clone, None)

        # convert int32 to int4*8
        scale_tmp = scale.clone().npu()
        scale_tmp[0] = 1
        x1_clone = torch_npu.npu_quantize(x1_clone, scale_tmp, None, torch.quint4x2, -1, False)
        x2_clone = torch_npu.npu_quantize(x2_clone, scale_tmp, None, torch.quint4x2, -1, False)

        supported_output = torch.matmul(x1.to(torch.int32), x2.to(torch.int32)) * scale
        custom_output = torch_npu.npu_quant_matmul(x1_clone, x2_clone, scale_quant, output_dtype=torch.float16)
        self.assertRtolEqual(supported_output.float().cpu().numpy(), custom_output.float().cpu().numpy(), 0.01)

    @SupportedDevices(['Ascend910B'])
    def test_npu_quant_matmul_a4w4_pertoken(self):
        torch.manual_seed(0)
        x1 = torch.randint(-5, 5, (8192, 320), dtype=torch.int32)
        x2 = torch.randint(-5, 5, (320, 2560), dtype=torch.int32)
        x1_clone = x1.clone().float().npu()
        x2_clone = x2.clone().float().npu()
        scale = torch.randn(1, dtype=torch.float32)
        pertoken_scale = torch.randn(8192, dtype=torch.float32)
        scale_clone = scale.clone().npu()
        pertoken_scale_clone = pertoken_scale.clone().npu()

        # convert int32 to int4*8
        scale_tmp = scale.clone().npu()
        scale_tmp[0] = 1
        x1_clone = torch_npu.npu_quantize(x1_clone, scale_tmp, None, torch.quint4x2, -1, False)
        x2_clone = torch_npu.npu_quantize(x2_clone, scale_tmp, None, torch.quint4x2, -1, False)

        supported_output = torch.matmul(x1.to(torch.int32), x2.to(torch.int32)) * scale * pertoken_scale.unsqueeze(-1)
        custom_output_bf16 = torch_npu.npu_quant_matmul(x1_clone, x2_clone, scale_clone, pertoken_scale=pertoken_scale_clone, output_dtype=torch.bfloat16)
        custom_output_fp16 = torch_npu.npu_quant_matmul(x1_clone, x2_clone, scale_clone, pertoken_scale=pertoken_scale_clone, output_dtype=torch.float16)
        self.assertRtolEqual(supported_output.float().cpu().numpy(), custom_output_bf16.float().cpu().numpy(), 0.01)
        self.assertRtolEqual(supported_output.float().cpu().numpy(), custom_output_fp16.float().cpu().numpy(), 0.01)

    def gen_inputs_for_npu_quant_matmul_a4w4_pergroup(self, dtype):
        x1 = torch.randint(-5, 5, (256, 2048), dtype=dtype, device="npu")
        x2 = torch.randint(-5, 5, (5120, 2048), dtype=dtype, device="npu")
        x1, x1_scale = torch_npu.npu_dynamic_quant(x1, dst_type=torch.quint4x2)
        x2, x2_scale, x2_offset = quantize_w_per_group_asymmetric(x2.transpose(-1, -2))
        x2_offset = x2_offset.to(torch.float16)
        x2_scale = x2_scale.to(torch.float32)
        x2 = torch_npu.npu_convert_weight_to_int4pack(x2.to(torch.int32).transpose(-1, -2).contiguous()).transpose(-1, -2)
        return x1, x2, x1_scale.reshape(-1, 1), x2_scale, x2_offset

    @unittest.skip("skip test_npu_quant_matmul_a4w4_pergroup")
    def test_npu_quant_matmul_a4w4_pergroup(self):
        torch.manual_seed(0)
        x1, x2, x1_scale, x2_scale, x2_offset = self.gen_inputs_for_npu_quant_matmul_a4w4_pergroup(torch.bfloat16)
        supported_output_bf16 = cpu_quant_matmul_a4w4_pergroup(x1, x2.T, x1_scale, x2_scale, x2_offset)
        custom_output_bf16 = torch_npu.npu_quant_matmul(x1, x2, scale=x2_scale, offset=x2_offset, pertoken_scale=x1_scale, bias=None, output_dtype=torch.bfloat16, group_sizes=[1, 1, 256])
        self.assertRtolEqual(custom_output_bf16.float().cpu().numpy(), supported_output_bf16.float().cpu().numpy(), 0.01)
        x1, x2, x1_scale, x2_scale, x2_offset = self.gen_inputs_for_npu_quant_matmul_a4w4_pergroup(torch.float16)
        supported_output_fp16 = cpu_quant_matmul_a4w4_pergroup(x1, x2.T, x1_scale, x2_scale, x2_offset)
        custom_output_fp16 = torch_npu.npu_quant_matmul(x1, x2, scale=x2_scale, offset=x2_offset, pertoken_scale=x1_scale, bias=None, output_dtype=torch.float16, group_sizes=[1, 1, 256])
        self.assertRtolEqual(custom_output_fp16.float().cpu().numpy(), supported_output_fp16.float().cpu().numpy(), 0.01)

    @SupportedDevices(['Ascend910B'])
    def test_npu_quant_matmul_continuous_x2_tensor(self):
        torch.manual_seed(0)
        x1 = torch.randint(-5, 5, (5, 160), dtype=torch.int32)
        x2 = torch.randint(-5, 5, (80, 160), dtype=torch.int32)
        x1_clone = x1.clone().float().npu()
        x2_clone = x2.clone().float().npu()
        scale = torch.randn(1, dtype=torch.float32)
        scale_clone = scale.clone().npu()
        scale_quant = torch_npu.npu_trans_quant_param(scale_clone, None)

        # convert int32 to int4*8
        scale_tmp = scale.clone().npu()
        scale_tmp[0] = 1
        x1_clone = torch_npu.npu_quantize(x1_clone, scale_tmp, None, torch.quint4x2, -1, False)
        x2_clone = torch_npu.npu_quantize(x2_clone, scale_tmp, None, torch.quint4x2, -1, False)

        supported_output = torch.matmul(x1.to(torch.int32), x2.t().to(torch.int32)) * scale
        custom_output = torch_npu.npu_quant_matmul(x1_clone, x2_clone.t(), scale_quant, output_dtype=torch.float16)
        self.assertRtolEqual(supported_output.float().cpu().numpy(), custom_output.float().cpu().numpy(), 0.01)

    @SupportedDevices(['Ascend910B', 'Ascend950'])
    def test_npu_quant_matmul_bf16(self):
        x1 = torch.randint(-5, 5, (8192, 320), dtype=torch.int8)
        x2 = torch.randint(-5, 5, (320, 2560), dtype=torch.int8)
        x1_clone = x1.clone()
        x2_clone = x2.clone()
        scale = torch.randn(1, dtype=torch.float32)
        supported_output = torch.matmul(x1.to(torch.int32), x2.to(torch.int32)) * scale
        custom_output = torch_npu.npu_quant_matmul(x1_clone.npu(), x2_clone.npu(), scale.npu(), output_dtype=torch.bfloat16)
        self.assertRtolEqual(supported_output.float().cpu().numpy(), custom_output.float().cpu().numpy(), 0.01)

    @SupportedDevices(['Ascend910B', 'Ascend950'])
    def test_npu_quant_matmul_bf16_nz(self):
        x1 = torch.randint(-5, 5, (8192, 320), dtype=torch.int8)
        x2 = torch.randint(-5, 5, (320, 2560), dtype=torch.int8)
        x1_clone = x1.clone()
        x2_clone = x2.clone()
        scale = torch.randn(1, dtype=torch.float32)
        supported_output = torch.matmul(x1.to(torch.int32), x2.to(torch.int32)) * scale
        x2_nz = torch_npu.npu_format_cast(x2_clone.npu().contiguous(), 29)
        custom_output = torch_npu.npu_quant_matmul(x1_clone.npu(), x2_nz.npu(), scale.npu(), output_dtype=torch.bfloat16)
        self.assertRtolEqual(supported_output.float().cpu().numpy(), custom_output.float().cpu().numpy(), 0.01)

    @SupportedDevices(['Ascend910B', 'Ascend950'])
    def test_npu_quant_matmul_fp16_nz(self):
        x1 = torch.randint(-5, 5, (8192, 320), dtype=torch.int8)
        x2 = torch.randint(-5, 5, (320, 2560), dtype=torch.int8)
        x1_clone = x1.clone()
        x2_clone = x2.clone()
        scale = torch.randn(1, dtype=torch.float32)
        supported_output = torch.matmul(x1.to(torch.int32), x2.to(torch.int32)) * scale
        x2_nz = torch_npu.npu_format_cast(x2_clone.npu().contiguous(), 29)
        custom_output = torch_npu.npu_quant_matmul(x1_clone.npu(), x2_nz.npu(), scale.npu(), output_dtype=torch.float16)
        self.assertRtolEqual(supported_output.float().cpu().numpy(), custom_output.float().cpu().numpy(), 0.01)

    @unittest.skip("skip test_npu_quant_matmul_int32")
    def test_npu_quant_matmul_int32(self):
        x1 = torch.randint(-5, 5, (16, 6656), dtype=torch.int8)
        x2 = torch.randint(-5, 5, (6656, 4992), dtype=torch.int8)
        x1_clone = x1.clone()
        x2_clone = x2.clone()
        scale = torch.randn(1, dtype=torch.float32)
        supported_output = torch.matmul(x1.to(torch.int32), x2.to(torch.int32))
        custom_output = torch_npu.npu_quant_matmul(x1_clone.npu(), x2_clone.npu(), scale.npu(), output_dtype=torch.int32)
        self.assertRtolEqual(supported_output.cpu().numpy().astype(np.float32), custom_output.cpu().numpy().astype(np.float32), 0.001)

    @SupportedDevices(['Ascend950'])
    def test_npu_quant_matmul_fp8_pertensor(self):
        x1 = torch.randint(-5, 5, (16, 38), dtype=torch.float8_e4m3fn)
        x2 = torch.randint(-5, 5, (16, 112), dtype=torch.float8_e5m2)
        x1_clone = x1.clone()
        x2_clone = x2.clone()
        scale = torch.randn(1, dtype=torch.float32)
        scale_clone = scale_clone.clone()
        supported_output = torch.matmul(x1.to(torch.float32), x2.to(torch.float32)) * scale
        custom_output = torch_npu.npu_quant_matmul(x1_clone.npu().t(), x2_clone.npu(), scale_clone.npu(), output_dtype=torch.float32)
        self.assertRtolEqual(supported_output.float().cpu().numpy(), custom_output.float().cpu().numpy(), 0.0001)

    @SupportedDevices(['Ascend950'])
    def test_npu_quant_matmul_hif8_perchannel(self):
        x1 = torch.randint(0, 255, (224, 64), dtype=torch.int8)
        x2 = torch.randint(0, 255, (64, 8360), dtype=torch.int8)
        x1_clone = x1.clone()
        x2_clone = x2.clone()
        x1 = torch.from_numpy(trans_np_hifuint8_tensor_to_float32(x1.numpy()))
        x2 = torch.from_numpy(trans_np_hifuint8_tensor_to_float32(x2.numpy()))
        scale = torch.randn(8360, dtype=torch.float32)
        scale_clone = scale_clone.clone()
        supported_output = torch.matmul(x1.to(torch.float32), x2.to(torch.float32)) * scale
        custom_output = torch_npu.npu_quant_matmul(x1_clone.npu(), x2_clone.npu(), scale_clone.npu(), x1_dtype=torch_npu.hifloat8, x2_dtype=torch_npu.hifloat8, output_dtype=torch.bfloat16)
        self.assertRtolEqual(supported_output.float().cpu().numpy(), custom_output.float().cpu().numpy(), 0.001)

    @SupportedDevices(['Ascend950'])
    def test_npu_quant_matmul_int8_pertoken(self):
        x1 = torch.randint(-5, 5, (4183, 1088), dtype=torch.int8)
        x2 = torch.randint(-5, 5, (960, 1088), dtype=torch.int8)
        x1_clone = x1.clone()
        x2_clone = x2.clone()
        scale = torch.randn(1, dtype=torch.float32)
        pertoken_scale = torch.randn(4183, dtype=torch.float32)
        scale_clone = scale_clone.clone()
        pertoken_scale_clone = pertoken_scale.clone()
        supported_output = torch.matmul(x1.to(torch.int32), x2.to(torch.int32)) * scale * pertoken_scale.unsqueeze(-1)
        custom_output = torch_npu.npu_quant_matmul(x1_clone.npu(), x2_clone.npu().t(), scale_clone.npu(), pertoken_scale=pertoken_scale_clone.npu(), output_dtype=torch.bfloat16)
        self.assertRtolEqual(supported_output.float().cpu().numpy(), custom_output.float().cpu().numpy(), 0.001)

    @SupportedDevices(['Ascend950'])
    def test_npu_quant_matmul_fp8_pertoken(self):
        x1 = torch.randint(-5, 5, (8192, 320), dtype=torch.float8_e4m3fn)
        x2 = torch.randint(-5, 5, (320, 2560), dtype=torch.float8_e4m3fn)
        x1_clone = x1.clone()
        x2_clone = x2.clone()
        scale = torch.randn(2560, dtype=torch.float32)
        pertoken_scale = torch.randn(4183, dtype=torch.float32)
        scale_clone = scale_clone.clone()
        pertoken_scale_clone = pertoken_scale.clone()
        supported_output = torch.matmul(x1.to(torch.float32), x2.to(torch.float32)) * scale * pertoken_scale.unsqueeze(-1)
        custom_output = torch_npu.npu_quant_matmul(x1_clone.npu(), x2_clone.npu(), scale_clone.npu(), pertoken_scale=pertoken_scale_clone.npu(), output_dtype=torch.float16)
        self.assertRtolEqual(supported_output.float().cpu().numpy(), custom_output.float().cpu().numpy(), 0.001)

    @SupportedDevices(['Ascend950'])
    def test_npu_quant_matmul_hif8_pertoken(self):
        x1 = torch.randint(0, 255, (8192, 320), dtype=torch.uint8)
        x2 = torch.randint(0, 255, (320, 2560), dtype=torch.uint8)
        x1_clone = x1.clone()
        x2_clone = x2.clone()
        x1 = torch.from_numpy(trans_np_hifuint8_tensor_to_float32(x1.numpy()))
        x2 = torch.from_numpy(trans_np_hifuint8_tensor_to_float32(x2.numpy()))
        scale = torch.randn(2560, dtype=torch.float32)
        pertoken_scale = torch.randn(4183, dtype=torch.float32)
        scale_clone = scale_clone.clone()
        pertoken_scale_clone = pertoken_scale.clone()
        supported_output = torch.matmul(x1.to(torch.float32), x2.to(torch.float32)) * scale * pertoken_scale.unsqueeze(-1)
        custom_output = torch_npu.npu_quant_matmul(x1_clone.npu(), x2_clone.npu(), scale_clone.npu(), pertoken_scale=pertoken_scale_clone.npu(), x1_dtype=torch_npu.hifloat8, x2_dtype=torch_npu.hifloat8, output_dtype=torch.float32)
        self.assertRtolEqual(supported_output.float().cpu().numpy(), custom_output.float().cpu().numpy(), 0.0001)

    @SupportedDevices(['Ascend950'])
    def test_npu_quant_matmul_fp8_doublescale(self):
        x1 = torch.randint(-5, 5, (544, 236), dtype=torch.float8_e5m2)
        x2 = torch.randint(-5, 5, (544, 568), dtype=torch.float8_e5m2)
        x1_clone = x1.clone()
        x2_clone = x2.clone()
        scale = torch.randn(1, dtype=torch.float32)
        pertoken_scale = torch.randn(1, dtype=torch.float32)
        scale_clone = scale_clone.clone()
        pertoken_scale_clone = pertoken_scale.clone()
        double_scale = scale * pertoken_scale
        supported_output = torch.matmul(x1.to(torch.float32), x2.to(torch.float32)) * double_scale
        custom_output = torch_npu.npu_quant_matmul(x1_clone.npu().t(), x2_clone.npu(), scale_clone.npu(), pertoken_scale=pertoken_scale_clone.npu(), output_dtype=torch.float32)
        self.assertRtolEqual(supported_output.float().cpu().numpy(), custom_output.float().cpu().numpy(), 0.0001)

    @SupportedDevices(['Ascend950'])
    def test_npu_quant_matmul_hif8_doublescale(self):
        x1 = torch.randint(0, 255, (30, 32), dtype=torch.uint8)
        x2 = torch.randint(0, 255, (32, 8), dtype=torch.uint8)
        x1_clone = x1.clone()
        x2_clone = x2.clone()
        x1 = torch.from_numpy(trans_np_hifuint8_tensor_to_float32(x1.numpy()))
        x2 = torch.from_numpy(trans_np_hifuint8_tensor_to_float32(x2.numpy()))
        scale = torch.randn(1, dtype=torch.float32)
        pertoken_scale = torch.randn(1, dtype=torch.float32)
        scale_clone = scale_clone.clone()
        pertoken_scale_clone = pertoken_scale.clone()
        double_scale = scale * pertoken_scale
        supported_output = torch.matmul(x1.to(torch.float32), x2.to(torch.float32)) * double_scale
        custom_output = torch_npu.npu_quant_matmul(x1_clone.npu(), x2_clone.npu(), scale_clone.npu(), pertoken_scale=pertoken_scale_clone.npu(), x1_dtype=torch_npu.hifloat8, x2_dtype=torch_npu.hifloat8, output_dtype=torch.bfloat16)
        self.assertRtolEqual(supported_output.float().cpu().numpy(), custom_output.float().cpu().numpy(), 0.001)

    @SupportedDevices(['Ascend950'])
    def test_npu_quant_matmul_mxfp8_odd_scaleK(self):
        x1 = torch.randint(-5, 5, (185, 480), dtype=torch.float8_e4m3fn)
        x2 = torch.randint(-5, 5, (1880, 480), dtype=torch.float8_e4m3fn)
        x1_clone = x1.clone()
        x2_clone = x2.clone()
        scale = torch.randint(-5, 5, (1880, 16), dtype=torch.int8)
        pertoken_scale = torch.randint(-5, 5, (185, 16), dtype=torch.int8)
        scale_clone = scale_clone.clone()
        pertoken_scale_clone = pertoken_scale.clone()
        x1 = x1.numpy()
        x2 = x2.numpy()
        scale = scale.numpy().transpose()
        pertoken_scale = pertoken_scale.numpy()
        scale = scale[:-1, :]
        pertoken_scale = pertoken_scale[:, :-1]
        scale_broadcast = np.repeat(scale, 32, axis=-1)
        pertoken_scale_broadcast = np.repeat(pertoken_scale, 32, axis=-2)
        x1_pad_len = pertoken_scale_broadcast.shape[-1] - x1.shape[-1]
        x2_pad_len = scale_broadcast[-2] - x2.shape[-2]
        x1_dims = len(x1.shape)
        x2_dims = len(x2.shape)
        x1 = np.pad(x1, [(0, 0)] * (x1_dims - 1) + [(0, x1_pad_len)], mode='constant', constant_values=0)
        x2 = np.pad(x2, [(0, 0)] * (x2_dims - 2) + [(0, x2_pad_len)] + [(0, 0)], mode='constant', constant_values=0)
        x1 = x1 * pertoken_scale_broadcast
        x2 = x2 * scale_broadcast
        supported_output = torch.matmul(x1.to(torch.float32), x2.to(torch.float32))
        custom_output = torch_npu.npu_quant_matmul(x1_clone.npu(), x2_clone.npu().t(), scale_clone.npu(), pertoken_scale=pertoken_scale_clone.npu(), scale_dtype=torch_npu.float8_e8m0fnu, pertoken_scale_dtype=torch_npu.float8_e8m0fnu, output_dtype=torch.float16)
        self.assertRtolEqual(supported_output.float().cpu().numpy(), custom_output.float().cpu().numpy(), 0.001)

    @SupportedDevices(['Ascend950'])
    def test_npu_quant_matmul_mxfp8_even_scaleK(self):
        x1 = torch.randint(-5, 5, (112, 944), dtype=torch.float8_e4m3fn)
        x2 = torch.randint(-5, 5, (184, 944), dtype=torch.float8_e4m3fn)
        x1_clone = x1.clone()
        x2_clone = x2.clone()
        scale = torch.randint(-5, 5, (184, 30), dtype=torch.int8)
        pertoken_scale = torch.randint(-5, 5, (112, 30), dtype=torch.int8)
        scale_clone = scale_clone.clone()
        pertoken_scale_clone = pertoken_scale.clone()
        x1 = x1.numpy()
        x2 = x2.numpy()
        scale = scale.numpy().transpose()
        pertoken_scale = pertoken_scale.numpy()
        scale = scale[:-1, :]
        pertoken_scale = pertoken_scale[:, :-1]
        scale_broadcast = np.repeat(scale, 32, axis=-1)
        pertoken_scale_broadcast = np.repeat(pertoken_scale, 32, axis=-2)
        x1_pad_len = pertoken_scale_broadcast.shape[-1] - x1.shape[-1]
        x2_pad_len = scale_broadcast[-2] - x2.shape[-2]
        x1_dims = len(x1.shape)
        x2_dims = len(x2.shape)
        x1 = np.pad(x1, [(0, 0)] * (x1_dims - 1) + [(0, x1_pad_len)], mode='constant', constant_values=0)
        x2 = np.pad(x2, [(0, 0)] * (x2_dims - 2) + [(0, x2_pad_len)] + [(0, 0)], mode='constant', constant_values=0)
        x1 = x1 * pertoken_scale_broadcast
        x2 = x2 * scale_broadcast
        supported_output = torch.matmul(x1.to(torch.float32), x2.to(torch.float32))
        custom_output = torch_npu.npu_quant_matmul(x1_clone.npu(), x2_clone.npu().t(), scale_clone.npu(), pertoken_scale=pertoken_scale_clone.npu(), scale_dtype=torch_npu.float8_e8m0fnu, pertoken_scale_dtype=torch_npu.float8_e8m0fnu, output_dtype=torch.bfloat16)
        self.assertRtolEqual(supported_output.float().cpu().numpy(), custom_output.float().cpu().numpy(), 0.001)

    @SupportedDevices(['Ascend950'])
    def test_npu_quant_matmul_mxfp8_with_batch(self):
        x1 = torch.randint(-5, 5, (1, 112, 944), dtype=torch.float8_e4m3fn)
        x2 = torch.randint(-5, 5, (184, 944), dtype=torch.float8_e4m3fn)
        x1_clone = x1.clone()
        x2_clone = x2.clone()
        scale = torch.randint(-5, 5, (184, 30), dtype=torch.int8)
        pertoken_scale = torch.randint(-5, 5, (112, 30), dtype=torch.int8)
        scale_clone = scale_clone.clone()
        pertoken_scale_clone = pertoken_scale.clone()
        x1 = x1.numpy().reshape(112, 944)
        x2 = x2.numpy()
        scale = scale.numpy().transpose()
        pertoken_scale = pertoken_scale.numpy()
        scale = scale[:-1, :]
        pertoken_scale = pertoken_scale[:, :-1]
        scale_broadcast = np.repeat(scale, 32, axis=-1)
        pertoken_scale_broadcast = np.repeat(pertoken_scale, 32, axis=-2)
        x1_pad_len = pertoken_scale_broadcast.shape[-1] - x1.shape[-1]
        x2_pad_len = scale_broadcast[-2] - x2.shape[-2]
        x1_dims = len(x1.shape)
        x2_dims = len(x2.shape)
        x1 = np.pad(x1, [(0, 0)] * (x1_dims - 1) + [(0, x1_pad_len)], mode='constant', constant_values=0)
        x2 = np.pad(x2, [(0, 0)] * (x2_dims - 2) + [(0, x2_pad_len)] + [(0, 0)], mode='constant', constant_values=0)
        x1 = x1 * pertoken_scale_broadcast
        x2 = x2 * scale_broadcast
        supported_output = torch.matmul(x1.to(torch.float32), x2.to(torch.float32))
        custom_output = torch_npu.npu_quant_matmul(x1_clone.npu(), x2_clone.npu().t(), scale_clone.npu(), pertoken_scale=pertoken_scale_clone.npu(), scale_dtype=torch_npu.float8_e8m0fnu, pertoken_scale_dtype=torch_npu.float8_e8m0fnu, output_dtype=torch.bfloat16)
        self.assertRtolEqual(supported_output.float().cpu().numpy(), custom_output.float().cpu().numpy(), 0.001)

    @SupportedDevices(['Ascend950'])
    def test_npu_quant_matmul_mxfp4(self):
        x1 = torch.randint(-5, 5, (112, 944), dtype=torch.int8)
        x2 = torch.randint(-5, 5, (184, 944), dtype=torch.int8)
        x1_clone = x1.clone()
        x2_clone = x2.clone()
        scale = torch.randint(-5, 5, (184, 30), dtype=torch.int8)
        pertoken_scale = torch.randint(-5, 5, (112, 30), dtype=torch.int8)
        scale_clone = scale_clone.clone()
        pertoken_scale_clone = pertoken_scale.clone()
        x1 = x1.numpy()
        x2 = x2.numpy()
        scale = scale.numpy().transpose()
        pertoken_scale = pertoken_scale.numpy()
        scale = scale[:-1, :]
        pertoken_scale = pertoken_scale[:, :-1]
        scale_broadcast = np.repeat(scale, 32, axis=-1)
        pertoken_scale_broadcast = np.repeat(pertoken_scale, 32, axis=-2)
        x1_pad_len = pertoken_scale_broadcast.shape[-1] - x1.shape[-1]
        x2_pad_len = scale_broadcast[-2] - x2.shape[-2]
        x1_dims = len(x1.shape)
        x2_dims = len(x2.shape)
        x1 = np.pad(x1, [(0, 0)] * (x1_dims - 1) + [(0, x1_pad_len)], mode='constant', constant_values=0)
        x2 = np.pad(x2, [(0, 0)] * (x2_dims - 2) + [(0, x2_pad_len)] + [(0, 0)], mode='constant', constant_values=0)
        x1 = x1 * pertoken_scale_broadcast
        x2 = x2 * scale_broadcast
        supported_output = torch.matmul(x1.to(torch.float32), x2.to(torch.float32))
        custom_output = torch_npu.npu_quant_matmul(x1_clone.npu(), x2_clone.npu().t(), scale_clone.npu(), pertoken_scale=pertoken_scale_clone.npu(), x1_dtype=torch_npu.float4_e2m1fn_x2, x2_dtype=torch_npu.float4_e2m1fn_x2, scale_dtype=torch_npu.float8_e8m0fnu, pertoken_scale_dtype=torch_npu.float8_e8m0fnu, output_dtype=torch.bfloat16)
        self.assertRtolEqual(supported_output.float().cpu().numpy(), custom_output.float().cpu().numpy(), 0.001)

    @SupportedDevices(['Ascend950'])
    def test_npu_quant_matmul_mxfp4_x1trans(self):
        x1 = torch.randint(-5, 5, (944, 112), dtype=torch.int8)
        x2 = torch.randint(-5, 5, (944, 184), dtype=torch.int8)
        x1_clone = x1.clone()
        x2_clone = x2.clone()
        pertoken_scale = torch.randint(-5, 5, (30, 112), dtype=torch.int8)
        scale = torch.randint(-5, 5, (30, 184), dtype=torch.int8)
        scale_clone = scale_clone.clone()
        pertoken_scale_clone = pertoken_scale.clone()
        x1 = x1.numpy()
        x2 = x2.numpy()
        scale = scale.numpy()
        pertoken_scale = pertoken_scale.numpy().transpose()
        scale = scale[:-1, :]
        pertoken_scale = pertoken_scale[:, :-1]
        scale_broadcast = np.repeat(scale, 32, axis=-1)
        pertoken_scale_broadcast = np.repeat(pertoken_scale, 32, axis=-2)
        x1_pad_len = pertoken_scale_broadcast.shape[-1] - x1.shape[-1]
        x2_pad_len = scale_broadcast[-2] - x2.shape[-2]
        x1_dims = len(x1.shape)
        x2_dims = len(x2.shape)
        x1 = np.pad(x1, [(0, 0)] * (x1_dims - 1) + [(0, x1_pad_len)], mode='constant', constant_values=0)
        x2 = np.pad(x2, [(0, 0)] * (x2_dims - 2) + [(0, x2_pad_len)] + [(0, 0)], mode='constant', constant_values=0)
        x1 = x1 * pertoken_scale_broadcast
        x2 = x2 * scale_broadcast
        supported_output = torch.matmul(x1.to(torch.float32), x2.to(torch.float32))
        custom_output = torch_npu.npu_quant_matmul(x1_clone.npu().t(), x2_clone.npu(), scale_clone.npu(), pertoken_scale=pertoken_scale_clone.npu(), x1_dtype=torch_npu.float4_e2m1fn_x2, x2_dtype=torch_npu.float4_e2m1fn_x2, scale_dtype=torch_npu.float8_e8m0fnu, pertoken_scale_dtype=torch_npu.float8_e8m0fnu, output_dtype=torch.bfloat16)
        self.assertRtolEqual(supported_output.float().cpu().numpy(), custom_output.float().cpu().numpy(), 0.001)

    @SupportedDevices(['Ascend950'])
    def test_npu_quant_matmul_mxfp4_x1trans_x2trans(self):
        x1 = torch.randint(-5, 5, (944, 112), dtype=torch.int8)
        x2 = torch.randint(-5, 5, (184, 944), dtype=torch.int8)
        x1_clone = x1.clone()
        x2_clone = x2.clone()
        pertoken_scale = torch.randint(-5, 5, (30, 112), dtype=torch.int8)
        scale = torch.randint(-5, 5, (184, 30), dtype=torch.int8)
        scale_clone = scale_clone.clone()
        pertoken_scale_clone = pertoken_scale.clone()
        x1 = x1.numpy()
        x2 = x2.numpy()
        scale = scale.numpy().transpose()
        pertoken_scale = pertoken_scale.numpy().transpose()
        scale = scale[:-1, :]
        pertoken_scale = pertoken_scale[:, :-1]
        scale_broadcast = np.repeat(scale, 32, axis=-1)
        pertoken_scale_broadcast = np.repeat(pertoken_scale, 32, axis=-2)
        x1_pad_len = pertoken_scale_broadcast.shape[-1] - x1.shape[-1]
        x2_pad_len = scale_broadcast[-2] - x2.shape[-2]
        x1_dims = len(x1.shape)
        x2_dims = len(x2.shape)
        x1 = np.pad(x1, [(0, 0)] * (x1_dims - 1) + [(0, x1_pad_len)], mode='constant', constant_values=0)
        x2 = np.pad(x2, [(0, 0)] * (x2_dims - 2) + [(0, x2_pad_len)] + [(0, 0)], mode='constant', constant_values=0)
        x1 = x1 * pertoken_scale_broadcast
        x2 = x2 * scale_broadcast
        supported_output = torch.matmul(x1.to(torch.float32), x2.to(torch.float32))
        custom_output = torch_npu.npu_quant_matmul(x1_clone.npu().t(), x2_clone.npu().t(), scale_clone.npu(), pertoken_scale=pertoken_scale_clone.npu(), x1_dtype=torch_npu.float4_e2m1fn_x2, x2_dtype=torch_npu.float4_e2m1fn_x2, scale_dtype=torch_npu.float8_e8m0fnu, pertoken_scale_dtype=torch_npu.float8_e8m0fnu, output_dtype=torch.bfloat16)
        self.assertRtolEqual(supported_output.float().cpu().numpy(), custom_output.float().cpu().numpy(), 0.001)

    @SupportedDevices(['Ascend950'])
    def test_npu_quant_matmul_mxfp4_notrans(self):
        x1 = torch.randint(-5, 5, (112, 944), dtype=torch.int8)
        x2 = torch.randint(-5, 5, (944, 184), dtype=torch.int8)
        x1_clone = x1.clone()
        x2_clone = x2.clone()
        pertoken_scale = torch.randint(-5, 5, (112, 30), dtype=torch.int8)
        scale = torch.randint(-5, 5, (30, 184), dtype=torch.int8)
        scale_clone = scale_clone.clone()
        pertoken_scale_clone = pertoken_scale.clone()
        x1 = x1.numpy()
        x2 = x2.numpy()
        scale = scale.numpy()
        pertoken_scale = pertoken_scale.numpy()
        scale = scale[:-1, :]
        pertoken_scale = pertoken_scale[:, :-1]
        scale_broadcast = np.repeat(scale, 32, axis=-1)
        pertoken_scale_broadcast = np.repeat(pertoken_scale, 32, axis=-2)
        x1_pad_len = pertoken_scale_broadcast.shape[-1] - x1.shape[-1]
        x2_pad_len = scale_broadcast[-2] - x2.shape[-2]
        x1_dims = len(x1.shape)
        x2_dims = len(x2.shape)
        x1 = np.pad(x1, [(0, 0)] * (x1_dims - 1) + [(0, x1_pad_len)], mode='constant', constant_values=0)
        x2 = np.pad(x2, [(0, 0)] * (x2_dims - 2) + [(0, x2_pad_len)] + [(0, 0)], mode='constant', constant_values=0)
        x1 = x1 * pertoken_scale_broadcast
        x2 = x2 * scale_broadcast
        supported_output = torch.matmul(x1.to(torch.float32), x2.to(torch.float32))
        custom_output = torch_npu.npu_quant_matmul(x1_clone.npu(), x2_clone.npu(), scale_clone.npu(), pertoken_scale=pertoken_scale_clone.npu(), x1_dtype=torch_npu.float4_e2m1fn_x2, x2_dtype=torch_npu.float4_e2m1fn_x2, scale_dtype=torch_npu.float8_e8m0fnu, pertoken_scale_dtype=torch_npu.float8_e8m0fnu, output_dtype=torch.bfloat16)
        self.assertRtolEqual(supported_output.float().cpu().numpy(), custom_output.float().cpu().numpy(), 0.001)

    @unittest.skip("skip test_npu_quant_matmul_mxfp8_scale_with_batch")
    def test_npu_quant_matmul_mxfp8_scale_with_batch(self):
        # fp8 MX scale带batch前缀: ps(B,M,ceilK,2), sc(B,ceilK,N,2)
        B, M, N, K = 2, 64, 128, 256
        ceilK = (K + 63) // 64
        x1 = torch.randint(-5, 5, (B, M, K)).to(torch.float8_e4m3fn)
        x2 = torch.randint(-5, 5, (B, K, N)).to(torch.float8_e4m3fn)
        pertoken_scale = torch.randint(125, 131, (B, M, ceilK, 2), dtype=torch.uint8)
        scale = torch.randint(125, 131, (B, ceilK, N, 2), dtype=torch.uint8)
        # golden: e8m0→f32, reshape→broadcast×32, matmul
        def e8m0_f32(t):
            e = t.float()
            return torch.where(t == 0, torch.zeros_like(e), torch.pow(2.0, e - 127.0))
        ps = e8m0_f32(pertoken_scale).reshape(B, M, ceilK * 2)
        sc = e8m0_f32(scale).transpose(-1, -2).reshape(B, ceilK * 2, N)
        supported_output = torch.matmul(
            x1.float() * ps.repeat_interleave(32, dim=-1)[..., :K],
            x2.float() * sc.repeat_interleave(32, dim=-2)[..., :K, :])
        custom_output = torch_npu.npu_quant_matmul(
            x1.npu(), x2.npu(), scale.npu(), pertoken_scale=pertoken_scale.npu(),
            scale_dtype=torch_npu.float8_e8m0fnu, pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
            output_dtype=torch.float16, group_sizes=[1, 1, 32])
        self.assertRtolEqual(supported_output.float().numpy(), custom_output.float().cpu().numpy(), 0.001)

    @SupportedDevices(['Ascend950'])
    def test_npu_quant_matmul_hif8_perblock(self):
        x1 = torch.randint(0, 255, (8192, 320), dtype=torch.uint8)
        x2 = torch.randint(0, 255, (320, 2560), dtype=torch.uint8)
        x1_clone = x1.clone()
        x2_clone = x2.clone()
        x1 = torch.from_numpy(trans_np_hifuint8_tensor_to_float32(x1.numpy()))
        x2 = torch.from_numpy(trans_np_hifuint8_tensor_to_float32(x2.numpy()))
        scale = torch.randint(-5, 5, (3, 20), dtype=torch.float32)
        pertoken_scale = torch.randint(-5, 5, (64, 3), dtype=torch.float32)
        scale_clone = scale_clone.clone()
        pertoken_scale_clone = pertoken_scale.clone()
        double_scale = scale * pertoken_scale
        supported_output = torch.matmul(x1.to(torch.float32), x2.to(torch.float32)) * double_scale
        custom_output = torch_npu.npu_quant_matmul(x1_clone.npu(), x2_clone.npu(), scale_clone.npu(), pertoken_scale=pertoken_scale_clone.npu(), x1_dtype=torch_npu.hifloat8, x2_dtype=torch_npu.hifloat8, output_dtype=torch.bfloat16)
        self.assertRtolEqual(supported_output.float().cpu().numpy(), custom_output.float().cpu().numpy(), 0.001)

    @SupportedDevices(['Ascend950'])
    def test_npu_quant_matmul_fp8_pertile(self):
        x1 = torch.randint(-5, 5, (8192, 320), dtype=torch.float8_e5m2)
        x2 = torch.randint(-5, 5, (320, 2560), dtype=torch.float8_e5m2)
        x1_clone = x1.clone()
        x2_clone = x2.clone()
        scale = torch.randint(-5, 5, (3, 20), dtype=torch.float32)
        pertoken_scale = torch.randint(-5, 5, (8192, 3), dtype=torch.float32)
        scale_clone = scale_clone.clone()
        pertoken_scale_clone = pertoken_scale.clone()
        double_scale = scale * pertoken_scale
        supported_output = torch.matmul(x1.to(torch.float32), x2.to(torch.float32)) * double_scale
        custom_output = torch_npu.npu_quant_matmul(x1_clone.npu().t(), x2_clone.npu(), scale_clone.npu(), pertoken_scale=pertoken_scale_clone.npu(), output_dtype=torch.float32)
        self.assertRtolEqual(supported_output.float().cpu().numpy(), custom_output.float().cpu().numpy(), 0.0001)

    @SupportedDevices(['Ascend950'])
    def test_npu_quant_matmul_fp8_pertile_invaild_trans(self):
        x1 = torch.randint(-5, 5, (10, 256), dtype=torch.float8_e5m2)
        x2 = torch.randint(-5, 5, (512, 256), dtype=torch.float8_e5m2)
        scale = torch.randint(-5, 5, (4, 2), dtype=torch.float32)
        pertoken_scale = torch.randint(-5, 5, (10, 2), dtype=torch.float32)
        try:
            custom_output = torch_npu.npu_quant_matmul(x1.npu(), x2.npu().t(), scale.npu(), pertoken_scale=pertoken_scale.npu(), output_dtype=torch.float32)
        except RuntimeError as e:
            self.assertTrue("transpose are not same, please check input" in str(e))

    @SupportedDevices(['Ascend950'])
    def test_npu_quant_matmul_block_scale_rejects_singleton_transpose_mismatch(self):
        m, k, n = 256, 128, 512
        x1 = torch.ones((k, m)).to(torch.float8_e4m3fn).npu().t()
        x2 = torch.ones((k, n)).to(torch.float8_e4m3fn).npu()
        scale = torch.ones((1, n // 128), dtype=torch.float32).npu()
        self.assertEqual(x1.stride(), (1, m))
        for group_m in (1, 128):
            with self.subTest(group_m=group_m):
                pertoken = torch.ones((m // group_m, 1), dtype=torch.float32).npu()
                self.assertEqual(pertoken.stride(), (1, 1))
                with self.assertRaisesRegex(RuntimeError, "Input x1 tensor and pertoken_scale tensor's transpose"):
                    torch_npu.npu_quant_matmul(
                        x1, x2, scale, pertoken_scale=pertoken, output_dtype=torch.float32,
                        group_sizes=[group_m, 128, 128])

    # pylint:disable = huawei-too-many-arguments
    def a8w4_quant_golden(self, x, weight, scale, perTokenScale, groupList, bias, output_dtype):
        m, k = x.shape
        k, n = weight.shape
        x = x.numpy()
        weight = weight.cpu().numpy()
        scale = scale.numpy()
        perTokenScale = perTokenScale.numpy()
        bias = bias.numpy()
        bias = bias.reshape(1, -1)
        weight_int8 = weight.astype(np.int8)
        x = np.concatenate([x.reshape(m, 1, k) // 16, (x.reshape(m, 1, k) & 0x0F) - 8], axis=1).reshape(m * 2, k)

        groupNum = 1
        quantGroupNum = scale.shape[0]
        index = np.cumsum(groupList)
        xSplit = np.split(x, index * 2, axis=0)
        xSplit[0] = x
        perTokenScaleSplit = np.split(perTokenScale, index, axis=0)
        weightGroup = weight_int8.reshape(groupNum, quantGroupNum, k // quantGroupNum, n).astype(np.int32)
        mmOuts = []
        atomic = np.float16
        mmi = []
        for i in range(groupNum):
            xi = xSplit[i].reshape(-1, quantGroupNum, k // quantGroupNum).astype(np.int32)
            mmi = np.zeros([xi.shape[0], n], dtype=atomic)
            for j in range(quantGroupNum):
                mm = np.matmul(xi[:, j, :], weightGroup[i, j, ...])
                mm = mm.astype(np.float32) * scale[j, :].reshape(1, -1)
                mmi = (mmi.astype(atomic) + mm.astype(atomic)).astype(atomic)

            mmi = mmi.reshape(-1, 2, n).astype(np.float32)
            mmi = mmi[:, 0, :] * 16 + mmi[:, 1, :] + bias[i].reshape(1, n)
            mmi = mmi * perTokenScale
            mmOuts.append(mmi)
        golden = np.concatenate(mmOuts, axis=0)
        golden_tensor = torch.from_numpy(mmi)

        return golden_tensor.to(output_dtype)

    def get_eb(self, golden: torch.Tensor, actual: torch.Tensor):
        golden = golden.to(torch.float32)
        golden_nmax = torch.clamp(torch.abs(golden), min=1)
        actual_error = actual.to(torch.float32) - golden
        EB = torch.mean(actual_error / golden_nmax)
        if golden.dtype == torch.float16:
            result = EB <= 2 ** (-10)
        else:
            result = EB <= 2 ** (-7)
        return result

    def ref_compare(self, golden: torch.Tensor, actual: torch.Tensor, thresh: float):
        golden = golden.to(torch.float32)
        golden_nmax = torch.clamp(torch.abs(golden), min=1)
        abs_error = torch.abs(actual.to(torch.float32) - golden)
        result = (abs_error <= thresh * golden_nmax).all()
        return result

    def golden_compare(self, out_tensor, golden_out_tensor, ksize):
        eb = self.get_eb(golden_out_tensor, out_tensor)
        if out_tensor.dtype == torch.float16:
            cmp = self.ref_compare(golden_out_tensor, out_tensor, 2 ** -8 if ksize < 2048 else 2**-7)
        else:
            cmp = self.ref_compare(golden_out_tensor, out_tensor, 2 ** -7 if ksize < 2048 else 2**-6)
        return eb and cmp

    def trans_np_hifuint8_tensor_to_float32(self, in_tensor):
        for i in range(in_tensor.shape[0]):
            for j in range(in_tensor.shape[1]):
                if in_tensor[i][j] == 0 or in_tensor[i][j] == 128:
                    in_tensor[i][j] = float(0)
                elif in_tensor[i][j] == 239:
                    in_tensor[i][j] = -32768
                elif in_tensor[i][j] == 111:
                    in_tensor[i][j] = 32768
                else:
                    if in_tensor[i][j] >= 128:
                        sign = -1.0
                    else:
                        sign = 1.0
                    dot_4_bits = in_tensor[i][j] & 120
                    dot_4_value = dot_4_bits >> 3
                    if dot_4_value >= 12:
                        exponent = in_tensor[i][j] & 30
                        exponent_int = exponent >> 1
                        if exponent_int >= 8:
                            exponent_value = -exponent_int
                        else:
                            exponent_value = exponent_int + 8
                        fra_int = in_tensor[i][j] & 1
                        m_value = 1.0 + fra_int * 0.5
                    elif dot_4_value >= 8:
                        exponent = in_tensor[i][j] & 28
                        exponent_int = exponent >> 2
                        if exponent_int >= 4:
                            exponent_value = -exponent_int
                        else:
                            exponent_value = exponent_int + 4
                        fra_int = in_tensor[i][j] & 3
                        m_value = 1.0 + fra_int * 0.25
                    elif dot_4_value >= 4:
                        exponent = in_tensor[i][j] & 24
                        exponent_int = exponent >> 3
                        if exponent_int >= 2:
                            exponent_value = -exponent_int
                        else:
                            exponent_value = exponent_int + 2
                        fra_int = in_tensor[i][j] & 7
                        m_value = 1.0 + fra_int * 0.125
                    elif dot_4_value >= 2:
                        exponent = in_tensor[i][j] & 8
                        exponent_sign = exponent >> 3
                        if exponent_sign >= 1:
                            exponent_value = -1
                        else:
                            exponent_value = 1
                        fra_int = in_tensor[i][j] & 7
                        m_value = 1.0 + fra_int * 0.125
                    elif dot_4_value == 1:
                        exponent_value = 0
                        fra_int = in_tensor[i][j] & 7
                        m_value = 1.0 + fra_int * 0.125
                    elif dot_4_value == 0:
                        m_value = 1
                        exponent_value = (in_tensor[i][j] & 7) - 23
                    else:
                        print("error, dot error")
                        m_value = 0.0
                        exponent_value = 0.0
                    in_tensor[i][j] = sign + pow(2.0, exponent_value) * m_value
        return in_tensor.astype(np.float32)

    @SupportedDevices(['Ascend910B'])
    def test_npu_quant_matmul_A8W4_float16(self):
        M = 1
        K = 8192
        N = 128 * 8
        group_size = 256

        x1 = torch.randint(-128, 128, [M, K], dtype=torch.int8)
        x2 = torch.randint(1, 8, (K, N), dtype=torch.int32)
        y_offset = torch.randn([N, ], dtype=torch.float32)
        x1_scale = torch.randn([M, 1], dtype=torch.float32) * 0.01
        x2_scale = torch.randn([K // group_size, N], dtype=torch.float32).uniform_(0, 1)
        group_size_list = [0, 0, group_size]

        x1_npu = x1.npu()
        x2_npu = torch_npu.npu_convert_weight_to_int4pack(x2.npu())
        y_offset_npu = y_offset.npu()
        x1_scale_npu = x1_scale.npu()
        x2_scale_tmp = torch_npu.npu_trans_quant_param(x2_scale.npu().reshape([K // group_size * N, ]))
        x2_scale_npu = x2_scale_tmp.reshape([K // group_size, N])

        npu_out = torch_npu.npu_quant_matmul(x1_npu, x2_npu, scale=x2_scale_npu,
                                             offset=y_offset_npu, pertoken_scale=x1_scale_npu,
                                             bias=None, output_dtype=torch.float16, group_sizes=group_size_list)
        cpu_out = self.a8w4_quant_golden(x=x1, weight=x2, scale=x2_scale, perTokenScale=x1_scale,
                                         groupList=group_size_list, bias=y_offset, output_dtype=torch.float16)

        self.assertTrue(self.golden_compare(npu_out.cpu(), cpu_out, K))

    @SupportedDevices(['Ascend910B'])
    def test_npu_quant_matmul_A8W4_bfloat16(self):
        M = 1
        K = 8192
        N = 128 * 8
        group_size = 256

        x1 = torch.randint(-128, 128, [M, K], dtype=torch.int8)
        x2 = torch.randint(1, 8, (K, N), dtype=torch.int32)
        y_offset = torch.randn([N, ], dtype=torch.float32)
        x1_scale = torch.randn([M, 1], dtype=torch.float32) * 0.01
        x2_scale = torch.randn([K // group_size, N], dtype=torch.float32).uniform_(0, 1)
        group_size_list = [0, 0, group_size]

        x1_npu = x1.npu()
        x2_npu = torch_npu.npu_convert_weight_to_int4pack(x2.npu())
        y_offset_npu = y_offset.npu()
        x1_scale_npu = x1_scale.npu()
        x2_scale_tmp = torch_npu.npu_trans_quant_param(x2_scale.npu().reshape([K // group_size * N, ]))
        x2_scale_npu = x2_scale_tmp.reshape([K // group_size, N])

        npu_out = torch_npu.npu_quant_matmul(x1_npu, x2_npu, scale=x2_scale_npu,
                                             offset=y_offset_npu, pertoken_scale=x1_scale_npu,
                                             bias=None, output_dtype=torch.bfloat16, group_sizes=group_size_list)
        cpu_out = self.a8w4_quant_golden(x=x1, weight=x2, scale=x2_scale, perTokenScale=x1_scale,
                                         groupList=group_size_list, bias=y_offset, output_dtype=torch.bfloat16)

        self.assertTrue(self.golden_compare(npu_out.cpu(), cpu_out, K))

    @SupportedDevices(['Ascend950'])
    def test_npu_quant_matmul_a8w4_float_tcg_nz_uint8(self):
        # A8W4-float T-CG NZ: x1=fp8, x2=uint8 载体打包 2 个 fp4(NZ 布局), x2Scale=fp16, yScale=u64
        fp4_table = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                              -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)
        m, k, n, gs = 16, 64, 64, 32
        rng = np.random.default_rng(42)
        x1_np = rng.uniform(-1.0, 1.0, size=(m, k)).astype(np.float32)
        weight_np = rng.integers(0, 256, size=(k, n // 2), dtype=np.uint8)
        scale_np = rng.choice(np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float32),
                              size=(k // gs, n)).astype(np.float16)
        yscale_np = rng.choice(np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float32), size=(1, n))

        # golden: fp4 解码 -> fp16 反量化(对齐 kernel CastWeightF4ToF16) -> 舍入 fp8 -> matmul -> yScale
        w_dec = np.zeros((k, n), dtype=np.float32)
        w_dec[:, 0::2] = fp4_table[weight_np & 0x0F]
        w_dec[:, 1::2] = fp4_table[(weight_np >> 4) & 0x0F]
        scale_br = np.repeat(scale_np.astype(np.float32), gs, axis=0)
        w_deq = (w_dec.astype(np.float16) * scale_br.astype(np.float16)).astype(np.float32)
        x1_fp8 = torch.from_numpy(x1_np).to(torch.float8_e4m3fn)
        w_deq_fp8 = torch.from_numpy(w_deq).to(torch.float8_e4m3fn).float().numpy()
        golden = (np.matmul(x1_fp8.float().numpy(), w_deq_fp8) * yscale_np).astype(np.float16)

        # NZ weight 由 preprocess 产出(替代 format_cast), uint8 {K, N/2} 直接作 x2
        out_weight, out_scale, _, _ = torch_npu.npu_weight_quant_preprocess(
            torch.from_numpy(weight_np).npu(), torch.from_numpy(scale_np).npu(),
            x_dtype=torch.float8_e4m3fn, weight_dtype=torch_npu.float4_e2m1fn_x2,
            weight_scale_dtype=torch.float16, x_scale_dtype=None, k_group_size=gs)
        yscale_u64 = torch.from_numpy(
            (yscale_np.view(np.uint32).astype(np.uint64)
             | (np.uint64(1) << np.uint64(46))).view(np.int64)).npu()
        custom_output = torch_npu.npu_quant_matmul(
            x1_fp8.npu(), out_weight, out_scale,
            x2_dtype=torch_npu.float4_e2m1fn_x2, y_scale=yscale_u64,
            group_sizes=[0, 0, gs], output_dtype=torch.float16)
        self.assertRtolEqual(golden, custom_output.cpu().numpy(), 0.001)

    @SupportedDevices(['Ascend950'])
    def test_npu_quant_matmul_a8w4_float_tcg_nd_uint8(self):
        # A8W4-float T-CG ND: x1=fp8, x2=uint8 载体(K 维打包), x2Scale=fp16, yScale=u64
        # 调用约定: preprocess 直拷出的 {K/2, N} 转置视图直传(aclnn ND 入口自翻连续并置
        # transposeX2=true, 恰满足 TCG 强制); {N,K/2} 连续形态 V5 拒收
        fp4_table = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                              -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)
        m, k, n, gs = 16, 64, 64, 32
        rng = np.random.default_rng(42)
        x1_np = rng.uniform(-1.0, 1.0, size=(m, k)).astype(np.float32)
        w_packed = rng.integers(0, 256, size=(n, k // 2), dtype=np.uint8)  # 物理 (N, K/2) 连续
        scale_np = rng.choice(np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float32),
                              size=(k // gs, n)).astype(np.float16)  # 逻辑 {G,N}
        yscale_np = rng.choice(np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float32), size=(1, n))

        # golden: fp4 解码(低 nibble=偶数 k) -> fp16 反量化 -> 舍入 fp8 -> matmul -> yScale
        w_dec = np.zeros((k, n), dtype=np.float32)
        w_dec[0::2, :] = fp4_table[w_packed & 0x0F].T
        w_dec[1::2, :] = fp4_table[(w_packed >> 4) & 0x0F].T
        scale_br = np.repeat(scale_np.astype(np.float32), gs, axis=0)
        w_deq = (w_dec.astype(np.float16) * scale_br.astype(np.float16)).astype(np.float32)
        x1_fp8 = torch.from_numpy(x1_np).to(torch.float8_e4m3fn)
        w_deq_fp8 = torch.from_numpy(w_deq).to(torch.float8_e4m3fn).float().numpy()
        golden = (np.matmul(x1_fp8.float().numpy(), w_deq_fp8) * yscale_np).astype(np.float16)

        # ND weight 由 preprocess 转置直拷产出: uint8 视图 {K/2, N} stride [1, K/2]
        scale_phys = np.ascontiguousarray(scale_np.T)  # 物理 (N, G) 连续
        out_weight, out_scale, _, _ = torch_npu.npu_weight_quant_preprocess(
            torch.from_numpy(w_packed).npu().transpose(0, 1),
            torch.from_numpy(scale_phys).npu().transpose(0, 1),
            x_dtype=torch.float8_e4m3fn, weight_dtype=torch_npu.float4_e2m1fn_x2,
            weight_scale_dtype=torch.float16, x_scale_dtype=None, k_group_size=gs)
        yscale_u64 = torch.from_numpy(
            (yscale_np.view(np.uint32).astype(np.uint64)
             | (np.uint64(1) << np.uint64(46))).view(np.int64)).npu()
        # 直传 {K/2,N} 转置视图(唯一约定形态)
        custom_output = torch_npu.npu_quant_matmul(
            x1_fp8.npu(), out_weight, out_scale.transpose(0, 1),
            x2_dtype=torch_npu.float4_e2m1fn_x2, y_scale=yscale_u64,
            group_sizes=[0, 0, gs], output_dtype=torch.float16)
        self.assertRtolEqual(golden, custom_output.cpu().numpy(), 0.001)

        # N=1 退化: scale {G,1} 转置视图直传(stride {1,G}, aclnn 规范化处理);
        # torch 连续性判定对 size-1 维放水, 用 as_strided 保证 stride 真实
        m1, k1, n1, gs1 = 1, 64, 1, 32
        g1 = k1 // gs1
        rng1 = np.random.default_rng(7)
        x1_np1 = rng1.uniform(-1.0, 1.0, size=(m1, k1)).astype(np.float32)
        w_packed1 = rng1.integers(0, 256, size=(n1, k1 // 2), dtype=np.uint8)
        scale_np1 = rng1.choice(np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float32),
                                size=(g1, n1)).astype(np.float16)
        yscale_np1 = rng1.choice(np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float32), size=(1, n1))
        w_dec1 = np.zeros((k1, n1), dtype=np.float32)
        w_dec1[0::2, :] = fp4_table[w_packed1 & 0x0F].T
        w_dec1[1::2, :] = fp4_table[(w_packed1 >> 4) & 0x0F].T
        w_deq1 = (w_dec1.astype(np.float16) * np.repeat(scale_np1.astype(np.float32), gs1, axis=0).astype(np.float16)
                  ).astype(np.float32)
        x1_fp8_1 = torch.from_numpy(x1_np1).to(torch.float8_e4m3fn)
        golden1 = (np.matmul(x1_fp8_1.float().numpy(),
                             torch.from_numpy(w_deq1).to(torch.float8_e4m3fn).float().numpy())
                   * yscale_np1).astype(np.float16)
        scale_buf1 = torch.from_numpy(np.ascontiguousarray(scale_np1.T)).npu()  # {N,G} 物理连续
        out_weight1, out_scale1, _, _ = torch_npu.npu_weight_quant_preprocess(
            torch.from_numpy(w_packed1).npu().transpose(0, 1),
            scale_buf1.as_strided((g1, n1), (1, g1)),  # {G,N} stride {1,G} 转置视图
            x_dtype=torch.float8_e4m3fn, weight_dtype=torch_npu.float4_e2m1fn_x2,
            weight_scale_dtype=torch.float16, x_scale_dtype=None, k_group_size=gs1)
        yscale_u64_1 = torch.from_numpy(
            (yscale_np1.view(np.uint32).astype(np.uint64)
             | (np.uint64(1) << np.uint64(46))).view(np.int64)).npu()
        custom_output1 = torch_npu.npu_quant_matmul(
            x1_fp8_1.npu(), out_weight1, out_scale1,  # scale 直传(转置视图)
            x2_dtype=torch_npu.float4_e2m1fn_x2, y_scale=yscale_u64_1,
            group_sizes=[0, 0, gs1], output_dtype=torch.float16)
        self.assertRtolEqual(golden1, custom_output1.cpu().numpy(), 0.001)

    @SupportedDevices(['Ascend950'])
    def test_npu_quant_matmul_a8w4_float_tcg_native_fp4(self):
        # torch 2.8+ 原生 float4_e2m1fn_x2 与 uint8 载体物理等价（1 字节打包 2 个 FP4）:
        # NZ/ND 两路结果与 golden 一致, 且支持省略 x2_dtype 自动识别
        if not hasattr(torch, 'float4_e2m1fn_x2'):
            self.skipTest("torch < 2.8 has no native float4_e2m1fn_x2")
        fp4_table = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                              -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)
        m, k, n, gs = 16, 256, 128, 32
        g = k // gs
        rng = np.random.default_rng(42)
        x1_np = rng.uniform(-1.0, 1.0, size=(m, k)).astype(np.float32)
        scale_np = rng.choice(np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float32),
                              size=(g, n)).astype(np.float16)
        yscale_np = rng.choice(np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float32), size=(1, n))
        x1_fp8 = torch.from_numpy(x1_np).to(torch.float8_e4m3fn)
        scale_br = np.repeat(scale_np.astype(np.float32), gs, axis=0)
        yscale_u64 = torch.from_numpy(
            (yscale_np.view(np.uint32).astype(np.uint64)
             | (np.uint64(1) << np.uint64(46))).view(np.int64)).npu()

        def golden_of(w_dec):
            w_deq = (w_dec.astype(np.float16) * scale_br.astype(np.float16)).astype(np.float32)
            w_deq_fp8 = torch.from_numpy(w_deq).to(torch.float8_e4m3fn).float().numpy()
            return (np.matmul(x1_fp8.float().numpy(), w_deq_fp8) * yscale_np).astype(np.float16)

        # NZ: 原生 fp4 {K, N/2} 沿 N 打包, preprocess 产出 NZ weight
        weight_np = rng.integers(0, 256, size=(k, n // 2), dtype=np.uint8)
        w_dec = np.zeros((k, n), dtype=np.float32)
        w_dec[:, 0::2] = fp4_table[weight_np & 0x0F]
        w_dec[:, 1::2] = fp4_table[(weight_np >> 4) & 0x0F]
        golden = golden_of(w_dec)
        out_weight, out_scale, _, _ = torch_npu.npu_weight_quant_preprocess(
            torch.from_numpy(weight_np).view(torch.float4_e2m1fn_x2).npu(),
            torch.from_numpy(scale_np).npu(),
            x_dtype=torch.float8_e4m3fn, weight_dtype=torch_npu.float4_e2m1fn_x2,
            weight_scale_dtype=torch.float16, x_scale_dtype=None, k_group_size=gs)
        for x2_dtype in (torch_npu.float4_e2m1fn_x2, torch.float4_e2m1fn_x2, None):
            custom_output = torch_npu.npu_quant_matmul(
                x1_fp8.npu(), out_weight, out_scale,
                x2_dtype=x2_dtype, y_scale=yscale_u64,
                group_sizes=[0, 0, gs], output_dtype=torch.float16)
            self.assertRtolEqual(golden, custom_output.cpu().numpy(), 0.001)

        # ND 转置: 原生 fp4 物理 {N, K/2} 沿 K 打包, 视图 {K/2, N} 直传
        w_packed = rng.integers(0, 256, size=(n, k // 2), dtype=np.uint8)
        w_dec_nd = np.zeros((k, n), dtype=np.float32)
        w_dec_nd[0::2, :] = fp4_table[w_packed & 0x0F].T
        w_dec_nd[1::2, :] = fp4_table[(w_packed >> 4) & 0x0F].T
        golden_nd = golden_of(w_dec_nd)
        scale_phys = np.ascontiguousarray(scale_np.T)
        out_weight_nd, out_scale_nd, _, _ = torch_npu.npu_weight_quant_preprocess(
            torch.from_numpy(w_packed).view(torch.float4_e2m1fn_x2).npu().transpose(0, 1),
            torch.from_numpy(scale_phys).npu().transpose(0, 1),
            x_dtype=torch.float8_e4m3fn, weight_dtype=torch_npu.float4_e2m1fn_x2,
            weight_scale_dtype=torch.float16, x_scale_dtype=None, k_group_size=gs)
        for x2_dtype in (torch_npu.float4_e2m1fn_x2, torch.float4_e2m1fn_x2, None):
            custom_output_nd = torch_npu.npu_quant_matmul(
                x1_fp8.npu(), out_weight_nd, out_scale_nd.transpose(0, 1),
                x2_dtype=x2_dtype, y_scale=yscale_u64,
                group_sizes=[0, 0, gs], output_dtype=torch.float16)
            self.assertRtolEqual(golden_nd, custom_output_nd.cpu().numpy(), 0.001)


class TestQuantMatmulScaleNz(TestCase):
    @staticmethod
    def make_case(fp4=False, transpose_a=False, transpose_b=False, byte_scale=False,
                  weight_nz=True, scale_nz=True, equal_axes=False, bad_scale=False, gemm_shape=None):
        if gemm_shape is None:
            gemm_shape = (6, 194, 4) if equal_axes else (6, 130, 46)
        m, k, n = gemm_shape
        kg = (k + 63) // 64
        b_shape = (2, k, n) if transpose_b else (k, n)

        def values(shape, step):
            index = torch.arange(math.prod(shape)).reshape(shape)
            batch_phase = index // math.prod(shape[-2:])
            return ((index * step + batch_phase) % 5 - 2).float()

        def scales(shape, row_weight, column_weight, lane_weight):
            row = torch.arange(shape[-3]).view(-1, 1, 1)
            column = torch.arange(shape[-2]).view(1, -1, 1)
            lane = torch.arange(2).view(1, 1, 2)
            exponent = row * row_weight + column * column_weight + lane * lane_weight
            if len(shape) == 4:
                exponent = exponent + torch.arange(shape[0]).view(-1, 1, 1, 1)
            return (126 + exponent % 3).to(torch.uint8)

        def to_input(value):
            if not fp4:
                return value.to(torch.float8_e4m3fn).npu()
            # Exact E2M1 encodings for {-2, -1, 0, 1, 2}, low nibble first.
            codes = torch.tensor([12, 10, 0, 2, 4], dtype=torch.uint8)[(value + 2).long()]
            return (codes[..., 0::2] | (codes[..., 1::2] << 4)).contiguous().npu()

        def to_scale(value):
            return (value if byte_scale else value.view(torch.float8_e8m0fnu)).npu()

        a, b = values((m, k), 3), values(b_shape, 7)
        sa = scales((m, kg, 2), 1, 2, 1)
        sb = scales(b_shape[:-2] + (kg, n, 2), 2, 1, 2)
        if k == 32:
            sa[..., 1] = 0
            sb[..., 1] = 0
        sa_float = torch.pow(2.0, sa.float() - 127).flatten(-2).repeat_interleave(32, -1)[..., :k]
        sb_float = (torch.pow(2.0, sb.float() - 127).transpose(-1, -2).flatten(-3, -2)
                    .repeat_interleave(32, -2)[..., :k, :])
        golden = (a * sa_float) @ (b * sb_float)

        x1 = to_input(a.t().contiguous() if transpose_a else a)
        x2 = to_input(b.transpose(-1, -2).contiguous() if transpose_b else b)
        if weight_nz:
            # FP4 is packed in uint8; the existing weight producer accepts this carrier.
            x2 = torch_npu.npu_format_cast(x2, 29)
        if transpose_a:
            x1 = x1.t()
            sa = sa.transpose(-3, -2).contiguous()
        if transpose_b:
            x2 = x2.transpose(-1, -2)
        sa = to_scale(sa)
        if transpose_a:
            sa = sa.transpose(-3, -2)
        if bad_scale or (not scale_nz and transpose_b):
            sb = sb.transpose(-3, -2).contiguous()
        sb = to_scale(sb)
        if scale_nz:
            cast_kwargs = {"customize_dtype": torch_npu.float8_e8m0fnu,
                           "input_dtype": torch_npu.float8_e8m0fnu} if byte_scale else {}
            sb = torch_npu.npu_format_cast(sb, 29, **cast_kwargs)
        elif transpose_b:
            sb = sb.transpose(-3, -2)

        kwargs = {"output_dtype": torch.float32, "group_sizes": [1, 1, 32]}
        if fp4:
            kwargs.update(x1_dtype=torch_npu.float4_e2m1fn_x2, x2_dtype=torch_npu.float4_e2m1fn_x2)
        if byte_scale:
            kwargs.update(scale_dtype=torch_npu.float8_e8m0fnu,
                          pertoken_scale_dtype=torch_npu.float8_e8m0fnu)
        return x1, x2, sb, sa, kwargs, golden

    @SupportedDevices(['Ascend950'])
    def test_npu_quant_matmul_scalenz(self):
        # FP4 WeightNZ does not support transpose_a; FP8 covers all four combinations.
        for fp4 in (False, True):
            for transpose_a in ((False,) if fp4 else (False, True)):
                for transpose_b in (False, True):
                    for byte_scale in (False, True):
                        with self.subTest(fp4=fp4, ta=transpose_a, tb=transpose_b, byte_scale=byte_scale):
                            x1, x2, scale, pertoken, kwargs, golden = self.make_case(
                                fp4, transpose_a, transpose_b, byte_scale)
                            self.assertEqual(torch_npu.get_npu_format(scale), 29)
                            actual = torch_npu.npu_quant_matmul(x1, x2, scale, pertoken_scale=pertoken, **kwargs)
                            torch.testing.assert_close(actual.cpu(), golden, rtol=0, atol=1e-3)

    @unittest.skip(
        "aclnnQuantMatmulWeightNz requires ND x2Scale on tested CANN 9.2.0-beta.2 and 9.3.0-beta.1"
    )
    @SupportedDevices(['Ascend950'])
    def test_npu_quant_matmul_scalenz_singleton_k_group(self):
        x1, x2, scale, pertoken, kwargs, golden = self.make_case(
            byte_scale=True, gemm_shape=(16, 32, 512))
        self.assertEqual(scale.shape, (1, 512, 2))
        self.assertEqual(torch_npu.get_npu_format(x2), 29)
        self.assertEqual(torch_npu.get_npu_format(scale), 29)
        actual = torch_npu.npu_quant_matmul(x1, x2, scale, pertoken_scale=pertoken, **kwargs)
        torch.testing.assert_close(actual.cpu(), golden, rtol=0, atol=1e-3)

    @SupportedDevices(['Ascend950'])
    def test_npu_quant_matmul_scalenz_equal_axes(self):
        # N == Kg: distinct scale values make an accidental axis swap visible in the result.
        for byte_scale in (False, True):
            with self.subTest(byte_scale=byte_scale):
                x1, x2, scale, pertoken, kwargs, golden = self.make_case(
                    transpose_b=True, byte_scale=byte_scale, equal_axes=True)
                actual = torch_npu.npu_quant_matmul(x1, x2, scale, pertoken_scale=pertoken, **kwargs)
                torch.testing.assert_close(actual.cpu(), golden, rtol=0, atol=1e-3)

    @SupportedDevices(['Ascend950'])
    def test_npu_quant_matmul_scalenz_reject_nd_weight(self):
        for fp4 in (False, True):
            for byte_scale in (False, True):
                with self.subTest(fp4=fp4, byte_scale=byte_scale):
                    x1, x2, scale, pertoken, kwargs, _ = self.make_case(
                        fp4=fp4, byte_scale=byte_scale, weight_nz=False)
                    with self.assertRaisesRegex(RuntimeError, "ScaleNZ requires x2 in WeightNZ format"):
                        torch_npu.npu_quant_matmul(x1, x2, scale, pertoken_scale=pertoken, **kwargs)

    @SupportedDevices(['Ascend950'])
    def test_npu_quant_matmul_scalenz_keeps_a_transpose_check(self):
        for byte_scale in (False, True):
            with self.subTest(byte_scale=byte_scale):
                x1, x2, scale, pertoken, kwargs, _ = self.make_case(
                    transpose_a=True, byte_scale=byte_scale)
                # Build a dense scale on CPU, without requiring an E8M0 transpose kernel.
                bad_pertoken = torch.full(pertoken.shape, 127, dtype=torch.uint8).view(pertoken.dtype).npu()
                with self.assertRaisesRegex(RuntimeError, "Input x1 tensor and pertoken_scale tensor's transpose"):
                    torch_npu.npu_quant_matmul(x1, x2, scale, pertoken_scale=bad_pertoken, **kwargs)

    @SupportedDevices(['Ascend950'])
    def test_npu_quant_matmul_scalenz_reject_wrong_shape(self):
        for byte_scale in (False, True):
            with self.subTest(byte_scale=byte_scale):
                x1, x2, scale, pertoken, kwargs, _ = self.make_case(byte_scale=byte_scale, bad_scale=True)
                with self.assertRaisesRegex(RuntimeError, "aclnnQuantMatmulWeightNz"):
                    torch_npu.npu_quant_matmul(x1, x2, scale, pertoken_scale=pertoken, **kwargs)

    @SupportedDevices(['Ascend950'])
    def test_npu_quant_matmul_weightnz_nd_scale_regression(self):
        for fp4 in (False, True):
            for transpose_b in (False, True):
                for byte_scale in (False, True):
                    with self.subTest(fp4=fp4, tb=transpose_b, byte_scale=byte_scale):
                        x1, x2, scale, pertoken, kwargs, golden = self.make_case(
                            fp4=fp4, transpose_b=transpose_b, byte_scale=byte_scale, scale_nz=False)
                        actual = torch_npu.npu_quant_matmul(x1, x2, scale, pertoken_scale=pertoken, **kwargs)
                        torch.testing.assert_close(actual.cpu(), golden, rtol=0, atol=1e-3)
                        if transpose_b:
                            bad_scale = torch.full(scale.shape, 127, dtype=torch.uint8).view(scale.dtype).npu()
                            with self.assertRaisesRegex(RuntimeError, "Input x2 tensor and scale tensor's transpose"):
                                torch_npu.npu_quant_matmul(
                                    x1, x2, bad_scale, pertoken_scale=pertoken, **kwargs)


class TestQuantMatmulSingletonScale(TestCase):
    @staticmethod
    def make_case(m, n, k, weight_nz, transpose_b=False):
        kg = (k + 63) // 64
        x1_cpu = (torch.arange(m * k).reshape(m, k) % 5 - 2).float()
        x2_cpu = (torch.arange(k * n).reshape(k, n) % 7 - 3).float()
        sa = (126 + torch.arange(kg * m * 2).reshape(kg, m, 2) % 3).to(torch.uint8)
        sb = (126 + torch.arange(n * kg * 2).reshape(n, kg, 2) % 3).to(torch.uint8)
        if ((k + 31) // 32) % 2:
            sa[-1, :, 1] = 0
            sb[:, -1, 1] = 0
        sa_float = torch.pow(2.0, sa.float() - 127).transpose(0, 1)
        sa_float = sa_float.flatten(-2).repeat_interleave(32, -1)[:, :k]
        sb_float = torch.pow(2.0, sb.float() - 127).flatten(-2)
        sb_float = sb_float.repeat_interleave(32, -1)[:, :k].t()
        golden = (x1_cpu * sa_float) @ (x2_cpu * sb_float)

        x1 = x1_cpu.to(torch.float8_e4m3fn).npu()
        x2_storage = x2_cpu.t().contiguous() if transpose_b else x2_cpu
        x2 = x2_storage.to(torch.float8_e4m3fn).npu()
        if weight_nz:
            x2 = torch_npu.npu_format_cast(x2, 29)
        # Transpose on device: a CPU-to-NPU copy must not normalize the view's strides.
        pertoken = sa.npu().transpose(0, 1).contiguous()
        if transpose_b:
            x2 = x2.t()
            # Give the weight scale dense strides so it needs normalization for the transposed weight.
            scale = sb.transpose(0, 1).clone(memory_format=torch.contiguous_format).npu()
        else:
            scale = sb.npu().transpose(0, 1).contiguous()
        kwargs = {
            "output_dtype": torch.float32,
            "group_sizes": [1, 1, 32],
            "scale_dtype": torch_npu.float8_e8m0fnu,
            "pertoken_scale_dtype": torch_npu.float8_e8m0fnu,
        }
        return x1, x2, scale, pertoken, kwargs, golden

    @SupportedDevices(['Ascend950'])
    def test_mxfp8_singleton_weight_scale(self):
        for k in (32, 64, 128):
            for weight_nz in (False, True):
                with self.subTest(k=k, weight_nz=weight_nz):
                    x1, x2, scale, pertoken, kwargs, golden = self.make_case(16, 512, k, weight_nz)
                    self.assertTrue(scale.is_contiguous())
                    expected_stride = (2, 2, 1) if k <= 64 else (1024, 2, 1)
                    self.assertEqual(scale.stride(), expected_stride)
                    actual = torch_npu.npu_quant_matmul(x1, x2, scale, pertoken_scale=pertoken, **kwargs)
                    torch.testing.assert_close(actual.cpu(), golden, rtol=0, atol=1e-3)

    @SupportedDevices(['Ascend950'])
    def test_mxfp8_singleton_scale_with_transposed_weight(self):
        x1, x2, scale, pertoken, kwargs, golden = self.make_case(16, 512, 32, False, transpose_b=True)
        self.assertEqual(x2.stride(), (1, 32))
        self.assertEqual(scale.shape, (1, 512, 2))
        self.assertEqual(scale.stride(), (1024, 2, 1))
        actual = torch_npu.npu_quant_matmul(x1, x2, scale, pertoken_scale=pertoken, **kwargs)
        torch.testing.assert_close(actual.cpu(), golden, rtol=0, atol=1e-3)

    @SupportedDevices(['Ascend950'])
    def test_mxfp8_singleton_activation_scale(self):
        for weight_nz in (False, True):
            with self.subTest(weight_nz=weight_nz):
                x1, x2, scale, pertoken, kwargs, golden = self.make_case(1, 512, 128, weight_nz)
                self.assertTrue(pertoken.is_contiguous())
                self.assertEqual(pertoken.stride(), (2, 2, 1))
                actual = torch_npu.npu_quant_matmul(x1, x2, scale, pertoken_scale=pertoken, **kwargs)
                torch.testing.assert_close(actual.cpu(), golden, rtol=0, atol=1e-3)

    @SupportedDevices(['Ascend950'])
    def test_mxfp8_non_singleton_transpose_mismatch(self):
        for weight_nz in (False, True):
            with self.subTest(weight_nz=weight_nz):
                x1, x2, scale, pertoken, kwargs, _ = self.make_case(16, 512, 128, weight_nz)
                bad_scale = scale.transpose(0, 1).contiguous().transpose(0, 1)
                with self.assertRaisesRegex(RuntimeError, "Input x2 tensor and scale tensor's transpose"):
                    torch_npu.npu_quant_matmul(x1, x2, bad_scale, pertoken_scale=pertoken, **kwargs)
                bad_pertoken = pertoken.transpose(0, 1).contiguous().transpose(0, 1)
                with self.assertRaisesRegex(RuntimeError, "Input x1 tensor and pertoken_scale tensor's transpose"):
                    torch_npu.npu_quant_matmul(x1, x2, scale, pertoken_scale=bad_pertoken, **kwargs)


if __name__ == "__main__":
    run_tests()
