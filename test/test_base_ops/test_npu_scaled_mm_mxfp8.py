import torch
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import SupportedDevices


class TestScaledMmMxFp8(TestCase):
    @staticmethod
    def make_case(m, n, k, weight_nz):
        kg = (k + 63) // 64
        a = (torch.arange(m * k).reshape(m, k) % 5 - 2).float()
        b = (torch.arange(k * n).reshape(k, n) % 7 - 3).float()
        sa = (126 + torch.arange(kg * m * 2).reshape(kg, m, 2) % 3).to(torch.uint8)
        sb = (126 + torch.arange(n * kg * 2).reshape(n, kg, 2) % 3).to(torch.uint8)
        if ((k + 31) // 32) % 2:
            sa[-1, :, 1] = 0
            sb[:, -1, 1] = 0
        sa_float = torch.pow(2.0, sa.float() - 127).transpose(0, 1)
        sa_float = sa_float.flatten(-2).repeat_interleave(32, -1)[:, :k]
        sb_float = torch.pow(2.0, sb.float() - 127).flatten(-2)
        sb_float = sb_float.repeat_interleave(32, -1)[:, :k].t()
        golden = (a * sa_float) @ (b * sb_float)
        a = a.to(torch.float8_e4m3fn).npu()
        b = b.to(torch.float8_e4m3fn).npu()
        if weight_nz:
            b = torch_npu.npu_format_cast(b, 29)
        # Transpose on device so a host-to-device copy cannot normalize the strides.
        scale_a = sa.npu().transpose(0, 1).contiguous().view(torch.float8_e8m0fnu)
        scale_b = sb.npu().transpose(0, 1).contiguous().view(torch.float8_e8m0fnu)
        return a, b, scale_a, scale_b, golden

    @staticmethod
    def scaled_mm(use_v2, a, b, scale_a, scale_b):
        if use_v2:
            # ScalingType::BlockWise1x32 == 3; no swizzle or contraction override.
            return torch._scaled_mm_v2(
                a, b, [scale_a], [3], [], [scale_b], [3], [],
                None, torch.float32, [], False)
        return torch._scaled_mm(a, b, scale_a, scale_b, out_dtype=torch.float32)

    @SupportedDevices(['Ascend950'])
    def test_mxfp8_singleton_scales(self):
        for use_v2 in (False, True):
            for m in (1, 16):
                for k in (32, 64, 128):
                    with self.subTest(v2=use_v2, m=m, k=k):
                        a, b, scale_a, scale_b, golden = self.make_case(m, 512, k, False)
                        self.assertTrue(scale_a.is_contiguous())
                        self.assertTrue(scale_b.is_contiguous())
                        self.assertEqual(scale_b.stride(), (2, 2, 1) if k <= 64 else (1024, 2, 1))
                        if m == 1:
                            self.assertEqual(scale_a.stride(), (2, 2, 1))
                        actual = self.scaled_mm(use_v2, a, b, scale_a, scale_b)
                        torch.testing.assert_close(actual.cpu(), golden, rtol=0, atol=1e-3)

    @SupportedDevices(['Ascend950'])
    def test_mxfp8_reject_non_singleton_transpose_mismatch(self):
        for use_v2 in (False, True):
            with self.subTest(v2=use_v2):
                a, b, scale_a, scale_b, _ = self.make_case(16, 512, 128, False)
                # Reorder bytes as uint8 to avoid requiring an E8M0 transpose kernel.
                bad_a = scale_a.view(torch.uint8).transpose(0, 1).contiguous().transpose(0, 1)
                bad_a = bad_a.view(torch.float8_e8m0fnu)
                with self.assertRaisesRegex(RuntimeError, "Input x1 tensor and pertoken_scale tensor's transpose"):
                    self.scaled_mm(use_v2, a, b, bad_a, scale_b)
                bad_b = scale_b.view(torch.uint8).transpose(0, 1).contiguous().transpose(0, 1)
                bad_b = bad_b.view(torch.float8_e8m0fnu)
                with self.assertRaisesRegex(RuntimeError, "Input x2 tensor and scale tensor's transpose"):
                    self.scaled_mm(use_v2, a, b, scale_a, bad_b)

    @SupportedDevices(['Ascend950'])
    def test_mxfp8_singleton_keeps_scale_shape_validation(self):
        for use_v2 in (False, True):
            with self.subTest(v2=use_v2):
                a, b, scale_a, scale_b, _ = self.make_case(1, 512, 64, False)
                bad_a = torch.full((2, 1, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).npu()
                with self.assertRaises(RuntimeError):
                    self.scaled_mm(use_v2, a, b, bad_a, scale_b)
                bad_b = torch.full((2, 512, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).npu()
                with self.assertRaises(RuntimeError):
                    self.scaled_mm(use_v2, a, b, scale_a, bad_b)

    @SupportedDevices(['Ascend950'])
    def test_mxfp8_public_entry_rejects_internal_format(self):
        for use_v2 in (False, True):
            with self.subTest(v2=use_v2):
                a, b, scale_a, scale_b, _ = self.make_case(16, 512, 128, True)
                with self.assertRaisesRegex(RuntimeError, "do not support internal format"):
                    self.scaled_mm(use_v2, a, b, scale_a, scale_b)


if __name__ == "__main__":
    run_tests()
