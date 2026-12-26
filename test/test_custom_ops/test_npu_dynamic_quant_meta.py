import importlib.util

import torch
import torch_npu
from torch_npu.testing.common_utils import SupportedDevices
from torch_npu.testing.testcase import TestCase, run_tests


class TestDynamicQuantMeta(TestCase):
    @SupportedDevices(['Ascend950'])
    def test_meta_matches_eager_layout(self):
        x = torch.randn(32, 16, device='npu', dtype=torch.bfloat16).t()
        meta_x = torch.empty_strided(x.shape, x.stride(), dtype=x.dtype, device='meta')
        for dtype in (torch.int8, torch.float8_e4m3fn, torch.float8_e5m2, torch_npu.hifloat8):
            with self.subTest(dtype=dtype):
                eager = torch_npu.npu_dynamic_quant(x, dst_type=dtype, quant_mode='pertensor')
                meta = torch_npu.npu_dynamic_quant(meta_x, dst_type=dtype, quant_mode='pertensor')
                for actual, inferred in zip(eager, meta):
                    self.assertEqual(actual.shape, inferred.shape)
                    self.assertEqual(actual.dtype, inferred.dtype)
                    self.assertEqual(actual.stride(), inferred.stride())

    @SupportedDevices(['Ascend950'])
    def test_compile_matches_eager(self):
        for module in ('torch._inductor', 'torch_npu._inductor', 'triton'):
            if importlib.util.find_spec(module) is None:
                self.skipTest(f"Inductor compilation requires {module}")

        def quantize(x):
            return torch_npu.npu_dynamic_quant(x, dst_type=torch.float8_e4m3fn, quant_mode='pertensor')

        x = torch.randn(32, 16, device='npu', dtype=torch.bfloat16).t()
        expected = quantize(x)
        actual = torch.compile(quantize, backend='inductor', fullgraph=True)(x)
        for result, reference in zip(actual, expected):
            self.assertEqual(result.stride(), reference.stride())
            torch.testing.assert_close(result.float(), reference.float(), rtol=0, atol=0)


if __name__ == '__main__':
    run_tests()
