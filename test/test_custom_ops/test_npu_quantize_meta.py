import torch
import torch_npu
from torch_npu.npu._backends import get_soc_version
from torch_npu.testing.testcase import TestCase, run_tests


class TestQuantizeMeta(TestCase):
    def _check_layout(self, cases):
        x = torch.randn(32, 16, device='npu', dtype=torch.float32).t()
        scale = torch.full((1,), 0.5, device='npu', dtype=torch.float32)
        meta_x = torch.empty_strided(x.shape, x.stride(), dtype=x.dtype, device='meta')
        meta_scale = torch.empty_like(scale, device='meta')
        for dtype, div_mode in cases:
            with self.subTest(dtype=dtype, div_mode=div_mode):
                actual = torch_npu.npu_quantize(x, scale, None, dtype, -1, div_mode)
                inferred = torch_npu.npu_quantize(meta_x, meta_scale, None, dtype, -1, div_mode)
                self.assertEqual(actual.shape, inferred.shape)
                self.assertEqual(actual.dtype, inferred.dtype)
                self.assertEqual(actual.stride(), inferred.stride())

    def test_integer_layout(self):
        self._check_layout((
            (torch.int8, False), (torch.qint8, True), (torch.uint8, True), (torch.quint8, True),
            (torch.int32, True), (torch.qint32, True), (torch.int32, False),
        ))

    def test_float8_layout(self):
        if get_soc_version() < 260:
            self.skipTest('requires Ascend950 or later')
        self._check_layout((
            (torch_npu.hifloat8, False), (torch.float8_e4m3fn, False), (torch.float8_e5m2, False),
        ))

    def test_compile_transposed_quantize(self):
        def quantize_and_scale(data, scale):
            quantized = torch_npu.npu_quantize(data, scale, None, torch.int32, -1, True)
            return quantized.to(torch.float32) * 2.0 + 1.0

        data = torch.randn(32, 16, device='npu', dtype=torch.float32).t()
        scale = torch.full((1,), 0.5, device='npu', dtype=torch.float32)
        compiled = torch.compile(quantize_and_scale, backend='inductor', fullgraph=True)
        self.assertEqual(compiled(data, scale), quantize_and_scale(data, scale))


if __name__ == '__main__':
    run_tests()
