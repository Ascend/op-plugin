import unittest
import torch
import numpy as np
import torch.nn as nn
if tuple(map(int, torch.__version__.split(".")[:2])) >= (2, 6):
    from torch.nn.attention import sdpa_kernel, SDPBackend
import torch.nn.functional as F
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import create_common_tensor
from torch_npu.testing.common_utils import SupportedDevices


class TestScaledDotProductAttention(TestCase):

    @unittest.skipIf(tuple(map(int, torch.__version__.split(".")[:2])) < (2, 6),
                     "SDPA graph test requires PyTorch 2.6 or later")
    @SupportedDevices(['Ascend950'])
    def test_sdpa_pattern_dynamic_batch(self):
        import math
        import os
        from unittest.mock import patch

        from importlib import import_module

        try:
            import_module("triton.backends.ascend.driver")
        except ImportError:
            self.skipTest("requires Triton-Ascend")

        try:
            from torch._dynamo.utils import counters
            from torch._inductor import config
            from torch._inductor.utils import run_and_get_code
        except ImportError:
            self.skipTest("requires Inductor code capture and Dynamo counters")

        def attention(q, k, v):
            return (q @ k.transpose(-2, -1) / math.sqrt(k.shape[-1])).softmax(-1) @ v

        torch._dynamo.reset()
        self.addCleanup(torch._dynamo.reset)
        graphs_before = counters["stats"]["unique_graphs"]
        fusions_before = counters["inductor"]["fuse_attention"]
        cache_options = {"fx_graph_cache": False}
        if hasattr(config, "fx_graph_remote_cache"):
            cache_options["fx_graph_remote_cache"] = False

        with patch.dict(os.environ, {"TORCHINDUCTOR_NPU_BACKEND": "triton_experimental"}):
            with config.patch(cache_options), torch.no_grad():
                compiled_attention = torch.compile(attention, backend="inductor", fullgraph=True)
                for batch in (4, 2, 7):
                    with self.subTest(batch=batch):
                        inputs = [torch.randn(batch, 2, 16, 32, dtype=torch.float32, device="npu")
                                  for _ in range(3)]
                        for tensor in inputs:
                            torch._dynamo.mark_dynamic(tensor, 0)
                        expected = attention(*inputs)
                        if batch == 4:
                            actual, sources = run_and_get_code(compiled_attention, *inputs)
                            self.assertRegex(
                                "\n".join(sources),
                                r"torch\.ops\.npu\.npu_fusion_attention(?:_v3)?\.default\(",
                            )
                        else:
                            actual = compiled_attention(*inputs)
                        torch.testing.assert_close(actual, expected, rtol=1.3e-6, atol=0.0015)

        self.assertGreater(counters["inductor"]["fuse_attention"], fusions_before)
        self.assertEqual(counters["stats"]["unique_graphs"] - graphs_before, 1)

    @SupportedDevices(['Ascend910B'])
    def test_sdpa_fia(self):
        shape_format1 = [
            [[np.float16, 0, (1, 3, 10, 32)], [np.float16, 0, (1, 3, 10, 32)], [np.float16, 0, (1, 3, 10, 32)]],
        ]
        for item in shape_format1:
            cpu_input1, npu_input1 = create_common_tensor(item[0], -1, 1)
            cpu_input2, npu_input2 = create_common_tensor(item[1], -1, 1)
            cpu_input3, npu_input3 = create_common_tensor(item[2], -1, 1)
            cpu_output = torch.nn.functional.scaled_dot_product_attention(cpu_input1.to(torch.float32), cpu_input2.to(torch.float32), cpu_input3.to(torch.float32))
            npu_output = torch.nn.functional.scaled_dot_product_attention(npu_input1, npu_input2, npu_input3)
            self.assertRtolEqual(cpu_output.to(torch.float16), npu_output, 0.001)

    @SupportedDevices(['Ascend910B'])
    def test_sdpa_attn_mask_dim_3(self):
        shape_format1 = [
            [[np.float16, 0, (1, 3, 32, 32)], [np.float16, 0, (1, 3, 32, 32)], [np.float16, 0, (1, 3, 32, 32)], [np.float16, 0, (1, 32, 32)]],
        ]
        for item in shape_format1:
            cpu_input1, npu_input1 = create_common_tensor(item[0], -1, 1)
            cpu_input2, npu_input2 = create_common_tensor(item[1], -1, 1)
            cpu_input3, npu_input3 = create_common_tensor(item[2], -1, 1)
            cpu_input4, npu_input4 = create_common_tensor(item[3], -1, 1)

            cpu_output = torch.nn.functional.scaled_dot_product_attention(cpu_input1.to(torch.float32), cpu_input2.to(torch.float32), cpu_input3.to(torch.float32),  attn_mask=cpu_input4.bool())
            npu_output = torch.nn.functional.scaled_dot_product_attention(npu_input1, npu_input2, npu_input3,  attn_mask=npu_input4.bool())
            self.assertRtolEqual(cpu_output.to(torch.float16), npu_output, 0.001)

    @unittest.skipIf(torch.__version__ < "2.5.1", "enable_gqa is only supported on torch's version >= 2.5")
    @SupportedDevices(['Ascend910B'])
    def test_sdpa_attn_enable_gqa(self):
        query = torch.rand(32, 32, 64, 64, dtype=torch.float16)
        key = torch.rand(32, 4, 64, 64, dtype=torch.float16)
        value = torch.rand(32, 4, 64, 64, dtype=torch.float16)
        attn_mask = torch.rand(32, 64, 64, dtype=torch.float16).bool()
        cpu_output = torch.nn.functional.scaled_dot_product_attention(query, key, value, attn_mask=attn_mask, enable_gqa=True)
        npu_output = torch.nn.functional.scaled_dot_product_attention(query.npu(), key.npu(), value.npu(), attn_mask=attn_mask.npu(), enable_gqa=True)
        self.assertRtolEqual(cpu_output, npu_output, 0.001)

    def fa_func(self, q, k, v, attn_mask, is_causal):
        with sdpa_kernel(
            [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH],
            set_priority=True,
        ):
            return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal)

    @unittest.skipIf(torch.__version__ < "2.6.0", "enable_gqa is only supported on torch's version >= 2.6")
    @SupportedDevices(['Ascend910B'])
    def test_sdpa_graph(self):
        dtype = torch.half
        Eqk, Ev = 64, 64
        Sq, Skv = 38, 38
        Hq, Hkv = 32, 32
        for B in [1, 2, 4]:
            q = torch.randn(B, Hq, Sq, Eqk, dtype=dtype).npu()
            k = torch.randn(B, Hkv, Skv, Eqk, dtype=dtype).npu()
            v = torch.randn(B, Hkv, Skv, Ev, dtype=dtype).npu()
            attn_mask = torch.zeros(B, Hq, Sq, Skv, dtype=torch.bool).npu()
            fa_func_compile = torch.compile(self.fa_func, backend="aot_eager")

            # q, k, v, attn_mask, is_causal
            res = self.fa_func(q, k, v, attn_mask, False)
            res_compile = fa_func_compile(q, k, v, attn_mask, False)
            self.assertRtolEqual(res, res_compile, 0.001)

            # q, k, v, attn_mask, is_causal
            res = self.fa_func(q, k, v, None, False)
            res_compile = fa_func_compile(q, k, v, None, False)
            self.assertRtolEqual(res, res_compile, 0.001)

            # q, k, v, attn_mask, is_causal
            res = self.fa_func(q, k, v, None, True)
            res_compile = fa_func_compile(q, k, v, None, True)
            self.assertRtolEqual(res, res_compile, 0.001)

    @unittest.skipIf(tuple(map(int, torch.__version__.split(".")[:2])) < (2, 6),
                     "SDPA graph test requires PyTorch 2.6 or later")
    @SupportedDevices(['Ascend910B', 'Ascend910_93', 'Ascend950'])
    def test_sdpa_dynamic_shape_default_scale(self):
        def attention(q, k, v):
            # Leave scale unset: dynamic head_dim produces a symbolic default scale.
            return F.scaled_dot_product_attention(q, k, v, dropout_p=0.1)

        torch._dynamo.reset()
        self.addCleanup(torch._dynamo.reset)
        torch.manual_seed(558)
        torch.npu.manual_seed(558)
        compiled_attention = torch.compile(attention, backend="aot_eager", dynamic=True, fullgraph=True)
        for batch in (4, 2, 7, 4):
            with self.subTest(batch=batch), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                inputs = [torch.randn(batch, 32, 38, 64, dtype=torch.float16, device="npu",
                                      requires_grad=True) for _ in range(3)]
                compiled_inputs = [tensor.detach().clone().requires_grad_() for tensor in inputs]
                rng_state = torch.npu.get_rng_state()
                expected = attention(*inputs)
                expected.sum().backward()
                torch.npu.set_rng_state(rng_state)
                actual = compiled_attention(*compiled_inputs)
                actual.sum().backward()

                pairs = [("output", expected, actual)]
                pairs.extend((name, eager.grad, compiled.grad) for name, eager, compiled in
                             zip(("q_grad", "k_grad", "v_grad"), inputs, compiled_inputs))
                for name, eager, compiled in pairs:
                    with self.subTest(tensor=name):
                        self.assertTrue(torch.isfinite(eager).all().item())
                        self.assertTrue(torch.isfinite(compiled).all().item())
                        torch.testing.assert_close(compiled, eager, rtol=1e-4, atol=1e-4)

    def fa_func2(self, q, k, v, B, Sq):
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        with sdpa_kernel(
            [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH],
            set_priority=True,
        ):
            o = F.scaled_dot_product_attention(q, k, v)
        o = o.transpose(1, 2).continguous()
        return o.view(B, Sq, -1)

    @unittest.skipIf(torch.__version__ < "2.6.0", "enable_gqa is only supported on torch's version >= 2.6")
    @SupportedDevices(['Ascend910B'])
    def test_sdpa_view_graph(self):
        dtype = torch.half
        Sq, Skv = 38, 38
        Eqk, Ev = 64, 64
        Hq, Hkv = 32, 32
        B = 8
        q = torch.randn(B, Hq, Sq, Eqk, dtype=dtype).npu().requires_grad_()
        k = torch.randn(B, Hkv, Skv, Eqk, dtype=dtype).npu().requires_grad_()
        v = torch.randn(B, Hkv, Skv, Ev, dtype=dtype).npu().requires_grad_()
        res = self.fa_func2(q, k, v, B, Sq)
        fa_func2_compile = torch.compile(self.fa_func2, backend="aot_eager")
        res_compile = fa_func2_compile(q, k, v, B, Sq)
        self.assertRtolEqual(res, res_compile, 0.001)

    class SampleTransLayer(nn.Module):
        def __init__(self, D, H, E):
            super().__init__()
            self.num_head = H
            self.head_dim = E
            self.wq = nn.Linear(D, H * E, bias=False)
            self.wk = nn.Linear(D, H * E, bias=False)
            self.wv = nn.Linear(D, H * E, bias=False)
            self.wo = nn.Linear(H * E, D, bias=False)
        def attention(self, x):
            B, S, _ = x.shape
            q = self.wq(x)
            k = self.wk(x)
            v = self.wv(x)
            q = q.view(B, S, -1, self.head_dim)
            k = k.view(B, S, -1, self.head_dim)
            v = v.view(B, S, -1, self.head_dim)
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            with sdpa_kernel(
                    [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH],
                    set_priority=True,
            ):
                o = F.scaled_dot_product_attention(q, k, v)
            o = o.transpose(1, 2).clone(memory_format=torch.contiguous_format)
            o = o.view(B, S, -1)
            return self.wo(o)
        def forward(self, x):
            return self.attention(x)

    @unittest.skipIf(torch.__version__ < "2.6.0", "enable_gqa is only supported on torch's version >= 2.6")
    @SupportedDevices(['Ascend910B'])
    def test_sdpa_view_graph(self):
        dtype = torch.half
        B = 8
        S = 2048
        E = 16
        H = 16
        mod = self.SampleTransLayer(H * E, H, E).npu().to(dtype)
        x = torch.randn(B, S, H * E, dtype=dtype).npu().requires_grad_()
        y = mod(x)
        res = y.sum().backward()
        mod_compile = torch.compile(mod, backend="aot_eager")
        y_compile = mod_compile(x)
        res_compile = y_compile.sum().backward()
        self.assertRtolEqual(y, y_compile, 0.001)


    def test_sdpa_float_last_dim_not_aligned(self):
        torch_npu.npu.use_compatible_impl(True)
        query = torch.rand(1, 4, 10, 33, dtype=torch.float32)
        key = torch.rand(1, 4, 10, 33, dtype=torch.float32)
        value = torch.rand(1, 4, 10, 33, dtype=torch.float32)
        cpu_output = torch.nn.functional.scaled_dot_product_attention(query, key, value)
        npu_output = torch.nn.functional.scaled_dot_product_attention(query.npu(), key.npu(), value.npu())
        self.assertRtolEqual(cpu_output, npu_output, 0.001)


    def test_sdpa_last_dim_greater_than_256(self):
        torch_npu.npu.use_compatible_impl(True)
        query = torch.rand(1, 4, 10, 257, dtype=torch.float16)
        key = torch.rand(1, 4, 10, 257, dtype=torch.float16)
        value = torch.rand(1, 4, 10, 257, dtype=torch.float16)
        cpu_output = torch.nn.functional.scaled_dot_product_attention(query.to(torch.float32), key.to(torch.float32), value.to(torch.float32))
        npu_output = torch.nn.functional.scaled_dot_product_attention(query.npu(), key.npu(), value.npu())
        self.assertRtolEqual(cpu_output.to(torch.float16), npu_output, 0.001)

    @unittest.skipIf(torch.__version__ < "2.14.0", "Only validated on 2.14.0")
    def test_sdpa_attn_mask_and_is_causal_error(self):
        q = torch.randn(2, 4, 8, 16).npu()
        k = torch.randn(2, 4, 8, 16).npu()
        v = torch.randn(2, 4, 8, 16).npu()
        fp32_mask = torch.zeros(8, 8, device="npu")
        bool_mask = torch.zeros(8, 8, dtype=torch.bool, device="npu")
        expected = "_scaled_dot_product_attention: Explicit attn_mask should not be set when is_causal=True"

        for mask in (fp32_mask, bool_mask):
            with self.assertRaises(RuntimeError) as cm:
                F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=True)
            self.assertIn(expected, str(cm.exception))


if __name__ == "__main__":
    run_tests()
