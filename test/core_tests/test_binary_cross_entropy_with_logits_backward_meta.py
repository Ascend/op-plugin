import unittest

import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.testing._internal.common_utils import TestCase, run_tests

RUN_NPU = torch.npu.is_available()


class TestBinaryCrossEntropyWithLogitsBackwardMeta(TestCase):
    @unittest.skipIf(not RUN_NPU, "requires npu")
    def test_d1_meta_matches_eager(self):
        cases = [
            # self_shape, self_dtype, target_dtype, target_transposed, reduction, with_weight
            ((4, 3), torch.float32, torch.float32, False, 0, False),
            ((4, 3), torch.float16, torch.float32, False, 0, False),
            ((4, 3), torch.float32, torch.float16, False, 0, False),
            ((4, 3), torch.bfloat16, torch.float32, False, 1, False),
            ((4, 3), torch.float32, torch.float32, True, 0, False),
            ((4, 3), torch.float16, torch.float32, True, 1, False),
            # weight/pos_weight participate in promotion: a fp32 weight lifts a
            # bf16 self/target pair to a fp32 output, matching the opapi path.
            ((4, 3), torch.bfloat16, torch.bfloat16, False, 0, True),
            ((4, 3), torch.float16, torch.float16, False, 1, True),
        ]
        for self_shape, self_dtype, target_dtype, target_transposed, reduction, with_weight in cases:
            with self.subTest(self_dtype=self_dtype, target_dtype=target_dtype,
                              target_transposed=target_transposed, reduction=reduction,
                              with_weight=with_weight):
                self_t = torch.randn(self_shape, dtype=self_dtype, device="npu")
                if target_transposed:
                    target = torch.rand(3, 4, dtype=target_dtype, device="npu").t()
                else:
                    target = torch.rand(self_shape, dtype=target_dtype, device="npu")
                grad_shape = self_shape if reduction == 0 else ()
                grad_output = torch.randn(grad_shape, dtype=self_dtype, device="npu")
                if with_weight:
                    weight = torch.rand(self_shape, dtype=torch.float32, device="npu")
                    pos_weight = torch.rand(self_shape, dtype=torch.float32, device="npu")
                else:
                    weight = None
                    pos_weight = None
                real_out = torch.ops.npu.npu_binary_cross_entropy_with_logits_backward(
                    grad_output, self_t, target, weight, pos_weight, reduction)

                with FakeTensorMode():
                    fake_self = torch.empty_strided(
                        self_t.shape, self_t.stride(), dtype=self_dtype, device="npu")
                    fake_target = torch.empty_strided(
                        target.shape, target.stride(), dtype=target_dtype, device="npu")
                    fake_grad = torch.empty_strided(
                        grad_output.shape, grad_output.stride(),
                        dtype=self_dtype, device="npu")
                    fake_weight = None if weight is None else torch.empty_strided(
                        weight.shape, weight.stride(), dtype=weight.dtype, device="npu")
                    fake_pos_weight = None if pos_weight is None else torch.empty_strided(
                        pos_weight.shape, pos_weight.stride(),
                        dtype=pos_weight.dtype, device="npu")
                    fake_out = torch.ops.npu.npu_binary_cross_entropy_with_logits_backward(
                        fake_grad, fake_self, fake_target, fake_weight, fake_pos_weight, reduction)

                self.assertEqual(tuple(fake_out.shape), tuple(real_out.shape),
                                 msg=f"fake shape {tuple(fake_out.shape)} vs eager {tuple(real_out.shape)}")
                self.assertEqual(fake_out.dtype, real_out.dtype,
                                 msg=f"fake dtype {fake_out.dtype} vs eager {real_out.dtype}")
                self.assertEqual(tuple(fake_out.stride()), tuple(real_out.stride()),
                                 msg=f"fake stride {tuple(fake_out.stride())} vs eager {tuple(real_out.stride())}")

    def test_d1_meta_shape_check(self):
        with FakeTensorMode():
            self_t = torch.empty(4, 3, device="npu")
            target = torch.empty(4, 1, device="npu")
            grad_output = torch.empty(4, 3, device="npu")
            with self.assertRaisesRegex(RuntimeError, "must match"):
                torch.ops.npu.npu_binary_cross_entropy_with_logits_backward(
                    grad_output, self_t, target, None, None, 0)

    @unittest.skipIf(not RUN_NPU, "requires npu")
    def test_d5_dynamo_tracing(self):
        def bce_fn(x, target):
            return F.binary_cross_entropy_with_logits(x * 2, target)

        x = torch.randn(4, 3, device="npu", requires_grad=True)
        target = torch.rand(4, 3, device="npu")
        explanation = torch._dynamo.explain(bce_fn)(x, target)
        self.assertEqual(explanation.graph_count, 1)
        self.assertEqual(len(explanation.break_reasons), 0)
        self.assertIn("binary_cross_entropy_with_logits", explanation.graphs[0].code)

    @unittest.skipIf(not RUN_NPU, "requires npu")
    def test_d5_aot_tracing(self):
        from torch._functorch.aot_autograd import aot_function

        def bce_fn(x, target):
            return F.binary_cross_entropy_with_logits(x * 2, target)

        backward_graphs = []

        def fw_compiler(gm, args):
            return gm.forward

        def bw_compiler(gm, args):
            backward_graphs.append(gm)
            return gm.forward

        x = torch.randn(4, 3, device="npu", requires_grad=True)
        target = torch.rand(4, 3, device="npu")
        eager_x = x.detach().clone().requires_grad_(True)
        bce_fn(eager_x, target).backward()
        compiled = aot_function(bce_fn, fw_compiler, bw_compiler)
        compiled(x, target).backward()
        torch.testing.assert_close(x.grad, eager_x.grad, rtol=1e-5, atol=1e-5)
        self.assertTrue(any("npu_binary_cross_entropy_with_logits_backward" in gm.code
                            for gm in backward_graphs))

    @unittest.skipIf(not RUN_NPU, "requires npu")
    def test_d5_inductor_mixed_dtype_backward(self):
        # The meta output dtype must follow the promoted dtype of all inputs,
        # otherwise inductor's assert_tensor_metadata fails at runtime with
        # "expected dtype ... but got ...".
        def bce_fn(x, target):
            return F.binary_cross_entropy_with_logits(x * 2, target)

        for target_dtype in (torch.bfloat16, torch.float16):
            with self.subTest(target_dtype=target_dtype):
                x = torch.randn(10, 64, device="npu", requires_grad=True)
                target = torch.rand(10, 64, dtype=target_dtype, device="npu")
                eager_x = x.detach().clone().requires_grad_(True)
                bce_fn(eager_x, target).backward()
                compiled = torch.compile(bce_fn, fullgraph=True)
                compiled(x, target).backward()
                self.assertEqual(x.grad.dtype, torch.float32)
                torch.testing.assert_close(x.grad, eager_x.grad, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    run_tests()
