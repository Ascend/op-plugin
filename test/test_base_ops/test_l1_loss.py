import unittest

import torch
import numpy as np
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests


class TestL1LossMeta(unittest.TestCase):
    def test_l1_loss_backward_meta_contract(self):
        op = torch.ops.npu.l1_loss_backward.default
        cases = [
            # (name, grad_fn, input_fn, target_fn, reduction, exp_shape, exp_dtype, exp_stride)
            (
                "contiguous_r0",
                lambda: torch.empty((3, 4), device="meta", dtype=torch.float32),
                lambda: torch.empty((3, 4), device="meta", dtype=torch.float32),
                lambda: torch.empty((3, 4), device="meta", dtype=torch.float32),
                0,
                (3, 4),
                torch.float32,
                (4, 1),
            ),
            (
                "transpose_r0",
                lambda: torch.empty((3, 4), device="meta", dtype=torch.float32).t(),
                lambda: torch.empty((3, 4), device="meta", dtype=torch.float32).t(),
                lambda: torch.empty((3, 4), device="meta", dtype=torch.float32).t(),
                0,
                (4, 3),
                torch.float32,
                (3, 1),
            ),
            (
                "bcast_self_1x4_target_3x4_r0",
                lambda: torch.empty((3, 4), device="meta", dtype=torch.float32),
                lambda: torch.empty((1, 4), device="meta", dtype=torch.float32),
                lambda: torch.empty((3, 4), device="meta", dtype=torch.float32),
                0,
                (3, 4),
                torch.float32,
                (4, 1),
            ),
            (
                "bcast_grad_0d_r1",
                lambda: torch.empty((), device="meta", dtype=torch.float32),
                lambda: torch.empty((1, 4), device="meta", dtype=torch.float32),
                lambda: torch.empty((3, 4), device="meta", dtype=torch.float32),
                1,
                (3, 4),
                torch.float32,
                (4, 1),
            ),
            (
                "bcast_grad_0d_r2",
                lambda: torch.empty((), device="meta", dtype=torch.float32),
                lambda: torch.empty((1, 4), device="meta", dtype=torch.float32),
                lambda: torch.empty((3, 4), device="meta", dtype=torch.float32),
                2,
                (3, 4),
                torch.float32,
                (4, 1),
            ),
            (
                "bcast_grad_3x4_self_1x4_target_1x1_r0",
                lambda: torch.empty((3, 4), device="meta", dtype=torch.float32),
                lambda: torch.empty((1, 4), device="meta", dtype=torch.float32),
                lambda: torch.empty((1, 1), device="meta", dtype=torch.float32),
                0,
                (3, 4),
                torch.float32,
                (4, 1),
            ),
            (
                "mixed_2d_f16_f32_r0",
                lambda: torch.empty((3, 4), device="meta", dtype=torch.float16),
                lambda: torch.empty((3, 4), device="meta", dtype=torch.float16),
                lambda: torch.empty((3, 4), device="meta", dtype=torch.float32),
                0,
                (3, 4),
                torch.float32,
                (4, 1),
            ),
            (
                "mixed_0d_target_f32_2d_self_f16_r0",
                lambda: torch.empty((3, 4), device="meta", dtype=torch.float16),
                lambda: torch.empty((3, 4), device="meta", dtype=torch.float16),
                lambda: torch.empty((), device="meta", dtype=torch.float32),
                0,
                (3, 4),
                torch.float16,
                (4, 1),
            ),
            (
                "mixed_0d_self_f32_2d_target_f16_r0",
                lambda: torch.empty((3, 4), device="meta", dtype=torch.float16),
                lambda: torch.empty((), device="meta", dtype=torch.float32),
                lambda: torch.empty((3, 4), device="meta", dtype=torch.float16),
                0,
                (3, 4),
                torch.float16,
                (4, 1),
            ),
            (
                "mixed_0d_grad_f32_2d_self_f16_r1",
                lambda: torch.empty((), device="meta", dtype=torch.float32),
                lambda: torch.empty((3, 4), device="meta", dtype=torch.float16),
                lambda: torch.empty((3, 4), device="meta", dtype=torch.float16),
                1,
                (3, 4),
                torch.float32,
                (4, 1),
            ),
            (
                "mixed_grad_f16_self_bf16_target_bf16_r0",
                lambda: torch.empty((3, 4), device="meta", dtype=torch.float16),
                lambda: torch.empty((3, 4), device="meta", dtype=torch.bfloat16),
                lambda: torch.empty((3, 4), device="meta", dtype=torch.bfloat16),
                0,
                (3, 4),
                torch.float32,
                (4, 1),
            ),
            (
                "mixed_int32_bool_r0",
                lambda: torch.empty((3, 4), device="meta", dtype=torch.bool),
                lambda: torch.empty((3, 4), device="meta", dtype=torch.int32),
                lambda: torch.empty((3, 4), device="meta", dtype=torch.bool),
                0,
                (3, 4),
                torch.int32,
                (4, 1),
            ),
            (
                "empty_0x4_transpose_r0",
                lambda: torch.empty((4, 0), device="meta", dtype=torch.float32).t(),
                lambda: torch.empty((4, 0), device="meta", dtype=torch.float32).t(),
                lambda: torch.empty((4, 0), device="meta", dtype=torch.float32).t(),
                0,
                (0, 4),
                torch.float32,
                (4, 1),
            ),
            (
                "empty_bcast_0x4_1x4_r0",
                lambda: torch.empty((0, 4), device="meta", dtype=torch.float32),
                lambda: torch.empty((0, 4), device="meta", dtype=torch.float32),
                lambda: torch.empty((1, 4), device="meta", dtype=torch.float32),
                0,
                (0, 4),
                torch.float32,
                (4, 1),
            ),
            (
                "zero_stride_r0",
                lambda: torch.empty((1, 4), device="meta", dtype=torch.float32).expand(3, 4),
                lambda: torch.empty((1, 4), device="meta", dtype=torch.float32).expand(3, 4),
                lambda: torch.empty((1, 4), device="meta", dtype=torch.float32).expand(3, 4),
                0,
                (3, 4),
                torch.float32,
                (4, 1),
            ),
        ]
        for name, grad_fn, input_fn, target_fn, reduction, exp_shape, exp_dtype, exp_stride in cases:
            with self.subTest(case=name):
                output = op(grad_fn(), input_fn(), target_fn(), reduction)
                self.assertEqual(output.shape, torch.Size(exp_shape))
                self.assertEqual(output.dtype, exp_dtype)
                self.assertEqual(output.stride(), exp_stride)

    def test_l1_loss_backward_meta_incompatible_broadcast_raises(self):
        op = torch.ops.npu.l1_loss_backward.default
        with self.assertRaises(RuntimeError):
            op(
                torch.empty((3, 4), device="meta"),
                torch.empty((2, 4), device="meta"),
                torch.empty((3, 4), device="meta"),
                0,
            )


    @unittest.skipIf(not torch.npu.is_available(), "requires NPU")
    def test_l1_backward_meta_matches_eager_contract(self):
        op = torch.ops.npu.l1_loss_backward.default
        # op_api (jit_compile=False) is the canonical output contract for Meta.
        prev_jit_compile = not torch.npu.is_jit_compile_false()
        torch.npu.set_compile_mode(jit_compile=False)
        try:
            cases = [
                (
                    "contiguous_f16_r0",
                    lambda: torch.ones((3, 4), device="npu", dtype=torch.float16),
                    lambda: torch.arange(12, device="npu", dtype=torch.float16).reshape(3, 4),
                    lambda: torch.zeros((3, 4), device="npu", dtype=torch.float16),
                    0,
                ),
                (
                    "transpose_f16_r0",
                    lambda: torch.ones((3, 4), device="npu", dtype=torch.float16).t(),
                    lambda: torch.arange(12, device="npu", dtype=torch.float16).reshape(3, 4).t(),
                    lambda: torch.zeros((3, 4), device="npu", dtype=torch.float16).t(),
                    0,
                ),
                (
                    "contiguous_f32_r0",
                    lambda: torch.ones((3, 4), device="npu", dtype=torch.float32),
                    lambda: torch.arange(12, device="npu", dtype=torch.float32).reshape(3, 4),
                    lambda: torch.zeros((3, 4), device="npu", dtype=torch.float32),
                    0,
                ),
                (
                    "transpose_f32_r0",
                    lambda: torch.ones((3, 4), device="npu", dtype=torch.float32).t(),
                    lambda: torch.arange(12, device="npu", dtype=torch.float32).reshape(3, 4).t(),
                    lambda: torch.zeros((3, 4), device="npu", dtype=torch.float32).t(),
                    0,
                ),
                (
                    "bcast_self_1x4_target_3x4_r0",
                    lambda: torch.ones((3, 4), device="npu", dtype=torch.float32),
                    lambda: torch.arange(4, device="npu", dtype=torch.float32).reshape(1, 4),
                    lambda: torch.zeros((3, 4), device="npu", dtype=torch.float32),
                    0,
                ),
                (
                    "bcast_grad_0d_self_1x4_target_3x4_r1",
                    lambda: torch.tensor(1.0, device="npu", dtype=torch.float32),
                    lambda: torch.arange(4, device="npu", dtype=torch.float32).reshape(1, 4),
                    lambda: torch.zeros((3, 4), device="npu", dtype=torch.float32),
                    1,
                ),
                (
                    "bcast_grad_0d_self_1x4_target_3x4_r2",
                    lambda: torch.tensor(1.0, device="npu", dtype=torch.float32),
                    lambda: torch.arange(4, device="npu", dtype=torch.float32).reshape(1, 4),
                    lambda: torch.zeros((3, 4), device="npu", dtype=torch.float32),
                    2,
                ),
                (
                    "bcast_grad_3x4_self_1x4_target_1x1_r0",
                    lambda: torch.ones((3, 4), device="npu", dtype=torch.float32),
                    lambda: torch.arange(4, device="npu", dtype=torch.float32).reshape(1, 4),
                    lambda: torch.zeros((1, 1), device="npu", dtype=torch.float32),
                    0,
                ),
                (
                    "mixed_2d_f16_f32_r0",
                    lambda: torch.ones((3, 4), device="npu", dtype=torch.float16),
                    lambda: torch.arange(12, device="npu", dtype=torch.float16).reshape(3, 4),
                    lambda: torch.zeros((3, 4), device="npu", dtype=torch.float32),
                    0,
                ),
                (
                    "mixed_0d_target_f32_2d_self_f16_r0",
                    lambda: torch.ones((3, 4), device="npu", dtype=torch.float16),
                    lambda: torch.arange(12, device="npu", dtype=torch.float16).reshape(3, 4),
                    lambda: torch.tensor(1.0, device="npu", dtype=torch.float32),
                    0,
                ),
                (
                    "mixed_0d_self_f32_2d_target_f16_r0",
                    lambda: torch.ones((3, 4), device="npu", dtype=torch.float16),
                    lambda: torch.tensor(1.0, device="npu", dtype=torch.float32),
                    lambda: torch.zeros((3, 4), device="npu", dtype=torch.float16),
                    0,
                ),
                (
                    "mixed_0d_grad_f32_2d_self_f16_r1",
                    lambda: torch.tensor(1.0, device="npu", dtype=torch.float32),
                    lambda: torch.arange(12, device="npu", dtype=torch.float16).reshape(3, 4),
                    lambda: torch.zeros((3, 4), device="npu", dtype=torch.float16),
                    1,
                ),
                (
                    "mixed_grad_f16_self_bf16_target_bf16_r0",
                    lambda: torch.ones((3, 4), device="npu", dtype=torch.float16),
                    lambda: torch.arange(12, device="npu", dtype=torch.bfloat16).reshape(3, 4),
                    lambda: torch.zeros((3, 4), device="npu", dtype=torch.bfloat16),
                    0,
                ),
                (
                    "empty_0x4_transpose_r0",
                    lambda: torch.empty((4, 0), device="npu", dtype=torch.float32).t(),
                    lambda: torch.empty((4, 0), device="npu", dtype=torch.float32).t(),
                    lambda: torch.empty((4, 0), device="npu", dtype=torch.float32).t(),
                    0,
                ),
                (
                    "empty_bcast_0x4_1x4_r0",
                    lambda: torch.empty((0, 4), device="npu", dtype=torch.float32),
                    lambda: torch.empty((0, 4), device="npu", dtype=torch.float32),
                    lambda: torch.zeros((1, 4), device="npu", dtype=torch.float32),
                    0,
                ),
                (
                    "zero_stride_r0",
                    lambda: torch.ones((1, 4), device="npu", dtype=torch.float32).expand(3, 4),
                    lambda: torch.arange(4, device="npu", dtype=torch.float32).reshape(1, 4).expand(3, 4),
                    lambda: torch.zeros((1, 4), device="npu", dtype=torch.float32).expand(3, 4),
                    0,
                ),
            ]
            for name, grad_fn, input_fn, target_fn, reduction in cases:
                with self.subTest(case=name):
                    args = (grad_fn(), input_fn(), target_fn())
                    eager = op(*args, reduction)
                    torch.npu.synchronize()
                    meta_args = [
                        torch.empty_strided(t.size(), t.stride(), dtype=t.dtype, device="meta")
                        for t in args
                    ]
                    meta = op(*meta_args, reduction)
                    self.assertEqual(meta.shape, eager.shape)
                    self.assertEqual(meta.dtype, eager.dtype)
                    self.assertEqual(meta.stride(), eager.stride())
        finally:
            torch.npu.set_compile_mode(jit_compile=prev_jit_compile)


class TestL1Loss(TestCase):
    def generate_data(self, lo, hi, shape, dtype):
        predict = np.random.uniform(lo, hi, shape).astype(dtype)
        target = np.random.uniform(lo, hi, shape).astype(dtype)
        # modify from numpy.ndarray to torch.tensor
        npu_predict = torch.from_numpy(predict)
        npu_target = torch.from_numpy(target)
        return npu_predict, npu_target

    def cpu_op_exec(self, predict, target, reduction):
        loss = torch.nn.L1Loss(reduction=reduction)
        output = loss(predict, target)
        output = output.numpy()
        return output

    def npu_op_exec(self, predict, target, reduction):
        predict = predict.to("npu")
        target = target.to("npu")
        loss = torch.nn.L1Loss(reduction=reduction)
        output = loss(predict, target)
        output = output.to("cpu")
        output = output.numpy()
        return output

    def test_l1_loss_float32_mean(self):
        predict, target = self.generate_data(-2, 2, (4, 3), np.float32)
        cpu_output = self.cpu_op_exec(predict, target, "mean")
        npu_output = self.npu_op_exec(predict, target, "mean")
        self.assertRtolEqual(cpu_output, npu_output)

    def test_l1_loss_float32_none(self):
        predict, target = self.generate_data(-2, 2, (4, 3), np.float32)
        cpu_output = self.cpu_op_exec(predict, target, "none")
        npu_output = self.npu_op_exec(predict, target, "none")
        self.assertEqual(cpu_output, npu_output)

    def test_l1_loss_float32_sum(self):
        predict, target = self.generate_data(-2, 2, (4, 3), np.float32)
        cpu_output = self.cpu_op_exec(predict, target, "sum")
        npu_output = self.npu_op_exec(predict, target, "sum")
        self.assertRtolEqual(cpu_output, npu_output, 1e-5)

    def test_l1_loss_float32_mean_large(self):
        predict, target = self.generate_data(-2, 2, (11, 1023, 1025), np.float32)
        cpu_output = self.cpu_op_exec(predict, target, "mean")
        npu_output = self.npu_op_exec(predict, target, "mean")
        self.assertRtolEqual(cpu_output, npu_output)


if __name__ == '__main__':
    run_tests()
