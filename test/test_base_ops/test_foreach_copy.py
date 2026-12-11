import unittest
import random
import torch
import torch_npu
import numpy as np
import traceback
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import SupportedDevices


class TestForeachCopy(TestCase):
    @SupportedDevices(['Ascend910B'])
    def test_foreach_copy_out_bfloat16_shpae_tensor_num(self):
        q1 = torch.rand([2,3,4], device="npu").to(torch.float16)
        q2 = torch.rand([2,3,4], device="npu").to(torch.float16)
        k1 = torch.zeros([1,2,3], device="cpu", dtype=torch.int64)
        k2 = torch.zeros([1,2,3], device="cpu", dtype=torch.int64)
        dst_tensors = []
        src_tensors = []
        dst_tensors.append(q1)
        dst_tensors.append(k1)
        src_tensors.append(q2)
        src_tensors.append(k2)

        try:
            torch._foreach_copy_(dst_tensors, src_tensors)
        except Exception:
            traceback.print_exc()
            raise AssertionError("foreach copy failed, test won't pass")

    @SupportedDevices(['Ascend910B'])
    def test_foreach_copy_non_contiguous_src_d2d(self):
        # src 非连续 (slice), dst 连续, D2D
        base = torch.rand([4, 8], device="npu")
        src = base[:, 0:4]  # shape (4,4), 非连续
        dst = torch.zeros([4, 4], device="npu")
        self.assertFalse(src.is_contiguous())
        self.assertTrue(dst.is_contiguous())

        try:
            torch._foreach_copy_([dst], [src])
        except Exception:
            traceback.print_exc()
            raise AssertionError("non-contiguous src D2D foreach copy failed")
        self.assertRtolEqual(dst.cpu(), base[:, 0:4].cpu())

    @SupportedDevices(['Ascend910B'])
    def test_foreach_copy_non_contiguous_dst_d2d(self):
        # dst 非连续 (slice), src 连续, D2D
        base = torch.zeros([4, 8], device="npu")
        dst = base[:, 0:4]  # shape (4,4), 非连续
        src = torch.rand([4, 4], device="npu")
        self.assertFalse(dst.is_contiguous())
        self.assertTrue(src.is_contiguous())

        try:
            torch._foreach_copy_([dst], [src])
        except Exception:
            traceback.print_exc()
            raise AssertionError("non-contiguous dst D2D foreach copy failed")
        self.assertRtolEqual(base[:, 0:4].cpu(), src.cpu())

    @SupportedDevices(['Ascend910B'])
    def test_foreach_copy_non_contiguous_both_d2d(self):
        # src 和 dst 都非连续, D2D
        base_src = torch.rand([4, 8], device="npu")
        base_dst = torch.zeros([4, 8], device="npu")
        src = base_src[:, 0:4]
        dst = base_dst[:, 0:4]
        self.assertFalse(src.is_contiguous())
        self.assertFalse(dst.is_contiguous())

        try:
            torch._foreach_copy_([dst], [src])
        except Exception:
            traceback.print_exc()
            raise AssertionError("non-contiguous both D2D foreach copy failed")
        self.assertRtolEqual(base_dst[:, 0:4].cpu(), base_src[:, 0:4].cpu())

    @SupportedDevices(['Ascend910B'])
    def test_foreach_copy_non_contiguous_transpose_d2d(self):
        # src 非连续 (transpose), dst 连续, D2D
        src = torch.rand([4, 8], device="npu").transpose(0, 1)  # shape (8,4), 非连续
        dst = torch.zeros([8, 4], device="npu")
        self.assertFalse(src.is_contiguous())

        try:
            torch._foreach_copy_([dst], [src])
        except Exception:
            traceback.print_exc()
            raise AssertionError("non-contiguous transpose src foreach copy failed")
        self.assertRtolEqual(dst.cpu(), src.cpu())

    @SupportedDevices(['Ascend910B'])
    def test_foreach_copy_non_contiguous_src_d2h(self):
        # src 非连续 (slice), dst 连续, D2H
        base = torch.rand([4, 8], device="npu")
        src = base[:, 0:4]  # shape (4,4), 非连续
        dst = torch.zeros([4, 4], device="cpu")
        self.assertFalse(src.is_contiguous())

        try:
            torch._foreach_copy_([dst], [src])
        except Exception:
            traceback.print_exc()
            raise AssertionError("non-contiguous src D2H foreach copy failed")
        self.assertRtolEqual(dst, base[:, 0:4].cpu())

    @SupportedDevices(['Ascend910B'])
    def test_foreach_copy_non_contiguous_src_h2d(self):
        # src 非连续 (slice), dst 连续, H2D
        base = torch.rand([4, 8], device="cpu")
        src = base[:, 0:4]  # shape (4,4), 非连续
        dst = torch.zeros([4, 4], device="npu")
        self.assertFalse(src.is_contiguous())

        try:
            torch._foreach_copy_([dst], [src])
        except Exception:
            traceback.print_exc()
            raise AssertionError("non-contiguous src H2D foreach copy failed")
        self.assertRtolEqual(dst.cpu(), base[:, 0:4])

    @SupportedDevices(['Ascend910B'])
    def test_foreach_copy_non_contiguous_strided(self):
        # src 非连续 (strided), dst 连续, D2D
        base = torch.rand([2, 4, 8], device="npu")
        src = base[0, 0:2, 0:4]  # shape (2,4), 非连续
        dst = torch.zeros([2, 4], device="npu")
        self.assertFalse(src.is_contiguous())

        try:
            torch._foreach_copy_([dst], [src])
        except Exception:
            traceback.print_exc()
            raise AssertionError("non-contiguous strided src foreach copy failed")
        self.assertRtolEqual(dst.cpu(), base[0, 0:2, 0:4].cpu())

    @SupportedDevices(['Ascend910B'])
    def test_foreach_copy_mixed_contiguous_non_contiguous(self):
        # 混合场景: 一个非连续 tensor + 一个连续 tensor 在同一个列表中
        base_src = torch.rand([4, 8], device="npu")
        base_dst = torch.zeros([4, 8], device="npu")
        src_non_contig = base_src[:, 0:4]  # 非连续
        dst_non_contig = base_dst[:, 0:4]  # 非连续

        src_contig = torch.rand([2, 3], device="npu")  # 连续
        dst_contig = torch.zeros([2, 3], device="npu")  # 连续

        self.assertFalse(src_non_contig.is_contiguous())
        self.assertFalse(dst_non_contig.is_contiguous())
        self.assertTrue(src_contig.is_contiguous())
        self.assertTrue(dst_contig.is_contiguous())

        try:
            torch._foreach_copy_([dst_non_contig, dst_contig], [src_non_contig, src_contig])
        except Exception:
            traceback.print_exc()
            raise AssertionError("mixed contiguous/non-contiguous foreach copy failed")
        self.assertRtolEqual(base_dst[:, 0:4].cpu(), base_src[:, 0:4].cpu())
        self.assertRtolEqual(dst_contig.cpu(), src_contig.cpu())

    @SupportedDevices(['Ascend910B'])
    def test_foreach_copy_mixed_dtype_h2d(self):
        # 混合 dtype H2D: 原始字节拷贝会静默错值, 必须回退到带类型转换的 slow path
        cases = [(torch.int32, torch.int8), (torch.int32, torch.int16),
                 (torch.int32, torch.float32), (torch.int64, torch.int32)]
        for dst_dtype, src_dtype in cases:
            for non_blocking in (False, True):
                src_cpu = torch.tensor([1, 2, 3, 4], dtype=src_dtype)
                expected = torch.zeros(4, dtype=dst_dtype)
                expected.copy_(src_cpu)
                dst = torch.zeros(4, dtype=dst_dtype, device="npu")
                torch._foreach_copy_([dst], [src_cpu], non_blocking=non_blocking)
                self.assertEqual(dst.cpu(), expected)

    @SupportedDevices(['Ascend910B'])
    def test_foreach_copy_mixed_dtype_d2h(self):
        cases = [(torch.int32, torch.int8), (torch.int32, torch.int16),
                 (torch.int32, torch.float32), (torch.int64, torch.int32)]
        for dst_dtype, src_dtype in cases:
            for non_blocking in (False, True):
                src = torch.tensor([1, 2, 3, 4], dtype=src_dtype, device="npu")
                expected = torch.zeros(4, dtype=dst_dtype)
                expected.copy_(src.cpu())
                dst = torch.zeros(4, dtype=dst_dtype)
                torch._foreach_copy_([dst], [src], non_blocking=non_blocking)
                torch.npu.synchronize()
                self.assertEqual(dst, expected)

    @SupportedDevices(['Ascend910B'])
    def test_foreach_copy_same_dtype_h2d_d2h(self):
        # 同 dtype 回归: 快路径行为应保持不变
        for dtype in (torch.float32, torch.int32):
            for non_blocking in (False, True):
                src_cpu = torch.tensor([1, 2, 3, 4], dtype=dtype)
                dst = torch.zeros(4, dtype=dtype, device="npu")
                torch._foreach_copy_([dst], [src_cpu], non_blocking=non_blocking)
                self.assertEqual(dst.cpu(), src_cpu)

                src = torch.tensor([5, 6, 7, 8], dtype=dtype, device="npu")
                dst_cpu = torch.zeros(4, dtype=dtype)
                torch._foreach_copy_([dst_cpu], [src], non_blocking=non_blocking)
                torch.npu.synchronize()
                self.assertEqual(dst_cpu, src.cpu())

    @SupportedDevices(['Ascend910B'])
    def test_foreach_copy_broadcast_same_dtype_h2d(self):
        # 同 dtype 广播 H2D: (1,4) -> (4,4) 原始字节拷贝同样会错值
        for non_blocking in (False, True):
            src_cpu = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
            dst = torch.zeros(4, 4, dtype=torch.float32, device="npu")
            torch._foreach_copy_([dst], [src_cpu], non_blocking=non_blocking)
            self.assertEqual(dst.cpu(), src_cpu.expand(4, 4))

    @SupportedDevices(['Ascend910B'])
    def test_foreach_copy_cross_dtype_cross_device(self):
        # 跨设备混合 dtype: 不应再落入 aclnnForeachCopy 抛 "all tensors on the same device"
        for non_blocking in (False, True):
            src_cpu = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
            dst = torch.zeros(3, dtype=torch.float16, device="npu")
            torch._foreach_copy_([dst], [src_cpu], non_blocking=non_blocking)
            self.assertEqual(dst.cpu(), src_cpu.to(torch.float16))

            src = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32, device="npu")
            dst_cpu = torch.zeros(3, dtype=torch.float16)
            torch._foreach_copy_([dst_cpu], [src], non_blocking=non_blocking)
            torch.npu.synchronize()
            self.assertEqual(dst_cpu, src.cpu().to(torch.float16))


if __name__ == "__main__":
    run_tests()
