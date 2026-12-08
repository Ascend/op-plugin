import unittest
import torch
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import SupportedDevices

# ScalingType enum values (row-wise = 0)
SCALING_TYPE_ROWWISE = 0


class TestScaledGroupedMmV2(TestCase):

    # ========== 实现选择测试 ==========

    @SupportedDevices(['Ascend950'])
    def test_npu_scaled_grouped_mm_v2_invalid_implementation(self):
        """测试无法找到有效的 scaled gemm 实现时报错 """
        mat_a = torch.rand(4, 128, 64, dtype=torch.bfloat16)  # 非 FP8 类型
        mat_b = torch.rand(4, 64, 32, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        scale_a = torch.rand(4, 128, dtype=torch.float32)
        scale_b = torch.rand(4, 32, dtype=torch.float32)
        with self.assertRaises(ValueError) as context:
            torch._scaled_grouped_mm_v2(
                mat_a.npu(), mat_b.npu(),
                [scale_a.npu()], [SCALING_TYPE_ROWWISE], [0],
                [scale_b.npu()], [SCALING_TYPE_ROWWISE], [0],
                offs=None, bias=None, out_dtype=torch.bfloat16,
                contraction_dim=(2,),
                use_fast_accum=False
            )
        self.assertTrue("failed to find valid scaled gemm implementation" in str(context.exception))

    # ========== 维度约束测试 ==========

    @SupportedDevices(['Ascend950'])
    def test_npu_scaled_grouped_mm_v2_invalid_mat_a_dim_1d(self):
        """测试 mat_a 为 1D 时报错"""
        mat_a = torch.rand(128, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        mat_b = torch.rand(4, 64, 32, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        scale_a = torch.rand(128, dtype=torch.float32)
        scale_b = torch.rand(4, 32, dtype=torch.float32)
        with self.assertRaises(RuntimeError) as context:
            torch._scaled_grouped_mm_v2(
                mat_a.npu(), mat_b.npu(),
                [scale_a.npu()], [SCALING_TYPE_ROWWISE], [0],
                [scale_b.npu()], [SCALING_TYPE_ROWWISE], [0],
                offs=None, bias=None, out_dtype=torch.bfloat16,
                contraction_dim=(0,),
                use_fast_accum=False
            )
        self.assertTrue("Input tensor mat_a must be 2D or 3D" in str(context.exception))

    @SupportedDevices(['Ascend950'])
    def test_npu_scaled_grouped_mm_v2_invalid_mat_a_dim_4d(self):
        """测试 mat_a 为 4D 时报错"""
        mat_a = torch.rand(2, 4, 16, 32, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        mat_b = torch.rand(4, 32, 64, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        scale_a = torch.rand(4, 16, dtype=torch.float32)
        scale_b = torch.rand(4, 64, dtype=torch.float32)
        with self.assertRaises(RuntimeError) as context:
            torch._scaled_grouped_mm_v2(
                mat_a.npu(), mat_b.npu(),
                [scale_a.npu()], [SCALING_TYPE_ROWWISE], [0],
                [scale_b.npu()], [SCALING_TYPE_ROWWISE], [0],
                offs=None, bias=None, out_dtype=torch.bfloat16,
                contraction_dim=(2,),
                use_fast_accum=False
            )
        self.assertTrue("Input tensor mat_a must be 2D or 3D" in str(context.exception))

    @SupportedDevices(['Ascend950'])
    def test_npu_scaled_grouped_mm_v2_invalid_mat_b_dim_1d(self):
        """测试 mat_b 为 1D 时报错"""
        mat_a = torch.rand(4, 128, 64, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        mat_b = torch.rand(32, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        scale_a = torch.rand(4, 128, dtype=torch.float32)
        scale_b = torch.rand(32, dtype=torch.float32)
        with self.assertRaises(RuntimeError) as context:
            torch._scaled_grouped_mm_v2(
                mat_a.npu(), mat_b.npu(),
                [scale_a.npu()], [SCALING_TYPE_ROWWISE], [0],
                [scale_b.npu()], [SCALING_TYPE_ROWWISE], [0],
                offs=None, bias=None, out_dtype=torch.bfloat16,
                contraction_dim=(2,),
                use_fast_accum=False
            )
        self.assertTrue("Input tensor mat_b must be 2D or 3D" in str(context.exception))

    @SupportedDevices(['Ascend950'])
    def test_npu_scaled_grouped_mm_v2_invalid_mat_b_dim_4d(self):
        """测试 mat_b 为 4D 时报错"""
        mat_a = torch.rand(4, 128, 64, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        mat_b = torch.rand(2, 4, 64, 32, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        scale_a = torch.rand(4, 128, dtype=torch.float32)
        scale_b = torch.rand(4, 32, dtype=torch.float32)
        with self.assertRaises(RuntimeError) as context:
            torch._scaled_grouped_mm_v2(
                mat_a.npu(), mat_b.npu(),
                [scale_a.npu()], [SCALING_TYPE_ROWWISE], [0],
                [scale_b.npu()], [SCALING_TYPE_ROWWISE], [0],
                offs=None, bias=None, out_dtype=torch.bfloat16,
                contraction_dim=(2,),
                use_fast_accum=False
            )
        self.assertTrue("Input tensor mat_b must be 2D or 3D" in str(context.exception))

    # ========== Scale维度约束测试 ==========

    @SupportedDevices(['Ascend950'])
    def test_npu_scaled_grouped_mm_v2_invalid_scale_a_dtype(self):
        """测试 scale_a 数据类型不支持时报错"""
        mat_a = torch.rand(4, 128, 64, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        mat_b = torch.rand(4, 64, 32, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        scale_a = torch.rand(4, 128, dtype=torch.bfloat16)  # 不支持的dtype
        scale_b = torch.rand(4, 32, dtype=torch.float32)
        with self.assertRaises(RuntimeError) as context:
            torch._scaled_grouped_mm_v2(
                mat_a.npu(), mat_b.npu(),
                [scale_a.npu()], [SCALING_TYPE_ROWWISE], [0],
                [scale_b.npu()], [SCALING_TYPE_ROWWISE], [0],
                offs=None, bias=None, out_dtype=torch.bfloat16,
                contraction_dim=(2,),
                use_fast_accum=False
            )
        self.assertTrue("scale_a must be float32 or float8_e8m0fnu" in str(context.exception))

    @SupportedDevices(['Ascend950'])
    def test_npu_scaled_grouped_mm_v2_invalid_scale_b_dtype(self):
        """测试 scale_b 数据类型不支持时报错"""
        mat_a = torch.rand(4, 128, 64, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        mat_b = torch.rand(4, 64, 32, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        scale_a = torch.rand(4, 128, dtype=torch.float32)
        scale_b = torch.rand(4, 32, dtype=torch.bfloat16)  # 不支持的dtype
        with self.assertRaises(RuntimeError) as context:
            torch._scaled_grouped_mm_v2(
                mat_a.npu(), mat_b.npu(),
                [scale_a.npu()], [SCALING_TYPE_ROWWISE], [0],
                [scale_b.npu()], [SCALING_TYPE_ROWWISE], [0],
                offs=None, bias=None, out_dtype=torch.bfloat16,
                contraction_dim=(2,),
                use_fast_accum=False
            )
        self.assertTrue("scale_b must be float32 or float8_e8m0fnu" in str(context.exception))

    @SupportedDevices(['Ascend950'])
    def test_npu_scaled_grouped_mm_v2_invalid_scale_a_dim_fp8(self):
        """测试 FP8 模式下 scale_a 维度不正确时报错"""
        mat_a = torch.rand(4, 128, 64, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        mat_b = torch.rand(4, 64, 32, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        scale_a = torch.rand(4, 128, 1, dtype=torch.float32)  # 3D for fp8 is invalid
        scale_b = torch.rand(4, 32, dtype=torch.float32)
        with self.assertRaises(RuntimeError) as context:
            torch._scaled_grouped_mm_v2(
                mat_a.npu(), mat_b.npu(),
                [scale_a.npu()], [SCALING_TYPE_ROWWISE], [0],
                [scale_b.npu()], [SCALING_TYPE_ROWWISE], [0],
                offs=None, bias=None, out_dtype=torch.bfloat16,
                contraction_dim=(2,),
                use_fast_accum=False
            )
        self.assertTrue("scale_a dimension must be 1D or 2D for fp8" in str(context.exception))

    @SupportedDevices(['Ascend950'])
    def test_npu_scaled_grouped_mm_v2_invalid_scale_b_dim_fp8(self):
        """测试 FP8 模式下 scale_b 维度不正确时报错"""
        mat_a = torch.rand(4, 128, 64, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        mat_b = torch.rand(4, 64, 32, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        scale_a = torch.rand(4, 128, dtype=torch.float32)
        scale_b = torch.rand(4, 32, 1, dtype=torch.float32)  # 3D for fp8 is invalid
        with self.assertRaises(RuntimeError) as context:
            torch._scaled_grouped_mm_v2(
                mat_a.npu(), mat_b.npu(),
                [scale_a.npu()], [SCALING_TYPE_ROWWISE], [0],
                [scale_b.npu()], [SCALING_TYPE_ROWWISE], [0],
                offs=None, bias=None, out_dtype=torch.bfloat16,
                contraction_dim=(2,),
                use_fast_accum=False
            )
        self.assertTrue("scale_b dimension must be 1D or 2D for fp8" in str(context.exception))

    # ========== 收缩维度约束测试 ==========

    @SupportedDevices(['Ascend950'])
    def test_npu_scaled_grouped_mm_v2_contraction_dim_mismatch(self):
        """测试 mat_a 和 mat_b 的收缩维度不匹配时报错"""
        mat_a = torch.rand(4, 128, 64, dtype=torch.bfloat16).to(torch.float8_e4m3fn)  # K=64
        mat_b = torch.rand(4, 128, 32, dtype=torch.bfloat16).to(torch.float8_e4m3fn)  # K=128
        scale_a = torch.rand(4, 128, dtype=torch.float32)
        scale_b = torch.rand(4, 32, dtype=torch.float32)
        with self.assertRaises(RuntimeError) as context:
            torch._scaled_grouped_mm_v2(
                mat_a.npu(), mat_b.npu(),
                [scale_a.npu()], [SCALING_TYPE_ROWWISE], [0],
                [scale_b.npu()], [SCALING_TYPE_ROWWISE], [0],
                offs=None, bias=None, out_dtype=torch.bfloat16,
                contraction_dim=(2,),
                use_fast_accum=False
            )
        self.assertTrue("contraction dimension mismatch between mat_a and mat_b" in str(context.exception))

    # ========== 16对齐约束测试 ==========

    @SupportedDevices(['Ascend950'])
    def test_npu_scaled_grouped_mm_v2_mat_a_trailing_dim_not_divisible_16(self):
        """测试 mat_a 的最后一个维度不能被 16 整除时报错"""
        mat_a = torch.rand(4, 128, 33, dtype=torch.bfloat16).to(torch.float8_e4m3fn)  # K=33 不能被16整除
        mat_b = torch.rand(4, 33, 64, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        scale_a = torch.rand(4, 128, dtype=torch.float32)
        scale_b = torch.rand(4, 64, dtype=torch.float32)
        with self.assertRaises(RuntimeError) as context:
            torch._scaled_grouped_mm_v2(
                mat_a.npu(), mat_b.npu(),
                [scale_a.npu()], [SCALING_TYPE_ROWWISE], [0],
                [scale_b.npu()], [SCALING_TYPE_ROWWISE], [0],
                offs=None, bias=None, out_dtype=torch.bfloat16,
                contraction_dim=(2,),
                use_fast_accum=False
            )
        self.assertTrue("mat_a trailing dimension must be multiple of 16" in str(context.exception))

    @SupportedDevices(['Ascend950'])
    def test_npu_scaled_grouped_mm_v2_mat_b_n_dim_not_divisible_16(self):
        """测试 mat_b 的 N 维度不能被 16 整除时报错"""
        mat_a = torch.rand(4, 128, 64, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        mat_b = torch.rand(4, 64, 33, dtype=torch.bfloat16).to(torch.float8_e4m3fn)  # N=33 不能被16整除
        scale_a = torch.rand(4, 128, dtype=torch.float32)
        scale_b = torch.rand(4, 33, dtype=torch.float32)
        with self.assertRaises(RuntimeError) as context:
            torch._scaled_grouped_mm_v2(
                mat_a.npu(), mat_b.npu(),
                [scale_a.npu()], [SCALING_TYPE_ROWWISE], [0],
                [scale_b.npu()], [SCALING_TYPE_ROWWISE], [0],
                offs=None, bias=None, out_dtype=torch.bfloat16,
                contraction_dim=(2,),
                use_fast_accum=False
            )
        self.assertTrue("mat_b dimensions must be multiple of 16" in str(context.exception))

    # ========== 不支持特性测试 ==========

    @SupportedDevices(['Ascend950'])
    def test_npu_scaled_grouped_mm_v2_bias_not_supported(self):
        """测试传入 bias 时报错"""
        mat_a = torch.rand(4, 128, 64, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        mat_b = torch.rand(4, 64, 32, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        scale_a = torch.rand(4, 128, dtype=torch.float32)
        scale_b = torch.rand(4, 32, dtype=torch.float32)
        bias = torch.rand(4, 32, dtype=torch.bfloat16)
        with self.assertRaises(RuntimeError) as context:
            torch._scaled_grouped_mm_v2(
                mat_a.npu(), mat_b.npu(),
                [scale_a.npu()], [SCALING_TYPE_ROWWISE], [0],
                [scale_b.npu()], [SCALING_TYPE_ROWWISE], [0],
                offs=None, bias=bias.npu(), out_dtype=torch.bfloat16,
                contraction_dim=(2,),
                use_fast_accum=False
            )
        self.assertTrue("NPU _scaled_grouped_mm_v2 does not support bias parameter" in str(context.exception))

    # ========== Offsets约束测试 ==========

    @SupportedDevices(['Ascend950'])
    def test_npu_scaled_grouped_mm_v2_missing_offsets_for_2d_mat_a(self):
        """测试 mat_a 为 2D 但未提供 offs 时报错"""
        mat_a = torch.rand(256, 64, dtype=torch.bfloat16).to(torch.float8_e4m3fn)  # 2D
        mat_b = torch.rand(4, 64, 32, dtype=torch.bfloat16).to(torch.float8_e4m3fn)  # 3D
        scale_a = torch.rand(256, dtype=torch.float32)
        scale_b = torch.rand(4, 32, dtype=torch.float32)
        with self.assertRaises(RuntimeError) as context:
            torch._scaled_grouped_mm_v2(
                mat_a.npu(), mat_b.npu(),
                [scale_a.npu()], [SCALING_TYPE_ROWWISE], [0],
                [scale_b.npu()], [SCALING_TYPE_ROWWISE], [0],
                offs=None, bias=None, out_dtype=torch.bfloat16,
                contraction_dim=(1,),
                use_fast_accum=False
            )
        self.assertTrue("offsets required when using 2D input tensor" in str(context.exception))

    @SupportedDevices(['Ascend950'])
    def test_npu_scaled_grouped_mm_v2_missing_offsets_for_2d_mat_b(self):
        """测试 mat_b 为 2D 但未提供 offs 时报错"""
        mat_a = torch.rand(4, 128, 64, dtype=torch.bfloat16).to(torch.float8_e4m3fn)  # 3D
        mat_b = torch.rand(64, 32, dtype=torch.bfloat16).to(torch.float8_e4m3fn)  # 2D
        scale_a = torch.rand(4, 128, dtype=torch.float32)
        scale_b = torch.rand(32, dtype=torch.float32)
        with self.assertRaises(RuntimeError) as context:
            torch._scaled_grouped_mm_v2(
                mat_a.npu(), mat_b.npu(),
                [scale_a.npu()], [SCALING_TYPE_ROWWISE], [0],
                [scale_b.npu()], [SCALING_TYPE_ROWWISE], [0],
                offs=None, bias=None, out_dtype=torch.bfloat16,
                contraction_dim=(2,),
                use_fast_accum=False
            )
        self.assertTrue("offsets required when using 2D input tensor" in str(context.exception))

    @SupportedDevices(['Ascend950'])
    def test_npu_scaled_grouped_mm_v2_invalid_offs_dim(self):
        """测试 offs 不是 1D 时报错"""
        mat_a = torch.rand(256, 64, dtype=torch.bfloat16).to(torch.float8_e4m3fn)  # 2D
        mat_b = torch.rand(4, 64, 32, dtype=torch.bfloat16).to(torch.float8_e4m3fn)  # 3D
        scale_a = torch.rand(256, dtype=torch.float32)
        scale_b = torch.rand(4, 32, dtype=torch.float32)
        offs = torch.tensor([[256]], dtype=torch.int32)  # 2D tensor
        with self.assertRaises(RuntimeError) as context:
            torch._scaled_grouped_mm_v2(
                mat_a.npu(), mat_b.npu(),
                [scale_a.npu()], [SCALING_TYPE_ROWWISE], [0],
                [scale_b.npu()], [SCALING_TYPE_ROWWISE], [0],
                offs=offs.npu(), bias=None, out_dtype=torch.bfloat16,
                contraction_dim=(1,),
                use_fast_accum=False
            )
        self.assertTrue("offsets tensor must be 1D" in str(context.exception))

    @SupportedDevices(['Ascend950'])
    def test_npu_scaled_grouped_mm_v2_invalid_offs_dtype(self):
        """测试 offs 不是 int32 时报错"""
        mat_a = torch.rand(256, 64, dtype=torch.bfloat16).to(torch.float8_e4m3fn)  # 2D
        mat_b = torch.rand(4, 64, 32, dtype=torch.bfloat16).to(torch.float8_e4m3fn)  # 3D
        scale_a = torch.rand(256, dtype=torch.float32)
        scale_b = torch.rand(4, 32, dtype=torch.float32)
        offs = torch.tensor([256], dtype=torch.int64)  # int64 instead of int32
        with self.assertRaises(RuntimeError) as context:
            torch._scaled_grouped_mm_v2(
                mat_a.npu(), mat_b.npu(),
                [scale_a.npu()], [SCALING_TYPE_ROWWISE], [0],
                [scale_b.npu()], [SCALING_TYPE_ROWWISE], [0],
                offs=offs.npu(), bias=None, out_dtype=torch.bfloat16,
                contraction_dim=(1,),
                use_fast_accum=False
            )
        self.assertTrue("offsets data type must be int32" in str(context.exception))

    # ========== 输出类型约束测试 ==========

    @SupportedDevices(['Ascend950'])
    def test_npu_scaled_grouped_mm_v2_invalid_out_dtype(self):
        """测试 out_dtype 不是 bfloat16 时报错"""
        mat_a = torch.rand(4, 128, 64, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        mat_b = torch.rand(4, 64, 32, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        scale_a = torch.rand(4, 128, dtype=torch.float32)
        scale_b = torch.rand(4, 32, dtype=torch.float32)
        with self.assertRaises(RuntimeError) as context:
            torch._scaled_grouped_mm_v2(
                mat_a.npu(), mat_b.npu(),
                [scale_a.npu()], [SCALING_TYPE_ROWWISE], [0],
                [scale_b.npu()], [SCALING_TYPE_ROWWISE], [0],
                offs=None, bias=None, out_dtype=torch.float32,
                contraction_dim=(2,),
                use_fast_accum=False
            )
        self.assertTrue("NPU _scaled_grouped_mm_v2 only supports BF16 output type" in str(context.exception))

    # ========== FP8 K-C K_SPLIT (k轴分组) 功能测试 ==========

    @SupportedDevices(['Ascend950'])
    def test_npu_scaled_grouped_mm_v2_fp8_kc_k_split_2d_2d(self):
        """对齐 v1 / 上游 test_scaled_grouped_gemm_2d_2d 的 K 分组数值用例

        上游参数: m=16, n=32, k=64, n_groups=4, strided ∈ {False, True},
        fast_accum ∈ {False, True}。X: (m, G*k), W: (n, G*k) -> W.t(),
        offs 沿 K 累计, scale_a: (m*G,), scale_b: (n*G,), 输出: (G, m, n)。
        """
        m, n, k = 16, 32, 64
        cases = [
            ([k], False, False),                    # G=1
            ([k, k], False, False),                 # G=2
            ([k, k, k, k], False, False),           # G=4（上游主用例）
            ([k, k, k, k], True, False),            # strided
            ([k, k, k, k], False, True),            # fast_accum
            ([k, k, k, k], True, True),             # strided + fast_accum
            ([k, 3 * k], False, False),             # 非均匀 K 切分
        ]
        for group_k, strided, fast_accum in cases:
            with self.subTest(group_k=group_k, strided=strided, fast_accum=fast_accum):
                E = len(group_k)
                K_total = sum(group_k)
                pad = k if strided else 0
                torch.manual_seed(2024)
                X_fp8 = torch.randn(m, K_total + pad).to(torch.float8_e4m3fn)[:, :K_total]
                W_fp8 = torch.randn(n, K_total + pad).to(torch.float8_e4m3fn)[:, :K_total]
                scale_a = torch.rand(m * E, dtype=torch.float32)
                scale_b = torch.rand(n * E, dtype=torch.float32)
                import itertools
                offs = torch.tensor(list(itertools.accumulate(group_k)), dtype=torch.int32)

                # 参考结果按上游语义逐 group 反量化后做 GEMM
                ref = self.k_split_2d_2d_reference(
                    X_fp8, W_fp8.t(), scale_a, scale_b, group_k)

                # NPU 计算：weight 以列主序 (K, N) 传入，与上游 b.t() 一致
                output = torch._scaled_grouped_mm_v2(
                    X_fp8.npu(), W_fp8.t().npu(),
                    [scale_a.npu()], [SCALING_TYPE_ROWWISE], [0],
                    [scale_b.npu()], [SCALING_TYPE_ROWWISE], [0],
                    offs=offs.npu(), bias=None, out_dtype=torch.bfloat16,
                    contraction_dim=(0,),
                    use_fast_accum=fast_accum)

                if isinstance(output, (list, tuple)):
                    output = output[0]
                self.assertEqual(output.shape, (E, m, n))
                self.assertEqual(output.dtype, torch.bfloat16)
                self.assertTrue(output.device.type == 'npu')
                torch.testing.assert_close(
                    ref.float(), output.float().cpu(),
                    rtol=5e-4, atol=5e-2)

    @SupportedDevices(['Ascend950'])
    def test_npu_scaled_grouped_mm_v2_k_split_invalid_3d_single_weight(self):
        """测试 K_SPLIT + 3D 单 weight 时报错"""
        mat_a = torch.rand(2, 128, 64, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        mat_b = torch.rand(1, 64, 32, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        scale_a = torch.rand(2, 128, dtype=torch.float32)
        scale_b = torch.rand(1, 32, dtype=torch.float32)
        with self.assertRaises(RuntimeError) as context:
            torch._scaled_grouped_mm_v2(
                mat_a.npu(), mat_b.npu(),
                [scale_a.npu()], [SCALING_TYPE_ROWWISE], [0],
                [scale_b.npu()], [SCALING_TYPE_ROWWISE], [0],
                offs=None, bias=None, out_dtype=torch.bfloat16,
                contraction_dim=(2,),
                use_fast_accum=False)
        self.assertTrue("only supports 2D mat_a" in str(context.exception))

    @SupportedDevices(['Ascend950'])
    def test_npu_scaled_grouped_mm_v2_k_split_mxfp8_not_supported(self):
        """测试 K_SPLIT + MXFP8 scale 时报错"""
        M, K, N = 128, 128, 64
        num_blocks_half = K // 64
        mat_a = torch.rand(M, K, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        mat_b = torch.rand(K, N, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        scale_a = torch.rand(M, num_blocks_half, 2, dtype=torch.bfloat16).to(torch.float8_e8m0fnu)
        scale_b = torch.rand(num_blocks_half, N, 2, dtype=torch.bfloat16).to(torch.float8_e8m0fnu)
        offs = torch.tensor([K], dtype=torch.int32)
        with self.assertRaises(RuntimeError) as context:
            torch._scaled_grouped_mm_v2(
                mat_a.npu(), mat_b.npu(),
                [scale_a.npu()], [SCALING_TYPE_ROWWISE], [0],
                [scale_b.npu()], [SCALING_TYPE_ROWWISE], [0],
                offs=offs.npu(), bias=None, out_dtype=torch.bfloat16,
                contraction_dim=(0,),
                use_fast_accum=False)
        self.assertTrue("MXFP8 scales is not supported yet" in str(context.exception))

    @SupportedDevices(['Ascend950'])
    def test_npu_scaled_grouped_mm_v2_k_split_invalid_scale_a_size(self):
        """测试 K_SPLIT 下 scale_a 长度不是 M*E 时报错"""
        group_k = [128, 128]
        E = len(group_k)
        K_total = sum(group_k)
        M, N = 256, 64
        mat_a = torch.rand(M, K_total, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        mat_b = torch.rand(K_total, N, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        scale_a = torch.rand(M * E - 1, dtype=torch.float32)  # 长度错误
        scale_b = torch.rand(N * E, dtype=torch.float32)
        offs = torch.tensor([group_k[0], K_total], dtype=torch.int32)
        with self.assertRaises(RuntimeError) as context:
            torch._scaled_grouped_mm_v2(
                mat_a.npu(), mat_b.npu(),
                [scale_a.npu()], [SCALING_TYPE_ROWWISE], [0],
                [scale_b.npu()], [SCALING_TYPE_ROWWISE], [0],
                offs=offs.npu(), bias=None, out_dtype=torch.bfloat16,
                contraction_dim=(0,),
                use_fast_accum=False)
        self.assertTrue("scale_a size[0] must equal" in str(context.exception))

    @SupportedDevices(['Ascend950'])
    def test_npu_scaled_grouped_mm_v2_k_split_invalid_scale_b_size(self):
        """测试 K_SPLIT 下 scale_b 长度不是 N*E 时报错"""
        group_k = [128, 128]
        E = len(group_k)
        K_total = sum(group_k)
        M, N = 256, 64
        mat_a = torch.rand(M, K_total, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        mat_b = torch.rand(K_total, N, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        scale_a = torch.rand(M * E, dtype=torch.float32)
        scale_b = torch.rand(N * E - 1, dtype=torch.float32)  # 长度错误
        offs = torch.tensor([group_k[0], K_total], dtype=torch.int32)
        with self.assertRaises(RuntimeError) as context:
            torch._scaled_grouped_mm_v2(
                mat_a.npu(), mat_b.npu(),
                [scale_a.npu()], [SCALING_TYPE_ROWWISE], [0],
                [scale_b.npu()], [SCALING_TYPE_ROWWISE], [0],
                offs=offs.npu(), bias=None, out_dtype=torch.bfloat16,
                contraction_dim=(0,),
                use_fast_accum=False)
        self.assertTrue("scale_b size mismatch" in str(context.exception))

  # ========== FP8 K-C 量化功能测试 (pertoken-perchannel, scale 为 fp32) ==========

    @SupportedDevices(['Ascend950'])
    def test_npu_scaled_grouped_mm_v2_fp8_kc_type_m_e1(self):
        """测试用例: TypeM (M分组), E=1, 1个group - FP8 K-C量化 (pertoken-perchannel)

        X: (128, 256), M=128, K=256
        W: (1, 256, 64), E=1, K=256, N=64
        scale_a (pertoken): (128,)
        scale_b (perchannel): (1, 64)
        offs: [128]
        输出: (128, 64)
        """
        M, K, N = 128, 256, 64
        E = 1
        seed = 42
        torch.manual_seed(seed)

        # 生成 FP8 数据
        X_fp8 = torch.rand(M, K, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        W_fp8 = torch.rand(E, K, N, dtype=torch.bfloat16).to(torch.float8_e4m3fn)

        # scale: pertoken (M,) 和 perchannel (E, N)
        scale_a = torch.rand(M, dtype=torch.float32)  # pertoken
        scale_b = torch.rand(E, N, dtype=torch.float32)  # perchannel

        # offs: [M]
        offs = torch.tensor([M], dtype=torch.int32)

        # NPU 计算
        output = torch._scaled_grouped_mm_v2(
            X_fp8.npu(), W_fp8.npu(),
            [scale_a.npu()], [SCALING_TYPE_ROWWISE], [],
            [scale_b.npu()], [SCALING_TYPE_ROWWISE], [],
            offs.npu(), None, torch.bfloat16,
            contraction_dim=(1,),
            use_fast_accum=False
        )

        # 验证输出形状和类型
        if isinstance(output, (list, tuple)):
            output = output[0]
        self.assertEqual(output.shape, (M, N))
        self.assertEqual(output.dtype, torch.bfloat16)
        self.assertTrue(output.device.type == 'npu')

    @SupportedDevices(['Ascend950'])
    def test_npu_scaled_grouped_mm_v2_fp8_kc_type_m_e2(self):
        """测试用例: TypeM (M分组), E=2, 2个group - FP8 K-C量化 (pertoken-perchannel)

        Group 0: M1=128, K=256, N=64
        Group 1: M2=128, K=256, N=64
        X: (256, 256), M_total=256
        W: (2, 256, 64), E=2
        scale_a (pertoken): (256,)
        scale_b (perchannel): (2, 64)
        offs: [128, 256]
        输出: (256, 64)
        """
        group_m = [128, 128]
        E = len(group_m)
        M_total = sum(group_m)
        K, N = 256, 64
        seed = 123
        torch.manual_seed(seed)

        # 生成 FP8 数据
        X_fp8 = torch.rand(M_total, K, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        W_fp8 = torch.rand(E, K, N, dtype=torch.bfloat16).to(torch.float8_e4m3fn)

        # scale: pertoken (M_total,) 和 perchannel (E, N)
        scale_a = torch.rand(M_total, dtype=torch.float32)  # pertoken
        scale_b = torch.rand(E, N, dtype=torch.float32)  # perchannel

        # offs: [M1, M_total]
        offs = torch.tensor([group_m[0], M_total], dtype=torch.int32)

        # NPU 计算
        output = torch._scaled_grouped_mm_v2(
            X_fp8.npu(), W_fp8.npu(),
            [scale_a.npu()], [SCALING_TYPE_ROWWISE], [],
            [scale_b.npu()], [SCALING_TYPE_ROWWISE], [],
            offs.npu(), None, torch.bfloat16,
            contraction_dim=(1,),
            use_fast_accum=False
        )

        # 验证输出形状和类型
        if isinstance(output, (list, tuple)):
            output = output[0]
        self.assertEqual(output.shape, (M_total, N))
        self.assertEqual(output.dtype, torch.bfloat16)
        self.assertTrue(output.device.type == 'npu')

    @SupportedDevices(['Ascend950'])
    def test_npu_scaled_grouped_mm_v2_fp8_kc_type_m_e4(self):
        """测试用例: TypeM (M分组), E=4, 4个group - FP8 K-C量化 (pertoken-perchannel)

        Group 0-3: M=64 each, K=256, N=128
        X: (256, 256), M_total=256
        W: (4, 256, 128), E=4
        scale_a (pertoken): (256,)
        scale_b (perchannel): (4, 128)
        offs: [64, 128, 192, 256]
        输出: (256, 128)
        """
        group_m = [64, 64, 64, 64]
        E = len(group_m)
        M_total = sum(group_m)
        K, N = 256, 128
        seed = 456
        torch.manual_seed(seed)

        # 生成 FP8 数据
        X_fp8 = torch.rand(M_total, K, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        W_fp8 = torch.rand(E, K, N, dtype=torch.bfloat16).to(torch.float8_e4m3fn)

        # scale: pertoken (M_total,) 和 perchannel (E, N)
        scale_a = torch.rand(M_total, dtype=torch.float32)  # pertoken
        scale_b = torch.rand(E, N, dtype=torch.float32)  # perchannel

        # offs: cumsum of group_m
        import itertools
        offs = torch.tensor(list(itertools.accumulate(group_m)), dtype=torch.int32)

        # NPU 计算
        output = torch._scaled_grouped_mm_v2(
            X_fp8.npu(), W_fp8.npu(),
            [scale_a.npu()], [SCALING_TYPE_ROWWISE], [],
            [scale_b.npu()], [SCALING_TYPE_ROWWISE], [],
            offs.npu(), None, torch.bfloat16,
            contraction_dim=(1,),
            use_fast_accum=False
        )

        # 验证输出形状和类型
        if isinstance(output, (list, tuple)):
            output = output[0]
        self.assertEqual(output.shape, (M_total, N))
        self.assertEqual(output.dtype, torch.bfloat16)
        self.assertTrue(output.device.type == 'npu')

    # ========== MXFP8 功能测试 (scale 为 float8_e8m0fnu) ==========

    @SupportedDevices(['Ascend950'])
    def test_npu_scaled_grouped_mm_v2_mxfp8_type_m_e1(self):
        """测试用例: TypeM (M分组), E=1, 1个group - MXFP8 (scale 为 float8_e8m0fnu)

        X: (128, 128), M=128, K=128
        W: (1, 128, 64), E=1, K=128, N=64
        scale_a (pertoken): (128, num_blocks/2, 2) = (128, 2, 2)
        scale_b (perchannel): (num_blocks/2, N, 2) = (2, 64, 2)  (E=1时squeeze)
        offs: [128]
        输出: (128, 64)
        """
        M, K, N = 128, 128, 64
        E = 1
        num_blocks_half = K // 64  # K/32/2 = K/64
        seed = 42
        torch.manual_seed(seed)

        # 生成 FP8 数据
        X_fp8 = torch.rand(M, K, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        W_fp8 = torch.rand(E, K, N, dtype=torch.bfloat16).to(torch.float8_e4m3fn)

        # scale: MXFP8 格式的 scale (float8_e8m0fnu)
        # scale_a (pertoken): (M, num_blocks/2, 2)
        scale_a = torch.rand(M, num_blocks_half, 2, dtype=torch.bfloat16).to(torch.float8_e8m0fnu)
        # scale_b (perchannel): (E, num_blocks/2, N, 2) -> E=1 时 squeeze 为 (num_blocks/2, N, 2)
        scale_b = torch.rand(num_blocks_half, N, 2, dtype=torch.bfloat16).to(torch.float8_e8m0fnu)

        # offs: [M]
        offs = torch.tensor([M], dtype=torch.int32)

        # NPU 计算
        output = torch._scaled_grouped_mm_v2(
            X_fp8.npu(), W_fp8.npu(),
            [scale_a.npu()], [SCALING_TYPE_ROWWISE], [],
            [scale_b.npu()], [SCALING_TYPE_ROWWISE], [],
            offs.npu(), None, torch.bfloat16,
            contraction_dim=(1,),
            use_fast_accum=False
        )

        # 验证输出形状和类型
        if isinstance(output, (list, tuple)):
            output = output[0]
        self.assertEqual(output.shape, (M, N))
        self.assertEqual(output.dtype, torch.bfloat16)
        self.assertTrue(output.device.type == 'npu')

    @SupportedDevices(['Ascend950'])
    def test_npu_scaled_grouped_mm_v2_mxfp8_type_m_e2(self):
        """测试用例: TypeM (M分组), E=2, 2个group - MXFP8 (scale 为 float8_e8m0fnu)

        Group 0: M1=128, K=128, N=64
        Group 1: M2=128, K=128, N=64
        X: (256, 128), M_total=256
        W: (2, 128, 64), E=2
        scale_a (pertoken): (256, num_blocks/2, 2) = (256, 2, 2)
        scale_b (perchannel): (E, num_blocks/2, N, 2) = (2, 2, 64, 2)
        offs: [128, 256]
        输出: (256, 64)
        """
        group_m = [128, 128]
        E = len(group_m)
        M_total = sum(group_m)
        K, N = 128, 64
        num_blocks_half = K // 64  # K/32/2 = K/64
        seed = 456
        torch.manual_seed(seed)

        # 生成 FP8 数据
        X_fp8 = torch.rand(M_total, K, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        W_fp8 = torch.rand(E, K, N, dtype=torch.bfloat16).to(torch.float8_e4m3fn)

        # scale: MXFP8 格式的 scale (float8_e8m0fnu)
        # scale_a (pertoken): (M_total, num_blocks/2, 2)
        scale_a = torch.rand(M_total, num_blocks_half, 2, dtype=torch.bfloat16).to(torch.float8_e8m0fnu)
        # scale_b (perchannel): (E, num_blocks/2, N, 2)
        scale_b = torch.rand(E, num_blocks_half, N, 2, dtype=torch.bfloat16).to(torch.float8_e8m0fnu)

        # offs: [M1, M_total]
        offs = torch.tensor([group_m[0], M_total], dtype=torch.int32)

        # NPU 计算
        output = torch._scaled_grouped_mm_v2(
            X_fp8.npu(), W_fp8.npu(),
            [scale_a.npu()], [SCALING_TYPE_ROWWISE], [],
            [scale_b.npu()], [SCALING_TYPE_ROWWISE], [],
            offs.npu(), None, torch.bfloat16,
            contraction_dim=(1,),
            use_fast_accum=False
        )

        # 验证输出形状和类型
        if isinstance(output, (list, tuple)):
            output = output[0]
        self.assertEqual(output.shape, (M_total, N))
        self.assertEqual(output.dtype, torch.bfloat16)
        self.assertTrue(output.device.type == 'npu')

    @SupportedDevices(['Ascend950'])
    def test_npu_scaled_grouped_mm_v2_mxfp8_type_m_multi_groups(self):
        """测试用例: TypeM (M分组), E=6, 多个group - MXFP8 (scale 为 float8_e8m0fnu)

        group_m = [128, 128, 256, 128, 512, 6]
        X: (1138, 128), M_total=1138
        W: (6, 128, 64), E=6
        scale_a (pertoken): (1138, num_blocks/2, 2)
        scale_b (perchannel): (6, num_blocks/2, N, 2)
        offs: cumsum of group_m
        输出: (1138, 64)
        """
        group_m = [128, 128, 256, 128, 512, 6]
        E = len(group_m)
        M_total = sum(group_m)
        K, N = 128, 64
        num_blocks_half = K // 64  # K/32/2 = K/64
        seed = 789
        torch.manual_seed(seed)

        # 生成 FP8 数据
        X_fp8 = torch.rand(M_total, K, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        W_fp8 = torch.rand(E, K, N, dtype=torch.bfloat16).to(torch.float8_e4m3fn)

        # scale: MXFP8 格式的 scale (float8_e8m0fnu)
        # scale_a (pertoken): (M_total, num_blocks/2, 2)
        scale_a = torch.rand(M_total, num_blocks_half, 2, dtype=torch.bfloat16).to(torch.float8_e8m0fnu)
        # scale_b (perchannel): (E, num_blocks/2, N, 2)
        scale_b = torch.rand(E, num_blocks_half, N, 2, dtype=torch.bfloat16).to(torch.float8_e8m0fnu)

        # offs: cumsum of group_m
        import itertools
        offs = torch.tensor(list(itertools.accumulate(group_m)), dtype=torch.int32)

        # NPU 计算
        output = torch._scaled_grouped_mm_v2(
            X_fp8.npu(), W_fp8.npu(),
            [scale_a.npu()], [SCALING_TYPE_ROWWISE], [],
            [scale_b.npu()], [SCALING_TYPE_ROWWISE], [],
            offs.npu(), None, torch.bfloat16,
            contraction_dim=(1,),
            use_fast_accum=False
        )

        # 验证输出形状和类型
        if isinstance(output, (list, tuple)):
            output = output[0]
        self.assertEqual(output.shape, (M_total, N))
        self.assertEqual(output.dtype, torch.bfloat16)
        self.assertTrue(output.device.type == 'npu')

    def k_split_2d_2d_reference(self, mat_a, mat_b, scale_a, scale_b, group_k):
        """逐 group 计算 K 分组（group_type=2）的参考结果。

        语义与上游 test_scaled_grouped_gemm_2d_2d 一致：
            ref[i] = (a[:, k_i] * scale_a[i*M:(i+1)*M]) @ (b[k_i, :] * scale_b[i*N:(i+1)*N])
        mat_a: (M, K_total) fp8；mat_b: 逻辑 (K_total, N) fp8（通常为 weight 转置）；
        group_k: 每个 group 沿 K 的长度。返回 (E, M, N) 的 bfloat16 结果。
        """
        m = mat_a.size(0)
        n = mat_b.size(1)
        ref = []
        start = 0
        for i, k_i in enumerate(group_k):
            a_i = mat_a[:, start:start + k_i].to(torch.float32)
            b_i = mat_b[start:start + k_i, :].to(torch.float32)
            a_i = a_i * scale_a[i * m:(i + 1) * m].reshape(-1, 1)
            b_i = b_i * scale_b[i * n:(i + 1) * n].reshape(1, -1)
            ref.append(a_i @ b_i)
            start += k_i
        return torch.stack(ref).to(torch.bfloat16)

if __name__ == "__main__":
    run_tests()
