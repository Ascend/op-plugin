# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# All rights reserved.
# Licensed under the BSD 3-Clause License. See LICENSE for details.

import inspect
import math
import unittest

import torch
import torch.nn.functional as F
import torch_npu
from torch_npu.testing.common_utils import SupportedDevices
from torch_npu.testing.testcase import TestCase, run_tests

_HAS_QUANTIZE_TENSOR = hasattr(torch.ops.aten, '_quantize_tensor')
_HAS_QUANTIZE_TENSOR_DUAL = hasattr(torch.ops.aten, '_quantize_tensor_dual')

# ScalingType / ScalingAlgorithm / SwizzleType enum values (mxfp8 layout)
SCALING_TYPE_BLOCK_WISE_1X32 = 3
SCALING_ALGORITHM_MXFP_E8M0_RU = 0
SWIZZLE_TYPE_NO_SWIZZLE = 0
SWIZZLE_TYPE_32_4_4 = 1


def quantize_tensor(x, dim=(0, 1), scaling_type=SCALING_TYPE_BLOCK_WISE_1X32,
                    qdata_dtype=torch.float8_e4m3fn,
                    scaling_algorithm=SCALING_ALGORITHM_MXFP_E8M0_RU,
                    swizzle_type=SWIZZLE_TYPE_NO_SWIZZLE,
                    scaling_type_use_square_block_size=False):
    return torch.ops.aten._quantize_tensor.default(
        x, dim=dim, scaling_type=scaling_type, qdata_dtype=qdata_dtype,
        scaling_algorithm=scaling_algorithm, swizzle_type=swizzle_type,
        scaling_type_use_square_block_size=scaling_type_use_square_block_size)


def quantize_tensor_dual(x, dim=(0, 1), scaling_type=SCALING_TYPE_BLOCK_WISE_1X32,
                         qdata_dtype=torch.float8_e4m3fn,
                         scaling_algorithm=SCALING_ALGORITHM_MXFP_E8M0_RU,
                         swizzle_type=SWIZZLE_TYPE_NO_SWIZZLE,
                         scaling_type_use_square_block_size=False):
    return torch.ops.aten._quantize_tensor_dual.default(
        x, dim=dim, scaling_type=scaling_type, qdata_dtype=qdata_dtype,
        scaling_algorithm=scaling_algorithm, swizzle_type=swizzle_type,
        scaling_type_use_square_block_size=scaling_type_use_square_block_size)


def mxfp8_reference(source, quant_axis):
    """CPU oracle: E8M0 round-up block scale plus RNE e4m3fn quantization.

    ``source`` is a CPU tensor of fp16/bf16/fp32, ``quant_axis`` the normalized
    quantization axis whose size is a multiple of 32.
    """
    ndim = source.dim()
    perm = [i for i in range(ndim) if i != quant_axis] + [quant_axis]
    inverse = [0] * ndim
    for index, axis in enumerate(perm):
        inverse[axis] = index
    scale_shape = list(source.shape)
    scale_shape[quant_axis] = source.shape[quant_axis] // 32
    if source.numel() == 0:
        return (torch.empty(source.shape, dtype=torch.float8_e4m3fn),
                torch.empty(scale_shape, dtype=torch.float8_e8m0fnu))
    values = source.permute(perm).contiguous().reshape(-1, scale_shape[quant_axis], 32).float()
    # E8M0 round-up over amax / 448 (OCP MXFP8 rule, matches torch MXFP_E8M0_RU):
    # the block scale is the smallest power of two not smaller than amax / 448,
    # encoded as exponent code = round_up(log2(amax / 448)) + 127.
    max_abs = values.abs().amax(dim=-1)
    exponent = torch.clamp(torch.ceil(torch.log2(max_abs / 448.0)), -127.0, 127.0) + 127.0
    exponent = torch.where(torch.isnan(max_abs), 255.0, exponent)
    # An infinite block maximum also invalidates the scale (255 / NaN), as in
    # torch's mxfp8_test_utils mixed_inf/mixed_nan cases.
    exponent = torch.where(torch.isinf(max_abs), 255.0, exponent)
    exponent = torch.where(max_abs == 0, 0.0, exponent)
    codes = exponent.to(torch.int64)
    scale_value = torch.where(codes == 255, torch.tensor(float("nan"), dtype=torch.float64),
                              torch.exp2(codes.to(torch.float64) - 127.0))
    scale_value = torch.where(codes == 0, 0.0, scale_value)
    # Zero-scale blocks keep the sign of zero instead of dividing by zero.
    scaled = torch.where((codes == 0)[..., None], values * 0, values / scale_value[..., None])
    # e4m3fn saturates at +/-448; the cast below performs the RNE rounding.
    qdata = torch.clamp(scaled, -448.0, 448.0).reshape(
        source.permute(perm).shape).permute(inverse).contiguous().to(torch.float8_e4m3fn)
    scale = codes.reshape(*source.permute(perm).shape[:-1], scale_shape[quant_axis]).permute(
        inverse).contiguous().to(torch.uint8).view(torch.float8_e8m0fnu)
    return qdata, scale


def swizzle_scale(compact_scale, dim):
    """Pack compact E8M0 scales into the torch SWIZZLE_32_4_4 d-block layout.

    Mirrors ``torch.testing._internal.common_quantized.to_blocked``: per matrix
    the scales are zero padded to a multiple of 128 rows x 4 blocks, then every
    128x4 window becomes a 512-byte tile ordered as
    ``(row % 32) * 16 + (row // 32) * 4 + block``. The result keeps the input
    shape with the row axis collapsed to 1 and the quantized axis replaced by
    the packed byte count.
    """
    ndim = compact_scale.dim()
    row_axis, quant_axis = (axis % ndim for axis in dim)
    permutation = ([axis for axis in range(ndim) if axis not in (row_axis, quant_axis)]
                   + [row_axis, quant_axis])
    inverse = [0] * ndim
    for position, axis in enumerate(permutation):
        inverse[axis] = position
    if compact_scale.numel() == 0:
        # Match the kernel/meta empty shape: L = 512 * ceil(rows / 128) *
        # ceil(blocks / 4) from the logical row/block sizes, not zero.
        empty_shape = list(compact_scale.shape)
        rows = compact_scale.shape[row_axis]
        blocks = compact_scale.shape[quant_axis]
        empty_shape[row_axis] = 1
        empty_shape[quant_axis] = (rows + 127) // 128 * ((blocks + 3) // 4) * 512
        return torch.empty(empty_shape, dtype=torch.float8_e8m0fnu)
    canonical = compact_scale.permute(permutation).contiguous()
    matrices = canonical.reshape(-1, *canonical.shape[-2:]).view(torch.uint8)
    packed = []
    for matrix in matrices:
        rows, columns = matrix.shape
        row_tiles = (rows + 127) // 128
        col_tiles = (columns + 3) // 4
        padded = torch.zeros((row_tiles * 128, col_tiles * 4), dtype=torch.uint8)
        padded[:rows, :columns] = matrix
        blocks = padded.view(row_tiles, 128, col_tiles, 4).permute(0, 2, 1, 3)
        packed.append(
            blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16).flatten())
    return (torch.stack(packed).reshape(*canonical.shape[:-2], 1, packed[0].numel())
            .permute(inverse).contiguous().view(torch.float8_e8m0fnu))


def mxfp8_square_reference(source, dim):
    """CPU oracle for 32x32 (square) block scaling.

    Mirrors ``mxfp8_32x32_swizzle_f`` with the same canonicalization as the
    kernel: ``dim`` is the op's (row_axis, quant_axis) pair and the input is
    permuted to ``(*batch, row, quant)`` first, so interleaved batch layouts
    are supported. One E8M0 round-up scale per 32x32 block, the qdata computed
    by multiplying with the reciprocal scale (NaN blocks stay NaN). The scale
    matrix is repeated 32 times per row block so the compact scale can be
    packed by ``swizzle_scale`` exactly like the 1x32 path.
    """
    ndim = source.dim()
    row_axis, quant_axis = (axis % ndim for axis in dim)
    perm = ([axis for axis in range(ndim) if axis not in (row_axis, quant_axis)]
            + [row_axis, quant_axis])
    inverse = [0] * ndim
    for index, axis in enumerate(perm):
        inverse[axis] = index
    scale_shape = list(source.shape)
    scale_shape[quant_axis] = source.shape[quant_axis] // 32
    if source.numel() == 0:
        return (torch.empty(source.shape, dtype=torch.float8_e4m3fn),
                torch.empty(scale_shape, dtype=torch.float8_e8m0fnu))
    canonical = source.permute(perm).contiguous()
    rows, columns = canonical.shape[-2], canonical.shape[-1]
    row_blocks, column_blocks = rows // 32, columns // 32
    block_rows = (canonical.reshape(-1, row_blocks, 32, column_blocks, 32)
                  .transpose(-3, -2).contiguous().reshape(-1, row_blocks, column_blocks, 1024)
                  .float())
    amax = block_rows.abs().amax(dim=-1, keepdim=True)
    # E8M0 round-up (bit-identical to common_quantized._f32_to_e8m0_rceil).
    descale = amax / 448.0
    bits = descale.view(torch.int32)
    biased = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    needs_round_up = torch.where(biased == 0, mantissa > 0x400000, mantissa != 0)
    code = biased + needs_round_up.to(torch.int32)
    code = torch.where(torch.isfinite(descale), code, torch.tensor(255, dtype=torch.int32))
    reciprocal = torch.exp2(127.0 - code.float())
    reciprocal = torch.where(code == 255, torch.tensor(float("nan")), reciprocal)
    qdata = (block_rows * reciprocal).to(torch.float8_e4m3fn)
    qdata = (qdata.reshape(-1, row_blocks, column_blocks, 32, 32).transpose(-3, -2)
             .contiguous().reshape(-1, rows, columns).reshape(canonical.shape)
             .permute(inverse).contiguous())
    compact = (code.to(torch.uint8).reshape(-1, row_blocks, column_blocks)
               .repeat_interleave(32, dim=1).reshape(*canonical.shape[:-2], rows, column_blocks)
               .permute(inverse).contiguous())
    return qdata, compact


# Upstream _MXFP8_SINGLE_LAYOUTS / _MXFP8_DUAL_LAYOUTS: (shape, axes, view)
# per layout. ``axes`` is the (row, quant) pair; the optional view makes the
# input non-contiguous exactly like the CUDA layout variants.
_ND_LAYOUTS = {
    "leading": ((2, 3, 64, 128), (2, 3), None),
    "leading_reverse": ((2, 3, 64, 128), (3, 2), None),
    "leading_short_tile": ((2, 1024, 1152), (1, 2), None),
    "trailing": ((2, 64, 128, 3), (1, 2), None),
    "trailing_singleton": ((2, 64, 128, 1), (1, 2), None),
    "trailing_short_tile": ((1024, 1152, 2), (0, 1), None),
    "trailing_reverse": ((2, 64, 128, 3), (2, 1), None),
    "trailing_batch_tile": ((2, 64, 128, 32), (1, 2), None),
    "trailing_batch_partial": ((2, 160, 96, 33), (1, 2), None),
    "interleaved_trailing_batch": ((2, 160, 3, 96, 64), (1, 3), None),
    "interleaved_batch": ((2, 64, 4, 128), (1, 3), None),
    "interleaved_rank3": ((64, 4, 128), (0, 2), None),
    "interleaved_singleton": ((64, 1, 128), (0, 2), None),
    "interleaved_multi_batch": ((2, 3, 64, 4, 5, 128), (2, 5), None),
    "permuted_interleaved_batch": ((2, 3, 64, 4, 128), (0, 1),
                                   lambda x: x.permute(2, 4, 0, 3, 1)),
    "transposed_interleaved_batch": ((2, 64, 4, 128), (1, 3),
                                     lambda x: x.permute(0, 3, 2, 1)),
    "permuted_trailing_batch": ((2, 160, 96, 32), (2, 3),
                                lambda x: x.permute(0, 3, 1, 2)),
    "sliced_trailing_batch": ((2, 64, 256, 32), (1, 2), lambda x: x[:, :, ::2, :]),
    "interleaved": ((2, 64, 3, 128, 4), (1, 3), None),
    "permuted": ((2, 3, 64, 128), (1, 2), lambda x: x.permute(0, 2, 3, 1)),
    "transposed": ((2, 3, 128, 64), (1, 2), lambda x: x.permute(0, 3, 2, 1)),
}

# Upstream layout membership (order preserved).
_ND_SINGLE_LAYOUTS = (
    "leading", "leading_short_tile", "trailing", "trailing_singleton",
    "trailing_short_tile", "trailing_batch_tile", "trailing_batch_partial",
    "interleaved_trailing_batch", "interleaved_batch", "interleaved_rank3",
    "interleaved_singleton", "interleaved_multi_batch",
    "permuted_interleaved_batch", "transposed_interleaved_batch",
    "permuted_trailing_batch", "sliced_trailing_batch", "interleaved",
    "permuted", "transposed",
)
_ND_DUAL_LAYOUTS = (
    "leading", "leading_reverse", "trailing", "trailing_reverse",
    "trailing_batch_tile", "interleaved_batch", "interleaved_rank3",
    "interleaved_singleton", "interleaved_multi_batch",
    "permuted_interleaved_batch", "transposed_interleaved_batch",
    "interleaved", "permuted",
)


def _nd_source(name, generator):
    shape, axes, view = _ND_LAYOUTS[name]
    source = torch.randn(shape, dtype=torch.bfloat16, generator=generator)
    return (view(source) if view is not None else source), axes


class TestQuantizeTensorMeta(unittest.TestCase):
    """Meta path (no NPU required): shapes and validation errors."""

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    def test_shapes(self):
        """qdata mirrors the input shape; scale shrinks the quant axis by 32."""
        for shape, dim in (((4, 128), (0, 1)), ((32, 128), (1, 0)), ((2, 3, 96), (1, 2)),
                           ((3, 64, 4), (0, 1)), ((2, 3, 4, 64), (2, 3)), ((96, 3, 2), (2, 0))):
            with self.subTest(shape=shape, dim=dim):
                for dtype in (torch.float16, torch.bfloat16, torch.float32):
                    x = torch.empty(shape, dtype=dtype, device="meta")
                    qdata, scale = quantize_tensor(x, dim=dim)
                    quant_axis = dim[1] % x.dim()
                    self.assertEqual(qdata.dtype, torch.float8_e4m3fn)
                    self.assertEqual(tuple(qdata.shape), shape)
                    self.assertEqual(scale.dtype, torch.float8_e8m0fnu)
                    expected_scale = list(shape)
                    expected_scale[quant_axis] = shape[quant_axis] // 32
                    self.assertEqual(tuple(scale.shape), tuple(expected_scale))
                    # NPU has no transposed-output fast path: qdata/scale are
                    # always contiguous, unlike CUDA's blockscaled TMA layout
                    # (quant axis contiguous, e.g. stride (1, M) for dim-M).
                    self.assertTrue(qdata.is_contiguous())
                    self.assertTrue(scale.is_contiguous())

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    def test_empty_input(self):
        """Empty inputs (the CUDA suite's shape set) keep shapes and stay error-free."""
        for shape, dim in (((0, 32), (0, 1)), ((32, 0), (0, 1)), ((0, 0), (0, 1)),
                           ((0, 32, 64), (1, 2)), ((2, 0, 32), (1, 2)),
                           ((2, 32, 0), (1, 2)), ((2, 0, 64, 128), (2, 3)),
                           ((2, 0), (0, 1))):
            with self.subTest(shape=shape, dim=dim):
                x = torch.empty(shape, dtype=torch.float16, device="meta")
                qdata, scale = quantize_tensor(x, dim=dim)
                quant_axis = dim[1] % x.dim()
                expected_scale = list(shape)
                expected_scale[quant_axis] = shape[quant_axis] // 32
                self.assertEqual(tuple(qdata.shape), shape)
                self.assertEqual(tuple(scale.shape), tuple(expected_scale))
                self.assertEqual(qdata.numel(), 0)
                self.assertEqual(scale.numel(), 0)

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    def test_invalid_dtype(self):
        """fp8 inputs are rejected with the upstream message."""
        x = torch.empty((4, 128), dtype=torch.float8_e4m3fn, device="meta")
        with self.assertRaisesRegex(ValueError, "supports only fp16, bf16, and fp32"):
            quantize_tensor(x)

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    def test_invalid_format(self):
        """Only the mxfp8 format (e4m3fn + BlockWise1x32 + MXFP_E8M0_RU) is accepted."""
        x = torch.empty((4, 128), dtype=torch.float16, device="meta")
        with self.assertRaisesRegex(ValueError, "unsupported quantization format"):
            quantize_tensor(x, qdata_dtype=torch.float8_e5m2)
        with self.assertRaisesRegex(ValueError, "unsupported quantization format"):
            quantize_tensor(x, scaling_algorithm=1)
        with self.assertRaisesRegex(ValueError, "unsupported quantization format"):
            quantize_tensor(x, scaling_type=0)

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    def test_invalid_dim(self):
        """Wrong axis count, out-of-range or duplicate axes are rejected."""
        x = torch.empty((4, 128), dtype=torch.float16, device="meta")
        for dim in ((0,), (0, 1, 2), (-3, 1), (0, 2), (2, 1)):
            with self.subTest(dim=dim):
                with self.assertRaisesRegex(ValueError, "unsupported quantization dim"):
                    quantize_tensor(x, dim=dim)
        # (0, -2) normalizes to (0, 0) on a 2D input: the duplicate check fires.
        for dim in ((0, 0), (0, -2)):
            with self.subTest(dim=dim):
                with self.assertRaisesRegex(ValueError, "expected two distinct quantization axes"):
                    quantize_tensor(x, dim=dim)
        x1d = torch.empty((128,), dtype=torch.float16, device="meta")
        with self.assertRaisesRegex(ValueError, "unsupported quantization dim"):
            quantize_tensor(x1d, dim=(0, 0))
        # The same validation holds for the dual op (upstream parametrizes both).
        for dim in ((0, 0), (0, -2), (2, 1), (-3, 1), (0,), (0, 1, 2)):
            with self.subTest(dual=True, dim=dim):
                with self.assertRaisesRegex(ValueError, "quantization dim|distinct quantization axes"):
                    quantize_tensor_dual(x, dim=dim, swizzle_type=SWIZZLE_TYPE_32_4_4)

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    def test_invalid_matrix_size(self):
        """The divisible-by-32 error names the offending axis and size."""
        x = torch.empty((48, 80), dtype=torch.float16, device="meta")
        with self.assertRaisesRegex(ValueError, "quantized axis 1 must be divisible by 32; got size 80"):
            quantize_tensor(x)
        with self.assertRaisesRegex(ValueError, "quantized axis 0 must be divisible by 32; got size 48"):
            quantize_tensor_dual(x, swizzle_type=SWIZZLE_TYPE_32_4_4)

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    def test_invalid_swizzle(self):
        """Swizzle values outside {0, 1} are rejected."""
        x = torch.empty((4, 128), dtype=torch.float16, device="meta")
        with self.assertRaisesRegex(ValueError, "unsupported swizzle type"):
            quantize_tensor(x, swizzle_type=2)

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    def test_square_scaling_rejected(self):
        """Square blocks are rejected for compact (unswizzled) scales."""
        x = torch.empty((4, 128), dtype=torch.float16, device="meta")
        with self.assertRaisesRegex(ValueError, "compact scales do not support square scaling"):
            quantize_tensor(x, scaling_type_use_square_block_size=True)

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    def test_axis_not_divisible(self):
        """The quant axis must be a multiple of the 32-element block."""
        x = torch.empty((4, 100), dtype=torch.float16, device="meta")
        with self.assertRaisesRegex(ValueError, "must be divisible by 32"):
            quantize_tensor(x)

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    def test_swizzled_shapes(self):
        """Swizzled scales collapse the row axis to 1 and pack 512-byte tiles."""
        for shape, dim in (((4, 128), (0, 1)), ((128, 128), (0, 1)),
                           ((32, 128), (1, 0)), ((256, 160), (0, 1)),
                           ((2, 96, 160), (1, 2)), ((224, 3, 2), (2, 0))):
            with self.subTest(shape=shape, dim=dim):
                x = torch.empty(shape, dtype=torch.float16, device="meta")
                row_axis, quant_axis = (axis % len(shape) for axis in dim)
                qdata, scale = quantize_tensor(x, dim=dim, swizzle_type=SWIZZLE_TYPE_32_4_4)
                self.assertEqual(qdata.dtype, torch.float8_e4m3fn)
                self.assertEqual(tuple(qdata.shape), shape)
                expected_scale = list(shape)
                expected_scale[row_axis] = 1
                expected_scale[quant_axis] = (
                    (shape[row_axis] + 127) // 128 * ((shape[quant_axis] // 32 + 3) // 4) * 512)
                self.assertEqual(scale.dtype, torch.float8_e8m0fnu)
                self.assertEqual(tuple(scale.shape), tuple(expected_scale))
                self.assertTrue(qdata.is_contiguous())
                self.assertTrue(scale.is_contiguous())

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    def test_square_shapes(self):
        """32x32 scales reuse the same packed shape as the 1x32 swizzled path."""
        for shape, dim in (((64, 128), (0, 1)), ((128, 64), (1, 0)),
                           ((96, 64), (0, 1)), ((2, 64, 128), (1, 2))):
            with self.subTest(shape=shape, dim=dim):
                x = torch.empty(shape, dtype=torch.float16, device="meta")
                row_axis, quant_axis = (axis % len(shape) for axis in dim)
                qdata, scale = quantize_tensor(
                    x, dim=dim, swizzle_type=SWIZZLE_TYPE_32_4_4,
                    scaling_type_use_square_block_size=True)
                self.assertEqual(qdata.dtype, torch.float8_e4m3fn)
                self.assertEqual(tuple(qdata.shape), shape)
                expected_scale = list(shape)
                expected_scale[row_axis] = 1
                expected_scale[quant_axis] = (
                    (shape[row_axis] + 127) // 128
                    * ((shape[quant_axis] // 32 + 3) // 4) * 512)
                self.assertEqual(scale.dtype, torch.float8_e8m0fnu)
                self.assertEqual(tuple(scale.shape), tuple(expected_scale))

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    def test_square_axis_not_divisible(self):
        """Square scaling also requires the row axis to be a multiple of 32."""
        x = torch.empty((30, 96), dtype=torch.float16, device="meta")
        with self.assertRaisesRegex(ValueError, "32x32 scaling .* divisible by 32"):
            quantize_tensor(x, dim=(0, 1), swizzle_type=SWIZZLE_TYPE_32_4_4,
                            scaling_type_use_square_block_size=True)

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    def test_public_api_smoke(self):
        """Public F.quantize_tensor reaches the same result as the aten op."""
        x = torch.empty((4, 128), dtype=torch.float16, device="meta")
        qdata, scale = F.quantize_tensor(
            x, dim=(0, 1), scaling_type=F.ScalingType.BlockWise1x32,
            qdata_dtype=torch.float8_e4m3fn,
            scaling_algorithm=F.ScalingAlgorithm.MXFP_E8M0_RU,
            swizzle_type=F.SwizzleType.NO_SWIZZLE)
        self.assertEqual(qdata.dtype, torch.float8_e4m3fn)
        self.assertEqual(scale.dtype, torch.float8_e8m0fnu)
        self.assertEqual(tuple(scale.shape), (4, 4))

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    def test_public_api_argument_names(self):
        """The F wrappers and the aten schema share one argument contract (upstream
        test_quantize_tensor_argument_names)."""
        expected = ("input", "dim", "scaling_type", "qdata_dtype", "scaling_algorithm",
                    "swizzle_type", "scaling_type_use_square_block_size")
        for fn in (F.quantize_tensor, F.quantize_tensor_dual):
            params = tuple(inspect.signature(fn).parameters.values())
            self.assertEqual(tuple(param.name for param in params), expected)
            self.assertEqual(params[0].kind, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            for param in params[1:]:
                self.assertEqual(param.kind, inspect.Parameter.KEYWORD_ONLY)
            # swizzle_type is required; only square-block size defaults.
            self.assertEqual(params[5].default, inspect.Parameter.empty)
        native = torch.ops.aten._quantize_tensor.default._schema.arguments
        if _HAS_QUANTIZE_TENSOR_DUAL:
            native_dual = torch.ops.aten._quantize_tensor_dual.default._schema.arguments
            schema_args_list = (native, native_dual)
        else:
            schema_args_list = (native,)
        for schema_args in schema_args_list:
            self.assertEqual(tuple(arg.name for arg in schema_args), expected)
            self.assertEqual(str(schema_args[1].type), "List[int]")
            self.assertEqual(str(schema_args[4].type), "int")
            self.assertFalse(schema_args[0].kwarg_only)
            for arg in schema_args[1:]:
                self.assertTrue(arg.kwarg_only)
            self.assertFalse(schema_args[5].has_default_value())

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    def test_dim_required(self):
        """dim is a required keyword argument of both public wrappers."""
        x = torch.empty((64, 128), dtype=torch.float16, device="meta")
        for fn in (F.quantize_tensor, F.quantize_tensor_dual):
            with self.assertRaisesRegex(TypeError, "dim"):
                fn(x, scaling_type=F.ScalingType.BlockWise1x32,
                   qdata_dtype=torch.float8_e4m3fn,
                   scaling_algorithm=F.ScalingAlgorithm.MXFP_E8M0_RU,
                   swizzle_type=F.SwizzleType.SWIZZLE_32_4_4)

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    def test_dispatch_transposed_shape(self):
        """A transposed meta view keeps the logical shape and packed L scale."""
        x = torch.empty((32, 160), dtype=torch.float16, device="meta").t()
        qdata, scale = torch._quantize_tensor(
            x, dim=(-2, -1), qdata_dtype=torch.float8_e4m3fn,
            scaling_algorithm=F.ScalingAlgorithm.MXFP_E8M0_RU.value,
            scaling_type=F.ScalingType.BlockWise1x32.value,
            swizzle_type=F.SwizzleType.SWIZZLE_32_4_4.value)
        self.assertEqual(tuple(qdata.shape), (160, 32))
        self.assertEqual(tuple(scale.shape), (1, 1024))

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    def test_empty_swizzled_square_dual_shapes(self):
        """Empty inputs keep the packed L byte shape on swizzled/square/dual paths."""
        for shape, dim in (((0, 32), (0, 1)), ((32, 0), (0, 1)), ((0, 0), (0, 1)),
                           ((0, 32, 64), (1, 2)), ((2, 0, 32), (1, 2)),
                           ((2, 32, 0), (1, 2)), ((2, 0, 64, 128), (2, 3))):
            with self.subTest(shape=shape, dim=dim):
                row_axis, quant_axis = (axis % len(shape) for axis in dim)
                row_size, quant_size = shape[row_axis], shape[quant_axis]
                packed = (row_size + 127) // 128 * ((quant_size // 32 + 3) // 4) * 512
                expected_k = list(shape)
                expected_k[row_axis] = 1
                expected_k[quant_axis] = packed
                x = torch.empty(shape, dtype=torch.float16, device="meta")
                # Swizzled and square (32x32) share the same packed byte shape.
                for square in (False, True):
                    qdata, scale = quantize_tensor(
                        x, dim=dim, swizzle_type=SWIZZLE_TYPE_32_4_4,
                        scaling_type_use_square_block_size=square)
                    self.assertEqual(tuple(qdata.shape), shape)
                    self.assertEqual(tuple(scale.shape), tuple(expected_k))
                    self.assertEqual(qdata.numel(), 0)
                    self.assertEqual(scale.numel(), 0)
                # Dual packs each orientation's own quantized axis.
                expected_m = list(shape)
                expected_m[quant_axis] = 1
                expected_m[row_axis] = (
                    (quant_size + 127) // 128 * ((row_size // 32 + 3) // 4) * 512)
                qdata_k, scale_k, qdata_m, scale_m = quantize_tensor_dual(
                    x, dim=dim, swizzle_type=SWIZZLE_TYPE_32_4_4)
                self.assertEqual(tuple(qdata_k.shape), shape)
                self.assertEqual(tuple(qdata_m.shape), shape)
                self.assertEqual(tuple(scale_k.shape), tuple(expected_k))
                self.assertEqual(tuple(scale_m.shape), tuple(expected_m))
                for tensor in (qdata_k, scale_k, qdata_m, scale_m):
                    self.assertEqual(tensor.numel(), 0)

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    def test_dual_shapes(self):
        """Dual outputs mirror the input; each scale packs its own quantized axis."""
        for shape, dim in (((64, 128), (0, 1)), ((64, 128), (1, 0)),
                           ((2, 64, 128), (1, 2)), ((128, 2, 64), (2, 0))):
            with self.subTest(shape=shape, dim=dim):
                x = torch.empty(shape, dtype=torch.float16, device="meta")
                row_axis, quant_axis = (axis % len(shape) for axis in dim)
                qdata_k, scale_k, qdata_m, scale_m = quantize_tensor_dual(
                    x, dim=dim, swizzle_type=SWIZZLE_TYPE_32_4_4)
                for qdata in (qdata_k, qdata_m):
                    self.assertEqual(qdata.dtype, torch.float8_e4m3fn)
                    self.assertEqual(tuple(qdata.shape), shape)
                expected_k = list(shape)
                expected_k[row_axis] = 1
                expected_k[quant_axis] = (
                    (shape[row_axis] + 127) // 128
                    * ((shape[quant_axis] // 32 + 3) // 4) * 512)
                expected_m = list(shape)
                expected_m[quant_axis] = 1
                expected_m[row_axis] = (
                    (shape[quant_axis] + 127) // 128
                    * ((shape[row_axis] // 32 + 3) // 4) * 512)
                self.assertEqual(scale_k.dtype, torch.float8_e8m0fnu)
                self.assertEqual(scale_m.dtype, torch.float8_e8m0fnu)
                self.assertEqual(tuple(scale_k.shape), tuple(expected_k))
                self.assertEqual(tuple(scale_m.shape), tuple(expected_m))
                self.assertTrue(scale_k.is_contiguous())
                self.assertTrue(scale_m.is_contiguous())

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    def test_dual_validation(self):
        """Dual requires swizzle, rejects square, and checks both axes."""
        x = torch.empty((64, 128), dtype=torch.float16, device="meta")
        with self.assertRaisesRegex(ValueError, "requires SWIZZLE_32_4_4"):
            quantize_tensor_dual(x)
        with self.assertRaisesRegex(ValueError, "requires SWIZZLE_32_4_4"):
            quantize_tensor_dual(x, swizzle_type=2)
        with self.assertRaisesRegex(ValueError, "does not yet support 32x32"):
            quantize_tensor_dual(x, swizzle_type=SWIZZLE_TYPE_32_4_4,
                                 scaling_type_use_square_block_size=True)
        with self.assertRaisesRegex(ValueError, "must be divisible by 32"):
            quantize_tensor_dual(torch.empty((16, 128), dtype=torch.float16, device="meta"),
                                 dim=(0, 1), swizzle_type=SWIZZLE_TYPE_32_4_4)
        with self.assertRaisesRegex(ValueError, "must be divisible by 32"):
            quantize_tensor_dual(torch.empty((64, 100), dtype=torch.float16, device="meta"),
                                 dim=(0, 1), swizzle_type=SWIZZLE_TYPE_32_4_4)

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    def test_reference_sanity(self):
        """Lock the CPU oracle so the NPU comparison referee itself cannot regress."""
        generator = torch.Generator().manual_seed(20261216)
        for shape, dim in (((4, 128), (0, 1)), ((2, 3, 96), (1, 2)), ((3, 64, 4), (0, 1))):
            with self.subTest(shape=shape, dim=dim):
                source = torch.randn(shape, generator=generator)
                qdata, scale = mxfp8_reference(source, dim[1] % source.dim())
                self.assertEqual(qdata.dtype, torch.float8_e4m3fn)
                self.assertEqual(tuple(qdata.shape), shape)
                self.assertEqual(scale.dtype, torch.float8_e8m0fnu)
                expected_scale = list(shape)
                expected_scale[dim[1] % source.dim()] = shape[dim[1] % source.dim()] // 32
                self.assertEqual(tuple(scale.shape), tuple(expected_scale))
                self.assertTrue(qdata.float().abs().max().item() <= 448.0)
        # Constant block of 6.0: round-up scale over 6/448 is 2^-6 (E8M0 code 121),
        # qdata is 6 / 2^-6 = 384.
        qdata, scale = mxfp8_reference(torch.full((1, 32), 6.0), 1)
        self.assertEqual(scale.view(torch.uint8).item(), 121)
        self.assertTrue(torch.equal(qdata.view(torch.uint8), torch.full((1, 32), 0x7C, dtype=torch.uint8)))
        # Square oracle sanity: a constant 32x64 input is two 32x32 blocks, both
        # scale 121 (2^-6), qdata 6 / 2^-6 = 384, and the repeated scale matrix
        # keeps one E8M0 code per 32-row block.
        qdata, scale = mxfp8_square_reference(torch.full((32, 64), 6.0), (0, 1))
        self.assertTrue(torch.equal(scale.view(torch.uint8),
                                    torch.full((32, 2), 121, dtype=torch.uint8)))
        self.assertTrue(torch.equal(qdata.view(torch.uint8),
                                    torch.full((32, 64), 0x7C, dtype=torch.uint8)))
        # A zero block keeps code 0 and zero qdata.
        qdata, scale = mxfp8_square_reference(torch.zeros((32, 32)), (0, 1))
        self.assertEqual(scale.view(torch.uint8).max().item(), 0)
        self.assertEqual(qdata.view(torch.uint8).max().item(), 0)
        # NaN blocks invalidate the scale (code 255) and the qdata (all NaN).
        qdata, scale = mxfp8_square_reference(torch.full((32, 32), float("nan")), (0, 1))
        self.assertEqual(scale.view(torch.uint8).min().item(), 255)
        self.assertTrue(torch.equal(qdata.view(torch.uint8),
                                    torch.full((32, 32), 0x7F, dtype=torch.uint8)))


class TestQuantizeTensorNpu(TestCase):
    """Real-device path: output placement, validation and byte-exact numerics."""

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    @SupportedDevices(["Ascend950"])
    def test_shapes(self):
        """qdata/scale dtypes and shapes hold on-device too."""
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for shape, dim in (((4, 128), (0, 1)), ((32, 128), (1, 0)),
                               ((2, 3, 96), (1, 2)), ((3, 64, 4), (0, 1)),
                               ((2, 32, 64), (2, 1))):
                with self.subTest(dtype=dtype, shape=shape, dim=dim):
                    x = torch.randn(shape, dtype=dtype).npu()
                    qdata, scale = quantize_tensor(x, dim=dim)
                    quant_axis = dim[1] % x.dim()
                    self.assertEqual(qdata.dtype, torch.float8_e4m3fn)
                    self.assertEqual(tuple(qdata.shape), shape)
                    self.assertTrue(qdata.is_npu)
                    self.assertEqual(scale.dtype, torch.float8_e8m0fnu)
                    expected_scale = list(shape)
                    expected_scale[quant_axis] = shape[quant_axis] // 32
                    self.assertEqual(tuple(scale.shape), tuple(expected_scale))
                    self.assertTrue(scale.is_npu)

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    @SupportedDevices(["Ascend950"])
    def test_negative_dims(self):
        """Negative axis specs normalize identically to positive ones on-device."""
        generator = torch.Generator().manual_seed(20261216)
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for shape, dim in (((4, 128), (-2, -1)), ((32, 128), (-1, -2)),
                               ((2, 3, 96), (-2, -1)), ((3, 64, 96), (0, -1)),
                               ((2, 32, 64), (-1, -2))):
                with self.subTest(dtype=dtype, shape=shape, dim=dim):
                    self.check_source(torch.randn(shape, dtype=dtype, generator=generator), dim)

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    @SupportedDevices(["Ascend950"])
    def test_meta_matches_device(self):
        """Meta shape/stride/dtype must match the real kernel (compile contract)."""
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for shape, dim in (((4, 128), (0, 1)), ((32, 128), (1, 0)),
                               ((2, 3, 96), (1, 2)), ((2, 32, 64), (2, 1)),
                               ((96, 3, 2), (2, 0))):
                with self.subTest(dtype=dtype, shape=shape, dim=dim):
                    meta_qdata, meta_scale = quantize_tensor(
                        torch.empty(shape, dtype=dtype, device="meta"), dim=dim)
                    qdata, scale = quantize_tensor(
                        torch.zeros(shape, dtype=dtype).npu(), dim=dim)
                    for meta_out, real_out in ((meta_qdata, qdata), (meta_scale, scale)):
                        self.assertEqual(tuple(meta_out.shape), tuple(real_out.shape))
                        self.assertEqual(tuple(meta_out.stride()), tuple(real_out.stride()))
                        self.assertEqual(meta_out.dtype, real_out.dtype)

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    @SupportedDevices(["Ascend950"])
    def test_empty_input(self):
        """Empty inputs (the CUDA suite's shape set) stay error-free on-device."""
        for shape, dim in (((0, 32), (0, 1)), ((32, 0), (0, 1)), ((0, 0), (0, 1)),
                           ((0, 32, 64), (1, 2)), ((2, 0, 32), (1, 2)),
                           ((2, 32, 0), (1, 2)), ((2, 0, 64, 128), (2, 3)),
                           ((2, 0), (0, 1))):
            for dtype in (torch.float16, torch.bfloat16, torch.float32):
                with self.subTest(shape=shape, dim=dim, dtype=dtype):
                    x = torch.empty(shape, dtype=dtype).npu()
                    qdata, scale = quantize_tensor(x, dim=dim)
                    quant_axis = dim[1] % x.dim()
                    expected_scale = list(shape)
                    expected_scale[quant_axis] = shape[quant_axis] // 32
                    self.assertEqual(tuple(qdata.shape), shape)
                    self.assertEqual(qdata.dtype, torch.float8_e4m3fn)
                    self.assertEqual(tuple(scale.shape), tuple(expected_scale))
                    self.assertEqual(scale.dtype, torch.float8_e8m0fnu)
                    self.assertEqual(qdata.numel(), 0)
                    self.assertEqual(scale.numel(), 0)

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    @SupportedDevices(["Ascend950"])
    def test_invalid_dtype(self):
        """fp8 inputs are rejected on-device."""
        x = torch.zeros((4, 128), dtype=torch.float8_e4m3fn).npu()
        with self.assertRaises(RuntimeError) as context:
            quantize_tensor(x)
        self.assertTrue("quantize_tensor supports only fp16, bf16, and fp32 input"
                        in str(context.exception))

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    @SupportedDevices(["Ascend950"])
    def test_invalid_format(self):
        """Non-mxfp8 format combinations are rejected on-device."""
        x = torch.zeros((4, 128), dtype=torch.float16).npu()
        with self.assertRaises(RuntimeError) as context:
            quantize_tensor(x, qdata_dtype=torch.float8_e5m2)
        self.assertTrue("unsupported quantization format" in str(context.exception))

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    @SupportedDevices(["Ascend950"])
    def test_invalid_dim(self):
        """Out-of-range and duplicate quant axes are rejected on-device."""
        x = torch.zeros((4, 128), dtype=torch.float16).npu()
        with self.assertRaises(RuntimeError) as context:
            quantize_tensor(x, dim=(0, 2))
        self.assertTrue("unsupported quantization dim" in str(context.exception))
        with self.assertRaises(RuntimeError) as context:
            quantize_tensor(x, dim=(0, 0))
        self.assertTrue("expected two distinct quantization axes" in str(context.exception))

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    @SupportedDevices(["Ascend950"])
    def test_invalid_swizzle(self):
        """Swizzle values outside {0, 1} are rejected on-device."""
        x = torch.zeros((4, 128), dtype=torch.float16).npu()
        with self.assertRaises(RuntimeError) as context:
            quantize_tensor(x, swizzle_type=2)
        self.assertTrue("unsupported swizzle type" in str(context.exception))

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    @SupportedDevices(["Ascend950"])
    def test_square_scaling_rejected(self):
        """Square blocks are rejected for compact scales on-device."""
        x = torch.zeros((4, 128), dtype=torch.float16).npu()
        with self.assertRaises(RuntimeError) as context:
            quantize_tensor(x, scaling_type_use_square_block_size=True)
        self.assertTrue("compact scales do not support square scaling" in str(context.exception))

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    @SupportedDevices(["Ascend950"])
    def test_axis_not_divisible(self):
        """Quant axes not divisible by 32 are rejected on-device."""
        x = torch.zeros((4, 100), dtype=torch.float16).npu()
        with self.assertRaises(RuntimeError) as context:
            quantize_tensor(x)
        self.assertTrue("must be divisible by 32" in str(context.exception))

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    @SupportedDevices(["Ascend950"])
    def test_swizzled_shapes(self):
        """Swizzled scales keep the packed d-block shape on-device."""
        x = torch.zeros((128, 128), dtype=torch.float16).npu()
        qdata, scale = quantize_tensor(x, swizzle_type=SWIZZLE_TYPE_32_4_4)
        self.assertEqual(tuple(qdata.shape), (128, 128))
        self.assertEqual(tuple(scale.shape), (1, 512))
        self.assertTrue(scale.is_npu)
        self.assertTrue(scale.is_contiguous())

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    @SupportedDevices(["Ascend950"])
    def test_square_shapes(self):
        """32x32 scales keep the packed d-block shape on-device."""
        x = torch.zeros((64, 128), dtype=torch.float16).npu()
        qdata, scale = quantize_tensor(x, swizzle_type=SWIZZLE_TYPE_32_4_4,
                                       scaling_type_use_square_block_size=True)
        self.assertEqual(tuple(qdata.shape), (64, 128))
        self.assertEqual(tuple(scale.shape), (1, 512))
        self.assertTrue(scale.is_npu)
        self.assertTrue(scale.is_contiguous())

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    @SupportedDevices(["Ascend950"])
    def test_square_axis_not_divisible(self):
        """A row axis not divisible by 32 is rejected for square scaling."""
        x = torch.zeros((30, 96), dtype=torch.float16).npu()
        with self.assertRaises(RuntimeError) as context:
            quantize_tensor(x, swizzle_type=SWIZZLE_TYPE_32_4_4,
                            scaling_type_use_square_block_size=True)
        self.assertTrue("divisible by 32" in str(context.exception))

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    @SupportedDevices(["Ascend950"])
    def test_dual_shapes(self):
        """Dual output shapes hold on-device; qdata stays contiguous."""
        x = torch.zeros((64, 128), dtype=torch.float16).npu()
        qdata_k, scale_k, qdata_m, scale_m = quantize_tensor_dual(
            x, dim=(0, 1), swizzle_type=SWIZZLE_TYPE_32_4_4)
        self.assertEqual(tuple(qdata_k.shape), (64, 128))
        self.assertEqual(tuple(qdata_m.shape), (64, 128))
        self.assertEqual(tuple(scale_k.shape), (1, 512))
        self.assertEqual(tuple(scale_m.shape), (512, 1))
        for tensor in (qdata_k, scale_k, qdata_m, scale_m):
            self.assertTrue(tensor.is_npu)
            self.assertTrue(tensor.is_contiguous())

    def check_source(self, source, dim, swizzle_type=SWIZZLE_TYPE_NO_SWIZZLE, square=False):
        """Quantize on NPU and compare qdata/scale byte-for-byte with the CPU oracle."""
        quant_axis = dim[1] % source.dim()
        if square:
            expected_qdata, compact_scale = mxfp8_square_reference(source, dim)
        else:
            expected_qdata, compact_scale = mxfp8_reference(source, quant_axis)
        expected_scale = (compact_scale if swizzle_type == SWIZZLE_TYPE_NO_SWIZZLE
                          else swizzle_scale(compact_scale, dim))
        qdata, scale = quantize_tensor(source.npu(), dim=dim, swizzle_type=swizzle_type,
                                       scaling_type_use_square_block_size=square)
        self.assertEqual(qdata.dtype, torch.float8_e4m3fn)
        self.assertEqual(tuple(qdata.shape), tuple(source.shape))
        self.assertEqual(scale.dtype, torch.float8_e8m0fnu)
        self.assertEqual(tuple(scale.shape), tuple(expected_scale.shape))
        self.assertTrue(torch.equal(qdata.cpu().view(torch.uint8), expected_qdata.view(torch.uint8)))
        self.assertTrue(torch.equal(scale.cpu().view(torch.uint8), expected_scale.view(torch.uint8)))

    def check_dual_pair(self, qdata, scale, source, dim):
        """Compare one dual pair with the swizzled CPU oracle."""
        expected_qdata, compact_scale = mxfp8_reference(source, dim[1] % source.dim())
        expected_scale = swizzle_scale(compact_scale, dim)
        self.assertEqual(tuple(qdata.shape), tuple(source.shape))
        self.assertEqual(tuple(scale.shape), tuple(expected_scale.shape))
        self.assertTrue(torch.equal(qdata.cpu().view(torch.uint8), expected_qdata.view(torch.uint8)))
        self.assertTrue(torch.equal(scale.cpu().view(torch.uint8), expected_scale.view(torch.uint8)))

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    @SupportedDevices(["Ascend950"])
    def test_mxfp8_precision(self):
        """Byte-exact results across dtypes, axis positions and edge-value profiles."""
        generator = torch.Generator().manual_seed(20261216)
        cases = (((4, 128), (0, 1)), ((32, 128), (1, 0)), ((2, 3, 96), (1, 2)),
                 ((3, 64, 4), (0, 1)), ((2, 32, 64), (2, 1)))
        for dtype, (shape, dim) in ((dtype, case)
                                    for dtype in (torch.float16, torch.bfloat16, torch.float32)
                                    for case in cases):
            info = torch.finfo(dtype)
            smallest = torch.nextafter(torch.tensor(0, dtype=dtype), torch.tensor(1, dtype=dtype)).item()
            # Profiles: random noise, zeros, negative zero, NaNs, representable bounds,
            # exact RNE tie values, and extreme magnitudes scaled by the dtype max.
            profiles = (
                torch.randn(shape, generator=generator),
                torch.zeros(shape), torch.full(shape, -0.0), torch.full(shape, float("nan")),
                torch.tensor([0., -0., float("nan"), float("inf"), -float("inf"),
                              info.max, -info.max, info.tiny, -info.tiny, smallest, -smallest]),
                torch.tensor([0.25, -0.25, 0.75, -0.75, 1.25, -1.25, 1.75, -1.75,
                              2.5, -2.5, 3.5, -3.5, 5., -5., 6., -6.]),
                (torch.rand(shape, generator=generator) * 2 - 1) * info.max,
            )
            for profile_index, values in enumerate(profiles):
                with self.subTest(dtype=dtype, shape=shape, dim=dim, profile=profile_index):
                    source = values.flatten().repeat(
                        math.ceil(math.prod(shape) / values.numel()))[:math.prod(shape)].reshape(shape).to(dtype)
                    self.check_source(source, dim)

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    @SupportedDevices(["Ascend950"])
    def test_mxfp8_large_shapes(self):
        """Tile-boundary shapes from the CUDA suite stay byte-exact on NPU."""
        generator = torch.Generator().manual_seed(20261216)
        for dtype, shape, dim in ((torch.bfloat16, (1024, 1152), (0, 1)),
                                  (torch.bfloat16, (2080, 2048), (0, 1)),
                                  (torch.float16, (2048, 4224), (0, 1)),
                                  (torch.bfloat16, (32896, 128), (0, 1))):
            with self.subTest(dtype=dtype, shape=shape, dim=dim):
                source = torch.randn(shape, dtype=dtype, generator=generator)
                self.check_source(source, dim)

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    @SupportedDevices(["Ascend950"])
    def test_mxfp8_swizzled_precision(self):
        """SWIZZLE_32_4_4 scales (incl. tile padding, batch axes, NaN/Inf) are byte-exact."""
        generator = torch.Generator().manual_seed(20261216)
        cases = ((torch.float16, (4, 128), (0, 1)), (torch.float16, (128, 128), (0, 1)),
                 (torch.bfloat16, (32, 128), (1, 0)), (torch.bfloat16, (256, 160), (0, 1)),
                 (torch.float32, (2, 96, 160), (1, 2)), (torch.float32, (224, 3, 2), (2, 0)))
        for dtype, shape, dim in cases:
            with self.subTest(dtype=dtype, shape=shape, dim=dim):
                source = torch.randn(shape, dtype=dtype, generator=generator)
                self.check_source(source, dim, swizzle_type=SWIZZLE_TYPE_32_4_4)
        for values in (torch.full((128, 128), float("nan")), torch.full((128, 128), float("inf")),
                       torch.zeros((96, 160)), torch.randn((32, 32), generator=generator)):
            with self.subTest(profile=values.abs().max().item() if values.numel() else 0):
                self.check_source(values.to(torch.float16), (0, 1),
                                  swizzle_type=SWIZZLE_TYPE_32_4_4)

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    @SupportedDevices(["Ascend950"])
    def test_mxfp8_square_precision(self):
        """32x32 block scales (incl. NaN/Inf blocks) are byte-exact."""
        generator = torch.Generator().manual_seed(20261216)
        cases = ((torch.float16, (64, 128), (0, 1)), (torch.bfloat16, (128, 64), (1, 0)),
                 (torch.float32, (96, 64), (0, 1)), (torch.float16, (2, 64, 96), (1, 2)),
                 (torch.bfloat16, (2, 96, 64), (2, 1)))
        for dtype, shape, dim in cases:
            with self.subTest(dtype=dtype, shape=shape, dim=dim):
                source = torch.randn(shape, dtype=dtype, generator=generator)
                self.check_source(source, dim, swizzle_type=SWIZZLE_TYPE_32_4_4, square=True)
        for values in (torch.full((64, 128), float("nan")), torch.full((64, 128), float("inf")),
                       torch.zeros((64, 96)), torch.randn((32, 64), generator=generator)):
            with self.subTest(profile=values.abs().max().item() if values.numel() else 0):
                self.check_source(values.to(torch.float16), (0, 1),
                                  swizzle_type=SWIZZLE_TYPE_32_4_4, square=True)

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    @SupportedDevices(["Ascend950"])
    def test_mxfp8_dual_precision(self):
        """Dual outputs equal two independent swizzled single-axis passes."""
        generator = torch.Generator().manual_seed(20261216)
        for dtype, shape, dim in ((torch.float16, (128, 64), (0, 1)),
                                  (torch.bfloat16, (64, 128), (1, 0)),
                                  (torch.float32, (2, 64, 128), (1, 2)),
                                  (torch.float16, (128, 2, 64), (2, 0))):
            with self.subTest(dtype=dtype, shape=shape, dim=dim):
                source = torch.randn(shape, dtype=dtype, generator=generator)
                qdata_k, scale_k, qdata_m, scale_m = quantize_tensor_dual(
                    source.npu(), dim=dim, swizzle_type=SWIZZLE_TYPE_32_4_4)
                self.check_dual_pair(qdata_k, scale_k, source, dim)
                self.check_dual_pair(qdata_m, scale_m, source, dim[::-1])

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    @SupportedDevices(["Ascend950"])
    def test_mxfp8_shared_semantic_contract(self):
        """The CUDA semantic battery (zero/subnormal/inf/nan/satfinite, RCEIL
        boundaries, underflow zero-sign) must hold byte-for-byte on NPU."""
        try:
            from torch.testing._internal.mxfp8_test_utils import (
                assert_mxfp8_semantics,
                make_mxfp8_semantic_cases,
            )
        except ImportError:
            self.skipTest("torch.testing._internal.mxfp8_test_utils unavailable")
        for input_dtype in (torch.float32, torch.bfloat16):
            with self.subTest(input_dtype=input_dtype):
                cases = make_mxfp8_semantic_cases(input_dtype, device="cpu")
                qdata, scale = quantize_tensor(cases.inputs.npu(), dim=(0, 1))
                assert_mxfp8_semantics(qdata, scale, cases)

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    @SupportedDevices(["Ascend950"])
    def test_mxfp8_strided_and_empty(self):
        """Non-contiguous input is copied before quantizing; empty input stays empty."""
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for shape, dim in (((4, 128), (0, 1)), ((3, 64, 4), (0, 1))):
                with self.subTest(dtype=dtype, shape=shape, dim=dim):
                    source = torch.linspace(-2, 2, math.prod(shape)).reshape(shape).to(dtype)
                    # Build a strided view so the kernel must normalize with contiguous().
                    storage = torch.empty((*shape[:-1], shape[-1] * 2), dtype=dtype, device="npu")
                    x = storage[..., 1::2]
                    x.copy_(source.npu())
                    expected_qdata, expected_scale = mxfp8_reference(source, dim[1] % source.dim())
                    qdata, scale = quantize_tensor(x, dim=dim)
                    self.assertTrue(torch.equal(qdata.cpu().view(torch.uint8),
                                                expected_qdata.view(torch.uint8)))
                    self.assertTrue(torch.equal(scale.cpu().view(torch.uint8),
                                                expected_scale.view(torch.uint8)))
            with self.subTest(dtype=dtype, empty=True):
                qdata, scale = quantize_tensor(torch.empty((2, 0), dtype=dtype).npu())
                self.assertEqual(qdata.numel(), 0)
                self.assertEqual(scale.numel(), 0)

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    @SupportedDevices(["Ascend950"])
    def test_empty_swizzled_square_dual(self):
        """Empty inputs keep the packed L byte shape for swizzled/square/dual
        on-device (upstream test_to_mx_rceil_empty / _dual_empty)."""
        for shape, dim in (((0, 32), (0, 1)), ((32, 0), (0, 1)), ((0, 0), (0, 1)),
                           ((0, 32, 64), (1, 2)), ((2, 0, 32), (1, 2)),
                           ((2, 32, 0), (1, 2)), ((2, 0, 64, 128), (2, 3))):
            with self.subTest(shape=shape, dim=dim):
                row_axis, quant_axis = (axis % len(shape) for axis in dim)
                row_size, quant_size = shape[row_axis], shape[quant_axis]
                packed = (row_size + 127) // 128 * ((quant_size // 32 + 3) // 4) * 512
                expected_k = list(shape)
                expected_k[row_axis] = 1
                expected_k[quant_axis] = packed
                x = torch.empty(shape, dtype=torch.bfloat16).npu()
                for square in (False, True):
                    qdata, scale = quantize_tensor(
                        x, dim=dim, swizzle_type=SWIZZLE_TYPE_32_4_4,
                        scaling_type_use_square_block_size=square)
                    self.assertEqual(tuple(qdata.shape), shape)
                    self.assertEqual(tuple(scale.shape), tuple(expected_k))
                    self.assertEqual(qdata.dtype, torch.float8_e4m3fn)
                    self.assertEqual(scale.dtype, torch.float8_e8m0fnu)
                    self.assertEqual(qdata.numel(), 0)
                    self.assertEqual(scale.numel(), 0)
                expected_m = list(shape)
                expected_m[quant_axis] = 1
                expected_m[row_axis] = (
                    (quant_size + 127) // 128 * ((row_size // 32 + 3) // 4) * 512)
                qdata_k, scale_k, qdata_m, scale_m = quantize_tensor_dual(
                    x, dim=dim, swizzle_type=SWIZZLE_TYPE_32_4_4)
                self.assertEqual(tuple(qdata_k.shape), shape)
                self.assertEqual(tuple(qdata_m.shape), shape)
                self.assertEqual(tuple(scale_k.shape), tuple(expected_k))
                self.assertEqual(tuple(scale_m.shape), tuple(expected_m))
                for tensor in (qdata_k, scale_k, qdata_m, scale_m):
                    self.assertEqual(tensor.numel(), 0)

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    @SupportedDevices(["Ascend950"])
    def test_transposed_input(self):
        """Transposed input views quantize to their logical shape byte-for-byte
        (upstream test_to_mx_rceil_transposed_input / _dual / _square)."""
        generator = torch.Generator().manual_seed(20261216)
        cases = (((64, 128), (0, 1), SWIZZLE_TYPE_32_4_4, False),
                 ((64, 128), (1, 0), SWIZZLE_TYPE_32_4_4, False),
                 ((64, 128), (1, 0), SWIZZLE_TYPE_NO_SWIZZLE, False),
                 ((2, 128, 64), (0, 1), SWIZZLE_TYPE_32_4_4, False),
                 ((64, 128), (1, 0), SWIZZLE_TYPE_32_4_4, True),
                 ((2, 64, 96), (1, 2), SWIZZLE_TYPE_32_4_4, True))
        for shape, dim, swizzle, square in cases:
            with self.subTest(shape=shape, dim=dim, swizzle=swizzle, square=square):
                values = torch.randn(shape, dtype=torch.float16, generator=generator)
                cpu_input = values.transpose(-2, -1)
                if square:
                    expected_qdata, compact_scale = mxfp8_square_reference(cpu_input, dim)
                else:
                    expected_qdata, compact_scale = mxfp8_reference(
                        cpu_input, dim[1] % cpu_input.dim())
                expected_scale = (compact_scale if swizzle == SWIZZLE_TYPE_NO_SWIZZLE
                                  else swizzle_scale(compact_scale, dim))
                # Feed the kernel a genuinely non-contiguous NPU view.
                storage = torch.empty_like(values).npu()
                storage.transpose(-2, -1).copy_(values.npu().transpose(-2, -1))
                x = storage.transpose(-2, -1)
                self.assertTrue(not x.is_contiguous())
                qdata, scale = quantize_tensor(x, dim=dim, swizzle_type=swizzle,
                                               scaling_type_use_square_block_size=square)
                self.assertTrue(torch.equal(qdata.cpu().view(torch.uint8),
                                            expected_qdata.view(torch.uint8)))
                self.assertTrue(torch.equal(scale.cpu().view(torch.uint8),
                                            expected_scale.view(torch.uint8)))
        for shape, dim in (((64, 128), (0, 1)), ((2, 128, 64), (1, 2))):
            with self.subTest(dual=True, shape=shape, dim=dim):
                values = torch.randn(shape, dtype=torch.bfloat16, generator=generator)
                cpu_input = values.transpose(-2, -1)
                storage = torch.empty_like(values).npu()
                storage.transpose(-2, -1).copy_(values.npu().transpose(-2, -1))
                x = storage.transpose(-2, -1)
                qdata_k, scale_k, qdata_m, scale_m = quantize_tensor_dual(
                    x, dim=dim, swizzle_type=SWIZZLE_TYPE_32_4_4)
                self.check_dual_pair(qdata_k, scale_k, cpu_input, dim)
                self.check_dual_pair(qdata_m, scale_m, cpu_input, dim[::-1])

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    @SupportedDevices(["Ascend950"])
    def test_strided_swizzled(self):
        """A strided NPU view quantizes to the packed swizzled oracle (upstream
        test_to_mx_rceil_strided_input_fallback)."""
        generator = torch.Generator().manual_seed(20261216)
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                source = torch.randn(64, 256, dtype=dtype, generator=generator)[:, ::2]
                storage = torch.empty((64, 256), dtype=dtype, device="npu")
                storage[:, ::2].copy_(source.npu())
                x = storage[:, ::2]
                self.assertTrue(not x.is_contiguous())
                expected_qdata, compact_scale = mxfp8_reference(source.contiguous(), 1)
                expected_scale = swizzle_scale(compact_scale, (0, 1))
                qdata, scale = quantize_tensor(x, swizzle_type=SWIZZLE_TYPE_32_4_4)
                self.assertTrue(torch.equal(qdata.cpu().view(torch.uint8),
                                            expected_qdata.view(torch.uint8)))
                self.assertTrue(torch.equal(scale.cpu().view(torch.uint8),
                                            expected_scale.view(torch.uint8)))

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    @SupportedDevices(["Ascend950"])
    def test_batch_transpose_strides(self):
        """Transposing a batch axis commutes with quantization (upstream
        test_to_mx_rceil_batch_axis_transpose_strides)."""
        input = torch.randn(2, 256, 128, 3, dtype=torch.bfloat16)
        for dim, swizzle in (((1, 2), SWIZZLE_TYPE_32_4_4), ((2, 1), SWIZZLE_TYPE_32_4_4),
                             ((1, 2), SWIZZLE_TYPE_NO_SWIZZLE)):
            with self.subTest(dim=dim, swizzle=swizzle):
                outputs = quantize_tensor(input.npu(), dim=dim, swizzle_type=swizzle)
                transposed_outputs = quantize_tensor(
                    input.transpose(0, 3).npu(), dim=dim, swizzle_type=swizzle)
                for output, transposed in zip(outputs, transposed_outputs):
                    self.assertTrue(torch.equal(
                        output.cpu().view(torch.uint8),
                        transposed.transpose(0, 3).cpu().view(torch.uint8)))

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    @SupportedDevices(["Ascend950"])
    def test_nd_mxfp8_bytes(self):
        """Every upstream nd layout x {k_compact, k_swizzled, m_swizzled,
        k_square} byte-matches the CPU oracle (upstream test_to_mx_rceil_nd).

        NPU normalizes every layout to a contiguous permute (no TMA no-copy
        path), so CUDA's stride/no-copy assertions do not apply; the batch
        axis order, interleaved axes and both dim orientations are exercised."""
        generator = torch.Generator().manual_seed(20261216)
        for name in _ND_SINGLE_LAYOUTS:
            source, axes = _nd_source(name, generator)
            for mode in ("k_compact", "k_swizzled", "m_swizzled", "k_square"):
                with self.subTest(layout=name, mode=mode):
                    dim = axes[::-1] if mode == "m_swizzled" else axes
                    self.check_source(
                        source, dim,
                        swizzle_type=(SWIZZLE_TYPE_32_4_4 if mode != "k_compact"
                                      else SWIZZLE_TYPE_NO_SWIZZLE),
                        square=(mode == "k_square"))

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    @SupportedDevices(["Ascend950"])
    def test_nd_dual_bytes(self):
        """Every upstream dual nd layout byte-matches the swizzled single-axis
        oracle in both orientations (upstream test_to_mx_rceil_nd_dual)."""
        generator = torch.Generator().manual_seed(20261216)
        for name in _ND_DUAL_LAYOUTS:
            source, axes = _nd_source(name, generator)
            for dim in (axes, axes[::-1]):
                with self.subTest(layout=name, dim=dim):
                    qdata_k, scale_k, qdata_m, scale_m = quantize_tensor_dual(
                        source.npu(), dim=dim, swizzle_type=SWIZZLE_TYPE_32_4_4)
                    self.check_dual_pair(qdata_k, scale_k, source, dim)
                    self.check_dual_pair(qdata_m, scale_m, source, dim[::-1])

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    @SupportedDevices(["Ascend950"])
    def test_torch_compile(self):
        """torch.compile traces the op through the meta impl (upstream
        test_quantize_tensor_compile / _dual_compile). This env's inductor
        needs triton/torchnpugen, which are not installed, so the graph is
        traced fullgraph and executed with the eager backend (no torchair
        codegen): the assertion is that dynamo traces the op via its meta
        registration and the numerics are unchanged."""
        generator = torch.Generator().manual_seed(20261216)

        def single(x):
            return quantize_tensor(x, swizzle_type=SWIZZLE_TYPE_32_4_4)

        def dual(x):
            return quantize_tensor_dual(x, swizzle_type=SWIZZLE_TYPE_32_4_4)

        for name, fn in (("single", single), ("dual", dual)):
            with self.subTest(fn=name):
                input = torch.randn((160, 192), dtype=torch.bfloat16, generator=generator)
                expected = fn(input.npu())
                actual = torch.compile(fn, backend="eager", fullgraph=True)(input.npu())
                for got, reference in zip(actual, expected):
                    self.assertTrue(torch.equal(got.cpu().view(torch.uint8),
                                                reference.cpu().view(torch.uint8)))

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    @SupportedDevices(["Ascend950"])
    def test_torch_compile_variants(self):
        """transposed x square compile variants (upstream
        test_quantize_tensor_compile); same eager-backend contract as
        test_torch_compile."""
        generator = torch.Generator().manual_seed(20261216)
        data = torch.randn((160, 160), dtype=torch.bfloat16, generator=generator)

        def quant(x, square):
            return quantize_tensor(x, swizzle_type=SWIZZLE_TYPE_32_4_4,
                                   scaling_type_use_square_block_size=square)

        for transposed, square in ((False, False), (True, False),
                                   (False, True), (True, True)):
            with self.subTest(transposed=transposed, square=square):
                api_input = data.t() if transposed else data
                fn = lambda x, square=square: quant(x, square)
                expected = fn(api_input.npu())
                actual = torch.compile(fn, backend="eager", fullgraph=True)(api_input.npu())
                for got, reference in zip(actual, expected):
                    self.assertTrue(torch.equal(got.cpu().view(torch.uint8),
                                                reference.cpu().view(torch.uint8)))

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    @SupportedDevices(["Ascend950"])
    def test_torch_compile_nd(self):
        """5D interleaved single+dual compile (upstream
        test_quantize_tensor_nd_compile)."""
        generator = torch.Generator().manual_seed(20261216)

        def quant(x):
            return (quantize_tensor(x, dim=(1, 3), swizzle_type=SWIZZLE_TYPE_32_4_4),
                    quantize_tensor_dual(x, dim=(3, 1), swizzle_type=SWIZZLE_TYPE_32_4_4))

        input = torch.randn((2, 64, 3, 128, 4), dtype=torch.bfloat16, generator=generator)
        expected = [tensor for pair in quant(input.npu()) for tensor in pair]
        actual = [tensor for pair in torch.compile(
            quant, backend="eager", fullgraph=True)(input.npu()) for tensor in pair]
        for got, reference in zip(actual, expected):
            self.assertTrue(torch.equal(got.cpu().view(torch.uint8),
                                        reference.cpu().view(torch.uint8)))

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    @SupportedDevices(["Ascend950"])
    def test_scaled_mm_blockwise(self):
        """End-to-end MXFP8 GEMM (upstream test_quantize_tensor_scaled_mm):
        SWIZZLE_32_4_4 output feeds _scaled_mm, which dequantizes both operands
        in fp32 and accumulates a bf16 GEMM (fp32 accumulation inside the
        kernel; CANN has no blockwise MX QuantMatmul)."""
        generator = torch.Generator().manual_seed(20261216)
        for dtype in (torch.bfloat16, torch.float16):
            for m, k, n in ((128, 256, 192), (64, 128, 64), (256, 512, 128)):
                with self.subTest(dtype=dtype, shape=(m, k, n)):
                    mat_a = torch.randn((m, k), dtype=dtype, generator=generator)
                    mat_b = torch.randn((k, n), dtype=dtype, generator=generator)
                    qa, sa = quantize_tensor(mat_a.npu(), swizzle_type=SWIZZLE_TYPE_32_4_4)
                    # CUDA quantizes B^T (per-N scales) and passes qb.t() as mat_b.
                    qb, sb = quantize_tensor(mat_b.t().npu(), swizzle_type=SWIZZLE_TYPE_32_4_4)
                    out = torch._scaled_mm(qa, qb.t(), sa, sb, out_dtype=torch.float16)
                    self.assertEqual(out.dtype, torch.float16)
                    self.assertEqual(tuple(out.shape), (m, n))
                    expected = mat_a.float() @ mat_b.float()
                    snr_db = 20.0 * math.log10(
                        expected.norm().item() / (expected - out.float().cpu()).norm().item())
                    self.assertGreater(snr_db, 15.0)

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    @SupportedDevices(["Ascend950"])
    def test_scaled_mm_blockwise_clamp(self):
        """Blocks near the fp32 limit dequantize above the bf16 finite range
        (E8M0 code 247 -> scale 2^120); the bf16 path saturates them so the
        GEMM never sees inf inputs. Extreme rows land in the same overflow
        zone as CUDA's MX GEMM; healthy rows must stay finite and accurate."""
        generator = torch.Generator().manual_seed(20261217)
        m, k, n = 64, 64, 32
        mat_a = torch.randn((m, k), dtype=torch.float32, generator=generator)
        mat_a[0, :32] = 3.4e38  # fp32-finite; amax -> code 247, dequant > bf16 max
        mat_b = torch.randn((k, n), dtype=torch.float32, generator=generator)
        qa, sa = quantize_tensor(mat_a.npu(), swizzle_type=SWIZZLE_TYPE_32_4_4)
        qb, sb = quantize_tensor(mat_b.t().npu(), swizzle_type=SWIZZLE_TYPE_32_4_4)
        out = torch._scaled_mm(qa, qb.t(), sa, sb, out_dtype=torch.float16)
        self.assertEqual(tuple(out.shape), (m, n))
        expected = mat_a.float() @ mat_b.float()
        healthy = out[32:].float().cpu()
        self.assertTrue(healthy.isfinite().all())
        snr_db = 20.0 * math.log10(
            expected[32:].norm().item() / (expected[32:] - healthy).norm().item())
        self.assertGreater(snr_db, 15.0)

    @unittest.skipUnless(_HAS_QUANTIZE_TENSOR, "aten::_quantize_tensor not available in this torch version")
    @SupportedDevices(["Ascend950"])
    def test_scaled_mm_blockwise_validation(self):
        """Blockwise _scaled_mm keeps CUDA's constraints: no mixed scale types
        and fp16/bf16 output only."""
        mat_a = torch.randn((128, 256), dtype=torch.bfloat16).npu()
        mat_b = torch.randn((256, 192), dtype=torch.bfloat16).npu()
        qa, sa = quantize_tensor(mat_a, swizzle_type=SWIZZLE_TYPE_32_4_4)
        qb, sb = quantize_tensor(mat_b.t(), swizzle_type=SWIZZLE_TYPE_32_4_4)
        row_scale = torch.ones((128, 1), dtype=torch.float32).npu()
        with self.assertRaises(RuntimeError) as context:
            torch._scaled_mm(qa, qb.t(), row_scale, sb, out_dtype=torch.float16)
        self.assertTrue("Mixing scale types is not supported" in str(context.exception))
        with self.assertRaises(RuntimeError) as context:
            torch._scaled_mm(qa, qb.t(), sa, sb, out_dtype=torch.float32)
        self.assertTrue("blockwise _scaled_mm supports only fp16 or bf16 output"
                        in str(context.exception))


if __name__ == "__main__":
    run_tests()
