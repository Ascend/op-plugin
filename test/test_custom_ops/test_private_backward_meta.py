# Copyright (c) 2026 Huawei Technologies Co., Ltd
# All rights reserved.
# Licensed under the BSD 3-Clause License.

# Fake/eager metadata parity for private backward operators.

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.testing._internal.common_utils import (
    TestCase,
    run_tests,
    parametrize,
    instantiate_parametrized_tests,
)

import torch_npu  # noqa: F401 -- loads the op-plugin Meta registrations


# Empty FFT inputs are supported by fft_input_is_empty from PyTorch 2.15
# (including 2.15 dev/nightly builds).
_SUPPORTS_EMPTY_FFT = tuple(int(part) for part in torch.__version__.split(".")[:2]) >= (2, 15)


def _complex(*shape, dtype=torch.float32):
    # torch.randn(..., dtype=complex) goes through normal_, which aclnn does
    # not support for complex dtypes on this SoC; build it from a real pair.
    return torch.view_as_complex(torch.randn(*shape, 2, device="npu", dtype=dtype)).clone()


class TestNpuPrivateMeta(TestCase):
    """Private backward ops must have a Meta/fake impl, and it must agree with
    what eager actually returns on the device. A wrong shape or dtype silently
    mis-sizes compiled buffers, so each case asserts the declared metadata
    against the real eager output; no assertion or tolerance was relaxed by the
    migration.
    """

    OP_NAMES = tuple(name for name in (
        "npu_renorm_backward",
        "stft_backward",
        "fft_r2c_backward",
        "fft_c2r_backward",
        "repeat_interleave_backward_tensor",
    ) if hasattr(torch.ops.npu, name))

    def _args(self, op_name):
        if op_name == "npu_renorm_backward":
            self_t = torch.randn(5, 5, 5, device="npu")
            return (torch.randn(5, 5, 5, device="npu"), self_t, 2, 1, 0.5)
        if op_name == "stft_backward":
            return (
                _complex(2, 9, 17),
                torch.randn(2, 80, device="npu"),
                16,
                4,
                16,
                torch.hann_window(16, dtype=torch.float32, device="npu"),
                False,
                True,
                True,
            )
        if op_name == "fft_r2c_backward":
            return (_complex(17), [0], 2, True, 32)
        if op_name == "fft_c2r_backward":
            return (torch.randn(32, device="npu"), [0], 2)
        if op_name == "repeat_interleave_backward_tensor":
            return (
                torch.randn(6, 4, device="npu"),
                torch.randn(3, 4, device="npu"),
                torch.tensor([1, 2, 3], device="npu"),
                0,
            )
        raise AssertionError(f"no args for {op_name}")

    def test_meta_impls_registered_on_plain_import(self):
        # Plain `import torch_npu` above must be enough to register the Meta
        # impls; the test deliberately does not import inductor or call
        # register_inductor_npu().
        for name in self.OP_NAMES:
            qual = f"npu::{name}"
            self.assertTrue(
                torch._C._dispatch_has_kernel_for_dispatch_key(qual, "Meta"),
                f"{qual} has no Meta kernel after plain `import torch_npu`",
            )

    @parametrize("op_name", OP_NAMES)
    def test_fake_metadata_matches_eager(self, op_name):
        op = getattr(torch.ops.npu, op_name).default
        args = self._args(op_name)
        real = op(*args)

        with FakeTensorMode(allow_non_fake_inputs=True):
            fake = op(*args)

        self.assertEqual(fake.shape, real.shape)
        self.assertEqual(fake.dtype, real.dtype)
        self.assertEqual(fake.device, real.device)
        self.assertEqual(fake.stride(), real.stride())

    @parametrize("complex_input", [False, True])
    @parametrize("batched", [False, True])
    @parametrize("return_complex", [False, True])
    @parametrize("noncontiguous", [False, True])
    def test_stft_backward_metadata(self, complex_input, batched, return_complex, noncontiguous):
        shape = (2, 80) if batched else (80,)
        storage_shape = (80, 2) if batched and noncontiguous else (160,) if noncontiguous else shape
        self_t = _complex(*storage_shape) if complex_input else torch.randn(*storage_shape, device="npu")
        if noncontiguous:
            self_t = self_t.t() if batched else self_t[::2]
        freq = 16 if complex_input else 9
        grad_shape = (2, freq, 17) if batched else (freq, 17)
        grad = _complex(*grad_shape)
        if not return_complex:
            grad = torch.view_as_real(grad)
        args = (
            grad, self_t, 16, 4, 16,
            torch.hann_window(16, dtype=torch.float32, device="npu"),
            False, not complex_input, return_complex,
        )
        op = torch.ops.npu.stft_backward.default
        real = op(*args)
        with FakeTensorMode(allow_non_fake_inputs=True):
            fake = op(*args)

        # The private eager kernel retains two singleton dimensions for 1-D
        # input; its fake result must describe that existing output geometry.
        expected_shape = shape if batched else (1, 1, *shape)
        self.assertEqual(real.shape, torch.Size(expected_shape))
        self.assertEqual(real.dtype, self_t.dtype)
        self.assertEqual(fake.shape, real.shape)
        self.assertEqual(fake.dtype, real.dtype)
        self.assertEqual(fake.device, real.device)
        self.assertEqual(fake.stride(), real.stride())

    def test_fft_r2c_backward_onesided_false_keeps_grad_shape(self):
        # onesided=False takes the other branch of the eager kernel: no
        # zero-padding back to last_dim_size, so the shape stays grad's.
        op = torch.ops.npu.fft_r2c_backward.default
        args = (_complex(32), [0], 0, False, 32)
        real = op(*args)
        with FakeTensorMode(allow_non_fake_inputs=True):
            fake = op(*args)
        self.assertEqual(real.shape, torch.Size([32]))
        self.assertEqual(real.dtype, torch.float32)
        self.assertEqual(fake.shape, real.shape)
        self.assertEqual(fake.dtype, real.dtype)

    # grad layout, transformed dims, onesided, last_dim_size.
    # `stride=None` means a contiguous grad; a stride tuple is applied with
    # as_strided so the non-contiguous input orders the output axes.
    R2C_LAYOUT_CASES = (
        ((17,), None, [0], True, 32),          # review repro: pads 17 -> 32
        ((17,), None, [0], True, 33),
        ((32,), None, [0], True, 32),          # no padding, grad is transformed
        ((32,), None, [0], False, 32),
        ((4, 17), None, [1], True, 32),
        ((17, 4), None, [0], True, 32),
        ((8, 17), None, [0, 1], True, 32),
        ((17, 8), None, [1, 0], True, 32),
        ((4, 32), None, [1], False, 32),
        ((2, 17, 3), None, [1], True, 32),
        ((2, 3, 17), None, [2], True, 32),
        ((2, 5, 17), None, [1, 2], True, 32),
        ((2, 17, 5), None, [2, 1], True, 32),
        ((3, 5, 17), None, [0, 1, 2], True, 32),
        ((4, 17), (1, 4), [1], True, 32),
        ((4, 32), (1, 4), [1], True, 32),
        ((2, 3, 17), (3, 1, 6), [2], True, 32),
        ((2, 3, 32), (32, 64, 1), [2], True, 32),
        ((2, 4, 32), (128, 32, 1), [1, 2], False, 32),
        ((0, 17), None, [1], True, 32),        # empty input
        ((4, 1), None, [1], True, 1),          # single-element transform
        ((4, 1), None, [1], True, 2),
        # Batch axes whose input strides tie: the kernel's axis order then
        # uses axis numbers to break ties in both native FFT paths.
        ((2, 1, 32), None, [2], True, 32),     # size-1 batch axis
        ((2, 1, 17), None, [2], True, 32),     # ... and zero-padded
        ((1, 2, 32), None, [2], True, 32),
        ((2, 3, 32, 1), None, [2], True, 32),
        ((2, 1, 1, 32), None, [3], True, 32),
        ((2, 1, 3, 32), None, [3], True, 32),
        ((2, 1, 1, 1, 32), None, [4], True, 32),
        ((2, 1, 3, 1, 32), None, [4], True, 32),
        ((2, 1, 2, 1, 2, 32), None, [5], True, 32),
        # 7-D is the deepest the eager kernel can run: it views the complex
        # input as one more float axis, and the 9-D copy that a 8-D input needs
        # is rejected by aclnnInplaceCopy.
        ((2, 1, 1, 2, 1, 2, 32), None, [6], True, 32),
        ((2, 1, 1, 32, 1, 3), None, [3], True, 32),
        ((2, 1, 4, 1, 8), None, [2, 4], False, 8),
        ((2, 3, 32), (0, 0, 1), [2], False, 32),    # expanded batch axes tie
        ((2, 3, 32), (0, 32, 1), [2], False, 32),
        ((2, 4, 32), (32, 0, 1), [1, 2], False, 32),  # expanded signal axis
        # Review cases: eager skips the permuting code for an empty transform
        # and for a single length-1 transform, and returns the plain
        # contiguous buffer instead.
        ((17, 0, 4), None, [0], True, 32),     # empty batch, zero-padded
        ((2, 0, 3), None, [2], False, 3),      # empty batch, not padded
        ((1, 4), None, [0], False, 1),         # length-1 transform, not the last axis
        ((1, 4), None, [0], True, 2),          # ... and the padded counterpart
        # Two batch axes with equal strides: the layout used to depend on which
        # backend ran (aclnn vs ASDSIP), now both order tied axes by index.
        ((2, 3, 32), (32, 32, 1), [2], False, 32),
        ((2, 3, 32), (32, 32, 1), [2], True, 32),
    )

    if not _SUPPORTS_EMPTY_FFT:
        R2C_LAYOUT_CASES = tuple(case for case in R2C_LAYOUT_CASES if 0 not in case[0])

    @parametrize("case", R2C_LAYOUT_CASES, name_fn=lambda case: "_".join(
        [*(str(s) for s in case[0]),
         "s" + "x".join(str(s) for s in case[1]) if case[1] else "contig",
         "d" + "".join(str(d) for d in case[2]),
         "onesided" if case[3] else "twosided", "n" + str(case[4])]))
    def test_fft_r2c_backward_strides_match_eager(self, case):
        # The eager kernel ends in at::real() of the c2c buffer, so the output
        # is a strided view, not a contiguous tensor. Declaring it contiguous
        # makes compiled consumers read the wrong elements, so the fake result
        # must carry the same strides eager does.
        shape, stride, dim, onesided, last_dim_size = case
        numel = 1
        for size in shape:
            numel *= size
        grad = _complex(numel + 1024)
        grad = grad.as_strided(shape, stride, 0) if stride else grad[:numel].clone().view(shape)

        op = torch.ops.npu.fft_r2c_backward.default
        args = (grad, dim, 0, onesided, last_dim_size)
        real = op(*args)
        with FakeTensorMode(allow_non_fake_inputs=True):
            fake = op(*args)

        self.assertEqual(fake.shape, real.shape)
        self.assertEqual(fake.dtype, real.dtype)
        self.assertEqual(fake.stride(), real.stride())

    def test_fft_c2r_backward_halves_the_last_transformed_dim(self):
        # n -> n // 2 + 1 along dim[-1] only, and the dtype turns complex.
        op = torch.ops.npu.fft_c2r_backward.default
        for dim, expected in (
            ([0, 1], torch.Size([4, 5])),
            ([1], torch.Size([4, 5])),
            ([0], torch.Size([3, 8])),
        ):
            args = (torch.randn(4, 8, device="npu"), dim, 2)
            real = op(*args)
            with FakeTensorMode(allow_non_fake_inputs=True):
                fake = op(*args)
            self.assertEqual(real.shape, expected)
            self.assertEqual(real.dtype, torch.complex64)
            self.assertEqual(fake.shape, real.shape)
            self.assertEqual(fake.dtype, real.dtype)
            self.assertEqual(fake.stride(), real.stride())

    def test_fft_c2r_backward_strides_match_for_expanded_input(self):
        grad = torch.randn(1, 1, 5, 1, device="npu").expand(3, 4, 5, 6)
        op = torch.ops.npu.fft_c2r_backward.default
        for dims in ([1], [1, 3]):
            real = op(grad, dims, 0)
            with FakeTensorMode(allow_non_fake_inputs=True):
                fake = op(grad, dims, 0)
            self.assertEqual(fake.shape, real.shape)
            self.assertEqual(fake.stride(), real.stride())

    def test_stft_backward_mixed_dtype(self):
        op = torch.ops.npu.stft_backward.default
        args = (_complex(2, 9, 17), torch.randn(2, 80, device="npu", dtype=torch.float16),
                16, 4, 16, torch.hann_window(16, device="npu", dtype=torch.float32), False, True, True)
        real = op(*args)
        with FakeTensorMode(allow_non_fake_inputs=True):
            fake = op(*args)
        self.assertEqual(real.dtype, torch.float32)
        self.assertEqual(fake.dtype, real.dtype)
        self.assertEqual(fake.shape, real.shape)
        self.assertEqual(fake.stride(), real.stride())

    @parametrize("win_length,expected_dtype", [
        (8, torch.float64),
        (16, torch.float32),
    ])
    def test_stft_backward_implicit_window_dtype(self, win_length, expected_dtype):
        # When window is None and win_length < n_fft, StftKernelNpuOpApi.cpp
        # builds a padded window with self.options(), promoting grad_input's
        # dtype with self.dtype; when win_length == n_fft no window is built.
        op = torch.ops.npu.stft_backward.default
        self_t = torch.randn(2, 80, dtype=torch.float64).npu()
        args = (_complex(2, 9, 5), self_t, 16, 16, win_length, None, False, True, True)
        real = op(*args)
        with FakeTensorMode(allow_non_fake_inputs=True):
            fake = op(*args)
        self.assertEqual(real.dtype, expected_dtype)
        self.assertEqual(fake.dtype, real.dtype)
        self.assertEqual(fake.shape, real.shape)
        self.assertEqual(fake.stride(), real.stride())

    C2R_LAYOUT_CASES = (
        ((4, 32), None, [1]), ((4, 128), None, [1]),
        ((4, 129), None, [1]), ((4, 130), None, [1]),
        ((4, 131), None, [1]), ((4, 256), None, [1]),
        ((4, 512), None, [1]), ((4, 1024), None, [1]),
        ((256,), None, [0]), ((2, 3, 256), None, [2]),
        ((256, 4), None, [0]), ((2, 3, 256), (256, 256, 1), [2]),
        ((1, 4), None, [0]), ((4, 1), None, [1]),
    )

    @parametrize("case", C2R_LAYOUT_CASES)
    @parametrize("dtype", [torch.float16, torch.float32])
    def test_fft_c2r_backward_layout(self, case, dtype):
        self._check_fft_c2r_backward_layout(case, dtype)

    def _check_fft_c2r_backward_layout(self, case, dtype):
        shape, strides, dims = case
        grad = torch.randn(*shape, device="npu", dtype=dtype)
        if strides is not None:
            grad = grad.as_strided(shape, strides)
        op = torch.ops.npu.fft_c2r_backward.default
        real = op(grad, dims, 2)
        with FakeTensorMode(allow_non_fake_inputs=True):
            fake = op(grad, dims, 2)
        self.assertEqual(fake.shape, real.shape)
        self.assertEqual(fake.dtype, real.dtype)
        self.assertEqual(fake.stride(), real.stride())

    if _SUPPORTS_EMPTY_FFT:
        def test_fft_c2r_backward_empty_layout(self):
            # Use float32: empty ComplexHalf initialization is a separate
            # aclnnInplaceZero capability boundary, not a layout contract.
            self._check_fft_c2r_backward_layout(((2, 0, 256), None, [2]), torch.float32)

        @parametrize("complex_input", [False, True])
        def test_stft_backward_empty_layout(self, complex_input):
            self_t = _complex(80, 0).t() if complex_input else torch.randn(80, 0, device="npu").t()
            freq = 16 if complex_input else 9
            args = (_complex(0, freq, 17), self_t, 16, 4, 16,
                    torch.hann_window(16, device="npu", dtype=torch.float32), False, not complex_input, True)
            op = torch.ops.npu.stft_backward.default
            real = op(*args)
            with FakeTensorMode(allow_non_fake_inputs=True):
                fake = op(*args)
            self.assertEqual(fake.shape, real.shape)
            self.assertEqual(fake.dtype, real.dtype)
            self.assertEqual(fake.stride(), real.stride())

    if hasattr(torch.ops.npu, "npu_renorm_backward"):
        def test_renorm_backward_broadcast_mixed_dtype(self):
            args = (torch.randn(2, 3, device="npu", dtype=torch.float32),
                    torch.randn(1, 3, device="npu", dtype=torch.float16), 2, 1, 0.5)
            op = torch.ops.npu.npu_renorm_backward.default
            real = op(*args)
            with FakeTensorMode(allow_non_fake_inputs=True):
                fake = op(*args)
            self.assertEqual(fake.shape, real.shape)
            self.assertEqual(fake.dtype, real.dtype)
            self.assertEqual(fake.stride(), real.stride())

    @parametrize("dim", [0, None])
    @parametrize("dtype", [torch.float32, torch.int32, torch.bool])
    def test_repeat_interleave_backward_one_repeat(self, dim, dtype):
        grad_shape = (6, 4) if dim == 0 else (24,)
        if dtype.is_floating_point:
            self_t = torch.randn(3, 4, device="npu", dtype=dtype)
            grad = torch.randn(*grad_shape, device="npu", dtype=dtype)
        else:
            self_t = torch.zeros(3, 4, device="npu", dtype=dtype)
            grad = torch.ones(*grad_shape, device="npu", dtype=dtype)
        args = (grad, self_t, torch.tensor([2], device="npu"), dim)
        op = torch.ops.npu.repeat_interleave_backward_tensor.default
        real = op(*args)
        with FakeTensorMode(allow_non_fake_inputs=True):
            fake = op(*args)
        expected_dtype = dtype if dtype.is_floating_point else torch.int64
        self.assertEqual(real.dtype, expected_dtype)
        self.assertEqual(fake.shape, real.shape)
        self.assertEqual(fake.dtype, real.dtype)
        self.assertEqual(fake.stride(), real.stride())


instantiate_parametrized_tests(TestNpuPrivateMeta)

if __name__ == "__main__":
    run_tests()
