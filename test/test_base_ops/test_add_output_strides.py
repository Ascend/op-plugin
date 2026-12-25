import unittest

import torch


class TestAddOutputStrides(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch_npu
        except ModuleNotFoundError as error:
            if error.name != "torch_npu":
                raise
            raise unittest.SkipTest("NPU backend is not installed") from error
        if not torch_npu.npu.is_available():
            raise unittest.SkipTest("NPU device is not available")

    def _inputs(self, dtype, device):
        if dtype == torch.bool:
            base = (torch.arange(100).reshape(10, 10) % 2 == 0).to(device)
        else:
            vals = torch.arange(100).reshape(10, 10) % 7 - 3
            base = vals.to(dtype).to(device)
        return (
            base[:5, :5].contiguous().t(),
            base[::2, ::2],
            base[:1, :5].t(),
            base[:0, :5].t(),
            base[:1, :5].expand(3, 5),
            base[0, 0],
        )

    def _assert_output(self, actual, expected):
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertEqual(actual.stride(), expected.stride())
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)

    def test_add_output_strides(self):
        dtypes = (
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.complex64,
        )
        for dtype in dtypes:
            for x in self._inputs(dtype, "npu"):
                with self.subTest(
                    dtype=dtype, shape=x.shape, stride=x.stride()
                ):
                    y = torch.ones_like(x.contiguous())
                    self._assert_output(
                        torch.add(x, y), torch.add(x.cpu(), y.cpu())
                    )
                    self._assert_output(
                        torch.add(x, y, alpha=2),
                        torch.add(x.cpu(), y.cpu(), alpha=2),
                    )

    def test_add_bool_output_strides(self):
        for x in self._inputs(torch.bool, "npu"):
            y = torch.zeros_like(x.contiguous())
            for alpha in (True, False):
                with self.subTest(
                    shape=x.shape, stride=x.stride(), alpha=alpha
                ):
                    self._assert_output(
                        torch.add(x, y, alpha=alpha),
                        torch.add(x.cpu(), y.cpu(), alpha=alpha),
                    )

    def test_add_promotion_and_cpu_scalars(self):
        x = self._inputs(torch.float16, "npu")[0]
        operands = (
            (x, torch.arange(5, dtype=torch.float32).npu()),
            (x, torch.ones(5, 5, dtype=torch.float32).npu()),
            (x, torch.tensor(2.0)),
            (torch.tensor(2.0), x),
        )
        for left, right in operands:
            with self.subTest(
                left=left.dtype,
                right=right.dtype,
                left_device=left.device,
                right_device=right.device,
            ):
                self._assert_output(
                    torch.add(left, right),
                    torch.add(left.cpu(), right.cpu()),
                )

    def test_add_wrapped_scalar_paths(self):
        x = self._inputs(torch.float32, "npu")[0]
        # Wrapped scalar on right (aclnnAdds) and left (aclnnAddV3 / aclnnAdd)
        self._assert_output(x + 2.0, x.cpu() + 2.0)
        self._assert_output(2.0 + x, 2.0 + x.cpu())

    def test_add_invalid_alpha(self):
        x = torch.ones(2, dtype=torch.int32, device="npu")
        with self.assertRaisesRegex(RuntimeError, "alpha"):
            torch.add(x, x, alpha=0.5)
        with self.assertRaisesRegex(RuntimeError, "Boolean alpha"):
            torch.add(x, x, alpha=True)
        with self.assertRaisesRegex(
            RuntimeError,
            "Expected all tensors to be on the same device. "
            "Expected NPU tensor, please check whether the input tensor "
            "device is correct.",
        ):
            torch.add(torch.ones(2), torch.ones(2, device="npu"))
        out = torch.empty((0,), dtype=torch.int32, device="npu")
        before = (
            out.data_ptr(),
            out.untyped_storage().nbytes(),
            out.shape,
            out.stride(),
            out.storage_offset(),
        )
        with self.assertRaisesRegex(RuntimeError, "alpha"):
            torch.add(x, x, alpha=0.5, out=out)
        self.assertEqual(
            (
                out.data_ptr(),
                out.untyped_storage().nbytes(),
                out.shape,
                out.stride(),
                out.storage_offset(),
            ),
            before,
        )

    def test_add_strided_gradients(self):
        x = self._inputs(torch.float32, "npu")[0].detach().requires_grad_()
        y = torch.ones_like(x.contiguous())
        weight = torch.arange(25, dtype=torch.float32).reshape(5, 5).npu()
        out = torch.add(x, y)
        expected = x.detach().cpu() + 1
        self._assert_output(out, expected)
        (out * weight).sum().backward()
        torch.testing.assert_close(x.grad.cpu(), weight.cpu(), rtol=0, atol=0)

    def test_add_out_and_inplace_preserve_storage(self):
        def storage(tensor):
            return (
                tensor.data_ptr(),
                tensor.untyped_storage().nbytes(),
                tensor.shape,
                tensor.stride(),
                tensor.storage_offset(),
            )

        x = self._inputs(torch.float32, "npu")[0]
        y = torch.ones_like(x.contiguous())
        expected = x.cpu() + y.cpu()
        out = torch.empty_strided(x.shape, x.stride(), device="npu")
        before = storage(out)
        torch.add(x, y, out=out)
        self.assertEqual(storage(out), before)
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)

        before = storage(x)
        x.add_(y)
        self.assertEqual(storage(x), before)
        torch.testing.assert_close(x.cpu(), expected, rtol=0, atol=0)


    def test_pseudo_contiguous_and_zero_numel_layouts(self):
        # Negative controls for the fast-path predicates in allocate_add_output
        # (shared with add_bool). Every operand is built independently on its
        # own device with torch.empty_strided and filled through its target
        # layout: cross-device copies do not reliably transport non-dense
        # layouts, so layouts must never be carried via .npu()/.cpu().
        def pseudo_contiguous(device):
            # (5,1,5) with strides (5,999,1): upstream TensorImpl treats the
            # size-1 dim as transparent, so is_contiguous() is True while the
            # strides are not the canonical suffix product (5, 5, 1).
            t = torch.empty_strided((5, 1, 5), (5, 999, 1),
                                    dtype=torch.float32, device=device)
            t.copy_(torch.arange(25, dtype=torch.float32, device=device)
                    .mul(0.5).sub(3.0).reshape(5, 1, 5))
            self.assertEqual(t.stride(), (5, 999, 1))
            self.assertTrue(t.is_contiguous())
            self.assertNotEqual(t.stride(), (5, 5, 1))
            return t

        def strided_not_contiguous(device):
            # (1,5,5) with strides (999,25,1): neither is_contiguous() nor the
            # suffix-product check accepts it, so a broadcast against it must
            # always take the TensorIterator slow path on both sides.
            t = torch.empty_strided((1, 5, 5), (999, 25, 1),
                                    dtype=torch.float32, device=device)
            t.copy_(torch.arange(25, dtype=torch.float32, device=device)
                    .mul(0.5).sub(3.0).reshape(1, 5, 5))
            self.assertEqual(t.stride(), (999, 25, 1))
            self.assertFalse(t.is_contiguous())
            return t

        cpu_pseudo = pseudo_contiguous("cpu")
        npu_pseudo = pseudo_contiguous("npu")
        cpu_broad = strided_not_contiguous("cpu")
        npu_broad = strided_not_contiguous("npu")

        # Equal-shape pseudo-contiguous operands are is_contiguous() on both
        # sides, so the CPU CONTIGUOUS fast setup applies too and the output
        # is canonically contiguous.
        self._assert_output(torch.add(npu_pseudo, npu_pseudo),
                            torch.add(cpu_pseudo, cpu_pseudo))

        # Broadcasting against a non-contiguous operand must take the
        # TensorIterator slow path on both sides. This pair is an agreement
        # case only: the non-contiguous operand is rejected by any contiguous
        # broadcast predicate, strict or lenient. The pairs that discriminate a
        # lenient is_contiguous() broadcast predicate are the pseudo x
        # standard-contiguous ones below, where both operands pass
        # is_contiguous() but the pseudo operand fails the strict check.
        self._assert_output(torch.add(npu_pseudo, npu_broad),
                            torch.add(cpu_pseudo, cpu_broad))
        self._assert_output(torch.add(npu_broad, npu_pseudo),
                            torch.add(cpu_broad, cpu_pseudo))

        # Both operands pass is_contiguous() here, but the pseudo operand
        # fails the strict suffix-product check, so the broadcast must still
        # take the TensorIterator slow path. The slow-path output layout is
        # not the canonical suffix product (premise_check.py records
        # (5, 25, 1) for this round's CPU reference, both orders); a broadcast
        # fast path keyed on is_contiguous() alone would allocate a canonically
        # contiguous output and diverge from the CPU layout.
        npu_std = torch.ones(1, 1, 5, dtype=torch.float32, device="npu")
        cpu_std = torch.ones(1, 1, 5, dtype=torch.float32)
        self._assert_output(torch.add(npu_pseudo, npu_std),
                            torch.add(cpu_pseudo, cpu_std))
        self._assert_output(torch.add(npu_std, npu_pseudo),
                            torch.add(cpu_std, cpu_pseudo))

        def zero_numel_permuted(device, dtype=torch.float32):
            # numel == 0 makes is_contiguous() True upstream regardless of
            # strides (Contiguity.h), and (1,2,2) is not the suffix product of
            # (2,0,3); the zero-size dim collapses both layouts on the slow
            # path, so only CPU/NPU agreement is asserted.
            t = torch.empty(3, 0, 2, dtype=dtype,
                            device=device).permute(2, 1, 0)
            self.assertEqual(t.numel(), 0)
            self.assertEqual(t.stride(), (1, 2, 2))
            self.assertTrue(t.is_contiguous())
            return t

        cpu_empty = zero_numel_permuted("cpu")
        npu_empty = zero_numel_permuted("npu")
        self._assert_output(torch.add(npu_empty, npu_empty),
                            torch.add(cpu_empty, cpu_empty))

        # numel == 0 with a standard contiguous broadcast operand: the zero
        # operand fails the strict suffix-product check (numel == 0), so the
        # broadcast must take the TensorIterator slow path. The slow-path
        # zero-numel layout depends on the operand order (premise_check.py
        # records (1, 2, 0) and (0, 1, 0) for this round's CPU reference), and
        # neither matches a canonical zero-numel allocation, so a broadcast
        # fast path keyed on is_contiguous() alone would diverge from the CPU
        # layout in both orders.
        npu_ones231 = torch.ones(2, 1, 3, dtype=torch.float32, device="npu")
        cpu_ones231 = torch.ones(2, 1, 3, dtype=torch.float32)
        self._assert_output(torch.add(npu_empty, npu_ones231),
                            torch.add(cpu_empty, cpu_ones231))
        self._assert_output(torch.add(npu_ones231, npu_empty),
                            torch.add(cpu_ones231, cpu_empty))

        cpu_bool = zero_numel_permuted("cpu", torch.bool)
        npu_bool = zero_numel_permuted("npu", torch.bool)
        self._assert_output(
            torch.add(npu_bool, torch.ones(2, 1, 3, dtype=torch.bool,
                                           device="npu"), alpha=True),
            torch.add(cpu_bool, torch.ones(2, 1, 3, dtype=torch.bool),
                      alpha=True),
        )

    def test_channels_last_equal_shape_layouts(self):
        # Equal-shape 4D channels-last operands are the only inputs that reach
        # upstream FastSetupType::CHANNELS_LAST, where TensorIterator allocates
        # through at::empty(..., MemoryFormat::ChannelsLast). The NPU tensor
        # factory only accepts MemoryFormat::Contiguous, so without a dedicated
        # branch this raises instead of producing a channels-last output.
        def operands_4d(device, dtype):
            left = torch.arange(96).reshape(2, 4, 4, 3) % 7 - 3
            right = torch.arange(96).reshape(2, 4, 4, 3) % 5 - 2
            if dtype == torch.bool:
                left, right = left % 2 == 0, right % 3 == 0
            x = left.to(dtype).to(device).permute(0, 3, 1, 2)
            y = right.to(dtype).to(device).permute(0, 3, 1, 2)
            for t in (x, y):
                self.assertEqual(t.shape, (2, 3, 4, 4))
                self.assertEqual(t.stride(), (48, 1, 12, 3))
                self.assertTrue(t.is_contiguous(memory_format=torch.channels_last))
                self.assertFalse(t.is_contiguous())
            return x, y

        for dtype in (torch.float32, torch.int32, torch.bool):
            with self.subTest(dtype=dtype, ndim=4):
                cpu_x, cpu_y = operands_4d("cpu", dtype)
                npu_x, npu_y = operands_4d("npu", dtype)
                kwargs = {"alpha": True} if dtype == torch.bool else {}
                self._assert_output(torch.add(npu_x, npu_y, **kwargs),
                                    torch.add(cpu_x, cpu_y, **kwargs))

        # 5D channels_last_3d is deliberately not covered by the same branch:
        # is_contiguous(ChannelsLast) is 4D-only upstream, so these operands
        # reach FastSetupType::NON_OVERLAPPING_DENSE, which already allocates
        # with empty_strided. Locks that the 4D branch did not capture them.
        def operands_5d(device):
            left = (torch.arange(240).reshape(2, 4, 3, 2, 5) % 7 - 3).to(torch.float32)
            right = (torch.arange(240).reshape(2, 4, 3, 2, 5) % 5 - 2).to(torch.float32)
            x = left.to(device).permute(0, 4, 1, 2, 3)
            y = right.to(device).permute(0, 4, 1, 2, 3)
            for t in (x, y):
                self.assertTrue(t.is_contiguous(memory_format=torch.channels_last_3d))
                self.assertFalse(t.is_contiguous())
                self.assertFalse(t.is_contiguous(memory_format=torch.channels_last))
            return x, y

        with self.subTest(ndim=5):
            cpu_x, cpu_y = operands_5d("cpu")
            npu_x, npu_y = operands_5d("npu")
            self._assert_output(torch.add(npu_x, npu_y), torch.add(cpu_x, cpu_y))

    def test_add_fast_path_shape_error(self):
        # The equal-shape and broadcast fast paths bypass TensorIterator, so
        # incompatible broadcast shapes must still be rejected by the same
        # infer_size call the legacy path used, before any allocation.
        a = torch.ones(2, 3, device="npu")
        b = torch.ones(3, 2, device="npu")
        with self.assertRaisesRegex(RuntimeError, "must match"):
            torch.add(a, b)
        with self.assertRaisesRegex(RuntimeError, "must match"):
            torch.add(a.to(torch.bool), b.to(torch.bool), alpha=True)

    def test_add_fast_path_cross_device(self):
        # The contiguous fast path bypasses TensorIterator, so cross-card
        # mixes must be rejected by check_add_device before allocation.
        # Environment guard only: needs two visible NPU devices.
        if torch.npu.device_count() < 2:
            self.skipTest("requires at least two NPU devices")
        a = torch.ones(2, 3, device="npu:0")
        b = torch.ones(2, 3, device="npu:1")
        with self.assertRaisesRegex(RuntimeError, "same device"):
            torch.add(a, b)
        with self.assertRaisesRegex(RuntimeError, "same device"):
            torch.add(b, a)
        with self.assertRaisesRegex(RuntimeError, "same device"):
            torch.add(a.to(torch.bool), b.to(torch.bool), alpha=True)


if __name__ == "__main__":
    unittest.main()
