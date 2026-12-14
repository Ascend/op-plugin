import unittest

import torch
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests


# Class-level NPU guard: TestCase.setUpClass (torch_npu.testing.testcase) calls
# set_npu_device() -> torch.npu.set_device("npu:0"), which raises when no NPU is
# visible, so every method would error at setup before an in-method skipTest
# could run. The class-level skip keeps the suite "skipped" (not "error") on
# CPU-only hosts.
@unittest.skipIf(not torch.npu.is_available(), "requires NPU")
class TestOneHot(TestCase):

    def generate_single_data(self, low, high):
        npu_input1 = torch.arange(low, high)
        return npu_input1

    def cpu_op_exec(self, input1, num_classes):
        output = torch.nn.functional.one_hot(input1, num_classes=num_classes)
        output = output.to(torch.int32)
        output = output.numpy()
        return output

    def npu_op_exec(self, input1, num_classes):
        input1 = input1.to(torch.int32)
        input1 = input1.to("npu")
        output = torch.nn.functional.one_hot(input1, num_classes=num_classes)
        output = output.to("cpu")
        output = output.numpy()
        return output

    def test_one_hot_1(self):
        input1 = self.generate_single_data(0, 5)
        cpu_output = self.cpu_op_exec(input1, 5)
        npu_output = self.npu_op_exec(input1, 5)
        self.assertRtolEqual(cpu_output, npu_output)

    def test_one_hot_2(self):
        input1 = self.generate_single_data(0, 5)
        npu_output = self.npu_op_exec(input1, -1)
        cpu_output = self.cpu_op_exec(input1, -1)
        self.assertRtolEqual(cpu_output, npu_output)

    def test_one_hot_3(self):
        input1 = self.generate_single_data(0, 5)
        npu_output = self.npu_op_exec(input1, 6)
        cpu_output = self.cpu_op_exec(input1, 6)
        self.assertRtolEqual(cpu_output, npu_output)

    def test_one_hot_4(self):
        input1 = self.generate_single_data(0, 10)
        cpu_output = self.cpu_op_exec(input1, 10)
        npu_output = self.npu_op_exec(input1, 10)
        self.assertRtolEqual(cpu_output, npu_output)

    def test_one_hot_5(self):
        input1 = self.generate_single_data(0, 10)
        cpu_output = self.cpu_op_exec(input1, -1)
        npu_output = self.npu_op_exec(input1, -1)
        self.assertRtolEqual(cpu_output, npu_output)

    def test_one_hot_6(self):
        input1 = self.generate_single_data(0, 10)
        cpu_output = self.cpu_op_exec(input1, 12)
        npu_output = self.npu_op_exec(input1, 12)
        self.assertRtolEqual(cpu_output, npu_output)

    def test_one_hot_aicpu_int64(self):
        input1 = torch.randint(0, 4, size=(4, 64, 64, 64)).npu()
        cpu_output = self.cpu_op_exec(input1.cpu(), 4)
        npu_output = self.npu_op_exec(input1, 4)

        self.assertRtolEqual(cpu_output, npu_output)

    def test_one_hot_compile_fake(self):
        if not torch.npu.is_available():
            self.skipTest("requires NPU")

        def fn(x):
            return torch.nn.functional.one_hot(x, 128)
        compiled = torch.compile(fn, backend="aot_eager")
        input1 = torch.randint(0, 128, (5, 8), device="npu", dtype=torch.long)
        output1 = compiled(input1)

        self.assertEqual(output1.shape, (5, 8, 128))

    def test_one_hot_fake_infer_num_classes_is_data_dependent(self):
        if not torch.npu.is_available():
            self.skipTest("requires NPU")
        from torch._subclasses.fake_tensor import DataDependentOutputException, FakeTensorMode

        cpu_input = torch.randint(0, 5, (5,), dtype=torch.long)
        npu_input = cpu_input.npu()
        for tensor in (cpu_input, npu_input):
            with self.assertRaises(DataDependentOutputException):
                with FakeTensorMode() as mode:
                    torch.nn.functional.one_hot(mode.from_tensor(tensor), -1)

    def test_one_hot_compile_infer_num_classes(self):
        if not torch.npu.is_available():
            self.skipTest("requires NPU")

        # num_classes arrives as **kwargs here on purpose: that is the form
        # Dynamo cannot graph break on if the fake path raises a plain error.
        kwargs = {"num_classes": -1}

        def fn(x):
            return torch.nn.functional.one_hot(x, **kwargs)
        cpu_input = torch.randint(0, 5, (5,), dtype=torch.long)
        # Both backends. Measured on A2 / CANN 9.3.0-beta.1: the fake path now
        # raises DataDependentOutputException, Dynamo turns that into a single
        # `aten._local_scalar_dense` graph break, and nothing compilable is left
        # over, so with backend="inductor" compile_fx is never entered. This case
        # therefore pins the result and the absence of a hard error on the
        # inductor path; it does not exercise inductor lowering.
        for backend in ("aot_eager", "inductor"):
            with self.subTest(backend=backend):
                torch._dynamo.reset()
                try:
                    compiled = torch.compile(fn, backend=backend)
                    expected = fn(cpu_input)
                    actual = compiled(cpu_input.npu()).cpu()
                    self.assertEqual(actual.dtype, expected.dtype)
                    self.assertEqual(actual.shape, expected.shape)
                    self.assertEqual(actual, expected)
                finally:
                    torch._dynamo.reset()

    def test_one_hot_fake_empty_input(self):
        if not torch.npu.is_available():
            self.skipTest("requires NPU")
        from torch._subclasses.fake_tensor import DataDependentOutputException, FakeTensorMode

        # Empty input is the corner where at::native::one_hot's fake branch and its
        # eager branch disagree on purpose: the fake branch is taken before the
        # "can not infer from empty tensor" check, so num_classes == 0 still yields
        # a shape there while eager refuses, and num_classes == -1 is reported as
        # data-dependent rather than as that check. The NPU path has to reproduce
        # exactly that, which is why CPU is the reference on every line below.
        cpu_input = torch.empty((0,), dtype=torch.long)
        npu_input = cpu_input.npu()

        for num_classes in (-1, 0, 1, 3):
            with self.subTest(num_classes=num_classes, mode="fake"):
                def run_fake(tensor):
                    with FakeTensorMode() as mode:
                        return torch.nn.functional.one_hot(
                            mode.from_tensor(tensor), num_classes)

                if num_classes == -1:
                    # CPU reference: max().item() on the fake input, so the output
                    # is data-dependent instead of a hard error.
                    with self.assertRaises(DataDependentOutputException):
                        run_fake(cpu_input)
                    with self.assertRaises(DataDependentOutputException):
                        run_fake(npu_input)
                    continue

                expected = run_fake(cpu_input)
                actual = run_fake(npu_input)
                self.assertEqual(actual.shape, expected.shape)
                self.assertEqual(actual.dtype, expected.dtype)
                self.assertEqual(actual.stride(), expected.stride())
                self.assertEqual(actual.device.type, "npu")

        # Eager, for the same inputs: num_classes <= 0 is rejected on both devices,
        # a positive width gives the empty (0, num_classes) result.
        for num_classes in (-1, 0):
            with self.subTest(num_classes=num_classes, mode="eager"):
                message = "[Cc]an not infer total number of classes from empty tensor"
                with self.assertRaisesRegex(RuntimeError, message):
                    torch.nn.functional.one_hot(cpu_input, num_classes)
                with self.assertRaisesRegex(RuntimeError, message):
                    torch.nn.functional.one_hot(npu_input, num_classes)

        for num_classes in (1, 3):
            with self.subTest(num_classes=num_classes, mode="eager"):
                expected = torch.nn.functional.one_hot(cpu_input, num_classes)
                actual = torch.nn.functional.one_hot(npu_input, num_classes)
                self.assertEqual(actual.shape, expected.shape)
                self.assertEqual(actual.dtype, expected.dtype)
                self.assertEqual(actual.cpu(), expected)


if __name__ == "__main__":
    run_tests()
