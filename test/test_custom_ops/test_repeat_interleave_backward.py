import numpy as np
import torch_npu
import torch
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import get_npu_device


class TestRepeatInterleaveBackward(TestCase):

    def supported_op_exec(self, *args):
        inputs_data, repeats_data, output_grad, dim, all_back, repeat_int, repeat_tensor = args
        inputs_data = inputs_data.detach().clone().npu()
        repeats_data = repeats_data.detach().clone().npu()
        output_grad = output_grad.detach().clone().npu()
        if repeat_int:
            if all_back:
                result = torch_npu.repeat_interleave_backward_int(output_grad, inputs_data, repeats_data[0], dim)
                return result.cpu().float().detach().numpy()
            else:
                inputs_data.requires_grad_(True)
                inputs_data.retain_grad()
                if repeat_tensor:
                    y = torch.repeat_interleave(inputs_data, repeats_data[0], dim)
                else:
                    y = torch.repeat_interleave(inputs_data, int(repeats_data[0]), dim)
                y.backward(output_grad)
                return inputs_data.grad.cpu().float().detach().numpy()
        else:
            if all_back:
                result = torch_npu.repeat_interleave_backward_tensor(output_grad, inputs_data, repeats_data, dim)
                return result.cpu().float().detach().numpy()
            else:
                inputs_data.requires_grad_(True)
                inputs_data.retain_grad()
                y = torch.repeat_interleave(inputs_data, repeats_data, dim)
                y.backward(output_grad)
                return inputs_data.grad.cpu().float().detach().numpy()

    def custom_op_exec(self, *args):
        input_shape, repeat_shape, axis, data_type, repeats_type, repeat_int = args
        inputs_data = torch.rand(input_shape, dtype=data_type, requires_grad=True)
        repeat_low, repeat_high = 2, 129
        repeats_data = torch.randint(repeat_low, repeat_high, repeat_shape, dtype=repeats_type)

        if repeat_int:
            repeats = repeats_data[0]
        else:
            repeats = repeats_data
        y = torch.repeat_interleave(inputs_data.to(torch.float), repeats, axis).to(data_type)

        y_grad = torch.rand(y.shape, dtype=data_type, requires_grad=True)
        y.backward(y_grad)
        return inputs_data, repeats_data, y_grad

    def test_repeat_interleave_backward_zero_int(self):
        # Regression: the int repeats path (repeat_interleave_backward_int_symint)
        # routes to the same one_repeat function and also raised
        # "repeats must be not zero" for a zero repeat on NPU.
        x = torch.randn(2, 3, device="npu", requires_grad=True)
        y = torch.repeat_interleave(x, 0, dim=1, output_size=0)
        self.assertEqual(y.shape, (2, 0))
        y.sum().backward()
        self.assertEqual(x.grad, torch.zeros_like(x))

    def test_repeat_interleave_backward_zero_repeats(self, device="npu"):
        # Regression: a single-element repeats tensor with value 0 used to raise
        # "repeats must be not zero" in repeat_interleave_backward_one_repeat,
        # while CPU/CUDA return an all-zero gradient for this case.
        data_type_all = (torch.half, torch.bfloat16, torch.float)
        cases = (
            ((1, 8), [0], 0),
            ((1, 8), [0], None),
            ((3, 1), [0], 1),
            ((1, 8), [5], 0),
            ((2, 3, 4), [2], 1),
        )
        for data_type in data_type_all:
            for input_shape, repeats_values, dim in cases:
                cpu_input = torch.rand(input_shape, dtype=data_type)
                cpu_repeats = torch.tensor(repeats_values, dtype=torch.int64)

                cpu_input_grad = cpu_input.clone().requires_grad_(True)
                if dim is None:
                    cpu_out = torch.repeat_interleave(cpu_input_grad, cpu_repeats, dim=None)
                else:
                    cpu_out = torch.repeat_interleave(cpu_input_grad, cpu_repeats, dim=dim)
                cpu_out_grad = torch.rand_like(cpu_out)
                cpu_out.backward(cpu_out_grad)
                cpu_grad = cpu_input_grad.grad.float().detach().numpy()

                npu_input = cpu_input.npu().requires_grad_(True)
                npu_repeats = cpu_repeats.npu()
                npu_out_grad = cpu_out_grad.npu()
                if dim is None:
                    npu_out = torch.repeat_interleave(npu_input, npu_repeats, dim=None)
                else:
                    npu_out = torch.repeat_interleave(npu_input, npu_repeats, dim=dim)
                npu_out.backward(npu_out_grad)
                npu_grad = npu_input.grad.cpu().float().detach().numpy()

                self.assertRtolEqual(cpu_grad, npu_grad)

    def test_rms_norm(self, device="npu"):
        data_type_all = (torch.half, torch.bfloat16, torch.float)
        repeats_type_all = (
            torch.int64,
        )
        test_shape_all = (
            (40, 1, 16),
        )
        all_back = False
        if torch.__version__ == "2.0.1":
            all_back = True
        for input_shape in test_shape_all:
            axis_all = list(range(-len(input_shape), len(input_shape))) + [None]
            for axis in axis_all:
                for data_type in data_type_all:
                    for repeats_type in repeats_type_all:

                        for repeat_tensor in (False, True):
                            repeat_shape = (1,)
                            repeat_int = True
                            inputs_data, repeats_data, output_grad = self.custom_op_exec(input_shape,
                                                                                         repeat_shape,
                                                                                         axis,
                                                                                         data_type,
                                                                                         repeats_type,
                                                                                         repeat_int)
                            input_grad = inputs_data.grad.float().detach().numpy()
                            result = self.supported_op_exec(inputs_data, repeats_data, output_grad,
                                                            axis, all_back,
                                                            repeat_int, repeat_tensor)

                            self.assertRtolEqual(result, input_grad)


if __name__ == "__main__":
    run_tests()
