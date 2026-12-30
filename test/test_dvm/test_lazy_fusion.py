# Copyright (c) 2026 Huawei Technologies Co., Ltd
# All rights reserved.
#
# Licensed under the BSD 3-Clause License (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://opensource.org/licenses/BSD-3-Clause
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""DVM no-graph fusion regressions, isolated from ordinary operator tests."""

import itertools
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch_npu


def _check_lazy_fusion_training_backward():
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.npu.set_device(0)
    cases = [
        ((8, 3), 0.4, 2.0),
        ((2, 4, 6), 0.4, 2.0),
        ((4, 3, 5, 5), 0.4, 2.0),
        ((4, 3, 5, 5), 2.0, 0.0),
    ]
    checked = 0
    for shape, scale, shift in cases:
        for eps in (1e-5, 1e-2):
            channels = shape[1]
            x = (torch.randn(shape) * scale + shift).requires_grad_()
            weight = (torch.randn(channels) + 1).requires_grad_()
            bias = torch.randn(channels, requires_grad=True)
            grad = torch.randn_like(x)
            expected = torch.nn.functional.batch_norm(
                x, torch.zeros(channels), torch.ones(channels),
                weight, bias, True, 0.1, eps,
            )
            expected.backward(grad)
            x_npu = x.detach().npu()
            weight_npu = weight.detach().npu()
            actual, mean, saved_stat = torch.ops.aten.native_batch_norm.default(
                x_npu, weight_npu, bias.detach().npu(),
                torch.zeros(channels).npu(), torch.ones(channels).npu(),
                True, 0.1, eps,
            )
            torch.testing.assert_close(actual.cpu(), expected.detach(), rtol=1e-4, atol=1e-4)
            # Consume the statistic produced by the real forward. Its meaning
            # differs between BNTrainingUpdate (variance) and BatchNormV3 (invstd).
            for mask in itertools.product((False, True), repeat=3):
                if not any(mask):
                    continue
                actual_grads = torch.ops.aten.native_batch_norm_backward.default(
                    grad.npu(), x_npu, weight_npu, None, None,
                    mean, saved_stat, True, eps, list(mask),
                )
                for enabled, actual_grad, expected_grad in zip(
                    mask, actual_grads, (x.grad, weight.grad, bias.grad)
                ):
                    if enabled:
                        torch.testing.assert_close(
                            actual_grad.cpu(), expected_grad, rtol=1e-4, atol=1e-4,
                            msg=lambda msg: f"shape={shape}, eps={eps}, mask={mask}: {msg}",
                        )
                    else:
                        assert actual_grad is None
                checked += 1
    print(f"BN_FORWARD_BACKWARD_PASS cases={checked}")


def _check_lazy_fusion_inference_statistics():
    torch.manual_seed(7)
    torch.set_num_threads(4)
    torch.npu.set_device(0)
    cases = [
        ((4, 32), True, True),
        ((2, 32, 4, 8), False, True),
        ((2, 32, 4, 8), True, False),
    ]
    checked = 0
    for shape, with_weight, with_bias in cases:
        for eps in (1e-5, 1e-2):
            channels = shape[1]
            x = torch.randn(shape)
            weight = torch.randn(channels) if with_weight else None
            bias = torch.randn(channels) if with_bias else None
            running_mean = torch.randn(channels)
            running_var = torch.rand(channels) + 0.5
            expected = torch.nn.functional.batch_norm(
                x, running_mean, running_var, weight, bias, False, 0.1, eps)
            actual, save_mean, save_invstd = torch.ops.aten.native_batch_norm.default(
                x.npu(),
                None if weight is None else weight.npu(),
                None if bias is None else bias.npu(),
                running_mean.npu(), running_var.npu(), False, 0.1, eps)
            torch.testing.assert_close(actual.cpu(), expected, rtol=1e-4, atol=1e-4)
            # Match op_api::native_batch_norm inference contract: (C,) tensors
            # in input dtype, leaving inference statistics unwritten.
            assert save_mean.shape == (channels,) and save_mean.dtype == torch.float32
            assert save_invstd.shape == (channels,) and save_invstd.dtype == torch.float32
            checked += 1
    _check_eval_bn_fusion()
    print(f"BN_INFERENCE_STATISTICS_PASS cases={checked}")


def _check_eval_bn_fusion():
    x = torch.randn(2, 16, 4, 4)
    residual, dy = torch.randn_like(x), torch.randn_like(x)
    w, mean, var = torch.randn(16), torch.randn(16), torch.rand(16) + 0.5
    # Move inputs first so copies cannot flush the pending fusion graph.
    x_npu, res_npu, dy_npu, w_npu, mean_npu, var_npu = (t.npu() for t in (x, residual, dy, w, mean, var))
    mean = mean + 0.1
    ref = torch.nn.functional.batch_norm(x, mean, var, w)
    expected = torch.relu(ref + residual)
    # The pending 1D mean must be flushed before reuse as a 4D broadcast.
    mean_npu = mean_npu + 0.1
    y, sm, si = torch.ops.aten.native_batch_norm(
        x_npu, w_npu, None, mean_npu, var_npu, False, 0.1, 1e-5)
    out = torch._add_relu(y, res_npu)
    torch.testing.assert_close(out.cpu(), expected, rtol=1e-4, atol=1e-4)

    # Preserve pending reads across both inplace and out= writes.
    before = res_npu + 1
    torch._add_relu_(res_npu, w_npu.view(1, 16, 1, 1), alpha=0.5)
    torch.testing.assert_close(before.cpu(), residual + 1)
    updated = torch.relu(residual + 0.5 * w.view(1, 16, 1, 1))
    torch.testing.assert_close(res_npu.cpu(), updated)
    before = y + 1
    torch._add_relu(x_npu, res_npu, out=y)
    torch.testing.assert_close(before.cpu(), ref + 1, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(y.cpu(), torch.relu(x + updated))

    grad = torch.ops.aten.threshold_backward(dy, expected, 0)
    for mask in ([True, False, False], [True, True, True]):
        ref_grads = torch.ops.aten.native_batch_norm_backward(
            grad, x, w, mean, var, None, None, False, 1e-5, mask)
        g = torch.ops.aten.threshold_backward(dy_npu, out, 0)
        grads = torch.ops.aten.native_batch_norm_backward(
            g, x_npu, w_npu, mean_npu, var_npu, sm, si, False, 1e-5, mask)
        for actual, expected_grad in zip(grads, ref_grads):
            torch.testing.assert_close(None if actual is None else actual.cpu(), expected_grad, rtol=1e-4, atol=1e-4)


def _check_gelu_modes(output):
    torch.set_num_threads(4)
    torch.manual_seed(1337)
    torch.npu.set_device(0)
    fusion = os.environ["TORCH_NPU_LAZY_FUSION"].startswith("True")
    compatible = os.environ["TORCH_NPU_USE_COMPATIBLE_IMPL"] == "1"
    records = {}
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        for transposed in (False, True):
            x = (torch.randn(17, 31) * 2).to(dtype)
            grad = torch.randn_like(x)
            if transposed:
                x, grad = x.t(), grad.t()
            for mode in ("none", "tanh"):
                xn = x.npu().detach().requires_grad_(True)
                yn = torch.nn.functional.gelu(xn, approximate=mode)
                yn.backward(grad.npu())
                y, dx = yn.detach().cpu(), xn.grad.cpu()
                # The fused tanh formula is checked against CPU FP64. The
                # mode-aware native configuration also provides a CPU control.
                # Default native API accuracy is outside this DVM regression.
                if (fusion and mode == "tanh") or compatible:
                    expected_y = torch.nn.functional.gelu(x.double(), approximate=mode)
                    expected_dx = torch.ops.aten.gelu_backward.default(
                        grad.double(), x.double(), approximate=mode)
                    tolerance = {torch.float32: 1e-5 if mode == "tanh" else 1e-6,
                                 torch.float16: 3e-3, torch.bfloat16: 2e-2}[dtype]
                    torch.testing.assert_close(y.double(), expected_y, rtol=tolerance, atol=tolerance)
                    torch.testing.assert_close(dx.double(), expected_dx, rtol=tolerance, atol=tolerance)
                records[f"{dtype}-{transposed}-{mode}"] = {
                    "input": x, "grad": grad, "output": y, "grad_input": dx}
    torch.save(records, output)
    print(f"DVM_GELU_PASS cases={len(records)}")


def _check_eager_write_order():
    torch.npu.set_device(0)
    x = torch.ones((32, 32), device="npu")
    view = x[::2]
    increment = torch.full((16, 32), 2, device="npu", dtype=x.dtype)
    before = view + 1.5
    view.add_(increment)
    after = view * 3

    functional = torch.ones((16, 32)) + 2
    torch.testing.assert_close(before.cpu(), torch.full((16, 32), 2.5))
    torch.testing.assert_close(after.cpu(), functional * 3)
    expected_x = torch.ones((32, 32))
    expected_x[::2] = functional
    torch.testing.assert_close(x.cpu(), expected_x)

    # A broadcast reader can run in a separate kernel and must see the old GM value.
    source = (torch.arange(65537, dtype=torch.float32) % 31 - 15) / 16
    delta = source + 0.5
    broadcast_rhs = (torch.arange(3 * source.numel(), dtype=torch.float32) % 31).view(3, -1) / 16
    x, rhs, broadcast_rhs_npu = source.npu(), delta.npu(), broadcast_rhs.npu()
    broadcast = x + broadcast_rhs_npu
    snapshot = x * rhs
    x.add_(rhs, alpha=2)
    result = broadcast + x

    expected_broadcast = source + broadcast_rhs
    expected_x = source + 2 * delta
    torch.testing.assert_close(broadcast.cpu(), expected_broadcast, rtol=0, atol=0)
    torch.testing.assert_close(snapshot.cpu(), source * delta, rtol=0, atol=0)
    torch.testing.assert_close(result.cpu(), expected_broadcast + expected_x, rtol=0, atol=0)

    # The broadcast must read x before sum.out initializes the same storage.
    for inplace in (False, True):
        x = torch.ones((8, 16), device="npu")
        b = torch.full((3, 8, 16), 0.25, device="npu")
        x = x.add_(1.0) if inplace else x + 1.0
        snapshot = x + b
        torch.sum(b, dim=0, out=x)
        torch.testing.assert_close(snapshot.cpu(), torch.full((3, 8, 16), 2.25))
        torch.testing.assert_close(x.cpu(), torch.full((8, 16), 0.75))

    first = torch.full((1024,), 3.0)
    second = torch.full_like(first, 0.7)
    x = torch.empty_like(first, device="npu")
    a, b = first.npu(), second.npu()
    torch.ops.aten.gelu.out(a, approximate="tanh", out=x)
    snapshot = x + 1.5
    torch.ops.aten.gelu.out(b, approximate="tanh", out=x)
    result = snapshot + x

    expected_snapshot = torch.nn.functional.gelu(first, approximate="tanh") + 1.5
    expected_x = torch.nn.functional.gelu(second, approximate="tanh")
    torch.testing.assert_close(snapshot.cpu(), expected_snapshot, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(x.cpu(), expected_x, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(result.cpu(), expected_snapshot + expected_x, rtol=1e-5, atol=1e-6)
    print("DVM_WRITE_ORDER_PASS")


def _check_binary_inplace():
    torch.npu.set_device(0)
    # A CPU 0-D tensor retains its dtype during promotion, unlike a Python scalar.
    for x in (torch.tensor([4097], dtype=torch.int32), torch.tensor(1., dtype=torch.bfloat16)):
        x = x.npu()
        y = torch.tensor(1.5, dtype=torch.float16, device="cpu")
        with torch.npu.lazy_fusion.disabled():
            expected = x.add(y)
        torch.testing.assert_close(x.add(y), expected, rtol=0, atol=0)

    # ACLNN builds differ on whether INT32 alpha passes through FP32.
    y = torch.tensor([1, -1], dtype=torch.int32, device="npu")
    for alpha in (1 << 24, (1 << 24) + 1, -(1 << 24) - 1):
        x = torch.zeros_like(y)
        with torch.npu.lazy_fusion.disabled():
            expected_relu = torch._add_relu(x, y, alpha=alpha)
            expected = x.clone().add_(y, alpha=alpha)
        torch.testing.assert_close(torch._add_relu(x, y, alpha=alpha), expected_relu, rtol=0, atol=0)
        torch.testing.assert_close(x.add_(y, alpha=alpha), expected, rtol=0, atol=0)

    # Exercise FP16 product rounding and a halfway alpha on non-RegBase devices.
    x = torch.tensor([2., 0.], dtype=torch.float16, device="npu")
    y = torch.tensor([-3, 1], dtype=torch.int32, device="npu")
    for alpha in (2047, 2049):
        with torch.npu.lazy_fusion.disabled():
            expected = x.add(y, alpha=alpha)
        torch.testing.assert_close(x.add(y, alpha=alpha), expected, rtol=0, atol=0)

    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        source = (torch.arange(32 * 16).reshape(32, 16) % 11).to(dtype)
        base = source.npu()
        x, y = base[:16], base[16:]
        before = x + y
        x.add_(y, alpha=0.5)
        x.mul_(2)
        x.sub_(y)
        x.add_(x)
        after = x + 0.5
        torch.testing.assert_close(before.cpu(), source[:16] + source[16:], rtol=0, atol=0)
        torch.testing.assert_close(after.cpu(), source[:16] * 4 + 0.5, rtol=0, atol=0)
        torch.testing.assert_close(y.cpu(), source[16:], rtol=0, atol=0)

        # A broadcast RHS can share storage with a disjoint writable view.
        rhs = y[:1].expand_as(x)
        x.add_(rhs)
        added = x + 1
        x.sub_(rhs)
        torch.testing.assert_close(added.cpu(), source[:16] * 4 + source[16:17] + 1, rtol=0, atol=0)
        torch.testing.assert_close(x.cpu(), source[:16] * 4, rtol=0, atol=0)

    # Two StorageImpl objects can refer to the same allocation through DLPack.
    x = torch.ones(8195, device="npu")
    rhs = torch.full_like(x, 2)
    alias = torch.utils.dlpack.from_dlpack(torch.utils.dlpack.to_dlpack(x))
    x.add_(rhs)
    alias.add_(rhs)
    torch.testing.assert_close((x + alias).cpu(), torch.full((8195,), 10.0), rtol=0, atol=0)
    mask = torch.tensor([True, False], device="npu")
    condition = torch.utils.dlpack.from_dlpack(torch.utils.dlpack.to_dlpack(mask))
    a = torch.ones(2, device="npu")
    b = torch.zeros_like(a)
    expected = torch.tensor([1.0, 0.0])
    torch.testing.assert_close(torch.where(condition, a, b).cpu(), expected)
    out = torch.empty_like(a)
    torch.where(condition, a, b, out=out)
    torch.testing.assert_close(out.cpu(), expected)
    print("DVM_BINARY_INPLACE_PASS")


def _check_sum_output_dtype():
    torch.npu.set_device(0)
    scalar = torch.tensor(2.5)
    x = scalar.npu()
    torch.testing.assert_close(x.sum().cpu(), scalar)
    for dim in (0, -1):
        for keepdim in (False, True):
            torch.testing.assert_close(x.sum(dim, keepdim=keepdim).cpu(), scalar)
            out = torch.empty_like(x)
            torch.sum(x, dim=dim, keepdim=keepdim, out=out)
            torch.testing.assert_close(out.cpu(), scalar)

    for dtype in (torch.float16, torch.bfloat16):
        source = (torch.arange(60).reshape(4, 3, 5) / 8 - 3).to(dtype)
        x = source.npu()
        torch.testing.assert_close(x.sum().cpu(), source.sum())
        torch.testing.assert_close(
            x.sum((0, 2), keepdim=True).cpu(),
            source.sum((0, 2), keepdim=True),
        )

        for dim in (x.dim(), -x.dim() - 1):
            with unittest.TestCase().assertRaisesRegex((IndexError, RuntimeError), "Dimension out of range"):
                x.sum(dim)

    # The explicit dtype rounds the input before accumulation. Rounding only
    # the final output would produce 1 for both sums.
    for value, dtype in ((2049, torch.float16), (257, torch.bfloat16)):
        source = torch.tensor([value, 1 - value], dtype=torch.float32)
        x = source.npu()
        torch.testing.assert_close(x.sum(dtype=dtype).cpu(), source.sum(dtype=dtype))
        torch.testing.assert_close(x.sum(0, dtype=dtype).cpu(), source.sum(0, dtype=dtype))
    print("DVM_SUM_OUTPUT_DTYPE_PASS")


def _check_foreach_addcdiv_scalarlist():
    torch.npu.set_device(0)

    def run(enabled, case):
        with torch.npu.lazy_fusion.disabled():
            # Cross the 16-tensor boundary of the inplace Scalar kernel.
            dst = [torch.full((32,), 1.0).npu() for _ in range(17)]
            num = [torch.full_like(t, 2.0) for t in dst]
            den = [torch.full_like(t, 4.0) for t in dst]
            values = [-0.5] * len(dst)
            if case == "different":
                values[-1] = 0.25
            elif case == "alias":
                # The last update must read the first update's result.
                num[-1] = dst[0]
        with torch.npu.lazy_fusion.enabled(enabled):
            before = dst[0] + num[0]
            num[0].mul_(2.0)
            torch._foreach_addcdiv_(dst, num, den, values)
            after = dst[0] + dst[-1]
            torch.npu.synchronize()
        return [t.cpu() for t in [before, after, *dst]]

    for case in ("same", "different", "alias"):
        torch.testing.assert_close(run(True, case), run(False, case), rtol=0, atol=0)
    print("DVM_FOREACH_ADDCDIV_PASS")


def _check_fusion_limits(dump_dir):
    torch.npu.set_device(0)
    fusion = torch_npu.npu.lazy_fusion
    fusion.set_dump_disable()
    with fusion.disabled():
        x = torch.ones(4096).npu()
        y = torch.full((4096,), 2.0).npu()
        independent = [torch.ones(128).npu() for _ in range(33)]
        prefix = [torch.ones(128).npu() for _ in range(15)]
        short = [torch.ones(128).npu() for _ in range(8)]
        long = [torch.ones(65536).npu() for _ in range(9)]
        torch.npu.synchronize()

    fusion.set_dump_enable()
    for _ in range(130):
        x.add_(y)
    torch.npu.synchronize()
    for tensor in independent:
        tensor.mul_(2.0)
    torch.npu.synchronize()
    for tensor in prefix:
        tensor.mul_(2.0)
    torch._foreach_mul_(short, 2.0)
    torch._foreach_mul_(long, 2.0)
    torch.npu.synchronize()
    fusion.set_dump_disable()

    graphs = []
    for path in Path(dump_dir).glob("*_graph.txt"):
        ops = []
        for line in path.read_text().splitlines():
            if line.startswith("  %") and " = " in line:
                ops.append(line.split(" = ", 1)[1].split("(", 1)[0])
            elif line.startswith("  return("):
                graphs.append((ops, line.count("%")))
                ops = []
    assert graphs == [
        (["add_"] * 64, 1),
        (["add_"] * 64, 1),
        (["add_"] * 2, 1),
        (["mul_"] * 16, 16),
        (["mul_"] * 16, 16),
        (["mul_"], 1),
        (["mul_"] * 15, 15),
        (["_foreach_mul_"], 8),
    ], graphs
    torch.testing.assert_close(x.cpu(), torch.full((4096,), 261.0), rtol=0, atol=0)
    for tensor in independent + prefix + short + long:
        torch.testing.assert_close(tensor.cpu(), torch.full(tensor.shape, 2.0), rtol=0, atol=0)
    print("DVM_FUSION_LIMITS_PASS")


class TestDVMLazyFusion(unittest.TestCase):
    def setUp(self):
        if not torch.npu.is_available():
            self.skipTest("NPU not available")
        if not torch.npu.get_device_name(0).startswith(("Ascend910B", "Ascend910_93", "Ascend950")):
            self.skipTest("No-graph fusion is not supported on this device")

    def _run_worker(self, worker, env, output=None):
        command = [sys.executable, os.path.abspath(__file__), "--worker", worker]
        if output is not None:
            command.append(str(output))
        result = subprocess.run(command, cwd="/tmp", env=env, capture_output=True,
                                text=True, timeout=600)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        markers = {
            "bn": "BN_FORWARD_BACKWARD_PASS cases=56",
            "bn_inference": "BN_INFERENCE_STATISTICS_PASS cases=6",
            "gelu": "DVM_GELU_PASS cases=12",
            "write_order": "DVM_WRITE_ORDER_PASS",
            "binary_inplace": "DVM_BINARY_INPLACE_PASS",
            "sum_output_dtype": "DVM_SUM_OUTPUT_DTYPE_PASS",
            "foreach_addcdiv": "DVM_FOREACH_ADDCDIV_PASS",
            "fusion_limits": "DVM_FUSION_LIMITS_PASS",
        }
        self.assertIn(markers[worker], result.stdout)

    def test_bn_training_saved_statistics(self):
        env = os.environ.copy()
        env["TORCH_NPU_LAZY_FUSION"] = (
            "True enable_ops_only=native_batch_norm_backward,batch_norm_backward_elemt")
        self._run_worker("bn", env)

    def test_bn_inference_saved_statistics(self):
        env = os.environ.copy()
        env["TORCH_NPU_LAZY_FUSION"] = "True"
        self._run_worker("bn_inference", env)

    def test_inplace_and_gelu_out_write_order(self):
        env = os.environ.copy()
        env["TORCH_NPU_LAZY_FUSION"] = "True enable_ops_only=add,add_,mul,gelu,sum"
        self._run_worker("write_order", env)

    def test_binary_inplace_alias_and_broadcast(self):
        env = os.environ.copy()
        env["TORCH_NPU_LAZY_FUSION"] = "True enable_ops_only=add,add_,sub_,mul_,where,_add_relu"
        self._run_worker("binary_inplace", env)

    def test_sum_output_dtype(self):
        env = os.environ.copy()
        env["TORCH_NPU_LAZY_FUSION"] = "True enable_ops_only=sum"
        self._run_worker("sum_output_dtype", env)

    def test_foreach_addcdiv_scalarlist(self):
        env = os.environ.copy()
        env["TORCH_NPU_LAZY_FUSION"] = "True enable_ops_only=add,mul_,_foreach_addcdiv_"
        self._run_worker("foreach_addcdiv", env)

    def test_fusion_limits(self):
        with tempfile.TemporaryDirectory(prefix="dvm-fusion-limits-") as directory:
            env = os.environ.copy()
            env["TORCH_NPU_LAZY_FUSION"] = f"True dump_as_text dump_dir={directory}"
            self._run_worker("fusion_limits", env, directory)

    def test_gelu_approximate_modes(self):
        # Fusion and compatible-mode switches are cached: use fresh processes.
        with tempfile.TemporaryDirectory(prefix="dvm-gelu-") as directory:
            for compatible in ("0", "1"):
                with self.subTest(compatible=compatible):
                    for fusion in ("False", "True"):
                        env = os.environ.copy()
                        env["TORCH_NPU_LAZY_FUSION"] = (
                            "True enable_ops_only=gelu,gelu_backward" if fusion == "True" else "False")
                        env["TORCH_NPU_USE_COMPATIBLE_IMPL"] = compatible
                        output = Path(directory) / f"{compatible}-{fusion}.pt"
                        self._run_worker("gelu", env, output)
                    eager = torch.load(Path(directory) / f"{compatible}-False.pt", weights_only=True)
                    fused = torch.load(Path(directory) / f"{compatible}-True.pt", weights_only=True)
                    self.assertEqual(set(eager), set(fused))
                    for key in eager:
                        for name in ("input", "grad"):
                            torch.testing.assert_close(fused[key][name], eager[key][name], rtol=0, atol=0)
                        if key.endswith("-none"):
                            # Non-tanh dispatch must preserve op_api behavior,
                            # including the default native path on older SoCs.
                            for name in ("output", "grad_input"):
                                torch.testing.assert_close(fused[key][name], eager[key][name],
                                                           rtol=0, atol=0)


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker", "bn"]:
        _check_lazy_fusion_training_backward()
    elif sys.argv[1:] == ["--worker", "bn_inference"]:
        _check_lazy_fusion_inference_statistics()
    elif len(sys.argv) == 4 and sys.argv[1:3] == ["--worker", "gelu"]:
        _check_gelu_modes(sys.argv[3])
    elif sys.argv[1:] == ["--worker", "write_order"]:
        _check_eager_write_order()
    elif sys.argv[1:] == ["--worker", "binary_inplace"]:
        _check_binary_inplace()
    elif sys.argv[1:] == ["--worker", "sum_output_dtype"]:
        _check_sum_output_dtype()
    elif sys.argv[1:] == ["--worker", "foreach_addcdiv"]:
        _check_foreach_addcdiv_scalarlist()
    elif len(sys.argv) == 4 and sys.argv[1:3] == ["--worker", "fusion_limits"]:
        _check_fusion_limits(sys.argv[3])
    else:
        unittest.main()
