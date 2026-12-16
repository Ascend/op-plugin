import unittest
import time

import torch
import torch_npu

from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import check_operators_in_prof


def reset_mem():
    torch.npu.synchronize()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


def complex_randn(*size, dtype=torch.complex64, device='npu'):
    """NPU 上构造 complex 随机张量。

    aclnnInplaceNormal 不支持 DT_COMPLEX64（实测，CANN 9.2.0），torch.randn(complex64)
    在 NPU 会抛错；改用 torch.complex(real, imag) 组合，实虚部各自 randn。
    complex32 的实类型为 Half，同样按 real/imag 组合。
    """
    ctype = {
        torch.complex32: torch.float16,
        torch.complex64: torch.float32,
        torch.complex128: torch.float64,
    }[dtype]
    real = torch.randn(*size, dtype=ctype, device=device)
    imag = torch.randn(*size, dtype=ctype, device=device)
    return torch.complex(real, imag)


def shares_storage(a, b):
    # torch 2.15 dev 已移除 Tensor.shares_storage；等价判断底层 storage 指针
    return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()


def eq(a, b):
    # aclnnEqual 不支持 complex dtype（CANN 9.2.0，实测报 161002），complex 比较先落 CPU；
    # CPU/GPU/实数场景 .cpu() 为幂等操作，统一走此 helper
    return torch.equal(a.cpu(), b.cpu())


class TestConjPhysicalNPU(TestCase):
    """精度（正确性）用例 —— conj 精确，与 CPU/GPU 参考逐位一致（0 容差）。"""

    def test_conj_physical_complex64(self):
        x = torch.tensor([1 + 2j, 3 - 4j, 5j, -0.5 + 0j], device='npu')
        y = torch.conj_physical(x)
        expect = torch.tensor([1 - 2j, 3 + 4j, -5j, -0.5 - 0j], device='npu')
        self.assertTrue(eq(y, expect))

    def test_conj_physical_complex128(self):
        x = torch.tensor([1 + 2j, 3 - 4j], dtype=torch.complex128, device='npu')
        y = torch.conj_physical(x)
        expect = torch.tensor([1 - 2j, 3 + 4j], dtype=torch.complex128, device='npu')
        self.assertTrue(eq(y, expect))

    def test_conj_physical_complex32(self):
        # complex32 的实类型是 Half：mask 也不能再经 at::tensor 的 CPU 标量工厂创建。
        torch.manual_seed(3)
        real = torch.randn(4, dtype=torch.float16, device='npu')
        imag = torch.randn(4, dtype=torch.float16, device='npu')
        x = torch.complex(real, imag)
        self.assertEqual(x.dtype, torch.complex32)
        expect = torch.complex(real.cpu(), -imag.cpu())    # CPU 黄金标准

        # equal_cpu 未实现 ComplexHalf，按 float16 实虚分量逐位比较。
        def check(v):
            self.assertTrue(
                torch.equal(torch.view_as_real(v.cpu()), torch.view_as_real(expect))
            )

        y = torch.conj_physical(x)
        self.assertEqual(y.dtype, torch.complex32)
        check(y)
        out = torch.empty_like(x)
        torch.conj_physical(x, out=out)
        check(out)
        z = torch.complex(real, imag)
        z.conj_physical_()
        check(z)

    def test_conj_physical_out_dtype_mismatch(self):
        # .out 实数分支必须拦截不安全的 downcast，对齐 CPU/CUDA 抛 RuntimeError。
        x = torch.randn(3, device='npu')
        out = torch.empty(3, dtype=torch.long, device='npu')
        with self.assertRaises(RuntimeError):
            torch.conj_physical(x, out=out)

    def test_conj_physical_out_resize_warning(self):
        # 非空 out 被 resize 时必须发出标准警告。
        x = torch.randn(3, device='npu')
        out = torch.empty(10, device='npu')
        with self.assertWarnsRegex(
            UserWarning, "An output with one or more elements was resized"
        ):
            torch.conj_physical(x, out=out)
        self.assertEqual(out.shape, x.shape)

    def test_conj_physical_real_identity(self):
        # 功能式：实数原样返回（别名），不拷贝
        x = torch.tensor([1.0, 2.0, 3.0], device='npu')
        y = torch.conj_physical(x)
        self.assertTrue(y is x)
        # 整数 / 布尔亦直通
        xi = torch.arange(5, device='npu')
        self.assertTrue(torch.conj_physical(xi) is xi)
        xb = torch.tensor([True, False], device='npu')
        self.assertTrue(torch.conj_physical(xb) is xb)

    def test_conj_physical_real_out_copy(self):
        # .out 变体：实数 = 拷贝（对齐 GPU，非原样返回）
        x = torch.tensor([1.0, 2.0, 3.0], device='npu')
        out = torch.empty_like(x)
        y = torch.conj_physical(x, out=out)
        self.assertTrue(shares_storage(y, out))
        self.assertTrue(eq(y, x))
        self.assertFalse(y is x)

    def test_conj_physical_method(self):
        x = torch.tensor([1 + 2j, 3 + 4j], device='npu')
        self.assertTrue(eq(x.conj_physical(),
                                    torch.tensor([1 - 2j, 3 - 4j], device='npu')))

    def test_conj_physical_inplace(self):
        x = torch.tensor([1 + 2j, 3 + 4j], device='npu')
        xv = x.view(2)                                       # 视图（共享 storage）
        r = x.conj_physical_()
        self.assertTrue(shares_storage(x, r))
        self.assertTrue(shares_storage(x, xv))
        self.assertTrue(eq(x, torch.tensor([1 - 2j, 3 - 4j], device='npu')))
        self.assertTrue(eq(xv, torch.tensor([1 - 2j, 3 - 4j], device='npu')))  # 视图同步变化

    def test_conj_physical_inplace_real_noop(self):
        x = torch.tensor([1.0, 2.0], device='npu')
        r = x.conj_physical_()
        self.assertTrue(r is x)
        self.assertTrue(eq(x, torch.tensor([1.0, 2.0], device='npu')))

    def test_conj_physical_out_complex(self):
        x = torch.tensor([1 + 2j, 3 + 4j], device='npu')
        out = torch.empty_like(x)
        y = torch.conj_physical(x, out=out)
        self.assertTrue(shares_storage(y, out))
        self.assertTrue(eq(y, torch.tensor([1 - 2j, 3 - 4j], device='npu')))

    def test_conj_physical_out_is_conj_input(self):
        # .out 直接以 is_conj 输入调用时对齐 GPU/CPU：TensorIterator 不感知 conj 位时
        # 由 copy_ 感知（NPU copy_ 读出逻辑值 conj(P)），再取负 → 底层原值 P。
        x = torch.tensor([1 + 2j, 3 + 4j], device='npu')
        xc = x.conj()                                  # is_conj=True，逻辑=(1-2j,3-4j)，物理=P
        out = torch.empty_like(x)
        y = torch.conj_physical(xc, out=out)
        self.assertTrue(shares_storage(y, out))
        self.assertTrue(eq(y, x))            # 官方语义：输出底层原值 P
        self.assertFalse(y.is_conj())

    def test_conj_physical_special_values(self):
        # NaN / ±Inf / ±0 / 极值：conj 仅翻转虚部符号、无算术误差，非 NaN 元素应逐位一致。
        # 注意：NaN 的载荷位不逐位比较 —— NPU 与 CPU 的 NaN 编码可能不同
        # （实测 NPU aclnnMul 产出 0x7fffffff，CPU 规范 NaN 0x7fc00000），只比对 NaN 位点；
        # ±0 符号通过 signbit 校验（-0.0 → +0.0 的翻转必须正确）。
        vals = torch.tensor([complex('nan'), complex('inf'), complex('-inf'),
                             complex(0, 0), complex(-0.0, -0.0),
                             complex(3.4028235e38, 1.17549435e-38)],  # float32 极值
                            dtype=torch.complex64)
        expect = torch.conj_physical(vals)                 # CPU 官方 kernel 语义黄金标准
        y = torch.conj_physical(vals.to('npu')).cpu()
        self.assertTrue(torch.equal(torch.isnan(y), torch.isnan(expect)))
        mask = ~torch.isnan(expect)
        self.assertTrue(torch.equal(y[mask], expect[mask]))
        # ±0 符号（signbit 不支持 complex，拆实虚部）
        self.assertTrue(torch.equal(torch.signbit(y[mask].real), torch.signbit(expect[mask].real)))
        self.assertTrue(torch.equal(torch.signbit(y[mask].imag), torch.signbit(expect[mask].imag)))

    def test_conj_physical_subnormal_bitwise(self):
        # 664#4：mask[1,-1] 广播乘方案对次正规数虚部翻转的逐位断言。
        # IEEE 754 下 x * (-1.0) 对任意有限值（含次正规数）为精确符号翻转、无下溢，
        # A5(CANN 9.2.0) aclnnMul 实测不 flush-to-zero，与 CPU 黄金标准逐位一致
        # （probe_subnormal 预验；若硬件 FTZ，此处会如实失败而实现需另行调整）。
        # 注意：torch.finfo(...).tiny 是最小**正规**数（≈1.18e-38），最小正次正规数
        # ≈ 1.4e-45，此处显式取次正规数值。torch.equal 为数值比较（-0==0），±0 的
        # 符号翻转必须显式 signbit 断言（拆实虚部）。功能式 / .out / 原地三态均覆盖。
        tiny = 1.4e-45                                     # 最小正次正规数
        reals = torch.tensor([tiny, -tiny, 3 * tiny, -3 * tiny, 0.0],
                             dtype=torch.float32)
        imags = torch.tensor([-tiny, tiny, -5 * tiny, 5 * tiny, -0.0],
                             dtype=torch.float32)
        vals = torch.complex(reals, imags)
        ref = torch.conj_physical(vals)                   # CPU 官方语义黄金标准

        def check_bitwise(v):
            v = v.cpu()
            self.assertTrue(torch.equal(v, ref))          # 数值一致（无 NaN）
            # ±0 符号逐位断言（torch.equal 不敏感）
            self.assertTrue(torch.equal(torch.signbit(v.real), torch.signbit(ref.real)))
            self.assertTrue(torch.equal(torch.signbit(v.imag), torch.signbit(ref.imag)))

        check_bitwise(torch.conj_physical(vals.to('npu')))
        # .out 变体
        out = torch.empty_like(vals, device='npu')
        torch.conj_physical(vals.to('npu'), out=out)
        check_bitwise(out)
        # 原地变体（独立 clone，避免污染参考）
        v = vals.to('npu').clone()
        v.conj_physical_()
        check_bitwise(v)

    def test_conj_physical_long_dim_bitwise(self):
        # 664#4：极长一维（>2^22）下 mask[1,-1] 广播乘的虚部翻转与 CPU 逐位一致。
        # randn 数据无 NaN/±0，数值相等即逐位相等；仍以 int32 视图断言原始位模式，
        # 守护任何“数值上相等但符号位/编码不同”的实现。
        torch.manual_seed(21)
        n = (1 << 22) + 13                               # 非 2 的幂，覆盖余数路径（32MB）
        x = complex_randn(n)
        ref = torch.conj_physical(x.cpu())
        y = torch.conj_physical(x).cpu()
        self.assertTrue(torch.equal(y.view(torch.int32), ref.view(torch.int32)))
        # .out 变体（同一调用链）
        out = torch.empty_like(x)
        torch.conj_physical(x, out=out)
        self.assertTrue(torch.equal(out.cpu().view(torch.int32), ref.view(torch.int32)))

    def test_conj_physical_large_tensor(self):
        torch.manual_seed(42)
        x = complex_randn(1024, 1024)
        y = torch.conj_physical(x)
        self.assertTrue(eq(y.cpu(), torch.conj_physical(x.cpu())))

    def test_conj_physical_noncontiguous(self):
        # 转置/切片等非连续输入（最后一维不连续）
        torch.manual_seed(0)
        x = complex_randn(4, 8)
        x_t = x.t()                                             # 转置，stride 反序
        self.assertFalse(x_t.is_contiguous())
        self.assertTrue(eq(torch.conj_physical(x_t).cpu(), torch.conj_physical(x_t.cpu())))
        y = x.clone()
        y[::2] = 0
        self.assertTrue(eq(torch.conj_physical(y[::2]).cpu(), torch.conj_physical(y[::2].cpu())))
        # 原地非连续：参考必须独立 clone（detach 仍共享 storage，会被原地修改污染）
        z = x_t.clone()
        z0 = z.clone()
        z.conj_physical_()
        self.assertTrue(eq(z.cpu(), torch.conj_physical(z0.cpu())))

    def test_conj_physical_isdot_conj_marked(self):
        # is_conj 标记输入：功能式应物化为底层原值（对齐 GPU _conj_physical）
        x = torch.tensor([1 + 2j, 3 + 4j], device='npu')
        xc = x.conj()                                            # 逻辑共轭视图（is_conj=True）
        self.assertTrue(xc.is_conj())
        y = torch.conj_physical(xc)
        self.assertFalse(y.is_conj())
        self.assertTrue(eq(y, x))                       # conj(conj(x)) == x

    def test_conj_physical_twice(self):
        # conj_physical(conj_physical(x)) == x（可逆性）
        torch.manual_seed(1)
        x = complex_randn(32, dtype=torch.complex128)
        y = torch.conj_physical(torch.conj_physical(x))
        self.assertTrue(eq(y, x))

    def test_conj_physical_gradient(self):
        # 官方可微：torch 自 1.13 起注册 _conj_physical/conj_physical_ 导数
        # （grad.conj_physical()，conj 自反）。NPU 功能式经官方 composite
        # （conj_physical -> _conj_physical）走 .out kernel，autograd 正常反向，
        # 与 GPU/CPU 官方一致（第二轮检视修复：此前直接注册功能式 kernel 绕过
        # 可微路径，导致 NPU 功能式不可微）。
        x = torch.tensor([1 + 2j, 3 - 4j], device='npu', requires_grad=True)
        y = torch.conj_physical(x)
        self.assertTrue(y.requires_grad)
        self.assertTrue(eq(y, torch.tensor([1 - 2j, 3 + 4j], device='npu')))
        # L = ΣRe(y) + ΣIm(y) → dL/dy = (1+1j, 1+1j)；dx = conj_physical(dL/dy) = (1-1j, 1-1j)
        loss = y.real.sum() + y.imag.sum()
        loss.backward()
        self.assertTrue(eq(x.grad, torch.tensor([1 - 1j, 1 - 1j], device='npu')))

    def test_conj_physical_inplace_nonleaf_gradient(self):
        # 原地 conj_physical_ 作用于非 leaf（y = x*2，requires_grad）允许就地：
        # 翻转后反向正确（CPU 官方基准实测 x.grad = 2*conj_physical(dL/dy) = (2-2j,2-2j)）。
        x = torch.tensor([1 + 2j, 3 - 4j], device='npu', requires_grad=True)
        y = x * 2                                        # 非 leaf、非视图
        y.conj_physical_()
        self.assertTrue(eq(y, torch.tensor([2 - 4j, 6 + 8j], device='npu')))
        loss = y.real.sum() + y.imag.sum()
        loss.backward()
        self.assertTrue(eq(x.grad, torch.tensor([2 - 2j, 2 - 2j], device='npu')))

    def test_conj_physical_inplace_leaf_grad_rejected(self):
        # 原地作用于 requires_grad leaf：官方就地拒绝（kernel 不加 NoGradGuard，
        # 报错与 CPU 官方逐字一致，Spec §6.5）。
        x = torch.tensor([1 + 2j], device='npu', requires_grad=True)
        with self.assertRaisesRegex(
                RuntimeError,
                r"leaf Variable that requires grad is being used in an in-place operation"):
            x.conj_physical_()

    def test_conj_physical_inplace_view_grad_rejected(self):
        # 原地作用于非 leaf 但为 leaf 的视图：官方就地拒绝（view-of-leaf 语义）。
        x = torch.tensor([1 + 2j, 3 - 4j], device='npu', requires_grad=True)
        y = x[:]
        with self.assertRaisesRegex(
                RuntimeError,
                r"view of a leaf Variable that requires grad is being used in an in-place operation"):
            y.conj_physical_()

    def test_conj_physical_out_not_differentiable(self):
        # .out 官方不可微：requires_grad 随输入传播但 grad_fn=NotImplemented，
        # 对实标量 loss 反向时报 "derivative ... not implemented"（CPU 官方基准一致）。
        x = torch.tensor([1 + 2j, 3 - 4j], device='npu', requires_grad=True)
        o = torch.empty_like(x)
        out = torch.conj_physical(x, out=o)
        self.assertTrue(out.requires_grad)
        self.assertTrue(not out.is_leaf)                 # .out 结果不可能是 leaf
        self.assertTrue(out.grad_fn is not None and out.grad_fn.__class__.__name__ == "NotImplemented")
        with self.assertRaisesRegex(
                RuntimeError,
                r"derivative for aten::conj_physical is not implemented"):
            (out.real.sum() + out.imag.sum()).backward()

    def test_conj_physical_out_call_error_out_requires_grad(self):
        # .out 调用报错：out 张量显式 requires_grad 时，官方抛 "functions with out=...
        # arguments don't support automatic differentiation"（仅 out 带梯度、输入不带亦同）。
        x = torch.tensor([1 + 2j, 3 - 4j], device='npu', requires_grad=True)
        o = torch.empty_like(x).requires_grad_()
        with self.assertRaisesRegex(
                RuntimeError,
                r"functions with out=\.\.\. arguments don't support automatic differentiation"):
            torch.conj_physical(x, out=o)
        # 仅 out 带梯度（输入 requires_grad=False）同样报错
        x2 = torch.tensor([1 + 2j, 3 - 4j], device='npu')
        o2 = torch.empty_like(x2).requires_grad_()
        with self.assertRaisesRegex(
                RuntimeError,
                r"functions with out=\.\.\. arguments don't support automatic differentiation"):
            torch.conj_physical(x2, out=o2)

    def test_conj_physical_no_cpu_fallback(self):
        # 不触发 CPU fallback：断言走原生 aclnnMul 路径（未落到 real/imag/neg/complex
        # composite 回退）。仅查 device.type 不足证——composite 结果也可贴 npu 设备；
        # 用 profiler 命中 NPU kernel 事件才确凿（仓库既有 no-fallback 写法，test_viewcopy.py）。
        #
        # functional 复数路径实测（CANN 9.2.0 / 910B4）：非 is_conj 输入走官方
        # `_conj_physical` 的 `empty_like + conj_physical_out` → 本文件 .out kernel
        # （aclnnMul）；仅 is_conj 输入才走 `self.conj().clone()`（aclnnInplaceCopy），
        # 不进本 kernel。故非 is_conj 的 functional 与显式 .out 都应命中 aclnnMul。
        torch.manual_seed(7)
        x = complex_randn(256)
        with torch.autograd.profiler.profile(use_device='npu') as prof:
            y = torch.conj_physical(x)
            torch.npu.synchronize()
        self.assertEqual(y.device.type, 'npu')
        self.assertTrue(eq(y.cpu(), torch.conj_physical(x.cpu())))
        # 方案D kernel = view_as_real + aclnnMul（mask 广播乘），aclnnMul 即原生路径铁证；
        # 若 CPU 回退（real/imag/neg/complex），profiler 不会出现 aclnnMul。
        self.assertTrue(
            check_operators_in_prof(['aclnnMul'], prof),
            "conj_physical fell back to CPU composite: no aclnnMul kernel observed",
        )
        # 显式 .out 变体同样命中同一 .out kernel（aclnnMul），数值与参考一致
        out = torch.empty_like(x)
        with torch.autograd.profiler.profile(use_device='npu') as prof_out:
            torch.conj_physical(x, out=out)
            torch.npu.synchronize()
        self.assertTrue(
            check_operators_in_prof(['aclnnMul'], prof_out),
            "conj_physical.out fell back: no aclnnMul kernel observed",
        )
        self.assertTrue(eq(out.cpu(), torch.conj_physical(x.cpu())))


class TestConjPhysicalMemory(TestCase):
    """内存用例 —— 额外分配、峰值、泄漏；GPU 同场景对比（“不恶化”）。"""

    def test_mem_functional_peak(self):
        # 归因到算子的额外分配 = 输入/输出构造完成后、执行算子前重置峰值，
        # 排除 complex_randn 内部实虚部临时对峰值的污染（实测构造峰值可达 2×输入）。
        # 方案D（mask 广播乘直达输出）：功能式额外分配 = 输出 1× 输入 → 与 GPU 持平。
        reset_mem()
        x = complex_randn(4096, 4096)                                 # 128MB
        base = torch.npu.memory_allocated()
        torch.npu.reset_peak_memory_stats()
        # aclnn workspace 基线：同 shape/dtype 的 native mul.out（A5/CANN9.2.0 上任何
        # aclnn 调用都计费固定 ~16MiB、与张量尺寸无关，非本算子特有、非持久分配），先测出
        # 并扣除，使归因反映算子的真实边际分配——否则跨设备对比会把平台常量计费误判为算子
        # 开销（GPU 无此计费机制，结构上不公）。口径同 test_mem_out_reuses_buffer。
        ctrl = torch.empty_like(x)
        torch.mul(x, 2.0, out=ctrl)
        torch.npu.synchronize()
        workspace = torch.npu.max_memory_allocated() - base
        torch.npu.reset_peak_memory_stats()
        y = torch.conj_physical(x)
        torch.npu.synchronize()
        npu_attr = torch.npu.max_memory_allocated() - base - workspace   # 真实归因 = 1× 输出
        # NPU-only 硬约束：1× 输出 + 少量调度缓冲
        self.assertLessEqual(npu_attr, x.numel() * 8 * 1.2)
        if torch.cuda.is_available():                      # GPU 对照（同规模）
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            gx = complex_randn(4096, 4096, device='cuda')
            gbase = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            torch.conj_physical(gx)
            torch.cuda.synchronize()
            gpu_attr = torch.cuda.max_memory_allocated() - gbase   # GPU 归因 = 1×输入
            # “不恶化”：真实归因 1× 输入（GPU 持平）→ ≤1.1×（两端均已扣除平台常量，公平可比）
            self.assertLessEqual(npu_attr, gpu_attr * 1.1)

    def test_mem_inplace_no_extra_alloc(self):
        # 原地：mask 广播乘直接写回共享 storage，无同规模额外分配（峰值≈0，GPU 持平）
        reset_mem()
        x = complex_randn(8192, 8192)
        base = torch.npu.memory_allocated()
        torch.npu.reset_peak_memory_stats()
        x.conj_physical_()
        torch.npu.synchronize()
        peak_delta = torch.npu.max_memory_allocated() - base
        self.assertLessEqual(peak_delta, x.numel() * 4)            # 仅允许少量调度临时

    def test_mem_out_reuses_buffer(self):
        # out 变体：mask 乘直达用户 out，不新增大输出分配。
        # A5(CANN 9.2.0) 上任何 aclnn .out 调用都会产生一块固定大小 workspace
        # （实测约 16MB，与张量尺寸无关，native mul.out 亦如此）；先以同形状同调用链
        # 的 mul.out 测出该基线并扣除，再断言 conj_physical.out 不产生随尺寸放大的
        # 额外输出分配（若回归为“临时新建同规模输出”，将多出 ~8MB，超出基线+1MB）。
        reset_mem()
        x = complex_randn(1024, 1024)
        out = torch.empty_like(x)
        torch.npu.synchronize()
        base = torch.npu.memory_allocated()
        torch.npu.reset_peak_memory_stats()
        torch.mul(x, 2.0, out=out)                            # 对照基线（aclnnMul .out）
        torch.npu.synchronize()
        baseline = torch.npu.max_memory_allocated() - base
        torch.npu.reset_peak_memory_stats()
        torch.conj_physical(x, out=out)
        torch.npu.synchronize()
        self.assertLessEqual(torch.npu.max_memory_allocated() - base,
                             baseline + 1024 * 1024)          # 仅允许少量调度临时

    def test_mem_no_leak(self):
        # 泄漏：释放后内存回到基线（循环 100 次）
        reset_mem()
        x = complex_randn(1024, 1024)
        base = torch.npu.memory_allocated()
        for _ in range(100):
            y = torch.conj_physical(x)
            del y
        torch.npu.synchronize()
        self.assertLessEqual(torch.npu.memory_allocated(), base + 1024 * 1024)  # 回到基线（允许少量缓存）

    def test_mem_large_tensor(self):
        # 大张量压力：峰值有界、无 OOM
        reset_mem()
        x = complex_randn(16384, 16384)                        # 4GB
        y = torch.conj_physical(x)
        torch.npu.synchronize()
        # 设备侧先取标量再落 host：整块 .cpu() 会把 4GB 大张量搬去 host，只为比较一个元素
        self.assertTrue(eq(y[0, 0].cpu(), torch.conj_physical(x[0, 0].cpu())))
        del y, x
        torch.npu.empty_cache()


class TestConjPhysicalDeterministic(TestCase):
    """确定性用例 —— conj_physical 纯逐元素、无归约/原子/随机源，天然确定，固化该保证。"""

    def test_determinism_repeat_call(self):
        torch.manual_seed(3)
        x = complex_randn(512, 512)
        ref = torch.conj_physical(x)
        for _ in range(50):
            self.assertTrue(eq(torch.conj_physical(x), ref))
        # 原地重复同样确定
        y = x.clone()
        for _ in range(20):
            y2 = y.clone()
            y2.conj_physical_()
            self.assertTrue(eq(y2, torch.conj_physical(x)))

    def test_determinism_fixed_seed_cross_run(self):
        # 固定 seed 下构造同一输入 → 输出一致
        torch.manual_seed(11)
        a = complex_randn(256)
        r1 = torch.conj_physical(a)
        torch.manual_seed(11)
        b = complex_randn(256)
        self.assertTrue(eq(r1, torch.conj_physical(b)))

    def test_determinism_with_algorithms_switch(self):
        torch.manual_seed(0)
        x = complex_randn(128)
        y1 = torch.conj_physical(x)
        old_flag = torch.are_deterministic_algorithms_enabled()
        old_level = None
        if hasattr(torch.npu, '_get_deterministic_level'):
            old_level = torch.npu._get_deterministic_level()
        torch.use_deterministic_algorithms(True)
        try:
            if hasattr(torch.npu, 'set_deterministic_level'):
                torch.npu.set_deterministic_level(1)
        except (RuntimeError, NotImplementedError):
            pass
        try:
            y2 = torch.conj_physical(x)
            self.assertTrue(eq(y1, y2))
        finally:
            torch.use_deterministic_algorithms(old_flag)
            # 恢复 deterministic level：set_deterministic_level 是进程级全局状态，
            # 若不恢复会污染同 runner 后续用例（对齐 test_npu_mhc_pre.py 既有写法）。
            # restore 同样带 hasattr 守卫：与 set 侧对称，避免 "get 存在 / set 缺失"
            # 的非对称环境下 finally 抛 AttributeError 覆盖断言失败。
            if old_level is not None and hasattr(torch.npu, 'set_deterministic_level'):
                torch.npu.set_deterministic_level(old_level)

    def test_determinism_multi_stream(self):
        s1 = torch.npu.Stream()
        s2 = torch.npu.Stream()
        x = complex_randn(256)
        ref = torch.conj_physical(x)
        with torch.npu.stream(s1):
            r1 = torch.conj_physical(x)
        with torch.npu.stream(s2):
            r2 = torch.conj_physical(x)
        torch.npu.synchronize()
        self.assertTrue(eq(r1, ref))
        self.assertTrue(eq(r2, ref))


class TestConjPhysicalMeta(TestCase):
    """Meta/FX 专项用例 —— 守护 pytorch-npu 的 Meta 注册与 kernel 的 fake-or-meta 短路：

    torch_npu 的 opapi 算子在 FakeTensorMode / dynamo fake pass 下 dispatch 直达原生
    kernel（Meta 注册不拦截 NPU fake，实测 py_impl(Meta) 不被调用），因此 kernel 自身
    必须对 fake 输入短路、返回 shape/dtype 正确的空张量（对齐 OneHotKernelNpuOpApi 约定）。
    本组用例在 NPU fake 张量上验证 functional/out/inplace 三态及非连续 stride，守护
    图模式 shape 推导不回归（不落设备 kernel、不物化真实 mask）。"""

    def _make_complex_fake(self, *size, device='npu', dtype=torch.complex64):
        # FakeTensorMode 上下文内构造 NPU device 的 fake complex 张量
        ctype = torch.float32 if dtype == torch.complex64 else torch.float64
        return torch.complex(torch.randn(*size, dtype=ctype, device=device),
                             torch.randn(*size, dtype=ctype, device=device))

    def test_meta_functional(self):
        with FakeTensorMode():
            x = self._make_complex_fake(16)
            y = torch.conj_physical(x)
        self.assertIsInstance(y, FakeTensor)
        self.assertEqual(y.shape, torch.Size([16]))
        self.assertEqual(y.dtype, torch.complex64)
        self.assertEqual(y.device.type, 'npu')
        self.assertFalse(y.is_conj())

    def test_meta_real_alias(self):
        with FakeTensorMode():
            x = torch.randn(16, device='npu')
            y = torch.conj_physical(x)
        self.assertTrue(y is x)                       # 实数功能式 = 别名（与真实路径一致）

    def test_meta_out(self):
        with FakeTensorMode():
            x = self._make_complex_fake(8)
            out = torch.empty_like(x)
            y = torch.conj_physical(x, out=out)
        self.assertTrue(y is out)                     # .out：结果复用 out 缓冲
        self.assertEqual(y.shape, torch.Size([8]))

    def test_meta_inplace(self):
        with FakeTensorMode():
            x = self._make_complex_fake(8)
            r = x.conj_physical_()
        self.assertTrue(r is x)                       # 原地：共享 storage

    def test_meta_noncontiguous(self):
        # 非连续（转置，stride 反序）输入：Meta 推导不依赖连续性
        with FakeTensorMode():
            x = self._make_complex_fake(4, 8)
            xt = x.t()
            self.assertFalse(xt.is_contiguous())
            y = torch.conj_physical(xt)
        self.assertEqual(y.shape, torch.Size([8, 4]))

    def test_meta_is_conj_input(self):
        # is_conj 输入：功能式输出非 conj（物化为底层原值，与真实路径一致）
        with FakeTensorMode():
            x = self._make_complex_fake(8)
            xc = x.conj()
            self.assertTrue(xc.is_conj())
            y = torch.conj_physical(xc)
        self.assertFalse(y.is_conj())

    def test_meta_inplace_noncontig_view_chain(self):
        # 5737#1：inplace 嵌套在非连续视图链上时 alias 传播——原地作用于切片视图，
        # 返回视图本身且与基张量共享 storage（与 eager 一致）。
        with FakeTensorMode():
            base = self._make_complex_fake(16, 8)
            v = base[::2, :]
            self.assertFalse(v.is_contiguous())
            r = v.conj_physical_()
        self.assertTrue(r is v)
        self.assertIs(v.untyped_storage(), base.untyped_storage())  # 共享同一 storage 对象

    def test_meta_out_aliases_input(self):
        # 5737#1：out 与输入重叠（out=self）时 alias 传播——.out 直接写回输入，
        # 结果为输入本身（共享 storage）。
        with FakeTensorMode():
            x = self._make_complex_fake(8)
            y = torch.conj_physical(x, out=x)
        self.assertTrue(y is x)

    def test_meta_inplace_repeated_nested(self):
        # 5737#1：连续多次 inplace——每次均返回同一张量，alias 关系稳定
        # （用例名沿用 issue 的“嵌套”表述，实为顺序连续调用）。
        with FakeTensorMode():
            x = self._make_complex_fake(8)
            r1 = x.conj_physical_()
            r2 = x.conj_physical_()
            r3 = x.conj_physical_()
        self.assertTrue(r1 is x)
        self.assertTrue(r2 is x)
        self.assertTrue(r3 is x)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
class TestConjPhysicalGpuNpuCompare(TestCase):
    """与 GPU 基线对比 —— 精度逐位一致、吞吐/时延不低于阈值（“不恶化”）。"""

    def test_accuracy_gpu_npu_bitwise(self):
        torch.manual_seed(42)
        x = complex_randn(4, 8, 16, device='cuda')
        y_cuda = torch.conj_physical(x)
        y_npu = torch.conj_physical(x.to('npu'))
        self.assertTrue(eq(y_npu.cpu(), y_cuda.cpu()))

    def test_perf_gpu_npu_throughput(self):
        # 吞吐/时延对比（实测记录，验收阈值见 Spec §8.4）：NPU 吞吐 ≥ CUDA 的 50%
        # （"不恶化"宽松档）。不做 NPU ≥ CUDA 的硬断言：910B 系列实测 HBM 带宽
        # （约 1.6TB/s 级）低于 A100（约 2.0TB/s），硬断言在双卡机器上几乎必然失败；
        # 且亚毫秒级调用的墙钟计时噪声占比高。取最优（最短）耗时降噪。
        # 有效带宽按"读+写"计：complex64 每元素 8B 读 + 8B 写 = 16B/元素。
        sizes = [(1024, 1024), (2048, 2048), (4096, 4096)]
        throughput = {}
        for size in sizes:
            xc = complex_randn(*size, device='cuda')
            xn = complex_randn(*size, device='npu')
            for dev, x in (('cuda', xc), ('npu', xn)):
                for _ in range(10):                            # 预热
                    torch.conj_physical(x)
                (torch.cuda.synchronize() if dev == 'cuda' else torch.npu.synchronize())
                best_dt = float('inf')
                for _ in range(5):                             # 取最优耗时降噪
                    t0 = time.perf_counter()
                    for _ in range(50):
                        torch.conj_physical(x)
                    (torch.cuda.synchronize() if dev == 'cuda' else torch.npu.synchronize())
                    best_dt = min(best_dt, time.perf_counter() - t0)
                gbps = (50 * size[0] * size[1] * 16) / best_dt / 1e9   # 16B = 读8B + 写8B
                throughput[(dev, size)] = gbps
                print(f"{dev} {size}: {gbps:.2f} GB/s")
            self.assertGreaterEqual(
                throughput[('npu', size)],
                throughput[('cuda', size)] * 0.5,
                msg=f"NPU throughput is below 50% of the GPU baseline for {size}",
            )


if __name__ == "__main__":
    run_tests()
