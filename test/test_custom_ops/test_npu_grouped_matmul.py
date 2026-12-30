import math
import unittest
import copy
import struct
from struct import pack, unpack
import numpy as np
import torch
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import SupportedDevices


class TestGroupedMatmul(TestCase):
    def deq_scale_generate(self, deq_scale_shape):
        fp32_deq_scale = np.random.uniform(low=0.01, high=0.03, size=deq_scale_shape).astype(np.float32)
        temp_quant_tensor = np.random.randint(1, 3, deq_scale_shape).astype(np.float32)
        temp_quant_tensor_api = copy.deepcopy(temp_quant_tensor).astype(np.int64)
        for i, _ in enumerate(temp_quant_tensor_api):
            temp_quant_tensor_api[i] = struct.unpack('!I', struct.pack('!f', temp_quant_tensor_api[i]))[0]
            temp_quant_tensor_api[i] = temp_quant_tensor_api[i] | np.int64(0x400000000000)
        uint64_deq_scale = np.frombuffer(temp_quant_tensor_api, np.int64)
        return fp32_deq_scale, uint64_deq_scale

    def perchannelcube_templater_scale_generate(self, deq_scale_shape):
        fp32_deq_scale = np.random.uniform(low=-5, high=5, size=deq_scale_shape).astype(np.float32)

        uint32_deq_scale = np.frombuffer(fp32_deq_scale, np.uint32)
        uint32_deq_scale &= 0XFFFFE000
        fp32_deq_scale_post = np.frombuffer(uint32_deq_scale, np.float32)
        uint64_deq_scale = np.zeros(deq_scale_shape, np.uint64).flatten()
        uint64_deq_scale |= np.uint64(uint32_deq_scale)
        int64_deq_scale = np.frombuffer(uint64_deq_scale, np.int64)
        return fp32_deq_scale_post.reshape(deq_scale_shape), int64_deq_scale.reshape(deq_scale_shape)

    def single_matmul(self, x, w, *, b=None, scale=None, offset=None, antiquantScale=None, antiquantOffset=None, out_dtype=None):
        if antiquantScale is not None:
            w = torch.from_numpy(w).to(torch.float16)
            w = (w + antiquantOffset) * antiquantScale
        y = np.matmul(x, w)
        if b is not None:
            y += b
        if scale is not None:
            if out_dtype == torch.int8 or not out_dtype:
                y = y * scale
                y = self.float32_to_int9(y)
                y = np.clip(y, -128, 127)
                y = y.astype(np.int8)
            elif out_dtype == torch.bfloat16 or out_dtype == torch.float16 or out_dtype == torch.float32:
                y = y * scale
        return y

    def supported_op_exec(self, x, weight, *, bias=None, scale=None, offset=None, antiquantScale=None,
                          antiquantOffset=None, group_list=None, split_item=0, group_type=None, tuning_config=None, out_dtype=None):
        x_split = []
        if split_item == 0 or split_item == 2:
            x_split = x
        elif split_item == 1 or split_item == 3:
            x_offset = 0
            if group_type == 2:
                for item in group_list:
                    x_split.append(x[0][:, x_offset:item])
                    x_offset = item
            else:
                for item in group_list:
                    x_split.append(x[0][x_offset:item, :])
                    x_offset = item
        bias = bias or [None] * len(weight)
        output = []
        if antiquantScale is not None:
            output = [self.single_matmul(x_split[i], weight[i], b=bias[i], antiquantScale=antiquantScale[i],
                                         antiquantOffset=antiquantOffset[i]) for i in range(len(weight))]
        elif scale is not None:
            output = [torch.from_numpy(self.single_matmul(x_split[i], weight[i], b=bias[i],
                                       scale=scale[i], out_dtype=out_dtype)) for i in range(len(weight))]
        elif group_type == 2:
            output = []
            for i, _ in enumerate(weight):
                output.append(self.single_matmul(x_split[i], weight[i], b=bias[i]).unsqueeze(0))
        else:
            output = [self.single_matmul(x_split[i], weight[i], b=bias[i]) for i in range(len(weight))]
        if split_item == 2 or split_item == 3:
            output = [torch.cat(output, 0)]
        return output

    def weight_quant_single_matmul(self, x, w, *, b=None, scale=None, offset=None, antiquantScale=None,
                                   antiquantOffset=None, pertokenScale=None, out_dtype=None):
        is_mx_a8w4 = x.dtype == torch.float8_e4m3fn and w.dtype == torch.float32
        w = w.to(torch.float32)
        w = w / 64 if is_mx_a8w4 else w
        if antiquantOffset is not None:
            w = w + antiquantOffset
        w = w * antiquantScale.to(torch.float16)
        w = w.to(torch.float32)
        x = x.to(torch.float32)
        if pertokenScale is not None:
            x = x * pertokenScale.to(torch.float32)
        y = torch.matmul(x, w)
        if b is not None:
            y += b
        if scale is not None:
            if out_dtype == torch.int8 or not out_dtype:
                y = y * scale
                y = self.float32_to_int9(y)
                y = np.clip(y, -128, 127)
                y = y.astype(np.int8)
            elif out_dtype == torch.bfloat16 or out_dtype == torch.float16 or out_dtype == torch.float32:
                y = y * scale
        return y

    def gmm_weight_quant_op_exec(self, x, weight, *, bias=None, scale=None, offset=None, antiquantScale=None,
                                 pertokenScale=None, antiquantOffset=None, group_list=None, split_item=0,
                                 tuning_config=None, out_dtype=None, group_list_type=None):
        # 单单单
        wi = weight[0]
        ai = antiquantScale[0]
        # 数据按E切分
        x_split, w_split, pk_split, antiS_split, antiO_split = [], [], [], [], []
        E = len(group_list)
        if split_item == 3 and group_list_type == 1:
            s_offset = 0
            for i in range(E):
                end = s_offset + group_list[i]
                x_split.append(x[0][s_offset:end, :])
                pk_split.append(pertokenScale[0][s_offset:end, :])
                s_offset += group_list[i]
                w_split.append(wi[i])
                antiS_split.append(ai[i])
        if antiquantOffset is not None:
            antiO_split = np.split(antiquantOffset, E, axis=0)

        bias = bias or [None] * len(w_split)
        antiO_split = antiO_split if antiquantOffset is not None else [None] * len(w_split)
        pk_split = pk_split if pertokenScale is not None else [None] * len(w_split)

        output = []
        if antiquantOffset is None:
            output = [self.weight_quant_single_matmul(x_split[i], w_split[i], b=bias[i], antiquantScale=antiS_split[i],
                                            pertokenScale=pk_split[i], antiquantOffset=antiO_split[i])
                        for i in range(len(w_split))]
        if split_item == 2 or split_item == 3:
            output = [torch.cat(output, 0)]
        return output

    def float32_to_int9(self, fp32):
        int_value = (np.round(fp32.numpy())).astype(int)
        int9_value = np.clip(int_value, -256, 255)
        return int_value

    def custom_op_exec(self, x, weight, *, bias=None, scale=None, offset=None, antiquantScale=None,
                       antiquantOffset=None, group_list=None, split_item=0, group_type=None,
                       output_dtype=None, tuning_config=None, group_list_type=None, per_token_scale=None,
                       per_token_scale_dtype=None):
        if group_type is not None:
            return torch_npu.npu_grouped_matmul(x, weight, bias=bias, scale=scale, offset=offset,
                                                antiquant_scale=antiquantScale, antiquant_offset=antiquantOffset,
                                                group_list=group_list, split_item=split_item,
                                                group_type=group_type, output_dtype=output_dtype,
                                                group_list_type=group_list_type, per_token_scale=per_token_scale,
                                                per_token_scale_dtype=per_token_scale_dtype)
        else:
            return torch_npu.npu_grouped_matmul(x, weight, bias=bias, scale=scale, offset=offset,
                                                antiquant_scale=antiquantScale, antiquant_offset=antiquantOffset,
                                                group_list=group_list, split_item=split_item, output_dtype=output_dtype)

    def custom_op_exec_mxfp4(self, x, weight, *, bias=None, scale=None, offset=None, antiquantScale=None,
                       antiquantOffset=None, group_list=None, split_item=0, group_type=None,
                       output_dtype=None, tuning_config=None):
        if group_type is not None:
            return torch_npu.npu_grouped_matmul(x, weight, bias=bias, scale=scale, offset=offset,
                                                antiquant_scale=antiquantScale, antiquant_offset=antiquantOffset,
                                                group_list=group_list, split_item=split_item,
                                                group_type=group_type, output_dtype=output_dtype,
                                                x_dtype=torch_npu.float4_e2m1fn_x2, weight_dtype=torch_npu.float4_e2m1fn_x2,
                                                scale_dtype=torch_npu.float8_e8m0fnu, per_token_scale_dtype=torch_npu.float8_e8m0fnu)
        else:
            return torch_npu.npu_grouped_matmul(x, weight, bias=bias, scale=scale, offset=offset,
                                                antiquant_scale=antiquantScale, antiquant_offset=antiquantOffset,
                                                group_list=group_list, split_item=split_item, output_dtype=output_dtype,
                                                x_dtype=torch_npu.float4_e2m1fn_x2, weight_dtype=torch_npu.float4_e2m1fn_x2,
                                                scale_dtype=torch_npu.float8_e8m0fnu, per_token_scale_dtype=torch_npu.float8_e8m0fnu)

    FP4_E2M1_MAG = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    def mxfp4_decode(self, codes):
        signs = np.where((codes & 0x8) != 0, -1.0, 1.0)
        mags = np.array(self.FP4_E2M1_MAG, dtype=np.float64)[codes & 0x7]
        return signs * mags

    def e8m0_decode(self, codes):
        assert not np.any(codes == 255), "E8M0 code 255 is NaN"
        return np.exp2((codes.astype(np.int64) - 127).astype(np.float64))

    def pack_fp4(self, codes):
        _, cols = codes.shape
        assert cols % 2 == 0, "FP4 打包轴必须为偶数"
        low = codes[:, 0::2].astype(np.uint8)
        high = codes[:, 1::2].astype(np.uint8) << 4
        return (low | high).astype(np.uint8)

    def make_fp4_tensor(self, packed, transpose=False):
        buf = torch.empty(packed.shape, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        buf.view(torch.uint8).copy_(torch.from_numpy(packed))
        buf = buf.npu()
        return buf.t() if transpose else buf

    def mxfp4_splitk_golden(self, a_codes, b_codes, sa_codes, sb_codes, k_groups, m, n):
        a_val = self.mxfp4_decode(a_codes)
        b_val = self.mxfp4_decode(b_codes)
        sa_val = self.e8m0_decode(sa_codes)
        sb_val = self.e8m0_decode(sb_codes)
        out = np.zeros((len(k_groups), m, n), dtype=np.float64)
        p_g = 0
        for g, k_g in enumerate(k_groups):
            if k_g == 0:
                continue
            # 组 g 在 S 轴的起始行：s_g = floor(p_g/64) + g
            s_g = p_g // 64 + g
            a_g = a_val[p_g:p_g + k_g, :]
            b_g = b_val[p_g:p_g + k_g, :]
            acc = np.zeros((m, n), dtype=np.float64)
            for blk in range((k_g + 31) // 32):
                lo, hi = 32 * blk, min(32 * (blk + 1), k_g)
                row, sub = s_g + blk // 2, blk % 2
                acc += ((a_g[lo:hi, :].T @ b_g[lo:hi, :])
                        * sa_val[row, :, sub][:, None] * sb_val[row, :, sub][None, :])
            out[g] = acc
            p_g += k_g
        return out

    def mxfp4_splitk_case(self, m, n, k_groups, seed):
        g = len(k_groups)
        k = int(sum(k_groups))
        s = k // 64 + g
        rng = np.random.RandomState(seed)
        a_codes = rng.randint(0, 16, size=(k, m)).astype(np.uint8)
        b_codes = rng.randint(0, 16, size=(k, n)).astype(np.uint8)
        sa_codes = rng.randint(129, 136, size=(s, m, 2)).astype(np.uint8)
        sb_codes = rng.randint(129, 136, size=(s, n, 2)).astype(np.uint8)
        for gi in range(g):
            p_g = int(sum(k_groups[:gi]))
            sa_codes[p_g // 64 + gi] = 129 + gi % 7
            sb_codes[p_g // 64 + gi] = 129 + (2 * gi) % 7

        x = self.make_fp4_tensor(self.pack_fp4(a_codes), transpose=True)
        weight = self.make_fp4_tensor(self.pack_fp4(b_codes), transpose=False)
        sa = torch.from_numpy(sa_codes.copy()).view(torch.float8_e8m0fnu).npu().transpose(0, 1)
        sb = torch.from_numpy(sb_codes.copy()).view(torch.float8_e8m0fnu).npu()
        group_list = torch.tensor(np.cumsum(k_groups), dtype=torch.int64).npu()

        golden = self.mxfp4_splitk_golden(a_codes, b_codes, sa_codes, sb_codes, k_groups, m, n)
        golden_np = torch.from_numpy(golden).to(torch.bfloat16).to(torch.float32).numpy()

        output = torch_npu.npu_grouped_matmul(
            [x], [weight], bias=None, scale=[sb], offset=None,
            antiquant_scale=None, antiquant_offset=None, per_token_scale=[sa],
            group_list=group_list, split_item=3, group_type=2, group_list_type=0,
            output_dtype=torch.bfloat16,
            x_dtype=torch_npu.float4_e2m1fn_x2, weight_dtype=torch_npu.float4_e2m1fn_x2,
            scale_dtype=torch_npu.float8_e8m0fnu,
            per_token_scale_dtype=torch_npu.float8_e8m0fnu)[0]
        actual = output.to(torch.float32).cpu().numpy()

        for gi, k_g in enumerate(k_groups):
            if k_g == 0:
                self.assertTrue(np.all(actual[gi] == 0), f"空组 g={gi} 输出不全为 0")
        self.assertRtolEqual(golden_np, actual, 0.01, 0.01)

    def custom_op_exec_hif4(self, x, weight, *, bias=None, scale=None, offset=None, antiquantScale=None, pertoken_scale=None,
                       antiquantOffset=None, group_list=None, split_item=0, group_type=None,
                       output_dtype=None, tuning_config=None, group_list_type=None):
        if group_type is not None:
            return torch_npu.npu_grouped_matmul(x, weight, bias=bias, scale=scale, offset=offset,
                                                antiquant_scale=antiquantScale, antiquant_offset=antiquantOffset,
                                                group_list=group_list, split_item=split_item,
                                                group_type=group_type, output_dtype=output_dtype,
                                                per_token_scale=pertoken_scale,
                                                group_list_type=group_list_type,
                                                x_dtype=torch_npu.hifloat4_x2, weight_dtype=torch_npu.hifloat4_x2,
                                                scale_dtype=torch_npu.hifloat4_scale, per_token_scale_dtype=torch_npu.hifloat4_scale)
        else:
            return torch_npu.npu_grouped_matmul(x, weight, bias=bias, scale=scale, offset=offset,
                                                antiquant_scale=antiquantScale, antiquant_offset=antiquantOffset,
                                                per_token_scale=pertoken_scale,
                                                group_list=group_list, split_item=split_item, output_dtype=output_dtype,
                                                group_list_type=group_list_type,
                                                x_dtype=torch_npu.hifloat4_x2, weight_dtype=torch_npu.hifloat4_x2,
                                                scale_dtype=torch_npu.hifloat4_scale, per_token_scale_dtype=torch_npu.hifloat4_scale)

    def get_group_list(self, m, g):
        step = (m - 0) // (g - 1)
        data = [i * step for i in range(g)]
        group_list = torch.tensor(data, dtype=torch.int64).npu()
        group_list[-1] = m
        return group_list

    @SupportedDevices(['Ascend910B'])
    def test_npu_grouped_matmul_0(self): # 多多多
        torch.manual_seed(0)
        x1 = torch.normal(mean=0., std=0.1, size=(256, 256), dtype=torch.float16)
        x2 = torch.normal(mean=0., std=0.1, size=(1024, 256), dtype=torch.float16)
        x3 = torch.normal(mean=0., std=0.1, size=(512, 1024), dtype=torch.float16)
        x = [x1, x2, x3]
        weight1 = torch.normal(mean=0., std=0.1, size=(256, 256), dtype=torch.float16)
        weight2 = torch.normal(mean=0., std=0.1, size=(256, 1024), dtype=torch.float16)
        weight3 = torch.normal(mean=0., std=0.1, size=(1024, 128), dtype=torch.float16)
        weight = [weight1, weight2, weight3]
        bias1 = torch.normal(mean=0., std=0.1, size=(256,), dtype=torch.float16)
        bias2 = torch.normal(mean=0., std=0.1, size=(1024,), dtype=torch.float16)
        bias3 = torch.normal(mean=0., std=0.1, size=(128,), dtype=torch.float16)
        bias = [bias1, bias2, bias3]
        group_list = None
        split_item = 0

        x_clone = []
        weight_clone = []
        bias_clone = []
        for x_i in x:
            x_clone.append(x_i.clone().npu())
        for weight_i in weight:
            weight_clone.append(weight_i.clone().npu())
        for bias_i in bias:
            bias_clone.append(bias_i.clone().npu())

        supported_output = self.supported_op_exec(x, weight, bias=bias, group_list=group_list, split_item=split_item)
        custom_output = self.custom_op_exec(x_clone, weight_clone, bias=bias_clone, group_list=group_list,
                                            split_item=split_item, group_type=-1)

        self.assertRtolEqual(x[0], x_clone[0], 0.001)
        self.assertRtolEqual(x[1], x_clone[1], 0.001)
        self.assertRtolEqual(x[2], x_clone[2], 0.001)
        self.assertRtolEqual(supported_output[0], custom_output[0], 0.001)
        self.assertRtolEqual(supported_output[1], custom_output[1], 0.001)
        self.assertRtolEqual(supported_output[2], custom_output[2], 0.001)

    @SupportedDevices(['Ascend910B'])
    def test_npu_grouped_matmul_0_multi_dim(self): # 多多多（x多维）
        torch.manual_seed(0)
        x1 = torch.normal(mean=0., std=0.1, size=(7, 1024, 96), dtype=torch.float16)
        x2 = torch.normal(mean=0., std=0.1, size=(7, 1024, 32), dtype=torch.float16)
        x = [x1, x2]
        weight1 = torch.normal(mean=0., std=0.1, size=(96, 5120), dtype=torch.float16)
        weight2 = torch.normal(mean=0., std=0.1, size=(32, 8192), dtype=torch.float16)
        weight = [weight1, weight2]
        bias1 = torch.normal(mean=0., std=0.1, size=(5120,), dtype=torch.float16)
        bias2 = torch.normal(mean=0., std=0.1, size=(8192,), dtype=torch.float16)
        bias = [bias1, bias2]
        group_list = None
        split_item = 0

        x_clone = []
        weight_clone = []
        bias_clone = []
        for x_i in x:
            x_clone.append(x_i.clone().npu())
        for weight_i in weight:
            weight_clone.append(weight_i.clone().npu())
        for bias_i in bias:
            bias_clone.append(bias_i.clone().npu())

        supported_output = self.supported_op_exec(x, weight, bias=bias, group_list=group_list, split_item=split_item)
        custom_output = self.custom_op_exec(x_clone, weight_clone, bias=bias_clone, group_list=group_list,
                                            split_item=split_item, group_type=-1)

        self.assertRtolEqual(x[0], x_clone[0], 0.001)
        self.assertRtolEqual(x[1], x_clone[1], 0.001)
        self.assertRtolEqual(supported_output[0], custom_output[0], 0.001)
        self.assertRtolEqual(supported_output[1], custom_output[1], 0.001)

    @SupportedDevices(['Ascend910B'])
    def test_npu_grouped_matmul_1(self): # 单单单
        torch.manual_seed(0)
        x1 = torch.normal(mean=0., std=0.1, size=(1792, 1024), dtype=torch.float16)
        x = [x1]
        weight1 = torch.normal(mean=0., std=0.1, size=(2, 1024, 256), dtype=torch.float16)
        weight = [weight1[0], weight1[1]]
        group_list = torch.tensor([256, 1792]).npu()
        split_item = 3
        group_type = 0

        x_clone = []
        weight_clone = []
        bias_clone = []
        for x_i in x:
            x_clone.append(x_i.clone().npu())

        weight_clone.append(weight1.clone().npu())

        supported_output = self.supported_op_exec(x, weight, bias=None, group_list=group_list, split_item=split_item)
        custom_output = self.custom_op_exec(x_clone, weight_clone, bias=None, group_list=group_list,
                                            split_item=split_item, group_type=group_type)

        self.assertRtolEqual(supported_output[0], custom_output[0], 0.001)

    @SupportedDevices(['Ascend910B'])
    def test_npu_grouped_matmul_2(self): # 多多单
        torch.manual_seed(0)
        x1 = torch.normal(mean=0., std=0.1, size=(256, 256), dtype=torch.float16)
        x2 = torch.normal(mean=0., std=0.1, size=(1024, 256), dtype=torch.float16)
        x3 = torch.normal(mean=0., std=0.1, size=(512, 1024), dtype=torch.float16)
        x = [x1, x2, x3]
        weight1 = torch.normal(mean=0., std=0.1, size=(256, 256), dtype=torch.float16)
        weight2 = torch.normal(mean=0., std=0.1, size=(256, 256), dtype=torch.float16)
        weight3 = torch.normal(mean=0., std=0.1, size=(1024, 256), dtype=torch.float16)
        weight = [weight1, weight2, weight3]
        bias1 = torch.normal(mean=0., std=0.1, size=(256,), dtype=torch.float16)
        bias2 = torch.normal(mean=0., std=0.1, size=(256,), dtype=torch.float16)
        bias3 = torch.normal(mean=0., std=0.1, size=(256,), dtype=torch.float16)
        bias = [bias1, bias2, bias3]
        group_list = None
        split_item = 2
        group_type = 0

        x_clone = []
        weight_clone = []
        bias_clone = []
        for x_i in x:
            x_clone.append(x_i.clone().npu())
        for weight_i in weight:
            weight_clone.append(weight_i.clone().npu())
        for bias_i in bias:
            bias_clone.append(bias_i.clone().npu())

        supported_output = self.supported_op_exec(x, weight, bias=bias, group_list=group_list,
                                                  split_item=split_item)
        custom_output = self.custom_op_exec(x_clone, weight_clone, bias=bias_clone, group_list=group_list,
                                            split_item=split_item, group_type=group_type)

        self.assertRtolEqual(x[0], x_clone[0], 0.001)
        self.assertRtolEqual(x[1], x_clone[1], 0.001)
        self.assertRtolEqual(x[2], x_clone[2], 0.001)
        self.assertRtolEqual(supported_output[0], custom_output[0], 0.001)

    @SupportedDevices(['Ascend910B'])
    def test_npu_grouped_matmul_3(self): # 单多单
        torch.manual_seed(0)
        x1 = torch.normal(mean=0., std=0.1, size=(1792, 1024), dtype=torch.float16)
        x = [x1]
        weight1 = torch.normal(mean=0., std=0.1, size=(1024, 256), dtype=torch.float16)
        weight2 = torch.normal(mean=0., std=0.1, size=(1024, 256), dtype=torch.float16)
        weight3 = torch.normal(mean=0., std=0.1, size=(1024, 256), dtype=torch.float16)
        weight = [weight1, weight2, weight3]
        bias1 = torch.normal(mean=0., std=0.1, size=(256,), dtype=torch.float16)
        bias2 = torch.normal(mean=0., std=0.1, size=(256,), dtype=torch.float16)
        bias3 = torch.normal(mean=0., std=0.1, size=(256,), dtype=torch.float16)
        bias = [bias1, bias2, bias3]
        group_list = torch.tensor([256, 1280, 1792]).npu()
        split_item = 3
        group_type = 0

        x_clone = []
        weight_clone = []
        bias_clone = []
        for x_i in x:
            x_clone.append(x_i.clone().npu())
        for weight_i in weight:
            weight_clone.append(weight_i.clone().npu())
        for bias_i in bias:
            bias_clone.append(bias_i.clone().npu())

        supported_output = self.supported_op_exec(x, weight, bias=bias, group_list=group_list, split_item=split_item)
        custom_output = self.custom_op_exec(x_clone, weight_clone, bias=bias_clone, group_list=group_list,
                                            split_item=split_item, group_type=group_type)

        self.assertRtolEqual(x[0], x_clone[0], 0.001)
        self.assertRtolEqual(supported_output[0], custom_output[0], 0.001)

    @SupportedDevices(['Ascend910B'])
    def test_npu_grouped_matmul_4(self): # 单多单
        torch.manual_seed(0)
        x1 = torch.normal(mean=0., std=0.1, size=(1792, 256), dtype=torch.float16)
        x = [x1]
        weight1 = torch.normal(mean=0., std=0.1, size=(3, 256, 128), dtype=torch.float16)
        weight = [weight1[0], weight1[1], weight1[2]]
        bias1 = torch.normal(mean=0., std=0.1, size=(3, 128), dtype=torch.float16)
        bias = [bias1[0], bias1[1], bias1[2]]
        group_list = [256, 1280, 1792]
        split_item = 3

        x_clone = [x1.clone().npu()]
        weight_clone = [weight1.clone().npu()]
        bias_clone = [bias1.clone().npu()]
        group_list_npu = torch.tensor(group_list, dtype=torch.int64).npu()

        supported_output = self.supported_op_exec(x, weight, bias=bias, group_list=group_list, split_item=split_item)
        custom_output = self.custom_op_exec(x_clone, weight_clone, bias=bias_clone, group_list=group_list_npu,
                                            split_item=split_item, group_type=0)

        self.assertRtolEqual(supported_output[0], custom_output[0], 0.001)

    @SupportedDevices(['Ascend910B'])
    def test_npu_grouped_matmul_5(self): # 单多单
        torch.manual_seed(0)
        x1 = torch.normal(mean=0., std=0.1, size=(1792, 256), dtype=torch.float16)
        x = [x1]
        weight1 = torch.normal(mean=0., std=0.1, size=(3, 256, 128), dtype=torch.float16)
        weight = [weight1[0], weight1[1], weight1[2]]
        bias1 = torch.normal(mean=0., std=0.1, size=(3, 128), dtype=torch.float16)
        bias = [bias1[0], bias1[1], bias1[2]]
        group_list = [256, 1280, 1792]
        split_item = 3

        x_clone = [x1.clone().npu()]
        weight_clone = [weight1.clone().npu()]
        bias_clone = [bias1.clone().npu()]
        group_list_npu = torch.tensor(group_list, dtype=torch.int64).npu()

        supported_output = self.supported_op_exec(x, weight, bias=bias, group_list=group_list, split_item=split_item, tuning_config = [1792])
        custom_output = self.custom_op_exec(x_clone, weight_clone, bias=bias_clone, group_list=group_list_npu,
                                            split_item=split_item, group_type=0, tuning_config = [1792])
        self.assertRtolEqual(supported_output[0], custom_output[0], 0.001)

    @SupportedDevices(['Ascend910B'])
    def test_npu_grouped_matmul_6(self): # K切分 单单单
        torch.manual_seed(0)
        x1 = torch.normal(mean=0., std=0.1, size=(1792, 1024), dtype=torch.float16)
        x = [x1.T]
        weight1 = torch.normal(mean=0., std=0.1, size=(1792, 256), dtype=torch.float16)
        group_list = [256, 256, 512, 768]
        group_list_tensor = torch.cumsum(torch.tensor(group_list), dim=0).npu()
        weight = weight1.split(group_list)
        split_item = 3
        group_type = 2

        x_clone = [x1.T.clone().npu()]
        weight_clone = [weight1.clone().npu()]

        supported_output = self.supported_op_exec(x, weight, bias=None, group_list=group_list_tensor, split_item=split_item,
                                                  group_type=group_type)
        custom_output = self.custom_op_exec(x_clone, weight_clone, bias=None, group_list=group_list_tensor,
                                            split_item=split_item, group_type=group_type)
        self.assertRtolEqual(supported_output[0], custom_output[0], 0.001)

    @SupportedDevices(['Ascend910B'])
    def test_npu_grouped_matmul_7(self): # 单多单fp32
        torch.manual_seed(0)
        x1 = torch.normal(mean=0., std=0.1, size=(1792, 1024), dtype=torch.float32)
        x = [x1]
        weight1 = torch.normal(mean=0., std=0.1, size=(1024, 256), dtype=torch.float32)
        weight2 = torch.normal(mean=0., std=0.1, size=(1024, 256), dtype=torch.float32)
        weight3 = torch.normal(mean=0., std=0.1, size=(1024, 256), dtype=torch.float32)
        weight = [weight1, weight2, weight3]
        bias1 = torch.normal(mean=0., std=0.1, size=(256,), dtype=torch.float32)
        bias2 = torch.normal(mean=0., std=0.1, size=(256,), dtype=torch.float32)
        bias3 = torch.normal(mean=0., std=0.1, size=(256,), dtype=torch.float32)
        bias = [bias1, bias2, bias3]
        group_list = torch.tensor([256, 1280, 1792]).npu()
        split_item = 3
        group_type = 0

        x_clone = []
        weight_clone = []
        bias_clone = []
        for x_i in x:
            x_clone.append(x_i.clone().npu())
        for weight_i in weight:
            weight_clone.append(weight_i.clone().npu())
        for bias_i in bias:
            bias_clone.append(bias_i.clone().npu())

        supported_output = self.supported_op_exec(x, weight, bias=bias, group_list=group_list, split_item=split_item)
        custom_output = self.custom_op_exec(x_clone, weight_clone, bias=bias_clone, group_list=group_list,
                                            split_item=split_item, group_type=group_type)

        self.assertRtolEqual(x[0], x_clone[0], 0.001)
        self.assertRtolEqual(supported_output[0], custom_output[0], 0.001)

    @SupportedDevices(['Ascend910B'])
    def test_npu_grouped_matmul_8(self): # 单多单fp32
        torch.manual_seed(0)
        x1 = torch.normal(mean=0., std=0.1, size=(1792, 256), dtype=torch.float32)
        x = [x1]
        weight1 = torch.normal(mean=0., std=0.1, size=(3, 256, 128), dtype=torch.float32)
        weight = [weight1[0], weight1[1], weight1[2]]
        bias1 = torch.normal(mean=0., std=0.1, size=(3, 128), dtype=torch.float32)
        bias = [bias1[0], bias1[1], bias1[2]]
        group_list = [256, 1280, 1792]
        split_item = 3

        x_clone = [x1.clone().npu()]
        weight_clone = [weight1.clone().npu()]
        bias_clone = [bias1.clone().npu()]
        group_list_npu = torch.tensor(group_list, dtype=torch.int64).npu()

        supported_output = self.supported_op_exec(x, weight, bias=bias, group_list=group_list, split_item=split_item)
        custom_output = self.custom_op_exec(x_clone, weight_clone, bias=bias_clone, group_list=group_list_npu,
                                            split_item=split_item, group_type=0)

        self.assertRtolEqual(supported_output[0], custom_output[0], 0.001)

    @SupportedDevices(['Ascend910B'])
    def test_npu_grouped_matmul_9(self): # 单单单fp32
        torch.manual_seed(0)
        x1 = torch.normal(mean=0., std=0.1, size=(1792, 1024), dtype=torch.float32)
        x = [x1]
        weight1 = torch.normal(mean=0., std=0.1, size=(2, 1024, 256), dtype=torch.float32)
        weight = [weight1[0], weight1[1]]
        group_list = torch.tensor([256, 1792]).npu()
        split_item = 3
        group_type = 0

        x_clone = []
        weight_clone = []
        bias_clone = []
        for x_i in x:
            x_clone.append(x_i.clone().npu())

        weight_clone.append(weight1.clone().npu())

        supported_output = self.supported_op_exec(x, weight, bias=None, group_list=group_list, split_item=split_item)
        custom_output = self.custom_op_exec(x_clone, weight_clone, bias=None, group_list=group_list,
                                            split_item=split_item, group_type=group_type)

        self.assertRtolEqual(supported_output[0], custom_output[0], 0.001)

    @unittest.skip("skip test_npu_grouped_matmul_antiquant_0 now")
    @SupportedDevices(['Ascend910B'])
    def test_npu_grouped_matmul_antiquant_0(self): # 伪量化 多多多
        torch.manual_seed(0)
        x1 = torch.normal(mean=0., std=0.05, size=(256, 256), dtype=torch.float16)
        x2 = torch.normal(mean=0., std=0.05, size=(1024, 256), dtype=torch.float16)
        x3 = torch.normal(mean=0., std=0.05, size=(512, 1024), dtype=torch.float16)
        x = [x1, x2, x3]
        weight1 = np.random.randint(-9, 9, size=(256, 256), dtype=np.int8)
        weight2 = np.random.randint(-9, 9, size=(256, 1024), dtype=np.int8)
        weight3 = np.random.randint(-9, 9, size=(1024, 128), dtype=np.int8)
        weight = [weight1, weight2, weight3]
        bias1 = torch.normal(mean=0., std=0.05, size=(256,), dtype=torch.float16)
        bias2 = torch.normal(mean=0., std=0.05, size=(1024,), dtype=torch.float16)
        bias3 = torch.normal(mean=0., std=0.05, size=(128,), dtype=torch.float16)
        bias = [bias1, bias2, bias3]
        antiquantScale1 = torch.normal(mean=0., std=0.05, size=(256,), dtype=torch.float16)
        antiquantScale2 = torch.normal(mean=0., std=0.05, size=(1024,), dtype=torch.float16)
        antiquantScale3 = torch.normal(mean=0., std=0.05, size=(128,), dtype=torch.float16)
        antiquantScale = [antiquantScale1, antiquantScale2, antiquantScale3]
        antiquantOffset1 = torch.normal(mean=0., std=0.05, size=(256,), dtype=torch.float16)
        antiquantOffset2 = torch.normal(mean=0., std=0.05, size=(1024,), dtype=torch.float16)
        antiquantOffset3 = torch.normal(mean=0., std=0.05, size=(128,), dtype=torch.float16)
        antiquantOffset = [antiquantOffset1, antiquantOffset2, antiquantOffset3]
        group_list = None
        split_item = 0
        group_type = -1

        x_clone = []
        weight_clone = []
        bias_clone = []
        antiquantScale_clone = []
        antiquantOffset_clone = []
        for x_i in x:
            x_clone.append(x_i.clone().npu())
        for weight_i in weight:
            weight_clone.append(torch.from_numpy(weight_i).npu())
        for bias_i in bias:
            bias_clone.append(bias_i.clone().npu())
        for scale_i in antiquantScale:
            antiquantScale_clone.append(scale_i.clone().npu())
        for offset_i in antiquantOffset:
            antiquantOffset_clone.append(offset_i.clone().npu())

        supported_output = self.supported_op_exec(x, weight, bias=bias, antiquantScale=antiquantScale,
                                                  antiquantOffset=antiquantOffset, group_list=group_list,
                                                  split_item=split_item)
        custom_output = self.custom_op_exec(x_clone, weight_clone, bias=bias_clone,
                                            antiquantScale=antiquantScale_clone, antiquantOffset=antiquantOffset_clone,
                                            group_list=group_list, split_item=split_item, group_type=group_type)

        self.assertRtolEqual(x[0], x_clone[0], 0.001)
        self.assertRtolEqual(x[1], x_clone[1], 0.001)
        self.assertRtolEqual(x[2], x_clone[2], 0.001)
        self.assertRtolEqual(supported_output[0], custom_output[0], 0.005)
        self.assertRtolEqual(supported_output[1], custom_output[1], 0.005)
        self.assertRtolEqual(supported_output[2], custom_output[2], 0.005)

    @SupportedDevices(['Ascend910B'])
    def test_npu_grouped_matmul_quant_3(self): # 量化 单多单
        torch.manual_seed(0)
        x1 = torch.randint(1, 5, size=(1792, 1024), dtype=torch.int8)
        x = [x1]
        weight1 = torch.randint(1, 5, size=(1024, 256), dtype=torch.int8)
        weight2 = torch.randint(1, 5, size=(1024, 256), dtype=torch.int8)
        weight3 = torch.randint(1, 5, size=(1024, 256), dtype=torch.int8)
        weight = [weight1, weight2, weight3]
        bias1 = torch.randint(1, 5, size=(256,), dtype=torch.int32)
        bias2 = torch.randint(1, 5, size=(256,), dtype=torch.int32)
        bias3 = torch.randint(1, 5, size=(256,), dtype=torch.int32)
        bias = [bias1, bias2, bias3]
        group_list = torch.tensor([256, 1280, 1792]).npu()
        split_item = 3
        group_type = 0

        scale_output_dtype_list = [[torch.int64, None], [torch.float32, torch.float16], [torch.bfloat16, torch.bfloat16]]
        for item in scale_output_dtype_list:
            dtype = item[0]
            output_dtype = item[1]
            x_clone = []
            weight_clone = []
            bias_clone = []
            scale_npu = []
            scale_fp32 = []

            for x_i in x:
                x_clone.append(x_i.clone().npu())
            for weight_i in weight:
                weight_clone.append(weight_i.clone().npu())
            for bias_i in bias:
                bias_clone.append(bias_i.clone().npu())
            for _ in range(3):
                scale, _ = self.deq_scale_generate(256)
                scale_fp32.append(scale)
                scale_npu.append(torch.from_numpy(scale).npu().to(dtype))

            supported_output = self.supported_op_exec(x, weight, bias=bias, scale=scale_fp32, group_list=group_list,
                                                    split_item=split_item)
            custom_output = self.custom_op_exec(x_clone, weight_clone, bias=bias_clone, scale=scale_npu,
                                                group_list=group_list, split_item=split_item, group_type=group_type,
                                                output_dtype=output_dtype)

            self.assertRtolEqual(x[0], x_clone[0], 1)
            self.assertRtolEqual(supported_output[0], custom_output[0].to(torch.int8), 1)

    @unittest.skip("Skipping test_npu_grouped_matmul_quant_3_nz for now")
    @SupportedDevices(['Ascend910B'])
    def test_npu_grouped_matmul_quant_3_nz(self): # 量化 单多单 NZ
        torch.manual_seed(0)
        x1 = torch.randint(1, 5, size=(1792, 1024), dtype=torch.int8)
        x = [x1]
        weight1 = torch.randint(1, 5, size=(1024, 256), dtype=torch.int8)
        weight2 = torch.randint(1, 5, size=(1024, 256), dtype=torch.int8)
        weight3 = torch.randint(1, 5, size=(1024, 256), dtype=torch.int8)
        weight = [weight1, weight2, weight3]
        bias1 = torch.randint(1, 5, size=(256,), dtype=torch.int32)
        bias2 = torch.randint(1, 5, size=(256,), dtype=torch.int32)
        bias3 = torch.randint(1, 5, size=(256,), dtype=torch.int32)
        bias = [bias1, bias2, bias3]
        group_list = torch.tensor([256, 1280, 1792]).npu()
        split_item = 3
        group_type = 0

        scale_output_dtype_list = [[torch.float32, torch.float16], [torch.bfloat16, torch.bfloat16]]
        for item in scale_output_dtype_list:
            dtype = item[0]
            output_dtype = item[1]
            x_clone = []
            weight_clone = []
            bias_clone = []
            scale_npu = []
            scale_fp32 = []

            for x_i in x:
                x_clone.append(x_i.clone().npu())
            for weight_i in weight:
                weight_nz = torch_npu.npu_format_cast(weight_i.clone().npu(), 29)
                weight_clone.append(weight_nz)
            for bias_i in bias:
                bias_clone.append(bias_i.clone().npu())
            for _ in range(3):
                scale, _ = self.deq_scale_generate(256)
                scale_fp32.append(scale)
                scale_npu.append(torch.from_numpy(scale).npu().to(dtype))

            supported_output = self.supported_op_exec(x, weight, bias=bias, scale=scale_fp32, group_list=group_list,
                                                    split_item=split_item)
            custom_output = self.custom_op_exec(x_clone, weight_clone, bias=bias_clone, scale=scale_npu,
                                                group_list=group_list, split_item=split_item, group_type=group_type,
                                                output_dtype=output_dtype)

            self.assertRtolEqual(x[0], x_clone[0], 1)
            self.assertRtolEqual(supported_output[0], custom_output[0].to(torch.int8), 1)

    @SupportedDevices(['Ascend910B'])
    def test_npu_grouped_matmul_0_empty_x_w(self):
        torch.manual_seed(0)
        x = []
        weight = []
        bias1 = torch.normal(mean=0., std=0.1, size=(256,), dtype=torch.float16)
        bias2 = torch.normal(mean=0., std=0.1, size=(1024,), dtype=torch.float16)
        bias3 = torch.normal(mean=0., std=0.1, size=(128,), dtype=torch.float16)
        bias = [bias1.npu(), bias2.npu(), bias3.npu()]
        group_list = None
        split_item = 0

        with self.assertRaises(RuntimeError):
            custom_output = self.custom_op_exec(x, weight, bias=bias, group_list=group_list, split_item=split_item)

    @SupportedDevices(['Ascend910B', 'Ascend950'])
    def test_npu_grouped_matmul_invalid_single_weight_expert_num(self):
        x = [torch.empty((1, 16), dtype=torch.float16).npu()]
        for expert_num in [0, 1025]:
            weight = [torch.empty((expert_num, 16, 16), dtype=torch.float16).npu()]
            group_list = torch.ones((expert_num,), dtype=torch.int64).npu()
            error_msg = rf"number of experts, must be in the range \[1, 1024\], but got {expert_num}"

            with self.assertRaisesRegex(RuntimeError, error_msg):
                self.custom_op_exec(x, weight, group_list=group_list, split_item=3,
                                    group_type=0, group_list_type=0)

    @unittest.skip("Skipping test_npu_grouped_matmul_A16W4 for now")
    @SupportedDevices(['Ascend910B'])
    def test_npu_grouped_matmul_A16W4(self):
        # pylint:disable = huawei-too-many-arguments
        def gmm_a16_w4_golden(x_in, weight_in, bias_in, antiquant_scale_in, antiquant_offset_in, group_list):
            input_dtype = x_in[0].dtype
            x_in = x_in[0]
            weight_in = weight_in[0]
            bias_in = bias_in[0]
            output = []
            x_pre = []
            has_bias = True if bias_in is not None else False
            offset = 0

            antiquant_scale_pre = torch.unbind(antiquant_scale_in[0])
            antiquant_offset_pre = torch.unbind(antiquant_offset_in[0])

            for group in group_list:
                x_pre.append(x_in[offset: group, :])
                offset = group
            weight_pre = torch.unbind(weight_in)

            x = [None] * len(x_pre)
            weight = [None] * len(weight_pre)
            bias = [None] * len(bias_in)
            antiquant_scale = [None] * len(x_pre)
            antiquant_offset = [None] * len(x_pre)
            ds_torch = [None] * len(x_pre)

            for i, x_i in enumerate(x_pre):
                x[i] = x_i.to(torch.float32)
                if input_dtype == torch.bfloat16:
                    x[i] = (x[i].to(torch.bfloat16)).to(torch.float32)
                    antiquant_scale[i] = antiquant_scale_pre[i].to(torch.float32)
                    antiquant_offset[i] = antiquant_offset_pre[i].to(torch.float32)
                    weight[i] = weight_pre[i].to(torch.float32)
                    weight[i] = (weight[i] + antiquant_offset[i]) * antiquant_scale[i]

                    weight[i] = (weight[i].to(torch.bfloat16)).to(torch.float32)
                    ds_torch[i] = torch.matmul(x[i], weight[i])

                    if has_bias:
                        bias[i] = bias_in[i].to(torch.float32)
                        ds_torch[i] += bias[i]
                    output.append(ds_torch[i].to(torch.bfloat16))
                else:
                    x[i] = x_i.to(torch.float32)
                    weight[i] = weight_pre[i].to(torch.float16)

                    weight[i] = (weight[i] + antiquant_offset_pre[i]) * antiquant_scale_pre[i]
                    weight[i] = weight[i].to(torch.float32)

                    ds_torch[i] = torch.matmul(x[i], weight[i])

                    if has_bias:
                        bias[i] = bias_in[i].to(torch.float32)
                        ds_torch[i] += bias[i]
                    output.append(ds_torch[i].to(torch.float16))
            res = torch.cat(output, dim=0)
            return [res]

        E = 8
        M = 2048
        N = 2688
        K = 5120

        def calc_group_list():
            step = M // (E - 1)

            data = [i * step for i in range(E)]

            # 创建整数类型的张量
            group_list = torch.tensor(data, dtype=torch.int64).npu()
            group_list_cpu = torch.tensor(data, dtype=torch.int64)
            group_list[-1] = M
            group_list_cpu[-1] = M
            return group_list, group_list_cpu

        x = torch.randint(-5, 5, (M, K), device="npu").to(torch.bfloat16)
        weight = torch.randint(-5, 5, (E, K, N), dtype=torch.int32, device="npu").to(torch.int32)
        weight_quant = torch_npu.npu_quantize(weight.to(torch.float32), torch.tensor([1.]).npu(),
                                              None, torch.quint4x2, -1, False)
        bias = torch.randn((E, N), dtype=torch.float32, device="npu")
        quantScale = torch.randn((E, N), dtype=torch.bfloat16, device="npu").uniform_()
        quantOffset = torch.randn((E, N), dtype=torch.bfloat16, device="npu").uniform_()
        groupList, group_list_cpu = calc_group_list() # group_list_type=0

        out = torch_npu.npu_grouped_matmul([x], [weight_quant], bias=[bias], scale=None, offset=None,
                                           antiquant_scale=[quantScale], antiquant_offset=[quantOffset],
                                           per_token_scale=None, group_list=groupList, activation_input=None,
                                           activation_quant_scale=None, activation_quant_offset=None, split_item=3,
                                           group_type=0, group_list_type=0, act_type=0, output_dtype=None)
        out_gold = gmm_a16_w4_golden([x.cpu()], [weight.cpu()], [bias.cpu()],
                                     [quantScale.cpu()], [quantOffset.cpu()], group_list_cpu)

        array1 = out[0].cpu().to(torch.float32).numpy().flatten()
        array2 = out_gold[0].cpu().to(torch.float32).numpy().flatten()
        self.assertTrue(len(array1) == len(array2))
        diff = np.isclose(array1, array2, 0.005, 0.005, equal_nan=True)
        compare = np.sum(diff == True) / len(diff)
        self.assertTrue(compare >= 0.995)

    @unittest.skip("Skipping test_npu_grouped_matmul_A8W4 for now")
    @SupportedDevices(['Ascend910B'])
    def test_npu_grouped_matmul_A8W4(self):
        # pylint:disable = huawei-too-many-arguments
        def non_quant_golden(x, weight, scale, perTokenScale, groupList, bias):
            groupNum, k, n = weight.shape
            quantGroupNum = scale.shape[1]
            index = np.cumsum(groupList)
            xSplit = np.split(x, index * 2, axis=0)
            perTokenScaleSplit = np.split(perTokenScale, index, axis=0)
            weightGroup = weight.reshape(groupNum, quantGroupNum, k // quantGroupNum, n).astype(np.int32)
            mmOuts = []
            atomic = np.float16
            for i in range(groupNum):
                xi = xSplit[i].reshape(-1, quantGroupNum, k // quantGroupNum).astype(np.int32)
                mmi = np.zeros([xi.shape[0], n], dtype=atomic)
                for j in range(quantGroupNum):
                    mm = np.matmul(xi[:, j, :], weightGroup[i, j, ...])
                    mm = mm.astype(np.float32) * scale[i, j].reshape(1, -1)
                    mmi = (mmi.astype(atomic) + mm.astype(atomic)).astype(atomic)

                mmi = mmi.reshape(-1, 2, n).astype(np.float32)
                mmi = mmi[:, 0, :] * 16 + mmi[:, 1, :] + bias[i].reshape(1, n)
                mmi = mmi * perTokenScaleSplit[i]
                mmOuts.append(mmi)
            golden = np.concatenate(mmOuts, axis=0)
            golden_tensor = torch.from_numpy(golden)
            return golden_tensor.to(torch.float16)

        # pylint:disable = huawei-too-many-arguments
        def gmm_a8w4_golden(x_in, weight_in, bias_in, scale_in, groupList_in, perTokenScale_in):
            weightNz = weight_in.astype(np.int8)
            groupNum = groupList_in.shape[0]
            m = x_in.shape[0]
            k = x_in.shape[1]
            n = scale_in.shape[2]

            weight = weightNz.reshape(groupNum, k, n)
            xC12 = np.concatenate([x_in.reshape(m, 1, k) // 16, (x_in.reshape(m, 1, k) & 0x0F) - 8], axis=1).reshape(m * 2, k)
            scaleUint32 = scale_in.astype(np.uint32)
            scaleUint32.dtype = np.float32
            out = non_quant_golden(xC12, weight, scaleUint32, perTokenScale_in, groupList_in, bias_in)
            return out

        E = 8
        M = 768
        K = 7168
        N = 4096
        quantGroupSize = 256

        x = torch.randint(-5, 5, (M, K), device="npu").to(torch.int8)
        # A8W4 will inplace change the value of x.
        x_copy = x.clone()
        weight = torch.randint(-5, 5, (E, K, N), dtype=torch.int32, device="npu")
        weight_nz = torch_npu.npu_format_cast(weight.to(torch.float32), 29)
        weight_quant = torch_npu.npu_quantize(weight.to(torch.float32), torch.tensor([1.]).npu(), None, torch.quint4x2, -1, False)
        weight_quant_nz = torch_npu.npu_quantize(weight_nz, torch.tensor([1.]).npu(), None, torch.quint4x2, -1, False)
        bias = torch.zeros((E, N), dtype=torch.float32, device="npu").uniform_(-5, 5)
        scale_np = np.random.normal(0, 0.01, (E, 1, N)).astype(np.float32)
        perGroupScale = np.ones([E, K//quantGroupSize, N]).astype(np.float32)
        scaleUint32 = (scale_np * perGroupScale).astype(np.float16).astype(np.float32)
        scaleUint32.dtype = np.uint32
        scaleUint64 = np.zeros((E, K//quantGroupSize, N*2), dtype=np.uint32)
        scaleUint64[...,::2] = scaleUint32
        scaleUint64.dtype = np.int64
        scale = torch.from_numpy(scaleUint64).npu()
        groupList = torch.zeros((E,), dtype=torch.int64, device="npu").fill_(1)
        perTokenScale = torch.zeros((M,1), dtype=torch.float32, device="npu").uniform_()

        out = torch_npu.npu_grouped_matmul([x.clone()], [weight_quant.clone()], bias=[bias.clone()], scale=[scale.clone()], offset=None, antiquant_scale=None,
                                           antiquant_offset=None, per_token_scale=[perTokenScale.clone()], group_list=groupList.clone(),
                                           activation_input=None, activation_quant_scale=None, activation_quant_offset=None,
                                           split_item=3, group_type=0, group_list_type=1, act_type=0, output_dtype=torch.float16)

        out_nz = torch_npu.npu_grouped_matmul([x], [weight_quant_nz], bias=[bias], scale=[scale], offset=None, antiquant_scale=None,
                                              antiquant_offset=None, per_token_scale=[perTokenScale], group_list=groupList,
                                              activation_input=None, activation_quant_scale=None, activation_quant_offset=None,
                                              split_item=3, group_type=0, group_list_type=1, act_type=0, output_dtype=torch.float16)

        x_in = x_copy.cpu().numpy()
        weight_in = weight.cpu().numpy()
        bias_in = bias.cpu().numpy()
        scale_in = scaleUint64
        groupList_in = groupList.cpu().numpy()
        perTokenScale_in = perTokenScale.cpu().numpy()

        out_golden = gmm_a8w4_golden(x_in=x_in, weight_in=weight_in, bias_in=bias_in,
                                     scale_in=scale_in, groupList_in=groupList_in, perTokenScale_in=perTokenScale_in)

        out_shape = out[0].shape
        golden_shape = out_golden.shape

        out_dim1 = out_shape[1]

        golden_dim0 = golden_shape[0]
        golden_dim1 = golden_shape[1]

        self.assertEqual(out_dim1, golden_dim1)
        self.assertEqual(out[0][:golden_dim0, :], out_golden.npu())

        out_nz_shape = out_nz[0].shape
        out_nz_dim1 = out_nz_shape[1]
        self.assertEqual(out_nz_dim1, golden_dim1)
        self.assertEqual(out_nz[0][:golden_dim0, :], out_golden.npu())

    @SupportedDevices(['Ascend950'])
    def test_npu_grouped_matmul_hifloat8_output(self):
        # The first half of K contributes only to even output columns.
        # The two expert scales give exact HiFloat8 values 1 and 0.5.
        hifloat8_one, hifloat8_half = 0x08, 0x18
        expert_rows = [9, 25]
        k, n = 64, 128
        group_list = torch.tensor(expert_rows, dtype=torch.int64, device="npu")
        active_k = k // 2
        x = torch.zeros((sum(expert_rows), k), dtype=torch.uint8)
        x[:, :active_k] = hifloat8_one
        x = x.npu()
        scale = torch.tensor([1 / active_k, 0.5 / active_k], dtype=torch.float32, device="npu")
        weight_nd = torch.zeros((len(expert_rows), k, n), dtype=torch.uint8)
        weight_nd[:, :active_k, ::2] = hifloat8_one
        weight_nd[:, active_k:, 1::2] = hifloat8_one
        expected = torch.zeros((sum(expert_rows), n), dtype=torch.uint8)
        expected[:expert_rows[0], ::2] = hifloat8_one
        expected[expert_rows[0]:, ::2] = hifloat8_half

        for transpose_weight in (False, True):
            if transpose_weight:
                weight = weight_nd.transpose(-1, -2).contiguous().npu().transpose(-1, -2)
            else:
                weight = weight_nd.npu()
            for wscale in (scale, scale.unsqueeze(1)):
                with self.subTest(transpose_weight=transpose_weight, scale_shape=wscale.shape):
                    output = torch_npu.npu_grouped_matmul(
                        [x], [weight], scale=[wscale], group_list=group_list,
                        split_item=3, group_type=0, group_list_type=1,
                        x_dtype=torch_npu.hifloat8, weight_dtype=torch_npu.hifloat8,
                        output_dtype=torch_npu.hifloat8,
                    )
                    self.assertEqual(len(output), 1)
                    self.assertEqual(output[0].dtype, torch.uint8)
                    self.assertEqual(output[0].shape, expected.shape)
                    self.assertTrue(torch.equal(output[0].cpu(), expected))

    @SupportedDevices(['Ascend950'])
    def test_npu_grouped_matmul_hifloat8_rejects_nz_weight(self):
        fractal_nz = 29
        m, k, n = 16, 64, 128
        x = torch.zeros((m, k), dtype=torch.uint8, device="npu")
        weight = torch.zeros((1, k, n), dtype=torch.uint8, device="npu")
        weight_nz = torch_npu.npu_format_cast(weight, fractal_nz, customize_dtype=torch.int8)
        scale = torch.ones((1,), dtype=torch.float32, device="npu")
        group_list = torch.tensor([m], dtype=torch.int64, device="npu")
        with self.assertRaisesRegex(RuntimeError, "HiFloat8 output in npu_grouped_matmul requires ND weight"):
            torch_npu.npu_grouped_matmul(
                [x], [weight_nz], scale=[scale], group_list=group_list,
                split_item=3, group_type=0, group_list_type=1,
                x_dtype=torch_npu.hifloat8, weight_dtype=torch_npu.hifloat8,
                output_dtype=torch_npu.hifloat8,
            )

    @SupportedDevices(['Ascend950'])
    def test_npu_grouped_matmul_a8w4_per_group_weight_nz(self):
        """A8W4 WeightNz per-group dispatches quantGroupSize=256."""
        expert_num = 2
        m = 8
        k = 512
        n = 64
        quant_group_size = 256

        x = torch.zeros((m, k), dtype=torch.int8, device="npu")
        weight = torch.zeros((expert_num, k, n), dtype=torch.int32, device="npu")
        weight_nz = torch_npu.npu_format_cast(weight, 29, customize_dtype=torch.int8)
        weight_int4_nz = torch_npu.npu_convert_weight_to_int4pack(weight_nz)

        scale_fp32 = np.ones((expert_num, k // quant_group_size, n), dtype=np.float32)
        scale_uint64 = np.zeros(scale_fp32.shape, dtype=np.uint64)
        scale_uint64 |= scale_fp32.view(np.uint32).astype(np.uint64)
        scale = torch.from_numpy(scale_uint64.view(np.int64)).npu()
        bias = torch.zeros((expert_num, n), dtype=torch.float32, device="npu")
        per_token_scale = torch.ones((m,), dtype=torch.float32, device="npu")
        group_list = torch.tensor([m // 2, m], dtype=torch.int64, device="npu")

        output = torch_npu.npu_grouped_matmul(
            [x], [weight_int4_nz], bias=[bias], scale=[scale], offset=None,
            antiquant_scale=None, antiquant_offset=None, per_token_scale=[per_token_scale],
            group_list=group_list, activation_input=None, activation_quant_scale=None,
            activation_quant_offset=None, split_item=3, group_type=0, group_list_type=1,
            act_type=0, output_dtype=torch.bfloat16)

        torch_npu.npu.synchronize()
        self.assertEqual(output[0].shape, (m, n))
        self.assertEqual(output[0], torch.zeros((m, n), dtype=torch.bfloat16, device="npu"))

    @SupportedDevices(['Ascend910B'])
    def test_npu_grouped_matmul_group_list_none(self):
        torch.manual_seed(0)
        x1 = torch.normal(mean=0., std=0.1, size=(256, 256), dtype=torch.float16)
        x2 = torch.normal(mean=0., std=0.1, size=(1024, 256), dtype=torch.float16)
        x3 = torch.normal(mean=0., std=0.1, size=(512, 1024), dtype=torch.float16)
        x = [x1, x2, x3]
        weight1 = torch.normal(mean=0., std=0.1, size=(256, 256), dtype=torch.float16)
        weight2 = torch.normal(mean=0., std=0.1, size=(256, 1024), dtype=torch.float16)
        weight3 = torch.normal(mean=0., std=0.1, size=(1024, 128), dtype=torch.float16)
        weight = [weight1, weight2, weight3]
        bias1 = torch.normal(mean=0., std=0.1, size=(256,), dtype=torch.float16)
        bias2 = torch.normal(mean=0., std=0.1, size=(1024,), dtype=torch.float16)
        bias3 = torch.normal(mean=0., std=0.1, size=(128,), dtype=torch.float16)
        bias = [bias1, bias2, bias3]
        group_list = None
        split_item = 0

        x_clone = []
        weight_clone = []
        bias_clone = []
        for x_i in x:
            x_clone.append(x_i.clone().npu())
        for weight_i in weight:
            weight_clone.append(weight_i.clone().npu())
        for bias_i in bias:
            bias_clone.append(bias_i.clone().npu())

        with self.assertRaisesRegex(RuntimeError, "Requires manual passing group_type"):
            _ = self.custom_op_exec(x_clone, weight_clone, bias=bias_clone, group_list=group_list,
                                    split_item=split_item)

    @SupportedDevices(['Ascend910B'])
    def test_npu_grouped_matmul_invalid_group_type(self):
        # Negative test: invalid group_type should be rejected by C++ layer
        torch.manual_seed(0)
        x1 = torch.normal(mean=0., std=0.1, size=(1792, 256), dtype=torch.float16)
        x = [x1]
        weight1 = torch.normal(mean=0., std=0.1, size=(1792, 256), dtype=torch.float16)
        weight = [weight1]
        group_list = torch.tensor([256, 512, 1024, 1792]).npu()
        split_item = 3

        x_clone = [x1.clone().npu()]
        weight_clone = [weight1.clone().npu()]

        for invalid_type in [1, 3, 100]:
            with self.assertRaisesRegex(RuntimeError, "The group type must be"):
                self.custom_op_exec(x_clone, weight_clone, group_list=group_list,
                                    split_item=split_item, group_type=invalid_type)

    @SupportedDevices(['Ascend950'])
    def test_npu_grouped_matmul_quant_950(self): # 量化 单单单
        torch.manual_seed(0)
        group_list = torch.tensor([16, ]).to(torch.int64).npu()
        split_item = 2
        group_type = 0

        scale_output_dtype_list = [[torch.int64, torch.float32], [torch.float32, torch.float32]]
        for item in scale_output_dtype_list:
            x1 = torch.randint(2, 3, size=(16, 256), dtype=torch.int8).view(torch.float8_e4m3fn)
            x = [x1]
            weight1 = torch.randint(2, 3, size=(1, 256, 32), dtype=torch.int8).view(torch.float8_e4m3fn)
            weight = [weight1]
            dtype = item[0]
            output_dtype = item[1]
            x_clone = []
            weight_clone = []
            scales_npu = []
            scales_fp32 = []
            outs = []

            for x_i in x:
                x_clone.append(x_i.clone().npu())
            x[0] = x[0].to(torch.float32).numpy()
            for weight_i in weight:
                weight_clone.append(weight_i.clone().npu())
            weight[0] = weight[0].to(torch.float32).numpy()
            if dtype == torch.int64:
                scale_fp32, scale_int64 = self.perchannelcube_templater_scale_generate((1, 32))
                scales_fp32.append(scale_fp32)
                scales_npu.append(torch.from_numpy(scale_int64).npu().to(dtype))
            else:
                deq_scale = np.random.uniform(low=-5, high=5, size=(1, 32)).astype(np.float32)
                scales_fp32.append(deq_scale)
                scales_npu.append(torch.from_numpy(deq_scale).npu().to(dtype))

            supported_output = self.single_matmul(x[0], weight[0][0], b=None, scale=scales_fp32[0][0], out_dtype=output_dtype)
            custom_output = self.custom_op_exec(x_clone, weight_clone, bias=None, scale=scales_npu,
                                                group_list=group_list, split_item=split_item, group_type=group_type,
                                                output_dtype=output_dtype)

            self.assertRtolEqual(supported_output[0], custom_output[0].cpu().numpy(), 0.001)

    @SupportedDevices(['Ascend950'])
    def test_npu_grouped_matmul_no_quant_case_1(self): # 单单单
        torch.manual_seed(0)
        x1 = torch.normal(mean=0., std=0.1, size=(64, 256), dtype=torch.float16)
        x = [x1]
        weight1 = torch.normal(mean=0., std=0.1, size=(1, 256, 1024), dtype=torch.float16)
        weight = [weight1]
        group_list = torch.tensor([64]).npu()
        split_item = 3
        group_type = 0

        x_clone = []
        weight_clone = []
        bias_clone = []
        for x_i in x:
            x_clone.append(x_i.clone().npu())

        weight_clone.append(weight1.clone().npu())

        supported_output = self.supported_op_exec(x, weight, bias=None, group_list=group_list, split_item=split_item)
        custom_output = self.custom_op_exec(x_clone, weight_clone, bias=None, group_list=group_list,
                                            split_item=split_item, group_type=group_type)

        self.assertRtolEqual(supported_output[0], custom_output[0], 0.001)

    @SupportedDevices(['Ascend950'])
    def test_npu_grouped_matmul_quant_950_mxfp4(self): # 量化 单单单
        torch.manual_seed(0)
        group_list = torch.tensor([16, ]).to(torch.int64).npu()
        split_item = 2
        group_type = 0

        scale_output_dtype_list = [[torch.int64, torch.float32], [torch.float32, torch.float32]]
        for item in scale_output_dtype_list:
            x1 = torch.randint(2, 3, size=(16, 128), dtype=torch.int8).view(torch.uint8)
            x = [x1]
            weight1 = torch.randint(2, 3, size=(1, 256, 32), dtype=torch.int8).view(torch.uint8)
            weight = [weight1]
            dtype = item[0]
            output_dtype = item[1]
            x_clone = []
            weight_clone = []
            scales_npu = []
            scales_fp32 = []
            outs = []

            for x_i in x:
                x_clone.append(x_i.clone().npu())
            x[0] = x[0].to(torch.float32).numpy()
            for weight_i in weight:
                weight_clone.append(weight_i.clone().npu())
            weight[0] = weight[0].to(torch.float32).numpy()
            if dtype == torch.int64:
                scale_fp32, scale_int64 = self.perchannelcube_templater_scale_generate((1, 32))
                scales_fp32.append(scale_fp32)
                scales_npu.append(torch.from_numpy(scale_int64).npu().to(dtype))
            else:
                deq_scale = np.random.uniform(low=-5, high=5, size=(1, 32)).astype(np.float32)
                scales_fp32.append(deq_scale)
                scales_npu.append(torch.from_numpy(deq_scale).npu().to(dtype))

            supported_output = self.single_matmul(x[0], weight[0][0], b=None, scale=scales_fp32[0][0], out_dtype=output_dtype)
            custom_output = self.custom_op_exec_mxfp4(x_clone, weight_clone, bias=None, scale=scales_npu,
                                                      group_list=group_list, split_item=split_item,
                                                      group_type=group_type, output_dtype=output_dtype)

            self.assertRtolEqual(supported_output[0], custom_output[0].cpu().numpy(), 0.001)

    @SupportedDevices(['Ascend910_96', 'Ascend960'])
    def test_npu_grouped_matmul_quant_950_hifp4(self): # 量化 单单单
        torch.manual_seed(0)
        group_list = torch.tensor([40, 111]).to(torch.int64).npu()
        split_item = 2
        group_type = 0

        x1 = torch.randint(2, 3, size=(111, 40), dtype=torch.int8).view(torch.int8)
        weight = torch.randint(2, 3, size=(2, 80, 1756), dtype=torch.int8).view(torch.int8)
        scale = torch.randint(128, 130, size=(2, 2, 1756 * 2, 1), dtype=torch.int32).view(torch.int32)
        pertoken_scale = torch.randint(128, 130, size=(111, 2, 1), dtype=torch.int32).view(torch.int32)
        output_dtype = torch.bfloat16
        x = [x1.npu()]
        weight = [weight.npu()]
        scales_npu = [scale.npu()]
        pertoken_scale_npu = [pertoken_scale.npu()]
        group_list_type = 0
        custom_output = self.custom_op_exec_hif4(x, weight, bias=None, scale=scales_npu, pertoken_scale=pertoken_scale_npu,
                                                    group_list=group_list, split_item=split_item, group_list_type=group_list_type,
                                                    group_type=group_type, output_dtype=output_dtype)

        self.assertEqual(custom_output[0].shape, (111, 3512))
        self.assertEqual(custom_output[0].dtype, output_dtype)

    @SupportedDevices(['Ascend950'])
    def test_npu_grouped_matmul_quant_950_mxfp4_k_split(self): # 全量化 mx + K轴分组
        torch.manual_seed(0)
        self.mxfp4_splitk_case(128, 256, [64, 96], seed=1001) # k=[64,96]
        self.mxfp4_splitk_case(64, 64, [0, 128], seed=1004) # 空组

    @SupportedDevices(['Ascend950'])
    def test_npu_grouped_matmul_quant_int8_nz(self): # 全量化 NZ
        torch.manual_seed(0)
        x1 = torch.randint(1, 5, size=(16384, 7168), dtype=torch.int8)
        x = [x1]
        weight1 = torch.randint(1, 5, size=(4, 4096, 7168), dtype=torch.int8)
        weight = [weight1]
        bias1 = torch.randint(1, 5, size=(4, 4096), dtype=torch.int32)
        bias = [bias1]
        group_list = torch.tensor([8403, 808, 3101, 4072]).npu()
        split_item = 2
        group_type = 0

        scale_output_dtype_list = [[torch.float32, torch.float16], [torch.bfloat16, torch.bfloat16]]
        for item in scale_output_dtype_list:
            dtype = item[0]
            output_dtype = item[1]
            x_clone = []
            weight_clone = []
            bias_clone = []
            scale_npu = []
            scale_fp32 = []

            for x_i in x:
                x_clone.append(x_i.clone().npu())
            for weight_i in weight:
                weight_nz = torch_npu.npu_format_cast(weight_i.clone().npu(), 29)
                weight_clone.append(weight_nz)
            for bias_i in bias:
                bias_clone.append(bias_i.clone().npu())
            for _ in range(3):
                scale, _ = self.deq_scale_generate(256)
                scale_fp32.append(scale)
                scale_npu.append(torch.from_numpy(scale).npu().to(dtype))

            supported_output = self.supported_op_exec(x, weight, bias=bias, scale=scale_fp32, group_list=group_list,
                                                    split_item=split_item)
            custom_output = self.custom_op_exec(x_clone, weight_clone, bias=bias_clone, scale=scale_npu,
                                                group_list=group_list, split_item=split_item, group_type=group_type,
                                                output_dtype=output_dtype)

            self.assertRtolEqual(x[0], x_clone[0], 1)
            self.assertRtolEqual(supported_output[0], custom_output[0], 1)

    @SupportedDevices(['Ascend950'])
    def test_npu_grouped_matmul_mx_a8w4_nz_sss(self):
        # 单单单
        torch.manual_seed(0)
        m = 16
        k = 256
        n = 512
        e = 2
        group_size = 32
        split_item = 3
        group_type = 0
        group_list_type = 1

        x = torch.ones(size=(m, k)).to(torch.float8_e4m3fn)
        weight_nd = torch.ones(size=(e, n, k), dtype=torch.float32)
        weight_nz = torch_npu.npu_format_cast(weight_nd.npu(), 29, torch.float8_e4m3fn)
        weight_nz = torch_npu.npu_convert_weight_to_int4pack(weight_nz)
        antiquantscale = torch.randint(low=124, high=130, size=(e, n, k//group_size), dtype=torch.uint8)
        cpu_antiquantscale = (2 ** (antiquantscale.to(torch.float64) - 127))
        cpu_antiquantscale = torch.repeat_interleave(cpu_antiquantscale, group_size, dim=2)

        pertokenscale = torch.randint(low=124, high=130, size=(m, k//group_size), dtype=torch.uint8)
        cpu_pertokenscale = (2 ** (pertokenscale.to(torch.float64) - 127))
        cpu_pertokenscale = torch.repeat_interleave(cpu_pertokenscale, group_size, dim=1)

        group_list = torch.tensor([8, 8]).to(torch.int64).npu()

        weight_nz = weight_nz.transpose(-1, -2)
        weight_nd = weight_nd.transpose(-1, -2)
        antiquantscale = antiquantscale.transpose(-1, -2)
        cpu_antiquantscale = cpu_antiquantscale.transpose(-1, -2)
        supported_output = self.gmm_weight_quant_op_exec([x], [weight_nd], bias=None, antiquantScale=[cpu_antiquantscale],
                                                  pertokenScale=[cpu_pertokenscale], group_list=group_list,
                                                  split_item=split_item, group_list_type=group_list_type)
        custom_output = self.custom_op_exec([x.npu()], [weight_nz.npu()], antiquantScale=[antiquantscale.npu()],
                                            pertokenScale=[pertokenscale.npu()], bias=None, group_list=group_list,
                                            split_item=split_item, group_type=group_type, output_dtype=torch.float16,
                                            group_list_type=group_list_type, per_token_scale_dtype=torch_npu.float8_e8m0fnu)

        self.assertRtolEqual(supported_output[0].to(torch.float32).numpy(),
                             custom_output[0].to(torch.float32).cpu().numpy(), 0.001)

    @SupportedDevices(['Ascend950'])
    def test_npu_grouped_matmul_quant_float4_weight_nz(self): # 全量化 float4 + weight NZ
        torch.manual_seed(0)
        group_list = torch.tensor([16, ]).to(torch.int64).npu()
        split_item = 2
        group_type = 0

        dtype_list = [
            [torch_npu.float4_e2m1fn_x2, torch_npu.float4_e2m1fn_x2],
            [torch_npu.float4_e1m2fn_x2, torch_npu.float4_e1m2fn_x2],
        ]
        scale_output_dtype_list = [[torch.int64, torch.float32], [torch.float32, torch.float32]]

        for x_dtype, weight_dtype in dtype_list:
            for scale_dtype, output_dtype in scale_output_dtype_list:
                # uint8 storage: each byte packs two float4 values, logical K is 256.
                x1 = torch.randint(2, 3, size=(16, 128), dtype=torch.int8).view(torch.uint8)
                x = [x1]

                weight1 = torch.randint(2, 3, size=(1, 256, 32), dtype=torch.int8).view(torch.uint8)
                weight = [weight1]

                x_clone = [x1.clone().npu()]
                weight_nz = torch_npu.npu_format_cast(weight1.clone().npu(), 29)
                weight_clone = [weight_nz]

                scales_npu = []
                scales_fp32 = []
                if scale_dtype == torch.int64:
                    scale_fp32, scale_int64 = self.perchannelcube_templater_scale_generate((1, 32))
                    scales_fp32.append(scale_fp32)
                    scales_npu.append(torch.from_numpy(scale_int64).npu().to(scale_dtype))
                else:
                    deq_scale = np.random.uniform(low=-5, high=5, size=(1, 32)).astype(np.float32)
                    scales_fp32.append(deq_scale)
                    scales_npu.append(torch.from_numpy(deq_scale).npu().to(scale_dtype))

                # Golden follows existing mxfp4 UT style: use unpacked fp32 path for shape and scale validation.
                x_fp32 = x1.to(torch.float32).numpy()
                weight_fp32 = weight1.to(torch.float32).numpy()
                supported_output = self.single_matmul(
                    x_fp32, weight_fp32[0], b=None, scale=scales_fp32[0][0], out_dtype=output_dtype)

                custom_output = torch_npu.npu_grouped_matmul(
                    x_clone, weight_clone, bias=None, scale=scales_npu, offset=None,
                    antiquant_scale=None, antiquant_offset=None, group_list=group_list,
                    split_item=split_item, group_type=group_type, output_dtype=output_dtype,
                    x_dtype=x_dtype, weight_dtype=weight_dtype,
                    scale_dtype=torch_npu.float8_e8m0fnu,
                    per_token_scale_dtype=torch_npu.float8_e8m0fnu)

                self.assertRtolEqual(supported_output[0], custom_output[0].cpu().numpy(), 0.001)


if __name__ == "__main__":
    run_tests()
