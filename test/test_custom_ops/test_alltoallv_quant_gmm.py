import os
import unittest
import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import create_common_tensor, SupportedDevices
from torch_npu.testing.common_distributed import skipIfUnsupportMultiNPU

class TestAlltoAllvQuantGmm(TestCase):
    @classmethod
    def _init_dist_hccl(cls, rank, world_size):
        os.environ['MASTER_ADDR'] = '127.0.0.1'
        os.environ['MASTER_PORT'] = '50000'
        os.environ['HCCL_WHITELIST_DISABLE'] = '1'
        torch_npu.npu.set_device(rank)
        dist.init_process_group(backend='hccl', world_size=world_size, rank=rank)
        return dist

    @classmethod
    def _test_npu_alltoallv_quant_gmm(cls, rank, dtype, c2p, init_pg, input_list1, input_list2, expertTokenNum):
        gmmX, gmmWeight, gmm_x_scale, gmm_weight_scale, mmX, mmWeight, mm_x_scale, mm_weight_scale, gmm_y_dtype, mm_y_dtype = input_list1
        epWorldSize, e_epWorldSize, mc2_send_counts, mc2_recv_counts, balance = input_list2
        pg = init_pg(rank, epWorldSize)
        group = pg.distributed_c10d._get_default_group()
        if torch.__version__ >= '2.0':
            hcom_name = group._get_backend(torch.device('npu')).get_hccl_comm_name(rank)
        else:
            hcom_name = group.get_hccl_comm_name(rank)

        goldenOut = TestAlltoAllvGmm._construct_golden_output(rank, dtype, input_list1, input_list2, expertTokenNum)
        send_counts = torch.tensor(mc2_send_counts[rank]).npu().to(torch.int64).to(torch.device('cpu')).numpy()
        recv_counts = torch.tensor(mc2_recv_counts[rank]).npu().to(torch.int64).to(torch.device('cpu')).numpy()
        gmmX = gmmX.npu()
        gmmWeight = gmmWeight.npu()
        gmm_x_scale = gmm_x_scale.npu()
        gmm_weight_scale = gmm_weight_scale.npu()
        if mmX is not None:
            mmX = mmX.npu()
        if mmWeight is not None:
            mmWeight = mmWeight.npu()
        if mm_x_scale is not None:
            mm_x_scale = mm_x_scale.npu()
        if mm_weight_scale is not None:
            mm_weight_scale = mm_weight_scale.npu()
        gmmYOut, mmYOut, permuteOut = torch_npu.npu_alltoallv_quant_gmm(gmm_x=gmmX,
                                                                gmm_weight=gmmWeight,
                                                                gmm_x_scale=gmm_x_scale,
                                                                gmm_weight_scale=gmm_weight_scale,
                                                                hcom=hcom_name,
                                                                ep_world_size=epWorldSize,
                                                                send_counts=send_counts,
                                                                recv_counts=recv_counts,
                                                                gmm_y_dtype=gmm_y_dtype,
                                                                send_counts_tensor=None,
                                                                recv_counts_tensor=None,
                                                                mm_x=mmX,
                                                                mm_weight=mmWeight,
                                                                mm_x_scale=mm_x_scale,
                                                                mm_weight_scale=mm_weight_scale,
                                                                gmm_x_quant_mode=1,
                                                                gmm_weight_quant_mode=1,
                                                                mm_x_quant_mode=1,
                                                                mm_weight_quant_mode=1,
                                                                group_size=0,
                                                                gmm_x_dtype=torch_npu.hifloat8,
                                                                gmm_weight_dtype=torch_npu.hifloat8,
                                                                gmm_x_scale_dtype=torch.float32,
                                                                gmm_weight_scale_dtype=torch.float32,
                                                                mm_x_dtype=torch_npu.hifloat8,
                                                                mm_weight_dtype=torch_npu.hifloat8,
                                                                mm_x_scale_dtype=torch.float32,
                                                                mm_weight_scale_dtype=torch.float32,
                                                                mm_y_dtype=mm_y_dtype,
                                                                permute_out_flag=True)

        if mmYOut is not None:
            mmYOut = mmYOut.cpu()
        if permuteOut is not None:
            permuteOut = permuteOut.cpu()
        gmmYGolden, mmYGolden, permuteGolden = goldenOut
        c2p.put((rank, gmmYOut.cpu(), mmYOut, permuteOut))
        for golden_i, out_i in zip(gmmYGolden, gmmYOut):
            assert torch.allclose(golden_i, out_i, rtol=0.005, atol=0.005)
        if (mmYGolden is not None) or (mmYOut is not None):
            for golden_i, out_i in zip(mmYGolden, mmYOut):
                assert torch.allclose(golden_i, out_i, rtol=0.005, atol=0.005)
        for golden_i, out_i in zip(permuteGolden, permuteOut):
            assert torch.allclose(golden_i, out_i, rtol=0.005, atol=0.005)
        pg.barrier()


    @classmethod
    def _test_npu_alltoallv_quant_gmm_mxfp4_dtype(cls, rank, dtype, c2p, init_pg, input_list1, input_list2, expertTokenNum):
        gmmX, gmmWeight, gmm_x_scale, gmm_weight_scale, mmX, mmWeight, mm_x_scale, mm_weight_scale, gmm_y_dtype, mm_y_dtype = input_list1
        epWorldSize, e_epWorldSize, mc2_send_counts, mc2_recv_counts, balance = input_list2
        pg = init_pg(rank, epWorldSize)
        group = pg.distributed_c10d._get_default_group()
        if torch.__version__ >= '2.0':
            hcom_name = group._get_backend(torch.device('npu')).get_hccl_comm_name(rank)
        else:
            hcom_name = group.get_hccl_comm_name(rank)
        send_counts = torch.tensor(mc2_send_counts[rank]).npu().to(torch.int64).to(torch.device('cpu')).numpy()
        recv_counts = torch.tensor(mc2_recv_counts[rank]).npu().to(torch.int64).to(torch.device('cpu')).numpy()
        gmmYOut, mmYOut, permuteOut = torch_npu.npu_alltoallv_quant_gmm(gmm_x=gmmX.npu(),
                                                                         gmm_weight=gmmWeight.npu(),
                                                                         gmm_x_scale=gmm_x_scale.npu(),
                                                                         gmm_weight_scale=gmm_weight_scale.npu(),
                                                                         hcom=hcom_name,
                                                                         ep_world_size=epWorldSize,
                                                                         send_counts=send_counts,
                                                                         recv_counts=recv_counts,
                                                                         gmm_y_dtype=gmm_y_dtype,
                                                                         gmm_x_quant_mode=6,
                                                                         gmm_weight_quant_mode=6,
                                                                         gmm_x_dtype=torch_npu.float4_e2m1fn_x2,
                                                                         gmm_weight_dtype=torch_npu.float4_e2m1fn_x2,
                                                                         gmm_x_scale_dtype=torch_npu.float8_e8m0fnu,
                                                                         gmm_weight_scale_dtype=torch_npu.float8_e8m0fnu,
                                                                         permute_out_flag=True)
        assert permuteOut.dtype == torch.uint8, ("permute_out dtype should be uint8, but got {}").format(permuteOut.dtype)
        assert permuteOut.size(-1) == gmmX.size(1), ("permute_out last dim should be {}, but got {}").format(gmmX.size(1), permuteOut.size(-1))
        c2p.put((rank, permuteOut.dtype))
        pg.barrier()


    @classmethod
    def _construct_golden_output(cls, rank, dtype, input_list1, input_list2, expertTokenNum):
        gmmX, gmmWeight, gmm_x_scale, gmm_weight_scale, mmX, mmWeight, mm_x_scale, mm_weight_scale, gmm_y_dtype, mm_y_dtype = input_list1
        epWorldSize, e_epWorldSize, mc2_send_counts, mc2_recv_counts, balance = input_list2
        e = e_epWorldSize // epWorldSize
        hccl_send_counts = torch.tensor(np.sum(mc2_send_counts[rank].reshape(-1, e), axis=1).reshape(epWorldSize)).npu().to(torch.int64).to(torch.device('cpu')).numpy()
        hccl_recv_counts = torch.tensor(np.sum(mc2_recv_counts[rank].reshape(-1, e), axis=1).reshape(epWorldSize)).npu().to(torch.int64).to(torch.device('cpu')).numpy()
        gmmX = gmmX.npu()
        gmmWeight = gmmWeight.npu()
        num_tokens_per_local_expert = torch.tenser(np.sum(mc2_send_counts[rank].reshape(-1, e), axis=0).reshape(e)).npu().to(torch.int64)
        alltoAllvGolden = torch.empty((sum(hccl_recv_counts), gmmX.size(1)), dtype=dtype).npu()
        dist.all_to_all_single(
            alltoAllvGolden,
            gmmX,
            hccl_recv_counts,
            hccl_send_counts,
        )
        permuteGolden = TestAlltoAllvGmm.permute_with_npu(alltoAllvGolden, e, epWorldSize, expertTokenNum, rank)
        gmmYGolden = torch_npu.npu_grouped_matmul(
            x=[permuteGolden],
            weight=[gmmWeight],
            group_list=num_tokens_per_local_expert,
            group_list_type=1,
            split_item=3
        )
        mmGolden = None
        if (mmX is not None) and (mmWeight is not None):
            mmGolden = torch.matmul(mmX.npu(), mmWeight.npu())
        if mmGolden is not None:
            mmGolden = mmGolden.cpu()
        if permuteGolden is not None:
            permuteGolden = permuteGolden.cpu()
        return gmmYGolden[0].cpu(), mmGolden, permuteGolden

    @classmethod
    def permute_with_npu(cls, tokens, exp_per_card, epWorldSize, expertTokenNum, rank):
        indices = torch.zeros(exp_per_card, epWorldSize).long()
        for j in range(exp_per_card):
            for i in range(epWorldSize):
                indices[j][i] = expertTokenNum[i][j + (exp_per_card * rank)]
        trans = indices.permute(1, 0)
        flaten = trans.reshape(-1)
        sum_list = torch.cumsum(flaten.npu(), dim=0)
        tmp = []
        for i in range(len(sum_list)):
            if i == 0:
                tmp.append(range(0, sum_list[i]))
            else:
                tmp.append(range(sum_list[i - 1], sum_list[i]))
        out = []
        for e in range(exp_per_card):
            exp_token = []
            for r in range(epWorldSize):
                exp_token += list(tmp[e + r * exp_per_card])
            combined = torch.tensor(exp_token)
            out.append(tokens.npu().index_select(0, combined.npu()))
        return torch.cat(out, dim=0).npu()

    def _test_multiprocess(self, f, init_pg, input_list1, input_list2, dtype, expertTokenNum):
        ctx = mp.get_context("spawn")
        gmmX, gmmWeight, gmm_x_scale, gmm_weight_scale, mmX, mmWeight, mm_x_scale, mm_weight_scale, gmm_y_dtype, mm_y_dtype = input_list1
        epWorldSize, e_epWorldSize, mc2_send_counts, mc2_recv_counts, balance = input_list2
        c2p = ctx.Queue(epWorldSize)
        ps = []
        for i in range(epWorldSize):
            p = ctx.Process(
                target=f,
                args=(i, dtype, c2p, init_pg, input_list1, input_list2, expertTokenNum)
            )
            p.start()
            ps.append(p)
        for _ in range(epWorldSize):
            c2p.get()
        for p in ps:
            p.join()

    def generate_matrix(self, e, ep_world_size, bsk, balance=True, name="alltoallv_quant_gmm", max_iter=10000):
        if name is not None:
            import hashlib
            hash_bytes = hashlib.sha256(name.encode()).digest()
            seed = int.from_bytes(hash_bytes[:4], 'big')
            np.random.seed(seed)
        row_size = ep_world_size
        col_size = e * ep_world_size
        matrix = []
        if balance:
            avg = bsk // col_size
            tail_num = bsk % col_size
            matrix = np.full((row_size, col_size), avg)
            matrix[:, -1] += tail_num
        else:
            matrix = np.random.multinomial(bsk - col_size, [1 / col_size] * col_size, size=row_size) + 1
        return matrix

    @skipIfUnsupportMultiNPU(8)
    @SupportedDevices(['Ascend910_93', 'Ascend950'])
    def test_npu_alltoallv_gmm(self):
        dtype = torch_npu.hifloat8
        is_balance = True
        e = 2
        BS = 128
        K = 2
        H1 = 256
        N1 = 256
        H2 = 256
        N2 = 128
        gmm_y_dtype = torch.float16
        mm_y_dtype = torch.float16
        bsk = BS * K
        epWorldSize = 2
        e_epWorldSize = e * epWorldSize
        expertTokenNum = torch.tensor(self.generate_matrix(e, epWorldSize, bsk, balance=is_balance))
        mc2_send_counts = self.generate_matrix(e, epWorldSize, bsk, balance=is_balance)
        mc2_recv_counts = np.hstack(np.split(mc2_send_counts.reshape(-1, e), epWorldSize, axis=0))
        gmm_x_shape = (bsk, H1)
        gmm_weight_shape = (e, H1, N1)
        gmmX = torch.rand(gmm_x_shape).to(dtype)
        gmmWeight = torch.rand(gmm_weight_shape).to(dtype)
        mm_x_shape = (BS, H2)
        mm_weight_shape = (H2, N2)
        mmX = torch.rand(mm_x_shape)
        mmWeight = torch.rand(mm_weight_shape)
        if (H2 > 0) and (N2 > 0):
            mmX = mmX.to(dtype)
            mmWeight = mmWeight.to(dtype)
        else:
            mmX = None
            mmWeight = None
        self._test_multiprocess(
            TestAlltoAllvGmm._test_npu_alltoallv_quant_gmm,
            TestAlltoAllvGmm._init_dist_hccl,
            [gmmX, gmmWeight, gmm_x_scale, gmm_weight_scale, mmX, mmWeight, mm_x_scale, mm_weight_scale, gmm_y_dtype, mm_y_dtype],
            [epWorldSize, e_epWorldSize, mc2_send_counts, mc2_recv_counts, is_balance],
            dtype, expertTokenNum)

    @skipIfUnsupportMultiNPU(8)
    @SupportedDevices(['Ascend950'])
    def test_npu_alltoallv_quant_gmm_mxfp4_permute_out_dtype(self):
        # 看护 mxfp4 场景 permute_out 输出 dtype: 必须是 uint8 打包载体(2 fp4/byte),
        # 与 meta(gmm_x.dtype) 及 alltoallmatmul 的 alltoall_out 对齐, 不能是 float4
        e = 2
        BS = 128
        K = 2
        H1 = 256
        N1 = 256
        gmm_y_dtype = torch.float16
        bsk = BS * K
        epWorldSize = 2
        e_epWorldSize = e * epWorldSize
        is_balance = True
        expertTokenNum = torch.tensor(self.generate_matrix(e, epWorldSize, bsk, balance=is_balance))
        mc2_send_counts = self.generate_matrix(e, epWorldSize, bsk, balance=is_balance)
        mc2_recv_counts = np.hstack(np.split(mc2_send_counts.reshape(-1, e), epWorldSize, axis=0))
        # mxfp4: gmm_x K 轴打包(减半), gmm_weight(非转置) N 轴打包(减半)
        gmm_x = torch.randint(0, 256, (bsk, H1 // 2), dtype=torch.uint8)
        gmm_weight = torch.randint(0, 256, (e, H1, N1 // 2), dtype=torch.uint8)
        # MX scale: x 3D (bsk, ceil(H1/64), 2); weight 4D (e, ceil(H1/64), N1, 2)
        gmm_x_scale = torch.full((bsk, H1 // 64, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
        gmm_weight_scale = torch.full((e, H1 // 64, N1, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
        self._test_multiprocess(
            TestAlltoAllvQuantGmm._test_npu_alltoallv_quant_gmm_mxfp4_dtype,
            TestAlltoAllvQuantGmm._init_dist_hccl,
            [gmm_x, gmm_weight, gmm_x_scale, gmm_weight_scale, None, None, None, None, gmm_y_dtype, torch.float16],
            [epWorldSize, e_epWorldSize, mc2_send_counts, mc2_recv_counts, is_balance],
            None, expertTokenNum)

if __name__ == "__main__":
    run_tests()
