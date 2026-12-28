# torch_npu.npu_quant_mm_reduce_scatter

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term>: Supported
<!-- end id3 -->

## Function

- API function: Fuses MatMul (matrix multiplication) and ReduceScatter collective communication. The API performs matrix multiplication (with optional bias addition and dequantization) on input parameters `x1` (`self`) and `x2`, splits the M axis by the number of NPUs, and performs ReduceScatter communication. It is commonly used in distributed scenarios such as MoE (MC2).<br>
  This API is a functional extension of `torch_npu.npu_mm_reduce_scatter_base`. In addition to supporting `torch.float16`/`torch.bfloat16` for x1 and x2:
    <!-- npu="950" id4 -->
    - The Ascend 950DT products have added support for low-precision data types `torch.float8_e4m3fn`/`torch.float8_e5m2`/`torch_npu.hifloat8`/`torch_npu.float4_e2m1fn_x2` (supporting pertensor, perblock, and mx quantization methods, with mx quantization supporting MXFP8 and MXFP4 scenarios).
    <!-- end id4 -->
    <!-- npu="A3,910b" id23 -->
    - Atlas A3 products and Atlas A2 products add support for `torch.int8` (pertoken and perchannel quantization are supported).
    <!-- end id23 -->

- Formulas:
  - Scenario 1: When the data types of x1 and x2 are `torch.float16`/`torch.bfloat16`, matmul is performed on the inputs x1, x2, and bias, and then ReduceScatter communication is performed.

    $$
    output=ReduceScatter(x1@x2 + bias_{optional})
    $$

  - Scenario 2: When the data types of x1 and x2 are `torch.float8_e4m3fn`/`torch.float8_e5m2`/`torch_npu.hifloat8` in the pertensor scenario, or the data types of x1 and x2 are `torch.int8` in the perchannel and pertoken scenarios, and amax is not output, matmul and dequant are performed on the inputs x1 and x2, followed by ReduceScatter communication.

    $$
    output=ReduceScatter((x1Scale*x2Scale)*(x1@x2) + bias_{optional})
    $$

  - Scenario 3: When the data types of x1 and x2 are `torch.float8_e4m3fn`/`torch.float8_e5m2`/`torch_npu.hifloat8` in the perblock scenario, and amax is not output, and x1 has shape (m, k), x2 has shape (k, n), x1Scale has shape (ceildiv(m, 128), ceildiv(k, 128)), and x2Scale has shape (ceildiv(k, 128), ceildiv(n, 128)), matmul and dequant are performed on the inputs x1 and x2, followed by ReduceScatter communication.

    $$
    output=ReduceScatter(\sum_{0}^{ceildiv} (x1_{pr}@x2_{rq}*(x1Scale_{pr}*x2Scale_{rq})))
    $$

    where

    $$
    ceildiv = \left \lceil \frac{k}{blockSize=128} \right \rceil
    $$

  - Scenario 4: When the data types of x1 and x2 are `torch.float8_e4m3fn`/`torch.float8_e5m2`/`torch_npu.float4_e2m1fn_x2` in the MX quantization scenario, and amax is not output, and x1 has shape (m, k) and x1Scale has shape (m, ceildiv(k, 64), 2), matmul and dequant are performed on the inputs x1 and x2, followed by ReduceScatter communication. x2 supports both transposed and non-transposed scenarios: when x2 is transposed, the shape of x2 is (n, k) and the shape of x2Scale is (n, ceildiv(k, 64), 2). When x2 is not transposed, the shape of x2 is (k, n) and the shape of x2Scale is (ceildiv(k, 64), n, 2).

    $$
    output=ReduceScatter(\sum_{0}^{ceildiv} (x1_{pr}@x2_{rq}*(x1Scale_{pr}*x2Scale_{rq})) + bias_{optional})
    $$

    where

    $$
    ceildiv = \left \lceil \frac{k}{blockSize=32} \right \rceil
    $$

> [!NOTE]
>
> When `comm_mode` is not passed, the default value depends on the platform:
> <!-- npu="A3,910b" id24 -->
> The default value for Atlas A3 products and Atlas A2 products is "aiv".
> <!-- end id24 -->
> <!-- npu="950" id25 -->
> The default value for Ascend 950DT products is `None`. Input supports `"ai_cpu"`, `"ccu"`, and `None`. When the value is `None`, `"ai_cpu"` communication is used by default.
> <!-- end id25 -->

## Prototype

```python
torch_npu.npu_quant_mm_reduce_scatter(self, x2, hcom, world_size, *, reduce_op='sum', bias=None,
                                      x1_scale=None, x2_scale=None, quant_scale=None, block_size=0,
                                      comm_turn=0, group_sizes=None, amax_output=False, y_dtype=None,
                                      x1_dtype=None, x2_dtype=None, x1_scale_dtype=None,
                                      x2_scale_dtype=None, comm_mode=None) -> (Tensor, Tensor)
```

## Parameters

- **`self`** (`Tensor`): Required. The left matrix for mm, $x1$ in the formula. The current version only supports two-dimensional input with shape [m, k], and only non-transposed scenarios are supported. m must be an integer multiple of the number of cards (world_size), and the k-axis range is [256, 65535). The data layout can be ND, but non-contiguous tensors are not supported. The supported data types are as follows:

  <!-- npu="A3,910b" id5 -->
  - Atlas A3 products and Atlas A2 products: The data type can be `torch.float16`, `torch.bfloat16`, or `torch.int8`.
  <!-- end id5 -->
  <!-- npu="950" id6 -->
  - Ascend 950DT products: Supports `torch.float16`, `torch.bfloat16`, `torch.float8_e4m3fn`, `torch.float8_e5m2`, `torch_npu.hifloat8`, and `torch_npu.float4_e2m1fn_x2`.
  <!-- end id6 -->

- **`x2`** (`Tensor`): Required. The right-hand matrix of mm, $x2$ in the formula. The current version only supports two-dimensional inputs, supports both transposed and non-transposed scenarios, and specific shape requirements are detailed in the constraint description. Only non-contiguous tensors caused by transposing are supported. The supported data types are as follows:

  <!-- npu="A3,910b" id7 -->
  - Atlas A3 products and Atlas A2 products: The data type can be `torch.float16`, `torch.bfloat16`, or `torch.int8`. The data layout can be ND or FRACTAL_NZ.
  <!-- end id7 -->
  <!-- npu="950" id8 -->
  - Ascend 950DT products: Supports `torch.float16`, `torch.bfloat16`, `torch.float8_e4m3fn`, `torch.float8_e5m2`, `torch_npu.hifloat8`, and `torch_npu.float4_e2m1fn_x2`. The data layout can be ND only.
  <!-- end id8 -->

- **`hcom`** (`str`): Required. Communication domain name. It is obtained by using the get_hccl_comm_name API.
- **`world_size`** (`int`): Required. Number of NPUs (rank_size).

  <!-- npu="A3,910b" id9 -->
  - Atlas A3 products and Atlas A2 products: 2, 4, and 8 NPUs are supported.
  <!-- end id9 -->
  <!-- npu="950" id10 -->
  - Ascend 950DT products: 2, 4, 8, 16, 32, and 64 NPUs are supported.
  <!-- end id10 -->

- **`*`**: Position delimiter used to distinguish positional arguments from keyword arguments. Variables before it are positional arguments and must be passed in order. Variables after it are optional keyword arguments that can be passed in any order using key-value pairs. If not specified, their default values are used.
- **`reduce_op`** (`str`): Optional. Type of reduce operation. The current version only supports 'sum'. The default value is `'sum'`.
- **`bias`** (`Tensor`): Optional. The $bias$ in the calculation formula. The current version only supports one-dimensional input with shape (n,), and None can be passed. The data type is chosen according to the product series and quantization scenario:

  <!-- npu="A3,910b" id11 -->
  - Atlas A3 products and Atlas A2 products: When the data types of x1 and x2 are `torch.int8`, the data type of bias can be `torch.float16`, `torch.bfloat16`, or `torch.float32`. When the data type of x1 and x2 is `torch.float16`, the data type of bias must be `torch.float16` or `torch.float32`. When the data type of x1 and x2 is `torch.bfloat16`, the data type of bias must be `torch.bfloat16` or `torch.float32`.
  <!-- end id11 -->
  <!-- npu="950" id12 -->
  - Ascend 950DT products: If the data type of x1 is `torch.float16` or `torch.bfloat16`, the data type of bias must be `torch.float16` or `torch.bfloat16`. If the data type of x1 is `torch.float8_e4m3fn`, `torch.float8_e5m2`, `torch_npu.hifloat8`, or `torch_npu.float4_e2m1fn_x2`, the data type of bias must be `torch.float32` in the pertensor and MX quantization scenarios. In the perblock scenario, only None is supported.
  <!-- end id12 -->

- **`x1_scale`** (`Tensor`): Optional. Dequantization parameter of the left MM matrix. None can be passed. When the data types of x1 and x2 are `torch.float16`/`torch.bfloat16`, only None is supported.

  <!-- npu="A3,910b" id13 -->
  - Atlas A3 products and Atlas A2 products: In the pertoken scenario, the shape is (m, 1). The data type can be `torch.float32`.
  <!-- end id13 -->
  <!-- npu="950" id14 -->
  - Ascend 950DT products: for the pertensor scenario, the shape is [1]; for the perblock scenario, the shape is [ceildiv(m, 128), ceildiv(k, 128)]. The supported data type is `torch.float32`; for the MX quantization scenario (MXFP8 and MXFP4), the data type is `torch.float8_e8m0fnu`, and the shape is (m, ceildiv(k, 64), 2).
  <!-- end id14 -->

- **`x2_scale`** (`Tensor`): Optional. Dequantization parameter of the right MM matrix. None can be passed. When the data types of x1 and x2 are `torch.float16`/`torch.bfloat16`, only None is supported.

  <!-- npu="A3,910b" id15 -->
  - Atlas A3 products and Atlas A2 products: In the perchannel scenario, the shape is (1, n). The data type can be `torch.float32` or `torch.int64` (supported only when the output data type is `torch.float16`).
  <!-- end id15 -->
  <!-- npu="950" id16 -->
  - Ascend 950DT products: In the pertensor scenario, the shape is [1]. In the perblock scenario, the shape is [ceildiv(k, 128), ceildiv(n, 128)]. The data type can be `torch.float32`. In the MX quantization scenario (MXFP8 and MXFP4), the data type is `torch.float8_e8m0fnu`. The shape follows whether `x2` is transposed. For details about the shape requirements, see Constraints. Only non-contiguous tensors caused by transposition are supported.
  <!-- end id16 -->

- **`quant_scale`** (`Tensor`): Optional. Quantization scale of the output matrix. Currently, only None is supported. The default value is `None`.
- **`block_size`** (`int`): Optional. Number of values quantized together along the M and N axes of the MM output matrix. The default value is `0`. `block_size` is a packed integer composed of three 16-bit fields: `blockSizeM`, `blockSizeN`, and `blockSizeK`. The calculation formula is `block_size = blockSizeK | blockSizeN << 16 | blockSizeM << 32`. Since the MM output matrix does not involve the K axis, `blockSizeK` is fixed at `0`. The current version supports only `blockSizeM = blockSizeN = 0`, which means only `0` can be passed.
- **`comm_turn`** (`int`): Optional. Number of communication splits, that is, total data volume/single communication volume. In the current version, only 0 is supported. The default value is `0`.
- **`group_sizes`** (`List[int]`): Optional. Number of values in `x1`/`x2` along the corresponding dimension that can be dequantized by one value in `x1_scale`/`x2_scale`. The length is 3, in the order [groupSizeM, groupSizeN, groupSizeK]. Each value ranges from [0, 65535]. The internal concatenation formula is groupSize = groupSizeK | groupSizeN << 16 | groupSizeM << 32. Passing None or all 0s indicates the default value. The default value is `None`.

  <!-- npu="950" id17 -->
  - Ascend 950DT products: The groupSize value is valid only when both `x1_scale` and `x2_scale` inputs are 2-dimensional or higher; in other scenarios, 0 should be passed. When one or more of groupSizeM/groupSizeN/groupSizeK is 0, they will be re-derived based on the input shapes of x1/x2/`x1_scale`/`x2_scale`. For per-block quantization, groupSizeM = m / scaleM (m must be divisible by scaleM), groupSizeK = k / scaleK, and groupSizeN = n / scaleN. Generally, when both `x1_scale` and `x2_scale` inputs are 2-dimensional and of type `torch.float32`, the [groupSizeM, groupSizeN, groupSizeK] combination will be derived as [128, 128, 128]. For MX quantization using 3-dimensional `torch.float8_e8m0fnu` scaling factors, the last dimension's two elements correspond to two 32-element groups in the K direction, and the derived result is `[1, 1, 32]`.
  <!-- end id17 -->
  <!-- npu="A3,910b" id18 -->
  - Atlas A3 products and Atlas A2 products: In the current version, only 0 is supported.
  <!-- end id18 -->

- **`amax_output`** (`bool`): Optional. Specifies whether to return the maximum value `amax` of the matrix multiplication result. The default value is `False`. For scenarios 2, 3, and 4 described in the function documentation, use `False`.
- **`y_dtype`** (`int`): Optional. Output data type (ScalarType enum value). When the input is `torch.float16` or `torch.bfloat16`, the output should be consistent with the input data type (it can be omitted). When the input is another data type, it must be passed. The value can be `torch.float16`, `torch.bfloat16`, or `torch.float32`. The default value is `None`.
- **`x1_dtype`** (`int`): Optional. Data type of x1 (ScalarType enum value), used to interpret the storage type of x1 as a specified low-precision type. In the MX quantization scenario (MXFP4), it must be passed, and the value must be `torch_npu.float4_e2m1fn_x2`. The default value is `None`.
- **`x2_dtype`** (`int`): Optional. Data type of x2 (ScalarType enum value), used to interpret the storage type of x2 as a specified low-precision type. In the MX quantization scenario (MXFP4), it must be passed, and the value must be `torch_npu.float4_e2m1fn_x2`. The default value is `None`.
- **`x1_scale_dtype`** (`int`): Optional. Data type of x1_scale (TorchNPU data type enum value). In the MX quantization scenario (MXFP4), it must be passed, and the value must be `torch_npu.float8_e8m0fnu`. The default value is `None`.
- **`x2_scale_dtype`** (`int`): Optional. Data type of x2_scale (TorchNPU data type enum value). In the MX quantization scenario (MXFP4), it must be passed, and the value must be `torch_npu.float8_e8m0fnu`. The default value is `None`.
- **`comm_mode`** (`str`): Optional. Communication mode.

  <!-- npu="A3,910b" id19 -->
  - Atlas A3 products and Atlas A2 products: In the current version, only "aiv" is supported. The default value is `"aiv"`.
  <!-- end id19 -->
  <!-- npu="950" id20 -->
  - Ascend 950DT products: Supports inputs `"ai_cpu"`, "ccu", or None. The default value is `None`, selecting AICPU communication.
  <!-- end id20 -->

## Return Values

- **`output`** (`Tensor`): Result of ReduceScatter communication and MatMul computation, $output$ in the formulas. The shape is (m / world_size, n), where world_size is the number of NPUs. When the type of x1 is `torch.float16` or `torch.bfloat16`, the output type is consistent with that of x1. When the type of x1 is `torch.float8_e4m3fn`, `torch.float8_e5m2`, `torch_npu.hifloat8`, or `torch_npu.float4_e2m1fn_x2`, the output data type can be `torch.float16`, `torch.bfloat16`, or `torch.float32`. The data layout can be ND. Empty tensors are supported only when the output type is `torch.float16` or `torch.bfloat16`.
- **`amax`** (`Tensor`): Maximum value of the MM computation, $amaxOut$ in the formulas. When `amax_output` is True, a `torch.float32` tensor with shape [1] is returned. When `amax_output` is False, an empty tensor is returned.

## Constraints

- This API can be used in training and inference scenarios.
- Deterministic computation: The deterministic implementation is used by default.
- Input constraints (all products):
  - Only the `x2` matrix supports transposed/non-transposed. The `x1` matrix supports only the non-transposed scenario.
  - The input `x1` is 2-dimensional, with shape `(m, k)`, where `m` must be an integer multiple of the number of cards `world_size` in the communication domain, and the k-axis range is [256, 65535).
  - The input `x2` must be 2D with shape `(k, n)`. The axes must meet the input requirements of the MM operator, and the k axes must be equal.
  - `bias` is 1D with shape `(n,)`.
  - The output is 2-dimensional, with a shape of `(m / world_size, n)`, where `world_size` is the number of cards in the communication domain.

<!-- npu="950" id21 -->
- Ascend 950DT products constraints:
  - Communication constraints: The 950DT series supports inputs of `None`, 'ai_cpu', or 'ccu'. The default value `None` uses the AICPU, and the CCU only supports intra-domain interconnection for a single UB unit. The AICPU supports interconnection within the UB area across multiple machines.
  - When the data types of x1 and x2 are `torch.float16`/`torch.bfloat16`, x1/x2 support empty tensor scenarios. m and n can be empty, but k cannot be empty. When the data types of x1 and x2 are `torch.float8_e4m3fn`/`torch.float8_e5m2`/`torch_npu.hifloat8`/`torch_npu.float4_e2m1fn_x2`, empty tensors are not supported.
  - When the data types of x1 and x2 are `torch.float16`/`torch.bfloat16`/`torch_npu.hifloat8`/`torch_npu.float4_e2m1fn_x2`, the data types of x1 and x2 must be the same. When the data types of x1 and x2 are `torch.float8_e4m3fn`/`torch.float8_e5m2`, either of the two can be used.
  - The input x2 supports transposed and non-transposed scenarios, but the input constraint requires its shape to be (k, n). This is to meet the input requirements of the MM operator, that is, the shape of the left matrix x1 should be (output row dimension, reduction axis), and the shape of the right matrix x2 should be (reduction axis, output column dimension), where the output row dimension is m, the reduction axis is k, and the output column dimension is n. Supporting the transposed scenario means that x2 can be constructed as a contiguous tensor with shape (n, k), and x2.t() is executed before this API is called to obtain x2 with a view of (k, n) that meets the input requirements of the MM operator. In this case, x2 is non-contiguous, and x2 also supports non-contiguous tensors only in this scenario. In the non-transposed scenario, the shape of x2 is (k, n). In this case, x2 is contiguous and can be directly used as input.
  - In the MX quantization scenario, the input x2_scale is 3D, and its shape follows whether x2 is transposed. When x2 is transposed, the shape of x2_scale is (n, ceildiv(k, 64), 2). When x2 is not transposed, the shape of x2_scale is (ceildiv(k, 64), n, 2).
  - In the MX quantization scenario, when the inputs x1 and x2 are `torch_npu.float4_e2m1fn_x2` (MXFP4 quantization), k must be even. When x2 is not transposed, n must also be even.
  - 2, 4, 8, 16, 32, and 64 NPUs are supported.
  - The total ReduceScatter collective communication data volume must not exceed 63 \* 256 MB. The total collective communication data volume is calculated as m \* n \* sizeof(output_dtype). Because shapes differ, the internal implementation of the operator may vary, and the actual supported total communication volume may be slightly smaller than this value.
<!-- end id21 -->
<!-- npu="A3,910b" id22 -->
- Atlas A3 products and Atlas A2 products constraints:
  - Only comm_mode `"aiv"` is supported, and the communication buffer must be greater than or equal to 200 MB.
  - Empty tensors are not supported.
  - The data types of x1 and x2 must be the same.
  - 2, 4, and 8 NPUs are supported.
<!-- end id22 -->
- The value of `world_size` must be in the range [2, 4, 8, 16, 32, 64].
- The K axes of the input self and x2 must be equal, and the M axis of `self` must be divisible by `world_size`.
- `group_sizes` can be `None`. When a list is passed, its length should be 3, and each element should be within the range `[0, 65535]`.
- In the MX quantization scenario (MXFP4), `x1_dtype`, `x2_dtype`, `x1_scale_dtype`, and `x2_scale_dtype` are required. x1_dtype and x2_dtype must be `torch_npu.float4_e2m1fn_x2`, and x1_scale_dtype and x2_scale_dtype must be `torch_npu.float8_e8m0fnu`.

## Example

- Single-operator call

  Both the non-quantized and MX-quantized examples below are set with `amax_output=False`, and the second return value is an empty tensor.
  - Non-quantization input scenario:

    ```python
    # Each rank uses its local non-quantized matrix to perform matrix multiplication and ReduceScatter, and displays the shape of the result shard it receives.
    import torch
    import torch_npu
    import torch.distributed as dist
    import torch.multiprocessing as mp

    def run_npu_quant_mm_reduce_scatter(rank, world_size, master_ip, master_port, x1_shape, x2_shape, dtype, amax_output):
        torch_npu.npu.set_device(rank)
        init_method = 'tcp://' + master_ip + ':' + master_port
        dist.init_process_group(backend="hccl", rank=rank, world_size=world_size, init_method=init_method)
        from torch.distributed.distributed_c10d import _get_default_group
        default_pg = _get_default_group()
        if torch.__version__ > '2.0.1':
            hcomm_info = default_pg._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
        else:
            hcomm_info = default_pg.get_hccl_comm_name(rank)

        self_t = torch.randn(x1_shape, dtype=dtype).npu()
        x2 = torch.randn(x2_shape, dtype=dtype).npu()
        output, amax = torch_npu.npu_quant_mm_reduce_scatter(self_t, x2, hcomm_info, world_size, bias=None, x1_scale=None, x2_scale=None, amax_output=amax_output)
        print(output.shape, output.dtype)

    if __name__ == "__main__":
        worksize = 2
        master_ip = '127.0.0.1'
        master_port = '50001'
        x1_shape = [128, 512]
        x2_shape = [512, 64]
        dtype = torch.float16
        amax_output = False
        mp.spawn(run_npu_quant_mm_reduce_scatter, args=(worksize, master_ip, master_port, x1_shape, x2_shape, dtype, amax_output), nprocs=worksize)
    ```

    The output is as follows:

    ```text
    torch.Size([64, 64]) torch.float16
    torch.Size([64, 64]) torch.float16
    ```

  - MX quantization scenario: using `torch.float8_e4m3fn` input as an example

    ```python
    import torch
    import torch_npu
    import torch.distributed as dist
    import torch.multiprocessing as mp
    import math

    def run_npu_quant_mm_reduce_scatter(rank, world_size, master_ip, master_port, x1_shape, x2_shape, dtype, amax_output):
        torch_npu.npu.set_device(rank)
        init_method = 'tcp://' + master_ip + ':' + master_port
        dist.init_process_group(backend="hccl", rank=rank, world_size=world_size, init_method=init_method)
        from torch.distributed.distributed_c10d import _get_default_group
        default_pg = _get_default_group()
        if torch.__version__ > '2.0.1':
            hcomm_info = default_pg._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
        else:
            hcomm_info = default_pg.get_hccl_comm_name(rank)

        m, k = x1_shape
        n = x2_shape[1]
        self_t = torch.randn(x1_shape).to(dtype).npu()
        x2 = torch.randn(x2_shape).to(dtype).npu()
        # MX quantization scenario: The data type of x1_scale and x2_scale is torch.float8_e8m0fnu.
        # The shape of x1_scale is (m, ceildiv(k, 64), 2). When x2 is not transposed, the shape of x2_scale is (ceildiv(k, 64), n, 2).
        x1_scale = torch.rand((m, math.ceil(k / 64), 2)).to(torch.float8_e8m0fnu).npu()
        x2_scale = torch.rand((math.ceil(k / 64), n, 2)).to(torch.float8_e8m0fnu).npu()
        output, amax = torch_npu.npu_quant_mm_reduce_scatter(self_t, x2, hcomm_info, world_size, bias=None,
                                                             x1_scale=x1_scale, x2_scale=x2_scale,
                                                             amax_output=amax_output, y_dtype=torch.float16)
        print(output.shape, output.dtype)

    if __name__ == "__main__":
        worksize = 2
        master_ip = '127.0.0.1'
        master_port = '50001'
        x1_shape = [128, 256]
        x2_shape = [256, 64]  # Non-transposed scenario.
        dtype = torch.float8_e4m3fn
        amax_output = False
        mp.spawn(run_npu_quant_mm_reduce_scatter, args=(worksize, master_ip, master_port, x1_shape, x2_shape, dtype, amax_output), nprocs=worksize)
    ```

    The output is as follows:

    ```text
    torch.Size([64, 64]) torch.float16
    torch.Size([64, 64]) torch.float16
    ```

- Graph mode call

```python
# Compile quantized matrix multiplication and ReduceScatter with TorchAir. Each process uses the input of its own GPU and returns the output shard for its rank.
import torch
import torch_npu
import torch.distributed as dist
import torch.multiprocessing as mp

class MM_REDUCESCATTER_GRAPH_Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, input, weight, hcomm_info, world_size, reduce_op):
        output, amax_out = torch_npu.npu_quant_mm_reduce_scatter(input, weight, hcomm_info, world_size,reduce_op=reduce_op)
        return output

def define_model(model, graph_type):
    import torchair
    if graph_type == 1:
        npu_backend = torchair.get_npu_backend(compiler_config=None)
        model = torch.compile(model, backend=npu_backend, dynamic=False)
    elif graph_type == 2:
        npu_backend = torchair.get_npu_backend(compiler_config=None)
        model = torch.compile(model, backend=npu_backend, dynamic=True)
    else:
        print("Error type")
    return model

def get_graph(input, weight, hcomm_info, world_size):
    model = MM_REDUCESCATTER_GRAPH_Model()
    model = define_model(model, 2)
    model_output = model(input, weight, hcomm_info, world_size, reduce_op="sum")
    return model_output

def run_quant_mm_reduce_scatter(rank, world_size, master_ip, master_port, x1_shape, x2_shape, dtype):
    torch_npu.npu.set_device(rank)
    init_method = 'tcp://' + master_ip + ':' + master_port
    dist.init_process_group(backend="hccl", rank=rank, world_size=world_size, init_method=init_method)
    from torch.distributed.distributed_c10d import _get_default_group
    default_pg = _get_default_group()
    if torch.__version__ > '2.0.1':
        hcomm_info = default_pg._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
    else:
        hcomm_info = default_pg.get_hccl_comm_name(rank)
    input = torch.randn(x1_shape, dtype=dtype).npu()
    weight = torch.randn(x2_shape, dtype=dtype).npu()
    output = get_graph(input, weight, hcomm_info, world_size)
    print(output.shape, output.dtype)

if __name__ == "__main__":
    worksize = 2
    master_ip = '127.0.0.1'
    master_port = '50001'
    x1_shape = [128, 512]
    x2_shape = [512, 64]
    dtype = torch.float16
    mp.spawn(run_quant_mm_reduce_scatter, args=(worksize, master_ip, master_port, x1_shape, x2_shape, dtype), nprocs=worksize)
```

The output is as follows:

```text
torch.Size([64, 64]) torch.float16
torch.Size([64, 64]) torch.float16
```
