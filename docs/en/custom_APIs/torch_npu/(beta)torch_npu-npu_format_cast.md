# (beta) torch_npu.npu_format_cast

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id3 -->
<!-- npu="910" id4 -->
- <term>Atlas training products</term>: Supported
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas inference products</term>: Supported
<!-- end id5 -->

## Function

Modifies the data format of `input` to the target format. The modified new tensor will not replace the original tensor.

## Prototype

```python
torch_npu.npu_format_cast(input, acl_format, *, customize_dtype=None, input_dtype=None) -> Tensor
```

## Parameters

- **`input`** (`Tensor`): Required. The input tensor to be processed.

  <!-- npu="950" id6 -->
  - Ascend 950PR&950DT products: Data dimensions support 2-6 dimensions, and the data type can be `torch.int8`, `torch.uint8`, `torch.float8_e4m3fn`, `torch.float8_e8m0fnu`, `torch_npu.float4_e2m1fn_x2`, `torch_npu.float4_e1m2fn_x2`, `torch.int32`, `torch.float16`, `torch.bfloat16`, or `torch.float32`.
  <!-- end id6 -->

- **`acl_format`** (`int`/`Format`): Required. Target format. You can input an integer or a torch_npu.Format type. The torch_npu.Format type will be automatically converted to the corresponding integer value of the format. For example, when modifying the data layout of `input` to ND data layout, you can input either `2` or `torch_npu.Format.ND`. torch_npu.Format represents the data layout of torch_npu.

  <!-- npu="950" id7 -->
  - Ascend 950PR&950DT products: Currently only supports 29 (ACL_FORMAT_FRACTAL_NZ) and 2 (ACL_FORMAT_ND).
  <!-- end id7 -->
  - torch_npu supports the following data formats

    | torch_npu.Format Type | Integer Value | Description |
    | ------| ------|:------: |
    |torch_npu.Format.UNDEFINED|-1|Unknown data format. The corresponding AscendCL data format is ACL_FORMAT_UNDEFINED.|
    |torch_npu.Format.NCHW|0|NCHW data layout. The corresponding AscendCL data format is ACL_FORMAT_NCHW.|
    |torch_npu.Format.NHWC|1|NHWC data layout. The corresponding AscendCL data format is ACL_FORMAT_NHWC.|
    |torch_npu.Format.ND|2| Indicates support for any format. Apart from operators like Square and Tanh, which process a single input by themselves, exercise caution when using this format with other operators. The corresponding AscendCL data format is ACL_FORMAT_ND.|
    |torch_npu.Format.NC1HWC0| 3| 5-dimensional data format. Among them, C0 is closely related to the microarchitecture, and this value equals the size of a Cube unit, for example, 16; C1 is obtained by dividing the C dimension by C0: C1 = C / C0. If the result is not divisible, the last segment of data needs to be padded to C0. The corresponding AscendCL data format is ACL_FORMAT_NC1HWC0.|
    |torch_npu.Format.FRACTAL_Z|4|The format of convolution weights. The corresponding AscendCL data format is ACL_FORMAT_FRACTAL_Z.|
    |torch_npu.Format.NC1HWC0_C04|12|5-dimensional data format. Among them, C0 is fixed at 4, and C1 is obtained by dividing the C dimension by C0: C1 = C/C0. If the result is not divisible, the last portion of data needs to be padded to C0. Currently not supported. The corresponding AscendCL data format is ACL_FORMAT_NC1HWC0_C04.|
    |torch_npu.Format.HWCN|16|HWCN format. The corresponding AscendCL data format is ACL_FORMAT_HWCN.|
    |torch_npu.Format.NDHWC|27|NDHWC format. For 3D images, it is necessary to use a format with a D (Depth) dimension. The corresponding AscendCL data format is ACL_FORMAT_NDHWC.|
    |torch_npu.Format.FRACTAL_NZ|29|Internal format, currently not needed for user use. The corresponding AscendCL data format is ACL_FORMAT_FRACTAL_NZ.|
    |torch_npu.Format.NCDHW|30|NCDHW format. For 3D images, it is necessary to use a format with a D (Depth) dimension. The corresponding AscendCL data format is ACL_FORMAT_NCDHW.|
    |torch_npu.Format.NDC1HWC0|32|6-dimensional data format. Compared to NC1HWC0, it only adds the D (Depth) dimension. The corresponding AscendCL data format is ACL_FORMAT_NDC1HWC0.|
    |torch_npu.Format.FRACTAL_Z_3D|33|3D convolution weight format, for example, operators such as Conv3D/MaxPool3D/AvgPool3D all need to be expressed in this format. The corresponding AscendCL data format is ACL_FORMAT_FRACTAL_Z_3D.|
    |torch_npu.Format.NC|35|2D data format. The corresponding AscendCL data format is ACL_FORMAT_NC.|
    |torch_npu.Format.NCL|47|3D data format. The corresponding AscendCL data format is ACL_FORMAT_NCL.|

    > [!NOTE]
    > The data layout format can be specifically referred to in the "<a href="https://gitcode.com/cann/asc-devkit/blob/9.2.0/docs/en/guide/technical_appendix/concepts_and_terms/neural_networks_and_operators/data_layout.md">Data Layout Format</a>" chapter of 'CANN Ascend C Operator Development'.

<!-- npu="950,A3,910b" id15 -->
- **`customize_dtype`** (`int` / `torch.dtype`): Optional. Specifies the target data type during format conversion. This parameter can control the C0 value. The default value is `None`. The default C0 value for `torch.float32` and `torch.int32` data types is 16, while the default C0 value for `torch.int8` data type is 32.

  <!-- npu="A3,910b" id8 -->
  - Atlas A2 Training products, Atlas A3 Training products: When passing in `3` (corresponding to int(`torch.int32`)), the C0 value in FRACTAL_NZ data layout is 8.
  <!-- end id8 -->
  <!-- npu="950" id9 -->
  - Ascend 950PR&950DT products:
    - For MatMul scenarios where only the weights are quantized, when performing private format conversion on the weight W, it is necessary to pass in the data type of matrix A to infer the size of W's C0 axis. Supported data types include `torch.int8`, `torch.float8_e4m3fn`, `torch.float16`, and `torch.bfloat16`. If the default value `None` is used, it means that the dtype of A is the same as the dtype of W, and the size of W's C0 axis will be inferred.
    - For MX scale scenarios, `torch.float8_e8m0fnu` is supported. The default value `None` indicates using the actual data type specified by `input_dtype`.
  <!-- end id9 -->

<!-- end id15 -->
- **`input_dtype`** (`int`): Optional. True data type of `input`. Supported values are `torch_npu.float4_e2m1fn_x2`, `torch_npu.float4_e1m2fn_x2`, and `torch.float8_e8m0fnu`.

  <!-- npu="A3,910b,910,310p" id10 -->
  - Atlas inference products, Atlas Training products, Atlas A2 Training products, Atlas A3 Training products: This parameter is not supported for the time being, and the default value `None` can be used.
  <!-- end id10 -->
  <!-- npu="950" id11 -->
  - Ascend 950PR&950DT products: Supports this parameter. The default value `None` indicates that the actual type of `input` is consistent with the data type of the tensor.
  <!-- end id11 -->

## Return Values

`Tensor`

Returns the output tensor after modifying the data format.

## Constraints

<!-- npu="950,A3,910b" id16 -->
The `customize_dtype` parameter is supported only in the Atlas A2 training products / Atlas A3 training products / Ascend 950PR&950DT products when the CANN version is 9.1.0 or above. For other products or CANN versions below 9.1.0, passing this parameter will result in an exception.
<!-- end id16 -->

<!-- npu="950" id12 -->
- Ascend 950PR&950DT products

  Currently the input parameters support the following combinations. When the third combination is passed in, the converted format is 50 (ACL_FORMAT_FRACTAL_NZ_C0_16).

    | `input` Data Type | `input` Format | `acl_format` Values | `customize_dtype` Values | `input_dtype` Values |
    | --- | --- | --- | --- | --- |
    | `torch.int8` | $ND$ | 29 | `torch.int8` | NA |
    | `torch.float8_e4m3fn` | $ND$ | 29 | `torch.float8_e4m3fn` | NA |
    | `torch.int32` | $ND$ | 29 | `torch.float16`/`torch.bfloat16` | NA |
    | `torch.float16` | $ND$ | 29 | `torch.float16` | NA |
    | `torch.bfloat16` | $ND$ | 29 | `torch.bfloat16` | NA |
    | `torch.float8_e8m0fnu` (carried by `torch.uint8`) | $ND$/$NCL$/$NCHW$ | 29 | `torch.float8_e8m0fnu`/`None` | `torch.float8_e8m0fnu` |
    | `torch_npu.float4_e2m1fn_x2` (carried by `torch.float32`) | $ND$ | 29 | `torch.float8_e4m3fn` | NA |
    | `torch_npu.float4_e2m1fn_x2` (carried by `torch.uint8`/`torch.int8`) | $ND$ | 29 | `torch.float8_e4m3fn` | `torch_npu.float4_e2m1fn_x2` |
    | `torch_npu.float4_e2m1fn_x2` (carried by `torch.uint8`/`torch.int8`) | $FRACTAL\_NZ$ | 2 | NA | `torch_npu.float4_e2m1fn_x2` |
    | `torch_npu.float4_e2m1fn_x2` (carried by `torch.uint8`/`torch.int8`) | $FRACTAL\_NZ\_C0\_32$ | 2 | NA | `torch_npu.float4_e2m1fn_x2` |
    | `torch_npu.float4_e1m2fn_x2` (carried by `torch.uint8`/`torch.int8`) | $ND$ | 29 | NA | `torch_npu.float4_e1m2fn_x2` |
    | `torch.uint8` | $FRACTAL\_NZ$ | 2 | NA | NA |
    | `torch.uint8` | $FRACTAL\_NZ\_C0\_16$ | 2 | NA | NA |
    | `torch.uint8` | $FRACTAL\_NZ\_C0\_32$ | 2 | NA | NA |
    | `torch.int8` | $FRACTAL\_NZ$ | 2 | NA | NA |
    | `torch.int8` | $FRACTAL\_NZ\_C0\_16$ | 2 | NA | NA |
    | `torch.int8` | $FRACTAL\_NZ\_C0\_32$ | 2 | NA | NA |
    | `torch.float8_e4m3fn` | $FRACTAL\_NZ$ | 2 | NA | NA |
    | `torch.float16` | $FRACTAL\_NZ$ | 2 | NA | NA |
    | `torch.bfloat16` | $FRACTAL\_NZ$ | 2 | NA | NA |
    | `torch.int32` | $FRACTAL\_NZ\_C0\_2$ | 2 | NA | NA |
    | `torch.int32` | $FRACTAL\_NZ\_C0\_4$ | 2 | NA | NA |
    | `torch.int32` | $FRACTAL\_NZ\_C0\_16$ | 2 | NA | NA |
    | `torch.int32` | $FRACTAL\_NZ\_C0\_32$ | 2 | NA | NA |
    | `torch.float32` | $FRACTAL\_NZ\_C0\_2$ | 2 | NA | NA |
    | `torch.float32` | $FRACTAL\_NZ\_C0\_4$ | 2 | NA | NA |
    | `torch.float32` | $FRACTAL\_NZ\_C0\_16$ | 2 | NA | NA |
    | `torch.float32` | $FRACTAL\_NZ\_C0\_32$ | 2 | NA | NA |

  Special scenario description:

  - MX scale format conversion scenario: the actual data type of `input` is `torch.float8_e8m0fnu`, and only 3D or 4D inputs are supported. Each dimension size must be greater than 0, and the last axis must be 2. The output storage shape is `(..., ceil(N/16), KScale, 16, 2)`, where `KScale` and `N` are the sizes of the third-to-last and second-to-last dimensions of the input, respectively, while the leading dimensions remain unchanged. The logical shape remains consistent with the input.

  Currently unsupported special scenarios:

  - When the real data type of `input` is `torch.float8_e8m0fnu`, graph mode is not supported for MX scale format conversion; only single-operator mode is supported.
  - $ND$ to $FRACTAL\_NZ$ scenario: When the source data type used for format conversion is the same as the target data type and is `torch.float16` or `torch.bfloat16`, if the dimension is represented as \[k, n\], then the scenario where k is 1 is not currently supported.
  - After calling this API to FRACTAL_NZ data layout, any operations that modify tensor, including contiguous, pad, view, and slice, are not supported.
  - Any one dimension after the shape of `input` equals 1 scene; do not modify any tensor-related operations after $FRACTAL\_NZ$, including transpose.
  - Non-continuous `input` is not supported in the FRACTAL_NZ to ND scenario.
<!-- end id12 -->

## Example

- Example of calling with an integer value:

    ```python
    >>> import torch
    >>> import torch_npu
    >>> x = torch.rand(2, 3, 4, 5).npu()
    >>> torch_npu.get_npu_format(x)
    0
    >>> x1 = torch_npu.npu_format_cast(x, 2)
    >>> torch_npu.get_npu_format(x1)
    2
    ```

- Example of Format type call:

    ```python
    >>> import torch
    >>> import torch_npu
    >>> x = torch.rand(2, 3, 4, 5).npu()
    >>> x2 = torch_npu.npu_format_cast(x, torch_npu.Format.NHWC)
    >>> torch_npu.get_npu_format(x2)
    1
    ```

<!-- npu="A3,910b" id13 -->
- Use `customize_dtype=3` (ACL_INT32) to specify C0=8 (only for Atlas A2 Training products and Atlas A3 Training products with CANN >= 9.1.0)

    ```python
    >>> import torch
    >>> import torch_npu
    >>> # On the Atlas A2/A3 series, allow_internal_format defaults to False. You must enable the private format switch first; otherwise, the FRACTAL_NZ target is downgraded to ND.
    >>> torch_npu.npu.config.allow_internal_format = True
    >>> t = torch.randint(0, 100, (32, 32), dtype=torch.int32).npu()
        >>> out = torch_npu.npu_format_cast(t, 29, customize_dtype=3)
    >>> torch_npu.get_npu_format(out)
    29
    ```
<!-- end id13 -->
<!-- npu="950" id14 -->
- int8 input conversion to FRACTAL_NZ (only for Ascend 950PR&950DT products)

    ```python
    >>> import torch
    >>> import torch_npu
    >>> x = torch.randint(-5, 5, (1,64), dtype=torch.int8).npu()
    >>> y = torch_npu.npu_format_cast(x, 29, customize_dtype=torch.int8)
    >>> torch_npu.get_npu_format(y)
    29
    ```
<!-- end id14 -->
