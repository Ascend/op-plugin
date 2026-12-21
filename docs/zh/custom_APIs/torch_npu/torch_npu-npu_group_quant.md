# torch_npu.npu_group_quant

## 产品支持情况

<!-- npu="A3" id1 -->
- <term>Atlas A3系列产品</term>：支持
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2系列产品</term>：支持
<!-- end id2 -->

## 功能说明

- API功能：对输入的张量进行分组量化操作。
- 计算公式：令`g(i)`为第`i`行所在的组。`group_index[g]`给出第`g`组的累计结束行号（不含该行），第一组从第0行开始，其余组从上一组的结束行号开始。$offsetOptional$对应可选参数`offset`，未传入时为0。
    $$
    y_{i,j}=round(x_{i,j} \cdot scale_{g(i),j}+offsetOptional)
    $$

## 函数原型

```python
torch_npu.npu_group_quant(x, scale, group_index, *, offset=None, dst_dtype=None) -> Tensor
```

## 参数说明

- **x** (`Tensor`)：必选参数，需要做量化的源数据张量，对应公式中的`x`。数据类型支持`torch.float32`、`torch.float16`、`torch.bfloat16`。支持空Tensor，支持非连续的Tensor。数据格式支持$ND$。shape为2维，如果`dst_dtype`为`torch.quint4x2`，则输入`x`的shape的最后一维需要能被8整除。
- **scale** (`Tensor`)：必选参数，量化中的缩放因子，对应公式中的`scale`。数据类型支持`torch.float32`、`torch.float16`、`torch.bfloat16`。支持空Tensor，支持非连续的Tensor。数据格式支持$ND$。shape为2维。非空输入`x`对应的`scale`第0维需大于0。`scale`的第1维与`x`的第1维相等。
- **group_index** (`Tensor`)：必选参数，分组量化中的group编号值。数据类型支持`torch.int32`、`torch.int64`。当`x`为空时，可传入空Tensor。支持非连续的Tensor，数据格式为$ND$。`group_index`为1维张量，并且`group_index`的第0维与`scale`的第0维相等。
- <strong>*</strong>：语法分隔符，用于区分位置参数和关键字参数。其之前的变量是位置相关的，必须按照顺序输入；之后的变量是可选参数，位置无关，需要使用键值对赋值，不赋值会使用默认值。
- **offset** (`Tensor`)：可选参数，量化中的偏移值，对应公式中的`offsetOptional`。数据类型支持`torch.float32`、`torch.float16`、`torch.bfloat16`，且数据类型与`scale`的数据类型一致。使用默认值`None`表示不应用偏移。支持非连续的Tensor。数据格式支持$ND$。shape为1维，且只包含1个元素。
- **dst_dtype** (`ScalarType`)：可选参数，输入值允许为`torch.int8`或`torch.quint4x2`，默认值为`torch.int8`。

## 返回值说明

`Tensor`

代表`torch_npu.npu_group_quant`的计算结果，对应公式中的`y`。如果参数`dst_dtype`为`torch.int8`，输出shape与输入`x`的shape一致。如果参数`dst_dtype`为`torch.quint4x2`，输出的数据类型是`torch.int32`，shape的第0维大小与输入`x`的第0维大小一致，最后一维是输入`x`的最后一维的1/8。支持空Tensor，支持非连续的Tensor。

## 约束说明

- 输入`group_index`必须是非递减序列，最小值不能小于0，最大值必须与输入`x`的shape的第0维大小相等。
- 该接口支持图模式。

## 调用示例

- 单算子模式调用

    ```python
    # 按group_index划分输入行，使用各组的尺度及偏移量执行量化。
    import torch
    import torch_npu

    x = torch.randn(6, 4).to(torch.float16).npu()
    print(x)

    scale = torch.randn(4, 4).to(torch.float32).npu()
    print(scale)

    group_index = torch.tensor([1, 4, 6, 6], dtype=torch.int32).npu()
    print(group_index)

    offset = torch.randn(1).to(torch.float32).npu()
    print(offset)

    y = torch_npu.npu_group_quant(x, scale, group_index, offset=offset, dst_dtype=torch.int8)
    print(y)
    ```

    输出示例如下：

    ```text
    tensor([[ 1.0029, -1.2373,  1.0107, -0.2681],
            [ 0.5791,  0.1101,  1.0059, -0.9658],
            [-1.7637,  1.7588, -1.3193,  0.3989],
            [ 1.3262,  0.4854,  1.9551,  0.9697],
            [-0.8770, -1.8828,  2.1777, -0.0050],
            [ 0.4722,  0.5605,  0.8267, -0.9810]], device='npu:0',
        dtype=torch.float16)
    tensor([[-0.2710, -0.9381,  0.2850, -1.1230],
            [ 0.5217, -0.7233, -0.1730, -0.1245],
            [-1.5433, -0.9129, -2.2095,  1.7371],
            [-0.8253,  0.3973,  0.1430,  0.3885]], device='npu:0')
    tensor([1, 4, 6, 6], device='npu:0', dtype=torch.int32)
    tensor([-1.1658], device='npu:0')
    tensor([[-1,  0, -1, -1],
            [-1, -1, -1, -1],
            [-2, -2, -1, -1],
            [ 0, -2, -2, -1],
            [ 0,  1, -6, -1],
            [-2, -2, -3, -3]], device='npu:0', dtype=torch.int8)
    ```

- 图模式调用

    ```python
    # 将按组量化封装为模型，经TorchAir编译后检查量化输出。
    import torch
    import torch_npu
    import torchair as tng
    from torchair.ge_concrete_graph import ge_apis as ge
    from torchair.configs.compiler_config import CompilerConfig

    dst_dtype = torch.int8

    x = torch.randn(6, 4).to(torch.float16).npu()
    scale = torch.randn(4, 4).to(torch.float32).npu()
    group_index = torch.tensor([1, 4, 6, 6], dtype=torch.int32).npu()
    offset = torch.randn(1).to(torch.float32).npu()

    class Network(torch.nn.Module):
        def __init__(self):
            super(Network, self).__init__()

        def forward(self, x, scale, group_index, offset, dst_type):
            return torch_npu.npu_group_quant(x, scale, group_index, offset=offset, dst_dtype=dst_type)

    model = Network()
    config = CompilerConfig()
    npu_backend = tng.get_npu_backend(compiler_config=config)
    config.debug.graph_dump.type = 'pbtxt'
    model = torch.compile(model, fullgraph=True, backend=npu_backend, dynamic=True)

    output_data = model(x, scale, group_index, offset=offset, dst_type=dst_dtype)
    print(output_data)
    ```

    输出示例如下：

    ```text
    tensor([[ 2,  0,  0,  1],
            [-1,  1,  1,  0],
            [-1, -1,  0,  0],
            [ 2,  1,  1,  0],
            [ 1, -1,  0,  1],
            [ 0,  0, -1, -1]], device='npu:0', dtype=torch.int8)
    ```
