# torch_npu.npu.NpuGraphOpHandler

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：支持
<!-- end id3 -->
<!-- npu="310p" id4 -->
- <term>Atlas推理系列产品</term>：支持
<!-- end id4 -->

## 功能说明

本接口用于注册自定义算子处理器，使自定义算子支持NPUGraph的动态Shape更新与回放功能。在NPUGraph模式下，用户调用 `g.update()` 传入新的参数时，TorchNPU框架通过注册的处理器将数据映射到算子输入位置。

核心机制：

1. Capture预处理：定义算子捕获时的输入数据预处理逻辑。
2. Update动态更新：在Graph Replay（回放）阶段，无需重新Capture图结构，即可动态修改算子输入参数（如序列长度、Batch size等）。具体流程如下：
    1. 用户在Replay前调用`g.update(cpu_update_input=[...])`传入新参数。
    2. 框架遍历Graph中的算子，查找注册的`NpuGraphOpHandler`。
    3. 框架调用Handler的`update_args`方法，传入`dispatch_record` 和`update_input`。
    4. 在`update_args`中，用户直接修改`dispatch_record.args`指定索引的值。

## 定义文件

torch_npu/npu/_npugraph_handlers/npugraph_handler.py

## 函数原型

### NpuGraphOpHandler基类

```python
class NpuGraphOpHandler:
    @classmethod
    def prepare_capture(cls, func, args, kwargs): ...
    @classmethod
    def postprocess_result(cls, result, kwargs): ...
    @classmethod
    def update_args(cls, dispatch_record, update_input): ...
    @classmethod
    def record_wrap_kwarg(cls, key, value, tensor_param_names): ...
```

### register_npu_graph_handler装饰器

```python
def register_npu_graph_handler(op_names: str | list[str]): ...
```

## 参数说明

### NpuGraphOpHandler基类

#### 1. prepare_capture

- **func**（`Callable`）：原始算子函数对象。
- **args**（`Tuple`）：位置参数元组。
- **kwargs**（`Dict`）：关键字参数字典。

#### 2. postprocess_result

- **result**（`Any`）：算子执行的原始结果。
- **kwargs**（`Dict`）：关键字参数字典。

#### 3. update_args

- **dispatch_record**（`DispatchRecord`）：包含算子运行时信息的记录对象，可通过 `dispatch_record.args` 修改参数。
- **update_input**（`Dict`）：用户传入的更新参数字典。

#### 4. record_wrap_kwarg

- **key**（`str`）：关键字参数的键名。
- **value**（`Any`）：关键字参数的值。
- **tensor_param_names**（`List[str]`）：张量参数名称列表。

> [!CAUTION]<br>
> 所有方法必须声明为 `classmethod`，禁止使用 `self` 存储状态（无状态设计）。

### register_npu_graph_handler装饰器

**op_names**（`str`或`list[str]`）：算子名称，对应`func.__name__`。如果`prepare_capture`将默认重载替换为`.out`重载，还需为`.out`注册处理器，以便回放前更新参数。

## 返回值说明

### NpuGraphOpHandler基类

#### 1. prepare_capture

返回处理后的 `func, args, kwargs`，用于输出预分配或算子变体替换；若子类未重写该方法，则默认透传；源码中常用它把`.default`切换到`.out`并预分配workspace。

#### 2. postprocess_result

返回处理后的结果。用于调整返回值格式。默认返回result。源码中常用于将C++ TensorList转为Python list。

#### 3. update_args

无返回值。用于修改位置参数以响应动态更新。默认空实现。**核心更新逻辑在此实现**。

#### 4. record_wrap_kwarg

返回处理后的值。用于自定义kwargs存储方式。默认处理Tensor弱引用。

### register_npu_graph_handler装饰器

返回被装饰的原始类。

## 调用示例

本例用`torch.library`注册一个自定义算子，将两个输入张量分别乘以整数`scale`。在捕获阶段，`prepare_capture`预分配两个输出并切换到`.out`重载，`postprocess_result`返回这两个输出。关键字参数由基类的`record_wrap_kwarg`处理。

回放前，`g.update`根据捕获时记录的算子名查找处理器。本例为`.default`和`.out`注册同一个处理器。两种重载的第3个位置参数都是`scale`，可以共用`update_args`。

```python
import torch
import torch_npu
from torch_npu.npu import NpuGraphOpHandler, register_npu_graph_handler

# 注册默认重载和写入预分配输出的.out重载。
lib = torch.library.Library("npugraph_example", "DEF")
lib.define("scale_pair(Tensor x, Tensor y, int scale) -> Tensor[]")
lib.define("scale_pair.out(Tensor x, Tensor y, int scale, *, Tensor(a!)[] out) -> ()")


def scale_pair(x, y, scale):
    return [x * scale, y * scale]


def scale_pair_out(x, y, scale, *, out):
    torch.mul(x, scale, out=out[0])
    torch.mul(y, scale, out=out[1])


lib.impl("scale_pair", scale_pair, "PrivateUse1")
lib.impl("scale_pair.out", scale_pair_out, "PrivateUse1")
op = torch.ops.npugraph_example.scale_pair


@register_npu_graph_handler(["scale_pair.default", "scale_pair.out"])
class ScalePairHandler(NpuGraphOpHandler):
    @classmethod
    def prepare_capture(cls, func, args, kwargs):
        if "out" not in kwargs:
            kwargs["out"] = [torch.empty_like(args[0]), torch.empty_like(args[1])]
        return op.out, args, kwargs

    @classmethod
    def postprocess_result(cls, result, kwargs):
        return kwargs["out"]

    @classmethod
    def update_args(cls, dispatch_record, update_input):
        if "scale" in update_input:
            dispatch_record.args[2] = update_input["scale"]


x = torch.tensor([1.0, 2.0], device="npu")
y = torch.tensor([3.0, 4.0], device="npu")
# 捕获前先预热.out重载。
op.out(x, y, 2, out=[torch.empty_like(x), torch.empty_like(y)])
torch.npu.synchronize()

g = torch.npu.NPUGraph()
with torch.npu.graph(g, auto_dispatch_capture=True):
    outputs = op(x, y, 2)

# 复用同一张图，分别以2和3为缩放因子更新并回放。
for scale in (2, 3):
    g.update(cpu_update_input=[{"scale": scale}])
    g.replay()
    torch.npu.synchronize()
    print(outputs[0].cpu(), outputs[1].cpu())
```

第一次回放将两个输入分别乘以2，第二次回放将它们分别乘以3。

```text
tensor([2., 4.]) tensor([6., 8.])
tensor([3., 6.]) tensor([ 9., 12.])
```
