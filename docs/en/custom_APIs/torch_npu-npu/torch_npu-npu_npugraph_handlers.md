# torch_npu.npu.NpuGraphOpHandler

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
<!-- npu="310p" id4 -->
- <term>Atlas inference products</term>: Supported
<!-- end id4 -->

## Function

Registers custom operator handlers, enabling custom operators to support dynamic shape updates and playback functions in `NPUGraph`. In NPUGraph mode, when the user calls `g.update()` with new parameters, the TorchNPU framework maps the data to the operator input positions through the registered handlers.

Core mechanism:

1. Capture preprocessing: defines input data preprocessing logic during operator capture.
2. Dynamic update: allows dynamic modification of operator input parameters (such as sequence length and batch size) during the graph replay phase without re-capturing the graph structure. The procedure is as follows:
    1. Before replay, the user calls `g.update(cpu_update_input=[...])` to pass new parameters.
    2. The framework traverses operators in the graph and searches for registered `NpuGraphOpHandler` instances.
    3. The framework calls the `update_args` method of the handler, passing `dispatch_record` and `update_input`.
    4. In `update_args`, the user directly modifies the value at the specified index in `dispatch_record.args`.

## Definition File

torch_npu/npu/_npugraph_handlers/npugraph_handler.py

## Prototype

### NpuGraphOpHandler Base Class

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

### register_npu_graph_handler Decorator

```python
def register_npu_graph_handler(op_names: str | list[str]): ...
```

## Parameters

### NpuGraphOpHandler Base Class

#### 1. prepare_capture

- **`func`** (`Callable`): Original operator function object.
- **`args`** (`Tuple`): Tuple of positional arguments.
- **`kwargs`** (`Dict`): Dictionary of keyword arguments.

#### 2. postprocess_result

- **`result`** (`Any`): Original result of operator execution.
- **`kwargs`** (`Dict`): Dictionary of keyword arguments.

#### 3. update_args

- **`dispatch_record`** (`DispatchRecord`): Record object containing operator runtime information. You can modify arguments through `dispatch_record.args`.
- **`update_input`** (`Dict`): Dictionary of update parameters passed by the user.

#### 4. record_wrap_kwarg

- **`key`** (`str`): Key of the keyword argument.
- **`value`** (`Any`): Value of the keyword argument.
- **`tensor_param_names`** (`List[str]`): List of tensor parameter names.

> [!CAUTION]<br>
> All methods must be declared as `classmethod`. Do not use `self` to store state. This class is designed to be stateless.

### register_npu_graph_handler Decorator

**`op_names`** (`str` or `list[str]`): Operator name corresponding to `func.__name__`. If `prepare_capture` replaces the default overload with the `.out` overload, you must also register a handler for `.out` so that parameters can be updated before replay.

## Return Values

### NpuGraphOpHandler Base Class

#### 1. prepare_capture

Returns the processed `func`, `args`, and `kwargs` for output pre-allocation or operator variant replacement. If the subclass does not override this method, the default behavior passes the values through. In the source code, it is commonly used to switch from `.default` to `.out` and pre-allocate workspace.

#### 2. postprocess_result

Return the processed `result`. It is used to adjust the return value format. By default, it returns result. In the source code, it is often used to convert a C++ `TensorList` to a Python `list`.

#### 3. update_args

None. It is used to modify positional arguments to respond to dynamic updates. The default implementation is empty. **This method implements the core update logic.**

#### 4. record_wrap_kwarg

The processed value. It is used to customize how `kwargs` are stored. By default, weak references are used for `Tensor` objects.

### register_npu_graph_handler Decorator

Return the original class that has been decorated.

## Example

This example uses `torch.library` to register a custom operator that multiplies two input tensors by the integer `scale`. During capture, `prepare_capture` pre-allocates two outputs and switches to the `.out` overload, and `postprocess_result` returns these two outputs. Keyword arguments are handled by the base class's `record_wrap_kwarg`.

Before replay, `g.update` finds the handler by the operator name recorded during capture. This example registers the same handler for `.default` and `.out`. The third positional argument of both overloads is `scale`, so `update_args` can be shared.

```python
import torch
import torch_npu
from torch_npu.npu import NpuGraphOpHandler, register_npu_graph_handler

# Register the default overload and the .out overload that writes to pre-allocated outputs.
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
# Warm up the .out overload before capture.
op.out(x, y, 2, out=[torch.empty_like(x), torch.empty_like(y)])
torch.npu.synchronize()

g = torch.npu.NPUGraph()
with torch.npu.graph(g, auto_dispatch_capture=True):
    outputs = op(x, y, 2)

# Reuse the same graph, updating and replaying it with scaling factors of 2 and 3, respectively.
for scale in (2, 3):
    g.update(cpu_update_input=[{"scale": scale}])
    g.replay()
    torch.npu.synchronize()
    print(outputs[0].cpu(), outputs[1].cpu())
```

The first replay multiplies the two inputs by 2, and the second replay multiplies them by 3.

```text
tensor([2., 4.]) tensor([6., 8.])
tensor([3., 6.]) tensor([ 9., 12.])
```
