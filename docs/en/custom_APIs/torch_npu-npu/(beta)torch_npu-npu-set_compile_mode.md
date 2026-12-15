# (beta) torch_npu.npu.set_compile_mode

## Supported Products

<!-- npu="A3" id1 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2 -->
<!-- npu="310p" id3 -->
- <term>Atlas inference products</term>: Supported
<!-- end id3 -->
<!-- npu="910" id4 -->
- <term>Atlas training products</term>: Supported
<!-- end id4 -->

## Function

Sets whether to enable JIT compilation.

## Prototype

```python
torch_npu.npu.set_compile_mode(jit_compile = bool)
```

## Parameters

**`jit_compile`** (`bool`): Set to `True` to enable JIT compilation, set to `False` to disable JIT compilation.

> [!NOTE]  
>
><!-- npu="910,310p" id5 -->
>- The Atlas training products / Atlas inference products have `jit_compile=True` by default, that is, JIT compilation is enabled.
><!-- end id5 -->
><!-- npu="A3,910b" id6 -->
>- The Atlas A2 training products / Atlas A3 training products default to `jit_compile=False`, that is, JIT compilation is turned off.
><!-- end id6 -->

## Example

```python
import torch_npu

# Disable JIT compilation. jit_compile=False disables JIT compilation.
torch_npu.npu.set_compile_mode(jit_compile=False)
```
