# (beta) torch_npu.npu.aclnn.version

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id3 -->
<!-- npu="310p" id4 -->
- <term>Atlas inference products</term>: Supported
<!-- end id4 -->
<!-- npu="910" id5 -->
- <term>Atlas training products</term>: Supported
<!-- end id5 -->

## Function

Queries the ACLNN operator version. This reserved API currently returns `None`. For details about ACLNN operators, see the "<a href="https://gitcode.com/cann/docs/blob/9.3.0/docs/en/ops-lib/introduction.md">Introduction</a>" chapter in the 'CANN Operator Library'.

## Prototype

```python
torch_npu.npu.aclnn.version()
```

## Constraints

Querying versions is not currently supported by aclnn, which returns `None` by default. Once aclnn supports it, it can return the correct version information.

## Example

```python
import torch
import torch_npu
# The current version does not provide an ACLNN version number, so the return value here is None.
res = torch_npu.npu.aclnn.version()
```
