# torch_npu.npu.mstx.range_end

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3 inference products</term>: Supported
<!-- end id3 -->
<!-- npu="910b" id4 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id4 -->
<!-- npu="910b" id5 -->
- <term>Atlas A2 inference products</term>: Supported
<!-- end id5 -->
<!-- npu="310p" id6 -->
- <term>Atlas inference products</term>: Supported
<!-- end id6 -->
<!-- npu="910" id7 -->
- <term>Atlas training products</term>: Supported
<!-- end id7 -->

## Function

Marks the end of instrumentation.

Use it together with [torch_npu.npu.mstx.range_start](./torch_npu-npu-mstx-range_start.md).

## Prototype

```python
torch_npu.npu.mstx.range_end(range_id: int, domain: str='default') -> None
```

## Parameters

- **`range_id`** (`int`): Required. Pass in the ID returned by the `torch_npu.npu.mstx.range_start` API. The value range is the valid IDs returned by the range_start API. Do not pass in other values not returned by the API.
- **`domain`** (`str`): Optional. Specifies the domain name, the default value is `'default'`, indicating the end of a time period event within the specified domain. It needs to be consistent with the domain configuration of the `torch_npu.npu.mstx.range_start` API.

## Return Values

None

## Example

The following code sample demonstrates the key steps and is for reference only. Do not directly copy or run the code.

```python
# Record the starting point of the dataloader code segment on the host side.
id = torch_npu.npu.mstx.range_start("dataloader", None)
dataloader()
# Return the same scope ID and end this logging session.
torch_npu.npu.mstx.range_end(id)
```
