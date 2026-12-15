# torch_npu.npu.mstx.annotate

## Supported Products

<!-- npu="A3" id1 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 inference products</term>: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id3 -->
<!-- npu="910b" id4 -->
- <term>Atlas A2 inference products</term>: Supported
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas inference products</term>: Supported
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas training products</term>: Supported
<!-- end id6 -->

## Function

Performs API-level instrumentation that allows users to select APIs or functions for collecting execution duration.

## Prototype

```python
torch_npu.npu.mstx.annotate(message: str = '', stream=None, domain: str = 'default')
```

## Parameters

- **`message`** (`str`): String carrying information for the instrumentation point.

  When this API is called using a `with` statement, this parameter is required. When this API is called as a decorator, this parameter is optional, and the function name is used as the `message` by default.

  Length of the `message` string must not exceed 255 bytes in msPTI scenarios.

- **`stream`** (`torch_npu.npu.Stream`): Optional. Stream used to execute the instrumentation task (default value: `None`).

  - When set to `None` or not configured, only the duration on the host side is marked.
  - When set to a valid stream, the durations on both the host side and the corresponding device side are marked.

- **`domain`** (`str`): Optional. Name of the domain where instantaneous events are marked. The default value is `'default'`, indicating the default domain. If omitted, the default domain is used.

## Return Values

None

## Example

The following code sample demonstrates the key steps and is for reference only. Do not directly copy or run the code.

- Using a `with` statement

  ```python
  # Mark a code range named my_code_range on the specified stream and collect its execution duration.
  with torch_npu.npu.mstx.annotate('my_code_range', cur_stream):
      my_code()
  ```

  In the preceding example, the `with` statement instruments the APIs executed within its scope and collects their durations.

- Using it as a decorator

  ```python
  @torch_npu.npu.mstx.annotate()
  def my_code():
      print("my_code start")
      # Execute the business code that needs to be marked here.
      print("my_code end")
  ```

  As shown in the example above, the decorated function name is used as the message for this logging task by default.
