# (beta) torch\_npu.utils.save\_async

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

Asynchronously saves an object to a specified file.

## Prototype

```python
torch_npu.utils.save_async(obj, f, pickle_module=pickle, pickle_protocol=DEFAULT_PROTOCOL, _use_new_zipfile_serialization=True, _disable_byteorder_record=False, model=None)
```

## Parameters

- **`obj`** (`object`): Required. The object to be saved.
- **`f`** (`Union[str, BinaryIO, IO[bytes]]`): Required. The target file path to save to or a file object that supports writing binary data. When passing `pathlib.Path`, first convert it to a string using `str(f)`.
- **`pickle_module`** (`Any`): Optional. The module used for Pickle serialization, the default value is `pickle`.
- **`pickle_protocol`** (`int`): Optional. Pickle protocol version, default value is DEFAULT\_PROTOCOL.
- **`_use_new_zipfile_serialization`** (`bool`): Optional. Specifies whether to use the new ZIP file serialization format. The default value is `True`. Asynchronous saving requires ZIP serialization; passing `False` raises a `RuntimeError`.
- **`_disable_byteorder_record`** (`bool`): Optional. Specifies whether to disable byte order recording. Default value: `False`.
- **`model`** (`torch.nn.Module`): Optional. The model object, the default value is `None`. When a `torch.nn.Module` is passed, the API registers a backward hook when the asynchronous save stream is created for the current device for the first time.

## Example

The following example asynchronously saves the model's parameter state to the specified path. Please pass in the model on the first call from the current device to register the backward hook.

```python
import torch
import torch_npu

model = torch.nn.Linear(4, 2).npu()
torch_npu.utils.save_async(model.state_dict(), "model.pt", model=model)
```

The example generates `model.pt` in the background. The API returns immediately after starting the save thread.
