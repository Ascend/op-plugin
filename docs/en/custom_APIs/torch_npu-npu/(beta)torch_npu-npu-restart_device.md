# (beta) torch_npu.npu.restart_device

> [!NOTICE]  
> This API is a reserved API, and the support status is shown in the product support information below.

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

## Function

Restores the state on the corresponding device so that computation can continue on this device afterwards.

## Prototype

```python
torch_npu.npu.restart_device(device_id, rebuild_all_resources=False, disable_tensor_unsafe_check=False) -> None
```

## Parameters

- **`device_id`** (`int`): Required. Specifies the logical NPU device number to restore. The value range is `[0, torch.npu.device_count() - 1]`. For example, `0` indicates logical device 0.
- **`rebuild_all_resources`** (`bool`): Optional. Specifies whether to rebuild the resources on this device. Default value: `False`. When set to `True`, it will restore all NPU streams on this device and, in conjunction with `disable_tensor_unsafe_check`, determine whether to mark the data as dirty.
- **`disable_tensor_unsafe_check`** (`bool`): Optional. Specifies whether to disable data dirty marking. Default value: `False`. Only effective when `rebuild_all_resources=True`. When False, all NPU tensors on this device are marked as dirty. When True, dirty marking is skipped.

## Constraints

Make sure it is a valid device. This device can be either stopped or not stopped.
