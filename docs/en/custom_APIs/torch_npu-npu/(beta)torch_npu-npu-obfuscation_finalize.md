# (beta) torch_npu.npu.obfuscation_finalize

## Supported Products

<!-- npu="910b" id1 -->
- <term>Atlas A2 products</term>: Supported
<!-- end id1 -->
<!-- npu="310p" id2 -->
- <term>Atlas inference products</term>: supported
<!-- end id2 -->

## Function

Releases resources of the Privacy and Model Confidential Computing (PMCC) model obfuscation engine, that is, to disconnect the socket connection with the PMCC obfuscation engine CA (Client Application in a regular OS).
This API is for PMCC business, and both of the following results meet expectations:

* If the PMCC feature is deployed, this API returns a response result.
* When the PMCC feature is not deployed, calling this API will return error code 507018.

The deployment process for PMCC characteristics is as follows:

1. NPU drivers and firmware exist in the environment.
2. Install the AI obfuscation SDK and run the one-click deployment script, which will automatically complete the following tasks:
   * Configure `kmsAgent`.
   * Issue NPU certificate.
   * Generate `obf_sdk` client certificate.
   * Generate a PSK private key bound to the obfuscation factor.
3. Execute the obfuscation factor registration script.

For the detailed deployment process of PMCC features, see the corresponding deployment guide manual.

## Prototype

```python
torch_npu.npu.obfuscation_finalize(fd_to_close) -> Tensor
```

## Parameters

**`fd_to_close`** (`Tensor`): Required. Fill in the socket descriptor returned by calling the [obfuscation_initialize]((beta)torch_npu-npu-obfuscation_initialize.md) API. The data type is `torch.int32`. Only the return value of this API is supported; custom values are not supported.

## Return Values

`Tensor`

Represents the result after closing the socket connection, 1D, shape `(1)`, data type `torch.int32`.

## Example

```python
import torch
import torch_npu


def finalize_example(model_obf_seed_id, data_obf_seed_id):
    # Floating-point inference mode initialization uses the registered model and data obfuscation factor IDs.
    torch.npu.set_device(0)
    hidden_size = 3584
    tp_rank = 0
    cmd = 1
    fd = torch_npu.npu.obfuscation_initialize(
        hidden_size, tp_rank, cmd, data_type=torch.bfloat16,
        model_obf_seed_id=model_obf_seed_id, data_obf_seed_id=data_obf_seed_id,
        thread_num=4, obf_coefficient=1.0,
    )
    # Release connection resources using the socket descriptor returned by initialization.
    return torch_npu.npu.obfuscation_finalize(fd)
```
