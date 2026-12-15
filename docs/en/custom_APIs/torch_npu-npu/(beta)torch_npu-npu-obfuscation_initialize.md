# (beta) torch_npu.npu.obfuscation_initialize

## Supported Products

<!-- npu="910b" id1 -->
- <term>Atlas A2 products</term>: Supported
<!-- end id1 -->
<!-- npu="310p" id2 -->
- Atlas inference products: supported
<!-- end id2 -->

## Function

Completes resource initialization for the Privacy and Model Confidential Computing (PMCC) model obfuscation engine. It establishes a socket connection with the PMCC obfuscation engine CA (Client Application in a regular OS), initializes the CA and TA (Trusted Application in the TEE OS), and returns the socket connection descriptor.
This API is for PMCC business, and both of the following results meet expectations:

* If the PMCC feature is deployed, this API returns a response result.
* When the PMCC feature is not deployed, executing the test case will return error code 507018.

The deployment process for PMCC characteristics is as follows:

1. NPU drivers and firmware exist in the environment.
2. Install the AI obfuscation SDK and run the one-click deployment script, which will automatically complete the following tasks:
   * Configure kmsAgent.
   * Issue NPU certificate.
   * Generate obf_sdk client certificate.
   * Generate a PSK private key bound to the obfuscation factor.
3. Execute the obfuscation factor registration script.

For the detailed deployment process of PMCC features, please refer to the corresponding deployment guide manual.

## Prototype

```python
torch_npu.npu.obfuscation_initialize(hidden_size, tp_rank, cmd, data_type, model_obf_seed_id, data_obf_seed_id, thread_num, obf_coefficient) -> Tensor
```

## Parameters

- **`hidden_size`** (`int`): Required. The dimension of the hidden layer, data type is `int32`, supports an input range of 1-10000, only needs a valid value when `cmd` is set to 1 or 2, otherwise, fill in 0.
- **`tp_rank`** (`int`): Required. Tensor parallel TP Rank, data type is `int32`, supports input range 0-1024. A valid value needs to be provided only when `cmd` is set to 1 or 2. Otherwise, fill in 0.
- **`cmd`** (`int`): Required. Command number for resource initialization. The data type is `int32`. Valid values are `1`, `2`, and `3`.
    * `1`: Initializes resources for floating-point inference mode.
    * `2`: Initializes resources for quantized inference mode.
    * `3`: Releases resources.
- **`data_type`** (`torch.dtype`): Optional. Specifies the data type of the tensor. It only needs a valid value when `cmd` is set to 1 or 2. When `cmd` is 3, this parameter has no meaningful value.
    <!-- npu="310p" id3 -->
    * Atlas inference products: The data type can be `torch.float16`, `torch.float32`, or `torch.int8`.
    <!-- end id3 -->
    <!-- npu="910b" id4 -->
    * Atlas A2 products: The data type can be `torch.float16`, `torch.float32`, `torch.bfloat16`, or `torch.int8`.
    <!-- end id4 -->
- **`model_obf_seed_id`** (`int`): Optional. The model obfuscation factor ID, used by `TA` to query the model obfuscation factor from `TEE KMC`. The data type is `int32`. It only needs to be filled with a registered valid obfuscation factor ID when `cmd` is set to 1 or 2. Otherwise, fill in 0.
- **`data_obf_seed_id`** (`int`): Optional. The data obfuscation factor ID, used by `TA` to query the data obfuscation factor from `TEE KMC`. The data type is `int32`. It only needs to be filled with a registered valid obfuscation factor ID when `cmd` is set to 1 or 2. Otherwise, fill in 0.
- **`thread_num`** (`int`): Optional. Number of threads used by `CA`/`TA` for obfuscation processing. The data type is `int32`. Valid values are `1`, `2`, `3`, `4`, `5`, and `6`. This parameter is required only when `cmd` is `1` or `2`. Otherwise, set it to `0`.
- **`obf_coefficient`** (`float`): Optional. Obfuscation coefficient, supports input range 0-1, default value 1.0.

## Return Values

`Tensor`

Returns a 1D tensor with shape (1) and data type `torch.int32`. When `cmd` is 1 or 2 (resource initialization), this return value represents the socket connection identifier, which is used for subsequent model obfuscation calculations and resource release. When `cmd` is 3 (resource release), the API is used to disconnect the socket connection with the obfuscation engine CA, and this return value is no longer used as the socket connection identifier.

## Example

```python
import torch
import torch_npu


def initialize_example(model_obf_seed_id, data_obf_seed_id):
    # Two registered obfuscation factor IDs passed in by the caller.
    torch.npu.set_device(0)
    return torch_npu.npu.obfuscation_initialize(
        3584, 0, 1, data_type=torch.float16,
        model_obf_seed_id=model_obf_seed_id, data_obf_seed_id=data_obf_seed_id,
        thread_num=4, obf_coefficient=1.0,
    )
```
