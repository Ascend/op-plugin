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

For the detailed deployment process of PMCC features, see the corresponding deployment guide manual.

## Prototype

```python
torch_npu.npu.obfuscation_initialize(hidden_size, tp_rank, cmd, *, data_type=None, model_obf_seed_id=0, data_obf_seed_id=0, thread_num=4, obf_coefficient=1.0) -> Tensor
```

## Parameters

- **`hidden_size`** (`int`): Required. Dimension of the hidden layer. The data type is `int32`, with an input range of 1-10000.
- **`tp_rank`** (`int`): Required. Tensor parallelism TP rank. The data type is `int32`, with an input range of 0-1024.
- **`cmd`** (`int`): Required. Resource initialization command number. The data type is `int32`. 1 indicates normal mode initialization, and 2 indicates high-precision mode initialization.
- **`data_type`** (`torch.dtype`): Keyword argument. Specifies the data type of the tensor. During initialization, explicitly pass one of the types listed below.
    <!-- npu="310p" id3 -->
    * Atlas inference products: The data type can be `torch.float16`, `torch.float32`, or `torch.int8`.
    <!-- end id3 -->
    <!-- npu="910b" id4 -->
    * Atlas A2 products: The data type can be `torch.float16`, `torch.float32`, `torch.bfloat16`, or `torch.int8`.
    <!-- end id4 -->
- **`model_obf_seed_id`** (`int`): Optional. Model obfuscation factor ID, used by `TA` to query the model obfuscation factor from `TEE KMC`. The data type is `int32`. During initialization, enter a registered valid obfuscation factor ID.
- **`data_obf_seed_id`** (`int`): Optional. Data obfuscation factor ID, used by `TA` to query the data obfuscation factor from `TEE KMC`. The data type is `int32`. During initialization, enter a registered valid obfuscation factor ID.
- **`thread_num`** (`int`): Optional. Number of threads used by `CA`/`TA` for obfuscation processing. The data type is `int32`. Valid values are `1`, `2`, `3`, `4`, `5`, and `6`. The default value is `4`.
- **`obf_coefficient`** (`float`): Optional. Obfuscation coefficient, specifying the proportion of input data to obfuscate. During initialization, the value range is `(0.0, 1.0]`. The default value is `1.0`, which means all input data is obfuscated.

## Return Values

`Tensor`

Returns a 1D tensor with shape `(1,)` and data type `torch.int32`, representing the socket connection identifier used for subsequent model obfuscation calculations. When releasing resources, pass this return value to [torch_npu.npu.obfuscation_finalize]((beta)torch_npu-npu-obfuscation_finalize.md).

## Example

```python
import torch
import torch_npu


def initialize_example(model_obf_seed_id, data_obf_seed_id):
    # Two registered obfuscation factor IDs passed in by the caller.
    torch.npu.set_device(0)
    hidden_size = 3584
    tp_rank = 0
    cmd = 1  # Initializes normal mode.
    return torch_npu.npu.obfuscation_initialize(
        hidden_size, tp_rank, cmd, data_type=torch.float16,
        model_obf_seed_id=model_obf_seed_id, data_obf_seed_id=data_obf_seed_id,
        thread_num=4, obf_coefficient=1.0,
    )
```
