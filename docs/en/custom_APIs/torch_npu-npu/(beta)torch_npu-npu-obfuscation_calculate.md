
# (beta) torch_npu.npu.obfuscation_calculate

## Supported Products

<!-- npu="910b" id1 -->
- <term>Atlas A2 products</term>: Supported
<!-- end id1 -->
<!-- npu="310p" id2 -->
- Atlas inference products: supported
<!-- end id2 -->

## Function

Sends the tensor `x` and configuration parameters (such as `param`) to the Privacy and Model Confidential Computing (PMCC) obfuscation engine. The engine's CA (Client Application in a regular OS) module calls the TA (Trusted Application in the TEE OS) module to perform tensor obfuscation processing and finally returns the obfuscation result.
This API is for PMCC business, and both of the following results meet expectations:

* If the PMCC feature is deployed, this API returns a response result.
* When the PMCC feature is not deployed, executing the test case will return error code 507018.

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
torch_npu.npu.obfuscation_calculate(fd, x, param, obf_coefficient) -> Tensor
```

## Parameters

- **`fd`** (`Tensor`): Required. Must take the connector returned by the [obfuscation_initialize]((beta)torch_npu-npu-obfuscation_initialize.md) API (1D, shape (1), data type `torch.int32` `Tensor`). It is only available after resource initialization is complete. After executing resource release (cmd=3), this connector becomes invalid and cannot be used further.
- **x** (`Tensor`): Required. The `Tensor` input to be obfuscated. There are no restrictions on the dimensions of the `Tensor`. Its shape is (*, ..., hiddenSize), meaning the size of the last dimension is the `hidden_size` parameter of [obfuscation_initialize]((beta)torch_npu-npu-obfuscation_initialize.md) ND data layouts are supported.
    <!-- npu="310p" id3 -->
    * Atlas inference products: The data type can be `torch.float16`, `torch.float32`, or `torch.int8`.
    <!-- end id3 -->
    <!-- npu="910b" id4 -->
    * Atlas A2 products: The data type can be `torch.float16`, `torch.float32`, `torch.bfloat16`, or `torch.int8`.
    <!-- end id4 -->
- **`param`** (`Tensor`): Required. Dimension of the last axis of tensor `x`. Pass a 1D tensor with shape `(1,)` and data type `torch.int32`. Its value must equal the size of the last dimension of `x`, and its device must be the same as that of `x`.
- **`obf_coefficient`** (`float`): Optional. Obfuscation coefficient, supports input range (0.0, 1.0], default value 1.0.

## Return Values

`Tensor`

Represents the calculation result of `obfuscation_calculate`, with output data type and shape the same as `x`.

## Example

```python
import torch
import torch_npu


def calculate_example(model_obf_seed_id, data_obf_seed_id):
    # In an environment where PMCC is deployed, pass the registered model and data obfuscation factor IDs.
    device = "npu:0"
    torch.npu.set_device(device)
    hidden_size = 3584
    num_tokens = 1024
    tp_rank = 0
    cmd = 1  # Initializes floating-point inference mode.
    data_type = torch.bfloat16
    obf_coefficient = 1.0
    hidden_states = torch.randn(num_tokens, hidden_size, dtype=data_type, device=device)
    # param provides the hidden dimension used by subsequent obfuscation computation.
    param = torch.tensor([hidden_size], dtype=torch.int32, device=device)
    fd = torch_npu.npu.obfuscation_initialize(
        hidden_size, tp_rank, cmd, data_type=data_type,
        model_obf_seed_id=model_obf_seed_id, data_obf_seed_id=data_obf_seed_id,
        thread_num=4, obf_coefficient=obf_coefficient,
    )
    try:
        # Return an obfuscated result with the same shape and data type as hidden_states.
        return torch_npu.npu.obfuscation_calculate(
            fd, hidden_states, param, obf_coefficient=obf_coefficient,
        )
    finally:
        torch_npu.npu.obfuscation_finalize(fd)
```
