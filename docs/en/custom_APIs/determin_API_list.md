# Supported Deterministic Computing APIs

This document describes the methods to enable deterministic computation under the PyTorch framework and provides a list of APIs that can enable deterministic computation. Setting the deterministic computation switch eliminates randomness in operator computation. This is suitable for users who train with the PyTorch framework and require deterministic output.

## Overview

During training with the PyTorch framework, some operators may produce non-deterministic results during computation. If deterministic output is required, enable deterministic computation. When deterministic computation is enabled, performing the same operation with the same input on the same hardware and software produces the same output every time.

> [!NOTE]
>
> - The configuration method for deterministic computation must run in the same main process as the target network or operator to be fixed. In some model scripts, `main()` and the training network do not run in the same process.
> - Currently, the deterministic state can be configured only once within the same thread. If it is configured multiple times, only the first effective configuration takes effect, and subsequent configurations do not take effect.<br>
>    Effective setting: After deterministic computation is enabled, the setting takes effect only when an operator task is actually dispatched and executed. If the switch is enabled without dispatching any operator task, only the deterministic variable is turned on; the setting has not yet been applied to any operator. This is because the framework cannot determine which operators require deterministic computation until they are executed.<br>
>    Solution:
>      1. Repeatedly configuring deterministic computation within a single thread is not recommended.
>      2. This issue exists regardless of whether binary mode is enabled or disabled, and it will be resolved in a future release.

## Usage

For details about the usage and effects of deterministic computation, see the official documentation for [torch.use_deterministic_algorithms](https://pytorch.org/docs/stable/generated/torch.use_deterministic_algorithms.html#torch.use_deterministic_algorithms). This section describes only how to enable deterministic computation.

> [!CAUTION]
> Enabling the deterministic computation switch may lead to a decrease in performance.

1. Enable deterministic computation:

    ```python
    torch.use_deterministic_algorithms(True)
    ```

2. Verify whether the configuration is successful.

    ```python
    print(torch.are_deterministic_algorithms_enabled())
    ```

    Output `True` indicates that deterministic computation is enabled, and output `False` indicates that it is not enabled.

<!-- npu="950,A3,910b" id3 -->
## API Lists

<!-- npu="A3,910b" id1 -->
For Atlas A2 products or Atlas A3 products, the APIs listed in [Table 1](#api-list-for-enabling-deterministic-computation-1) may produce non-deterministic results during computation. Enabling deterministic computation ensures that the computation results are deterministic.

**Table 1** API list<a id="api-list-for-enabling-deterministic-computation-1"></a>

| API |
|-----|
| torch_npu.npu_convolution_transpose |
| torch_npu.npu_linear |
| torch_npu.npu_deformable_conv2d |
<!-- end id1 -->

<!-- npu="950" id2 -->
For Ascend 950DT, the APIs listed in [Table 2](#api-list-for-enabling-deterministic-computation-2) may produce non-deterministic results during computation. Enabling deterministic computation ensures that the computation results are deterministic.

**Table 2** API list<a id="api-list-for-enabling-deterministic-computation-2"></a>

| API |
|-----|
| torch_npu.npu_scatter_nd_update |
| torch_npu.npu_scatter_nd_update_ |
| torch_npu.scatter_update|
| torch_npu.scatter_update_ |
| torch_npu.npu_fusion_attention_grad |
<!-- end id2 -->

<!-- end id3 -->
