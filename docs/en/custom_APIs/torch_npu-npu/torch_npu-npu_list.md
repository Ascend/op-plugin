# torch_npu.npu APIs

This document lists the APIs of each submodule of torch_npu.npu (including random number and memory management APIs) and their functional descriptions. The npu module supports both torch.npu and torch_npu.npu calling methods, with identical functionality.

**Table 1** torch_npu.npu APIs

| API Name | Description |
| --- | --- |
| [(beta) torch_npu.npu.get_npu_overflow_flag]((beta)torch_npu-npu-get_npu_overflow_flag.md) | Detects whether there is a numerical overflow during NPU computation. |
| [(beta) torch_npu.npu.clear_npu_overflow_flag]((beta)torch_npu-npu-clear_npu_overflow_flag.md) | Clear the NPU overflow detection. |
| [torch_npu.npu.enable_deterministic_with_backward](torch_npu-npu-enable_deterministic_with_backward.md) | Enable the "deterministic" feature. |
| [torch_npu.npu.disable_deterministic_with_backward](torch_npu-npu-disable_deterministic_with_backward.md) | Disable the 'deterministic' feature. |
| [torch_npu.npu.matmul.allow_hf32](torch_npu-npu-matmul-allow_hf32.md) | matmul-type operators enable support for the hf32 type. |
| [torch_npu.npu.conv.allow_hf32](torch_npu-npu-conv-allow_hf32.md) | Enables the conv class operator to support the hf32 type. |
| [torch_npu.npu.matmul.cube_math_type](torch_npu-npu-matmul-cubeMathType.md) | Set or query the Cube computation type of matmul class operators. |
| [(beta) torch_npu.npu.set_option]((beta)torch_npu-npu-set_option.md) | For detailed usage, see the "<a href="https://gitcode.com/Ascend/docs/blob/master/FrameworkPTAdapter/26.0.0/en/pytorch_model_migration_fine_tuning/config_op_comp_opts.md">Setting Operator Compilation Options</a>" chapter in the *PyTorch Model Migration and Fine-Tuning Guide*. |
| [(beta) torch_npu.npu.config.allow_internal_format]((beta)torch_npu-npu-config-allow_internal_format.md) | Controls whether to use private format. Setting it to `True` allows the use of private format, while setting it to `False` disallows the allocation of any tensors in private format, preventing the circulation of private formats in the adaptation layer. |
| [(beta) torch_npu.npu.stress_detect]((beta)torch_npu-npu-stress_detect.md) | Provides an online accuracy detection API for model invocation. |
| [(beta) torch_npu.npu.stop_device]((beta)torch_npu-npu-stop_device.md) | Stops computation on the corresponding device, clears computations that have not been executed, and subsequent computations on this device will result in errors. |
| [(beta) torch_npu.npu.restart_device]((beta)torch_npu-npu-restart_device.md) | Restore the state on the corresponding device, after which computations can continue on this device. |
| [(beta) torch_npu.npu.check_uce_in_memory]((beta)torch_npu-npu-check_uce_in_memory.md) | Provides a fault memory address type detection API for MindCluster to make decisions on fault recovery strategies. |
| [torch_npu.npu.SyncLaunchStream](torch_npu-npu-SyncLaunchStream.md) | Create a synchronized NPUStream, tasks dispatched on this stream will no longer use the taskqueue for asynchronous dispatch. |
| [(beta) torch_npu.npu.utils.is_support_inf_nan]((beta)torch_npu-npu-utils-is_support_inf_nan.md) | Determines the overflow detection mode currently in use. |
| [(beta) torch_npu.npu.utils.npu_check_overflow]((beta)torch_npu-npu-utils-npu_check_overflow.md) | Detects whether the gradient has overflowed. |
| [(beta) torch_npu.npu.Event().recorded_time()](torch_npu-npu-Event()-recorded_time-().md) | Get the time when the NPU Event object was recorded on the device. |
| [(beta) torch_npu.npu.set_dump]((beta)torch_npu-npu-set_dump.md) | Pass in a configuration file to configure dump parameters. |
| [(beta) torch_npu.npu.init_dump]((beta)torch_npu-npu-init_dump.md) | Initializes the dump configuration, and is the starting API of the dump process. |
| [(beta) torch_npu.npu.finalize_dump]((beta)torch_npu-npu-finalize_dump.md) | Ends model data dump, turns off the dump switch, and stops collection. |
| [(beta) torch_npu.npu.set_compile_mode]((beta)torch_npu-npu-set_compile_mode.md) | Set whether to enable JIT compilation. |
| [(beta) torch_npu.npu.is_jit_compile_false]((beta)torch_npu-npu-is_jit_compile_false.md) | Checks whether the JIT compilation mode is disabled. If it is disabled, returns True; otherwise, returns False. |
| [(beta) torch_npu.npu.set_mm_bmm_format_nd]((beta)torch_npu-npu-set_mm_bmm_format_nd.md) | Set whether the mm and bmm operators in linear modules use ND data layout. |
| [(beta) torch_npu.npu.get_mm_bmm_format_nd]((beta)torch_npu-npu-get_mm_bmm_format_nd.md) | Check whether the mm and bmm operators in the linear module have enabled ND data layout. If ND is enabled, return True; otherwise, return False. |
| [torch_npu.npu.ExternalEvent](torch_npu-npu-ExternalEvent.md) | ExternalEvent is a wrapper for the AscendCL Event. |
| [torch_npu.npu.ExternalEvent().record()](torch_npu-npu-ExternalEvent().record().md) | Record an Event on the specified Stream. |
| [torch_npu.npu.ExternalEvent().reset()](torch_npu-npu-ExternalEvent().reset().md) | Reset an Event, used in Event reuse scenarios, for resetting the flag set due to the completion of a record task. |
| [torch_npu.npu.ExternalEvent().wait()](torch_npu-npu-ExternalEvent().wait().md) | Blocks the execution of the specified Stream until the specified Event is completed, only supports the scenario where a single Stream waits for a single Event. |
| [torch_npu.npu.graph_task_group_begin](torch_npu-npu-graph_task_group_begin.md) | In the NPUGraph scenario, used to mark the starting position of a task group. |
| [torch_npu.npu.graph_task_group_end](torch_npu-npu-graph_task_group_end.md) | In the NPUGraph scenario, used to mark the end position of a task group. |
| [torch_npu.npu.graph_task_update_begin](torch_npu-npu-graph_task_update_begin.md) | In the NPUGraph scenario, used to mark the start of the task to be updated. |
| [torch_npu.npu.graph_task_update_end](torch_npu-npu-graph_task_update_end.md) | Marks the end of tasks to be updated in NPUGraph scenarios. |
| [(beta) torch_npu.npu.obfuscation_initialize]((beta)torch_npu-npu-obfuscation_initialize.md) | Initializes the resources of the Privacy and Model Confidential Computing (PMCC) model obfuscation engine, that is, to establish a socket connection with the PMCC obfuscation engine CA (Client Application in a regular OS), initialize the CA and TA (Trusted Application in the TEE OS), and return the socket descriptor. |
| [(beta) torch_npu.npu.obfuscation_finalize]((beta)torch_npu-npu-obfuscation_finalize.md) | Releases the resources of the Privacy and Model Confidential Computing (PMCC) model obfuscation engine, that is, to disconnect the socket connection with the PMCC obfuscation engine CA (Client Application in a regular OS). |
| [(beta) torch_npu.npu.obfuscation_calculate]((beta)torch_npu-npu-obfuscation_calculate.md) | Sends tensor `x` and configuration parameters such as `param` to the Privacy and Model Confidential Computing (PMCC) obfuscation engine. |
| [(beta) torch_npu.npu.aclnn.version]((beta)torch_npu-npu-aclnn-version.md) | Reserved aclnn operator version query API. It currently returns None. |
| [torch_npu.npu.aclnn.allow_hf32](torch_npu-npu-aclnn-allow_hf32.md) | Set or query whether Conv operators support hf32. |
| [torch_npu.npu.set_op_timeout_ms](torch_npu-npu-set_op_timeout_ms.md) | Sets the execution timeout for operators on the NPU in milliseconds (ms). |
| [torch_npu.npu.set_deterministic_level](torch_npu-npu-set_deterministic_level.md) | Controls the deterministic computation level on the CANN side by reconfiguring the CANN parameters. Detailed parameter descriptions can be found at: aclSysParamOpt. |
| [torch_npu.npu.use_compatible_impl](torch_npu-npu-use_compatible_impl.md) | Controls whether the implementation of the operator API is fully aligned with the PyTorch community. |
| [torch_npu.npu.are_compatible_impl_enabled](torch_npu-npu-are_compatible_impl_enabled.md) | Checks the configuration of `torch_npu.npu.use_compatible_impl` and whether the operator API implementation is fully aligned with the community. |
| [(beta) torch_npu.npu.set_task_queue_enable]((beta)torch_npu-npu-set_task_queue_enable.md) | Dynamically sets the TaskQueue optimization level at runtime without restarting the process. |
| [(beta) torch_npu.npu.get_task_queue_enable]((beta)torch_npu-npu-get_task_queue_enable.md) | This API returns the currently effective TaskQueue optimization level. |

**Table 2** AMP API

| API Name | Description |
| --- | --- |
| [(beta) torch_npu.npu.get_amp_supported_dtype]((beta)torch_npu-npu-get_amp_supported_dtype.md) | Get the data types supported by the NPU device; the device may support more than one data type. |
| [(beta) torch_npu.npu.is_autocast_enabled]((beta)torch_npu-npu-is_autocast_enabled.md) | Check whether autocast is enabled. |
| [(beta) torch_npu.npu.set_autocast_enabled]((beta)torch_npu-npu-set_autocast_enabled.md) | Enable or disable AMP on the device. |
| [(beta) torch_npu.npu.get_autocast_dtype]((beta)torch_npu-npu-get_autocast_dtype.md) | Returns the target data type used by NPU automatic mixed precision (AMP). The default is `torch.float16`. It can be changed through torch_npu.npu.set_autocast_dtype. |
| [(beta) torch_npu.npu.set_autocast_dtype]((beta)torch_npu-npu-set_autocast_dtype.md) | Set the data type supported by the device in AMP scenarios. |

**Table 3** Random number generator APIs

<a name="table7835196103611"></a>
<table><thead align="left"><tr id="en-us_topic_0000001788617484_row835974815375"><th class="cellrowborder" valign="top" width="38.76%" id="mcps1.2.3.1.1"><p id="en-us_topic_0000001788617484_p435984813370"><a name="en-us_topic_0000001788617484_p435984813370"></a><a name="en-us_topic_0000001788617484_p435984813370"></a>API</p>
</th>
<th class="cellrowborder" valign="top" width="61.24000000000001%" id="mcps1.2.3.1.2"><p id="en-us_topic_0000001788617484_p113431258183712"><a name="en-us_topic_0000001788617484_p113431258183712"></a><a name="en-us_topic_0000001788617484_p113431258183712"></a>Description</p>
</th>
</tr>
</thead>
<tbody><tr id="en-us_topic_0000001788617484_row1616454104711"><td class="cellrowborder" valign="top" width="38.76%" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001788617484_p16616105411477"><a name="en-us_topic_0000001788617484_p16616105411477"></a><a name="en-us_topic_0000001788617484_p16616105411477"></a>(<span id="en-us_topic_0000001788617484_ph168289415199"><a name="en-us_topic_0000001788617484_ph168289415199"></a><a name="en-us_topic_0000001788617484_ph168289415199"></a>beta</span>) torch_npu.npu.get_rng_state</p>
</td>
<td class="cellrowborder" rowspan="9" valign="top" width="61.24000000000001%" headers="mcps1.2.3.1.2 "><p id="en-us_topic_0000001788617484_p45278137545"><a name="en-us_topic_0000001788617484_p45278137545"></a><a name="en-us_topic_0000001788617484_p45278137545"></a>TorchNPU provides some APIs related to random numbers, for details refer to <a href="https://gitcode.com/Ascend/pytorch/blob/master/docs/en/api/native_api/pytorch_2-14-0/torch-cuda.md">torch.cuda</a>.</p>
</td>
</tr>
<tr id="en-us_topic_0000001788617484_row1661655484720"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001788617484_p116160540479"><a name="en-us_topic_0000001788617484_p116160540479"></a><a name="en-us_topic_0000001788617484_p116160540479"></a>(<span id="en-us_topic_0000001788617484_ph81516268336"><a name="en-us_topic_0000001788617484_ph81516268336"></a><a name="en-us_topic_0000001788617484_ph81516268336"></a>beta</span>) torch_npu.npu.set_rng_state</p>
</td>
</tr>
<tr id="en-us_topic_0000001788617484_row126167543473"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001788617484_p11616195434714"><a name="en-us_topic_0000001788617484_p11616195434714"></a><a name="en-us_topic_0000001788617484_p11616195434714"></a>(<span id="en-us_topic_0000001788617484_ph4272112818331"><a name="en-us_topic_0000001788617484_ph4272112818331"></a><a name="en-us_topic_0000001788617484_ph4272112818331"></a>beta</span>) torch_npu.npu.get_rng_state_all</p>
</td>
</tr>
<tr id="en-us_topic_0000001788617484_row10616185434716"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001788617484_p261675474716"><a name="en-us_topic_0000001788617484_p261675474716"></a><a name="en-us_topic_0000001788617484_p261675474716"></a>(<span id="en-us_topic_0000001788617484_ph166121030133313"><a name="en-us_topic_0000001788617484_ph166121030133313"></a><a name="en-us_topic_0000001788617484_ph166121030133313"></a>beta</span>) torch_npu.npu.set_rng_state_all</p>
</td>
</tr>
<tr id="en-us_topic_0000001788617484_row3616135494714"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001788617484_p19616105410475"><a name="en-us_topic_0000001788617484_p19616105410475"></a><a name="en-us_topic_0000001788617484_p19616105410475"></a>(<span id="en-us_topic_0000001788617484_ph10518103217339"><a name="en-us_topic_0000001788617484_ph10518103217339"></a><a name="en-us_topic_0000001788617484_ph10518103217339"></a>beta</span>) torch_npu.npu.manual_seed</p>
</td>
</tr>
<tr id="en-us_topic_0000001788617484_row15616155411472"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001788617484_p13616254184720"><a name="en-us_topic_0000001788617484_p13616254184720"></a><a name="en-us_topic_0000001788617484_p13616254184720"></a>(<span id="en-us_topic_0000001788617484_ph151451035113319"><a name="en-us_topic_0000001788617484_ph151451035113319"></a><a name="en-us_topic_0000001788617484_ph151451035113319"></a>beta</span>) torch_npu.npu.manual_seed_all</p>
</td>
</tr>
<tr id="en-us_topic_0000001788617484_row12616854134712"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001788617484_p461635474710"><a name="en-us_topic_0000001788617484_p461635474710"></a><a name="en-us_topic_0000001788617484_p461635474710"></a>(<span id="en-us_topic_0000001788617484_ph1734073763311"><a name="en-us_topic_0000001788617484_ph1734073763311"></a><a name="en-us_topic_0000001788617484_ph1734073763311"></a>beta</span>) torch_npu.npu.seed</p>
</td>
</tr>
<tr id="en-us_topic_0000001788617484_row18616135418478"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001788617484_p166169540471"><a name="en-us_topic_0000001788617484_p166169540471"></a><a name="en-us_topic_0000001788617484_p166169540471"></a>(<span id="en-us_topic_0000001788617484_ph19137173903319"><a name="en-us_topic_0000001788617484_ph19137173903319"></a><a name="en-us_topic_0000001788617484_ph19137173903319"></a>beta</span>) torch_npu.npu.seed_all</p>
</td>
</tr>
<tr id="en-us_topic_0000001788617484_row661675419475"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001788617484_p96165545476"><a name="en-us_topic_0000001788617484_p96165545476"></a><a name="en-us_topic_0000001788617484_p96165545476"></a>(<span id="en-us_topic_0000001788617484_ph1394313404331"><a name="en-us_topic_0000001788617484_ph1394313404331"></a><a name="en-us_topic_0000001788617484_ph1394313404331"></a>beta</span>) torch_npu.npu.initial_seed</p>
</td>
</tr>
</tbody>
</table>

**Table 4** NPU device APIs

<a name="table14367204362414"></a>
<table><thead align="left"><tr id="en-us_topic_0000001835217389_row1888615477417"><th class="cellrowborder" valign="top" width="54.559999999999995%" id="mcps1.2.3.1.1"><p id="en-us_topic_0000001835217389_p188634764114"><a name="en-us_topic_0000001835217389_p188634764114"></a><a name="en-us_topic_0000001835217389_p188634764114"></a>API</p>
</th>
<th class="cellrowborder" valign="top" width="45.440000000000005%" id="mcps1.2.3.1.2"><p id="en-us_topic_0000001835217389_p188862474415"><a name="en-us_topic_0000001835217389_p188862474415"></a><a name="en-us_topic_0000001835217389_p188862474415"></a>Description</p>
</th>
</tr>
</thead>
<tbody><tr id="en-us_topic_0000001835217389_row939163412547"><td class="cellrowborder" valign="top" width="54.559999999999995%" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001835217389_p13919348541"><a name="en-us_topic_0000001835217389_p13919348541"></a><a name="en-us_topic_0000001835217389_p13919348541"></a>(<span id="en-us_topic_0000001835217389_ph168289415199"><a name="en-us_topic_0000001835217389_ph168289415199"></a><a name="en-us_topic_0000001835217389_ph168289415199"></a>beta</span>) torch_npu.npu.is_initialized</p>
</td>
<td class="cellrowborder" rowspan="11" valign="top" width="45.440000000000005%" headers="mcps1.2.3.1.2 "><p id="en-us_topic_0000001835217389_p20972816174218"><a name="en-us_topic_0000001835217389_p20972816174218"></a><a name="en-us_topic_0000001835217389_p20972816174218"></a>TorchNPU provides some device-related APIs, which can be specifically referred to <a href="https://gitcode.com/Ascend/pytorch/blob/master/docs/en/api/native_api/pytorch_2-14-0/torch-cuda.md">torch.cuda</a>.</p>
</td>
</tr>
<tr id="en-us_topic_0000001835217389_row13391173465410"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001835217389_p173915341547"><a name="en-us_topic_0000001835217389_p173915341547"></a><a name="en-us_topic_0000001835217389_p173915341547"></a>(<span id="en-us_topic_0000001835217389_ph1943317523417"><a name="en-us_topic_0000001835217389_ph1943317523417"></a><a name="en-us_topic_0000001835217389_ph1943317523417"></a>beta</span>) torch_npu.npu.init</p>
</td>
</tr>
<tr id="en-us_topic_0000001835217389_row17391173465415"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001835217389_p0391173495420"><a name="en-us_topic_0000001835217389_p0391173495420"></a><a name="en-us_topic_0000001835217389_p0391173495420"></a>(<span id="en-us_topic_0000001835217389_ph351513733413"><a name="en-us_topic_0000001835217389_ph351513733413"></a><a name="en-us_topic_0000001835217389_ph351513733413"></a>beta</span>) torch_npu.npu.get_device_name</p>
</td>
</tr>
<tr id="en-us_topic_0000001835217389_row939118343543"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001835217389_p15391534165418"><a name="en-us_topic_0000001835217389_p15391534165418"></a><a name="en-us_topic_0000001835217389_p15391534165418"></a>(<span id="en-us_topic_0000001835217389_ph718317101345"><a name="en-us_topic_0000001835217389_ph718317101345"></a><a name="en-us_topic_0000001835217389_ph718317101345"></a>beta</span>) torch_npu.npu.can_device_access_peer</p>
</td>
</tr>
<tr id="en-us_topic_0000001835217389_row539173445416"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001835217389_p23911634165410"><a name="en-us_topic_0000001835217389_p23911634165410"></a><a name="en-us_topic_0000001835217389_p23911634165410"></a>(<span id="en-us_topic_0000001835217389_ph9238212103412"><a name="en-us_topic_0000001835217389_ph9238212103412"></a><a name="en-us_topic_0000001835217389_ph9238212103412"></a>beta</span>) torch_npu.npu.get_device_properties</p>
</td>
</tr>
<tr id="en-us_topic_0000001835217389_row1139193417545"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001835217389_p133913348548"><a name="en-us_topic_0000001835217389_p133913348548"></a><a name="en-us_topic_0000001835217389_p133913348548"></a>(<span id="en-us_topic_0000001835217389_ph310411493415"><a name="en-us_topic_0000001835217389_ph310411493415"></a><a name="en-us_topic_0000001835217389_ph310411493415"></a>beta</span>) torch_npu.npu.device_of</p>
</td>
</tr>
<tr id="en-us_topic_0000001835217389_row19391103416545"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001835217389_p20391153411547"><a name="en-us_topic_0000001835217389_p20391153411547"></a><a name="en-us_topic_0000001835217389_p20391153411547"></a>(<span id="en-us_topic_0000001835217389_ph171181816173418"><a name="en-us_topic_0000001835217389_ph171181816173418"></a><a name="en-us_topic_0000001835217389_ph171181816173418"></a>beta</span>) torch_npu.npu.current_blas_handle</p>
</td>
</tr>
<tr id="en-us_topic_0000001835217389_row1739173414545"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001835217389_p239173495417"><a name="en-us_topic_0000001835217389_p239173495417"></a><a name="en-us_topic_0000001835217389_p239173495417"></a>(<span id="en-us_topic_0000001835217389_ph1024311813418"><a name="en-us_topic_0000001835217389_ph1024311813418"></a><a name="en-us_topic_0000001835217389_ph1024311813418"></a>beta</span>) torch_npu.npu.set_stream</p>
</td>
</tr>
<tr id="en-us_topic_0000001835217389_row13391163465411"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001835217389_p33911343541"><a name="en-us_topic_0000001835217389_p33911343541"></a><a name="en-us_topic_0000001835217389_p33911343541"></a>(<span id="en-us_topic_0000001835217389_ph43843205344"><a name="en-us_topic_0000001835217389_ph43843205344"></a><a name="en-us_topic_0000001835217389_ph43843205344"></a>beta</span>) torch_npu.npu.set_sync_debug_mode</p>
</td>
</tr>
<tr id="en-us_topic_0000001835217389_row73912034125411"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001835217389_p173918344543"><a name="en-us_topic_0000001835217389_p173918344543"></a><a name="en-us_topic_0000001835217389_p173918344543"></a>(<span id="en-us_topic_0000001835217389_ph15373102263415"><a name="en-us_topic_0000001835217389_ph15373102263415"></a><a name="en-us_topic_0000001835217389_ph15373102263415"></a>beta</span>) torch_npu.npu.get_sync_debug_mode</p>
</td>
</tr>
<tr id="en-us_topic_0000001835217389_row19886154310548"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001835217389_p1688617434546"><a name="en-us_topic_0000001835217389_p1688617434546"></a><a name="en-us_topic_0000001835217389_p1688617434546"></a>(<span id="en-us_topic_0000001835217389_ph94981924173410"><a name="en-us_topic_0000001835217389_ph94981924173410"></a><a name="en-us_topic_0000001835217389_ph94981924173410"></a>beta</span>) torch_npu.npu.utilization</p>
</td>
</tr>
<tr id="en-us_topic_0000001835217389_row16363129161417"><td class="cellrowborder" valign="top" width="54.559999999999995%" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001835217389_p83919341546"><a name="en-us_topic_0000001835217389_p83919341546"></a><a name="en-us_topic_0000001835217389_p83919341546"></a>(<span id="en-us_topic_0000001835217389_ph871092653413"><a name="en-us_topic_0000001835217389_ph871092653413"></a><a name="en-us_topic_0000001835217389_ph871092653413"></a>beta</span>) torch_npu.npu.get_device_capability</p>
</td>
<td class="cellrowborder" valign="top" width="45.440000000000005%" headers="mcps1.2.3.1.2 "><p id="en-us_topic_0000001835217389_p1036412951413"><a name="en-us_topic_0000001835217389_p1036412951413"></a><a name="en-us_topic_0000001835217389_p1036412951413"></a>Reserved API, not supported currently. The API returns <code>None</code> by default.</p>
</td>
</tr>
</tbody>
</table>

**Table 5** Memory management APIs

<a name="table1766013612371"></a>
<table><thead align="left"><tr id="en-us_topic_0000001863035964_row1357083844218"><th class="cellrowborder" valign="top" width="63.61%" id="mcps1.2.3.1.1"><p id="en-us_topic_0000001863035964_p1757053818424"><a name="en-us_topic_0000001863035964_p1757053818424"></a><a name="en-us_topic_0000001863035964_p1757053818424"></a>API</p>
</th>
<th class="cellrowborder" valign="top" width="36.39%" id="mcps1.2.3.1.2"><p id="en-us_topic_0000001863035964_p2057018381424"><a name="en-us_topic_0000001863035964_p2057018381424"></a><a name="en-us_topic_0000001863035964_p2057018381424"></a>Description</p>
</th>
</tr>
</thead>
<tbody><tr id="en-us_topic_0000001863035964_row12860101605513"><td class="cellrowborder" valign="top" width="63.61%" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001863035964_p486019163553"><a name="en-us_topic_0000001863035964_p486019163553"></a><a name="en-us_topic_0000001863035964_p486019163553"></a>(<span id="en-us_topic_0000001863035964_ph168289415199"><a name="en-us_topic_0000001863035964_ph168289415199"></a><a name="en-us_topic_0000001863035964_ph168289415199"></a>beta</span>) torch_npu.npu.caching_allocator_alloc</p>
</td>
<td class="cellrowborder" rowspan="18" valign="top" width="36.39%" headers="mcps1.2.3.1.2 "><p id="en-us_topic_0000001863035964_p6146131084320"><a name="en-us_topic_0000001863035964_p6146131084320"></a><a name="en-us_topic_0000001863035964_p6146131084320"></a>TorchNPU provides some APIs related to memory management. For details, see <a href="https://gitcode.com/Ascend/pytorch/blob/master/docs/en/api/native_api/pytorch_2-14-0/torch-cuda.md">torch.cuda</a>.</p>
</td>
</tr>
<tr id="en-us_topic_0000001863035964_row0860131635519"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001863035964_p19860111610554"><a name="en-us_topic_0000001863035964_p19860111610554"></a><a name="en-us_topic_0000001863035964_p19860111610554"></a>(<span id="en-us_topic_0000001863035964_ph1545853943420"><a name="en-us_topic_0000001863035964_ph1545853943420"></a><a name="en-us_topic_0000001863035964_ph1545853943420"></a>beta</span>) torch_npu.npu.caching_allocator_delete</p>
</td>
</tr>
<tr id="en-us_topic_0000001863035964_row1486071645519"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001863035964_p1886031615519"><a name="en-us_topic_0000001863035964_p1886031615519"></a><a name="en-us_topic_0000001863035964_p1886031615519"></a>(<span id="en-us_topic_0000001863035964_ph62311441113420"><a name="en-us_topic_0000001863035964_ph62311441113420"></a><a name="en-us_topic_0000001863035964_ph62311441113420"></a>beta</span>) torch_npu.npu.set_per_process_memory_fraction</p>
</td>
</tr>
<tr id="en-us_topic_0000001863035964_row12860161610554"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001863035964_p4860151635519"><a name="en-us_topic_0000001863035964_p4860151635519"></a><a name="en-us_topic_0000001863035964_p4860151635519"></a>(<span id="en-us_topic_0000001863035964_ph78914314341"><a name="en-us_topic_0000001863035964_ph78914314341"></a><a name="en-us_topic_0000001863035964_ph78914314341"></a>beta</span>) torch_npu.npu.empty_cache</p>
</td>
</tr>
<tr id="en-us_topic_0000001863035964_row38601116185513"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001863035964_p9860516115513"><a name="en-us_topic_0000001863035964_p9860516115513"></a><a name="en-us_topic_0000001863035964_p9860516115513"></a>(<span id="en-us_topic_0000001863035964_ph11300154553410"><a name="en-us_topic_0000001863035964_ph11300154553410"></a><a name="en-us_topic_0000001863035964_ph11300154553410"></a>beta</span>) torch_npu.npu.memory_stats</p>
</td>
</tr>
<tr id="en-us_topic_0000001863035964_row1186031665513"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001863035964_p10860316205512"><a name="en-us_topic_0000001863035964_p10860316205512"></a><a name="en-us_topic_0000001863035964_p10860316205512"></a>(<span id="en-us_topic_0000001863035964_ph111981047103411"><a name="en-us_topic_0000001863035964_ph111981047103411"></a><a name="en-us_topic_0000001863035964_ph111981047103411"></a>beta</span>) torch_npu.npu.memory_stats_as_nested_dict</p>
</td>
</tr>
<tr id="en-us_topic_0000001863035964_row16860116135518"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001863035964_p88601416155512"><a name="en-us_topic_0000001863035964_p88601416155512"></a><a name="en-us_topic_0000001863035964_p88601416155512"></a>(<span id="en-us_topic_0000001863035964_ph12169174953412"><a name="en-us_topic_0000001863035964_ph12169174953412"></a><a name="en-us_topic_0000001863035964_ph12169174953412"></a>beta</span>) torch_npu.npu.reset_accumulated_memory_stats</p>
</td>
</tr>
<tr id="en-us_topic_0000001863035964_row68601916145518"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001863035964_p4860141675510"><a name="en-us_topic_0000001863035964_p4860141675510"></a><a name="en-us_topic_0000001863035964_p4860141675510"></a>(<span id="en-us_topic_0000001863035964_ph678145115340"><a name="en-us_topic_0000001863035964_ph678145115340"></a><a name="en-us_topic_0000001863035964_ph678145115340"></a>beta</span>) torch_npu.npu.reset_peak_memory_stats</p>
</td>
</tr>
<tr id="en-us_topic_0000001863035964_row3860716175511"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001863035964_p178604162559"><a name="en-us_topic_0000001863035964_p178604162559"></a><a name="en-us_topic_0000001863035964_p178604162559"></a>(<span id="en-us_topic_0000001863035964_ph59721052153419"><a name="en-us_topic_0000001863035964_ph59721052153419"></a><a name="en-us_topic_0000001863035964_ph59721052153419"></a>beta</span>) torch_npu.npu.reset_max_memory_allocated</p>
</td>
</tr>
<tr id="en-us_topic_0000001863035964_row886012165551"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001863035964_p1786031612559"><a name="en-us_topic_0000001863035964_p1786031612559"></a><a name="en-us_topic_0000001863035964_p1786031612559"></a>(<span id="en-us_topic_0000001863035964_ph1373115517349"><a name="en-us_topic_0000001863035964_ph1373115517349"></a><a name="en-us_topic_0000001863035964_ph1373115517349"></a>beta</span>) torch_npu.npu.reset_max_memory_cached</p>
</td>
</tr>
<tr id="en-us_topic_0000001863035964_row286091645515"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001863035964_p9860111655513"><a name="en-us_topic_0000001863035964_p9860111655513"></a><a name="en-us_topic_0000001863035964_p9860111655513"></a>(<span id="en-us_topic_0000001863035964_ph0844859143419"><a name="en-us_topic_0000001863035964_ph0844859143419"></a><a name="en-us_topic_0000001863035964_ph0844859143419"></a>beta</span>) torch_npu.npu.memory_allocated</p>
</td>
</tr>
<tr id="en-us_topic_0000001863035964_row286071611551"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001863035964_p10860101655517"><a name="en-us_topic_0000001863035964_p10860101655517"></a><a name="en-us_topic_0000001863035964_p10860101655517"></a>(<span id="en-us_topic_0000001863035964_ph128776112351"><a name="en-us_topic_0000001863035964_ph128776112351"></a><a name="en-us_topic_0000001863035964_ph128776112351"></a>beta</span>) torch_npu.npu.max_memory_allocated</p>
</td>
</tr>
<tr id="en-us_topic_0000001863035964_row78608164553"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001863035964_p18603168555"><a name="en-us_topic_0000001863035964_p18603168555"></a><a name="en-us_topic_0000001863035964_p18603168555"></a>(<span id="en-us_topic_0000001863035964_ph2032720410358"><a name="en-us_topic_0000001863035964_ph2032720410358"></a><a name="en-us_topic_0000001863035964_ph2032720410358"></a>beta</span>) torch_npu.npu.memory_reserved</p>
</td>
</tr>
<tr id="en-us_topic_0000001863035964_row1686071675513"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001863035964_p5860121613559"><a name="en-us_topic_0000001863035964_p5860121613559"></a><a name="en-us_topic_0000001863035964_p5860121613559"></a>(<span id="en-us_topic_0000001863035964_ph3247476355"><a name="en-us_topic_0000001863035964_ph3247476355"></a><a name="en-us_topic_0000001863035964_ph3247476355"></a>beta</span>) torch_npu.npu.max_memory_reserved</p>
</td>
</tr>
<tr id="en-us_topic_0000001863035964_row1486051675515"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001863035964_p48601516195510"><a name="en-us_topic_0000001863035964_p48601516195510"></a><a name="en-us_topic_0000001863035964_p48601516195510"></a>(<span id="en-us_topic_0000001863035964_ph6190189103516"><a name="en-us_topic_0000001863035964_ph6190189103516"></a><a name="en-us_topic_0000001863035964_ph6190189103516"></a>beta</span>) torch_npu.npu.memory_cached</p>
</td>
</tr>
<tr id="en-us_topic_0000001863035964_row0860416105516"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001863035964_p15860151685516"><a name="en-us_topic_0000001863035964_p15860151685516"></a><a name="en-us_topic_0000001863035964_p15860151685516"></a>(<span id="en-us_topic_0000001863035964_ph188631121350"><a name="en-us_topic_0000001863035964_ph188631121350"></a><a name="en-us_topic_0000001863035964_ph188631121350"></a>beta</span>) torch_npu.npu.max_memory_cached</p>
</td>
</tr>
<tr id="en-us_topic_0000001863035964_row186031675517"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001863035964_p486041618550"><a name="en-us_topic_0000001863035964_p486041618550"></a><a name="en-us_topic_0000001863035964_p486041618550"></a>(<span id="en-us_topic_0000001863035964_ph844815154352"><a name="en-us_topic_0000001863035964_ph844815154352"></a><a name="en-us_topic_0000001863035964_ph844815154352"></a>beta</span>) torch_npu.npu.memory_snapshot</p>
</td>
</tr>
<tr id="en-us_topic_0000001863035964_row10860101635512"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001863035964_p1486012165555"><a name="en-us_topic_0000001863035964_p1486012165555"></a><a name="en-us_topic_0000001863035964_p1486012165555"></a>(<span id="en-us_topic_0000001863035964_ph34464179352"><a name="en-us_topic_0000001863035964_ph34464179352"></a><a name="en-us_topic_0000001863035964_ph34464179352"></a>beta</span>) torch_npu.npu.memory_summary</p>
</td>
</tr>
<tr id="en-us_topic_0000001863035964_row10860101635518"><td class="cellrowborder" width="63.61%" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001863035964_p1486012165556"><a name="en-us_topic_0000001863035964_p1486012165556"></a><a name="en-us_topic_0000001863035964_p1486012165556"></a><a href="torch_npu-npu-empty_virt_addr_cache.md">torch_npu.npu.empty_virt_addr_cache</a></p>
</td>
<td class="cellrowborder" valign="top" width="36.39%" headers="mcps1.2.3.1.2 "><p id="p26648741511"><a name="p26648741511"></a><a name="p26648741511"></a>Lightweight cache release API corresponding to torch.npu.empty_cache. It releases only virtual memory and unmaps the virtual addresses of free memory segments while retaining physical memory for reuse. expandable_segments must be enabled.</p>
</td>
</tr>
<tr id="en-us_topic_0000001863035964_row1933424017243"><td class="cellrowborder" valign="top" width="63.61%" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001863035964_p7819165411224"><a name="en-us_topic_0000001863035964_p7819165411224"></a><a name="en-us_topic_0000001863035964_p7819165411224"></a>torch_npu.npu.NPUPluggableAllocator</p>
</td>
<td class="cellrowborder" valign="top" width="36.39%" headers="mcps1.2.3.1.2 "><p id="en-us_topic_0000001863035964_p172891387259"><a name="en-us_topic_0000001863035964_p172891387259"></a><a name="en-us_topic_0000001863035964_p172891387259"></a>NPU memory allocator loaded from a so file. This API involves high-risk operations; see <a href="torch-npu-npu-NPUPluggableAllocator.md">torch_npu.npu.NPUPluggableAllocator</a> for usage.</p>
</td>
</tr>
<tr id="en-us_topic_0000001863035964_row12478193618244"><td class="cellrowborder" valign="top" width="63.61%" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001863035964_p681913541224"><a name="en-us_topic_0000001863035964_p681913541224"></a><a name="en-us_topic_0000001863035964_p681913541224"></a>torch_npu.npu.change_current_allocator</p>
</td>
<td class="cellrowborder" valign="top" width="36.39%" headers="mcps1.2.3.1.2 "><p id="en-us_topic_0000001863035964_p75031810165517"><a name="en-us_topic_0000001863035964_p75031810165517"></a><a name="en-us_topic_0000001863035964_p75031810165517"></a>Change the memory allocator being used. This API involves high-risk operations; see <a href="torch-npu-npu-change_current_allocator.md">torch_npu.npu.change_current_allocator</a> for usage.</p>
</td>
</tr>
<tr id="en-us_topic_0000001863035964_row10860101635520"><td class="cellrowborder" width="63.61%" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001863035964_p1486012165527"><a name="en-us_topic_0000001863035964_p1486012165527"></a><a name="en-us_topic_0000001863035964_p1486012165527"></a><a href="torch_npu-npu-host_empty_cache.md">torch_npu.npu.host_empty_cache</a></p>
</td>
<td class="cellrowborder" valign="top" width="36.39%" headers="mcps1.2.3.1.2 "><p id="p26648741511"><a name="p26648741511"></a><a name="p26648741511"></a>Releases all unused host physical memory currently held by the cache.</p>
</td>
</tr>
</tbody>
</table>

**Table 6** AOE API

| API Name | Description |
| --- | --- |
| [(beta) torch_npu.npu.set_aoe]((beta)torch_npu-npu-set_aoe.md) | Enable Ascend Optimization Engine (AOE) tuning. |

**Table 7** Profiler APIs

| API Name | Description |
| --- | --- |
| [torch_npu.npu.mstx](torch_npu-npu-mstx.md) | Obtains the MSTX tracing API object, which is used to mark custom tracing events in Profiler performance analysis. It supports marking instantaneous events and interval events. |
| [torch_npu.npu.mstx.mark](torch_npu-npu-mstx-mark.md) | Mark instantaneous events. |
| [torch_npu.npu.mstx.range_push](torch_npu-npu-mstx-range_push.md) | Marks the start of a point, thread-level. |
| [torch_npu.npu.mstx.range_pop](torch_npu-npu-mstx-range_pop.md) | Marks the end of a timestamp, thread level. |
| [torch_npu.npu.mstx.range_start](torch_npu-npu-mstx-range_start.md) | Marks the start of a trace point, process-level. |
| [torch_npu.npu.mstx.range_end](torch_npu-npu-mstx-range_end.md) | Marks the end of a timestamp, process-level. |
| [torch_npu.npu.mstx.annotate](torch_npu-npu-mstx-annotate.md) | API-level profiling, allows custom selection of target code segments or target functions for time collection. |
| [torch_npu.npu.mstx.mstx_range](torch_npu-npu-mstx-mstx_range.md) | The mstx_range decorator, used to collect the range execution time of the decorated function. |

**Table 8** torch_npu storage APIs

<a name="table15668753173210"></a>
<table><thead align="left"><tr id="en-us_topic_0000001835257369_row12327105314411"><th class="cellrowborder" valign="top" width="55.25%" id="mcps1.2.3.1.1"><p id="en-us_topic_0000001835257369_p43277535444"><a name="en-us_topic_0000001835257369_p43277535444"></a><a name="en-us_topic_0000001835257369_p43277535444"></a>API</p>
</th>
<th class="cellrowborder" valign="top" width="44.75%" id="mcps1.2.3.1.2"><p id="en-us_topic_0000001835257369_p11327125394418"><a name="en-us_topic_0000001835257369_p11327125394418"></a><a name="en-us_topic_0000001835257369_p11327125394418"></a>Description</p>
</th>
</tr>
</thead>
<tbody><tr id="en-us_topic_0000001835257369_row16495752115611"><td class="cellrowborder" valign="top" width="55.25%" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001835257369_p7524101655810"><a name="en-us_topic_0000001835257369_p7524101655810"></a><a name="en-us_topic_0000001835257369_p7524101655810"></a>torch_npu.npu.BoolStorage</p>
</td>
<td class="cellrowborder" rowspan="9" valign="top" width="44.75%" headers="mcps1.2.3.1.2 "><p id="en-us_topic_0000001835257369_p8060118"><a name="en-us_topic_0000001835257369_p8060118"></a><a name="en-us_topic_0000001835257369_p8060118"></a>The functionality and calling method are identical to those of <code>torch.Storage</code>. For details, see <a href="https://pytorch.org/docs/stable/storage.html#" target="_blank" rel="noopener noreferrer">https://pytorch.org/docs/stable/storage.html#</a>.</p>
</td>
</tr>
<tr id="en-us_topic_0000001835257369_row134951052155613"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001835257369_p16191172114583"><a name="en-us_topic_0000001835257369_p16191172114583"></a><a name="en-us_topic_0000001835257369_p16191172114583"></a>torch_npu.npu.ByteStorage</p>
</td>
</tr>
<tr id="en-us_topic_0000001835257369_row10495145210565"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001835257369_p9495175211563"><a name="en-us_topic_0000001835257369_p9495175211563"></a><a name="en-us_topic_0000001835257369_p9495175211563"></a>torch_npu.npu.ShortStorage</p>
</td>
</tr>
<tr id="en-us_topic_0000001835257369_row17495195275616"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001835257369_p8495252135612"><a name="en-us_topic_0000001835257369_p8495252135612"></a><a name="en-us_topic_0000001835257369_p8495252135612"></a>torch_npu.npu.LongStorage</p>
</td>
</tr>
<tr id="en-us_topic_0000001835257369_row18006055911"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001835257369_p07506945914"><a name="en-us_topic_0000001835257369_p07506945914"></a><a name="en-us_topic_0000001835257369_p07506945914"></a>torch_npu.npu.IntStorage</p>
</td>
</tr>
<tr id="en-us_topic_0000001835257369_row14341175718581"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001835257369_p03411057145811"><a name="en-us_topic_0000001835257369_p03411057145811"></a><a name="en-us_topic_0000001835257369_p03411057145811"></a>torch_npu.npu.HalfStorage</p>
</td>
</tr>
<tr id="en-us_topic_0000001835257369_row14341115716584"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001835257369_p734119575584"><a name="en-us_topic_0000001835257369_p734119575584"></a><a name="en-us_topic_0000001835257369_p734119575584"></a>torch_npu.npu.CharStorage</p>
</td>
</tr>
<tr id="en-us_topic_0000001835257369_row149709474586"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001835257369_p69703478581"><a name="en-us_topic_0000001835257369_p69703478581"></a><a name="en-us_topic_0000001835257369_p69703478581"></a>torch_npu.npu.DoubleStorage</p>
</td>
</tr>
<tr id="en-us_topic_0000001835257369_row5813195115817"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="en-us_topic_0000001835257369_p9813125165810"><a name="en-us_topic_0000001835257369_p9813125165810"></a><a name="en-us_topic_0000001835257369_p9813125165810"></a>torch_npu.npu.FloatStorage</p>
</td>
</tr>
</tbody>
</table>

**Table 9** NPU tensor API (beta)

<a name="table1576442216332"></a>
<table><thead align="left"><tr id="en-us_topic_0000001835257345_row74720376177"><th class="cellrowborder" valign="top" width="26.75%" id="mcps1.2.5.1.1"><p id="en-us_topic_0000001835257345_p18161141918211"><a name="en-us_topic_0000001835257345_p18161141918211"></a><a name="en-us_topic_0000001835257345_p18161141918211"></a>PyTorch Native API</p>
</th>
<th class="cellrowborder" valign="top" width="30.349999999999998%" id="mcps1.2.5.1.2"><p id="en-us_topic_0000001835257345_p3164023235"><a name="en-us_topic_0000001835257345_p3164023235"></a><a name="en-us_topic_0000001835257345_p3164023235"></a>NPU Counterpart</p>
</th>
<th class="cellrowborder" valign="top" width="6.22%" id="mcps1.2.5.1.3"><p id="en-us_topic_0000001835257345_p216112194214"><a name="en-us_topic_0000001835257345_p216112194214"></a><a name="en-us_topic_0000001835257345_p216112194214"></a>Supported</p>
</th>
<th class="cellrowborder" valign="top" width="36.68%" id="mcps1.2.5.1.4"><p id="en-us_topic_0000001835257345_p151413620217"><a name="en-us_topic_0000001835257345_p151413620217"></a><a name="en-us_topic_0000001835257345_p151413620217"></a>Reference Link</p>
</th>
</tr>
</thead>
<tbody><tr id="en-us_topic_0000001835257345_row16728461210"><td class="cellrowborder" valign="top" width="26.75%" headers="mcps1.2.5.1.1 "><p id="en-us_topic_0000001835257345_p137218461814"><a name="en-us_topic_0000001835257345_p137218461814"></a><a name="en-us_topic_0000001835257345_p137218461814"></a>torch.cuda.DoubleTensor</p>
</td>
<td class="cellrowborder" valign="top" width="30.349999999999998%" headers="mcps1.2.5.1.2 "><p id="en-us_topic_0000001835257345_p1996044910114"><a name="en-us_topic_0000001835257345_p1996044910114"></a><a name="en-us_topic_0000001835257345_p1996044910114"></a>torch_npu.npu.DoubleTensor</p>
</td>
<td class="cellrowborder" valign="top" width="6.22%" headers="mcps1.2.5.1.3 "><p id="en-us_topic_0000001835257345_p27215465118"><a name="en-us_topic_0000001835257345_p27215465118"></a><a name="en-us_topic_0000001835257345_p27215465118"></a>Yes</p>
</td>
<td class="cellrowborder" rowspan="9" valign="top" width="36.68%" headers="mcps1.2.5.1.4 "><p id="en-us_topic_0000001835257345_p225252418262"><a name="en-us_topic_0000001835257345_p225252418262"></a><a name="en-us_topic_0000001835257345_p225252418262"></a><a href="https://pytorch.org/docs/stable/tensors.html#data-types" target="_blank" rel="noopener noreferrer">https://pytorch.org/docs/stable/tensors.html#data-types</a></p>
</td>
</tr>
<tr id="en-us_topic_0000001835257345_row47210461517"><td class="cellrowborder" valign="top" headers="mcps1.2.5.1.1 "><p id="en-us_topic_0000001835257345_p4725461314"><a name="en-us_topic_0000001835257345_p4725461314"></a><a name="en-us_topic_0000001835257345_p4725461314"></a>torch.cuda.ShortTensor</p>
</td>
<td class="cellrowborder" valign="top" headers="mcps1.2.5.1.2 "><p id="en-us_topic_0000001835257345_p49600493114"><a name="en-us_topic_0000001835257345_p49600493114"></a><a name="en-us_topic_0000001835257345_p49600493114"></a>torch_npu.npu.ShortTensor</p>
</td>
<td class="cellrowborder" valign="top" headers="mcps1.2.5.1.3 "><p id="en-us_topic_0000001835257345_p772146719"><a name="en-us_topic_0000001835257345_p772146719"></a><a name="en-us_topic_0000001835257345_p772146719"></a>Yes</p>
</td>
</tr>
<tr id="en-us_topic_0000001835257345_row19728461116"><td class="cellrowborder" valign="top" headers="mcps1.2.5.1.1 "><p id="en-us_topic_0000001835257345_p19728461012"><a name="en-us_topic_0000001835257345_p19728461012"></a><a name="en-us_topic_0000001835257345_p19728461012"></a>torch.cuda.CharTensor</p>
</td>
<td class="cellrowborder" valign="top" headers="mcps1.2.5.1.2 "><p id="en-us_topic_0000001835257345_p109609491714"><a name="en-us_topic_0000001835257345_p109609491714"></a><a name="en-us_topic_0000001835257345_p109609491714"></a>torch_npu.npu.CharTensor</p>
</td>
<td class="cellrowborder" valign="top" headers="mcps1.2.5.1.3 "><p id="en-us_topic_0000001835257345_p8724460120"><a name="en-us_topic_0000001835257345_p8724460120"></a><a name="en-us_topic_0000001835257345_p8724460120"></a>Yes</p>
</td>
</tr>
<tr id="en-us_topic_0000001835257345_row47317466110"><td class="cellrowborder" valign="top" headers="mcps1.2.5.1.1 "><p id="en-us_topic_0000001835257345_p1873154618118"><a name="en-us_topic_0000001835257345_p1873154618118"></a><a name="en-us_topic_0000001835257345_p1873154618118"></a>torch.cuda.ByteTensor</p>
</td>
<td class="cellrowborder" valign="top" headers="mcps1.2.5.1.2 "><p id="en-us_topic_0000001835257345_p1896013491711"><a name="en-us_topic_0000001835257345_p1896013491711"></a><a name="en-us_topic_0000001835257345_p1896013491711"></a>torch_npu.npu.ByteTensor</p>
</td>
<td class="cellrowborder" valign="top" headers="mcps1.2.5.1.3 "><p id="en-us_topic_0000001835257345_p11739461719"><a name="en-us_topic_0000001835257345_p11739461719"></a><a name="en-us_topic_0000001835257345_p11739461719"></a>Yes</p>
</td>
</tr>
<tr id="en-us_topic_0000001835257345_row1509152312215"><td class="cellrowborder" valign="top" headers="mcps1.2.5.1.1 "><p id="en-us_topic_0000001835257345_p5471124912115"><a name="en-us_topic_0000001835257345_p5471124912115"></a><a name="en-us_topic_0000001835257345_p5471124912115"></a>torch.cuda.FloatTensor</p>
</td>
<td class="cellrowborder" valign="top" headers="mcps1.2.5.1.2 "><p id="en-us_topic_0000001835257345_p195091923112118"><a name="en-us_topic_0000001835257345_p195091923112118"></a><a name="en-us_topic_0000001835257345_p195091923112118"></a>torch_npu.npu.FloatTensor</p>
</td>
<td class="cellrowborder" valign="top" headers="mcps1.2.5.1.3 "><p id="en-us_topic_0000001835257345_p155091223162115"><a name="en-us_topic_0000001835257345_p155091223162115"></a><a name="en-us_topic_0000001835257345_p155091223162115"></a>Yes</p>
</td>
</tr>
<tr id="en-us_topic_0000001835257345_row16510192372120"><td class="cellrowborder" valign="top" headers="mcps1.2.5.1.1 "><p id="en-us_topic_0000001835257345_p8471144914219"><a name="en-us_topic_0000001835257345_p8471144914219"></a><a name="en-us_topic_0000001835257345_p8471144914219"></a>torch.cuda.HalfTensor</p>
</td>
<td class="cellrowborder" valign="top" headers="mcps1.2.5.1.2 "><p id="en-us_topic_0000001835257345_p155102231215"><a name="en-us_topic_0000001835257345_p155102231215"></a><a name="en-us_topic_0000001835257345_p155102231215"></a>torch_npu.npu.HalfTensor</p>
</td>
<td class="cellrowborder" valign="top" headers="mcps1.2.5.1.3 "><p id="en-us_topic_0000001835257345_p951012235213"><a name="en-us_topic_0000001835257345_p951012235213"></a><a name="en-us_topic_0000001835257345_p951012235213"></a>Yes</p>
</td>
</tr>
<tr id="en-us_topic_0000001835257345_row17861230162113"><td class="cellrowborder" valign="top" headers="mcps1.2.5.1.1 "><p id="en-us_topic_0000001835257345_p9584195616219"><a name="en-us_topic_0000001835257345_p9584195616219"></a><a name="en-us_topic_0000001835257345_p9584195616219"></a>torch.cuda.IntTensor</p>
</td>
<td class="cellrowborder" valign="top" headers="mcps1.2.5.1.2 "><p id="en-us_topic_0000001835257345_p158615305219"><a name="en-us_topic_0000001835257345_p158615305219"></a><a name="en-us_topic_0000001835257345_p158615305219"></a>torch_npu.npu.IntTensor</p>
</td>
<td class="cellrowborder" valign="top" headers="mcps1.2.5.1.3 "><p id="en-us_topic_0000001835257345_p5861530152110"><a name="en-us_topic_0000001835257345_p5861530152110"></a><a name="en-us_topic_0000001835257345_p5861530152110"></a>Yes</p>
</td>
</tr>
<tr id="en-us_topic_0000001835257345_row8752162662111"><td class="cellrowborder" valign="top" headers="mcps1.2.5.1.1 "><p id="en-us_topic_0000001835257345_p95841156132111"><a name="en-us_topic_0000001835257345_p95841156132111"></a><a name="en-us_topic_0000001835257345_p95841156132111"></a>torch.cuda.BoolTensor</p>
</td>
<td class="cellrowborder" valign="top" headers="mcps1.2.5.1.2 "><p id="en-us_topic_0000001835257345_p1575212662118"><a name="en-us_topic_0000001835257345_p1575212662118"></a><a name="en-us_topic_0000001835257345_p1575212662118"></a>torch_npu.npu.BoolTensor</p>
</td>
<td class="cellrowborder" valign="top" headers="mcps1.2.5.1.3 "><p id="en-us_topic_0000001835257345_p13752162642116"><a name="en-us_topic_0000001835257345_p13752162642116"></a><a name="en-us_topic_0000001835257345_p13752162642116"></a>Yes</p>
</td>
</tr>
<tr id="en-us_topic_0000001835257345_row97533261212"><td class="cellrowborder" valign="top" headers="mcps1.2.5.1.1 "><p id="en-us_topic_0000001835257345_p6753182613210"><a name="en-us_topic_0000001835257345_p6753182613210"></a><a name="en-us_topic_0000001835257345_p6753182613210"></a>torch.cuda.LongTensor</p>
</td>
<td class="cellrowborder" valign="top" headers="mcps1.2.5.1.2 "><p id="en-us_topic_0000001835257345_p775314269219"><a name="en-us_topic_0000001835257345_p775314269219"></a><a name="en-us_topic_0000001835257345_p775314269219"></a>torch_npu.npu.LongTensor</p>
</td>
<td class="cellrowborder" valign="top" headers="mcps1.2.5.1.3 "><p id="en-us_topic_0000001835257345_p975372632115"><a name="en-us_topic_0000001835257345_p975372632115"></a><a name="en-us_topic_0000001835257345_p975372632115"></a>Yes</p>
</td>
</tr>
</tbody>
</table>
