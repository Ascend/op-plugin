# torch_npu.npu接口列表

本文档列出torch_npu.npu各子模块接口（如随机数、内存管理等）及其功能说明。npu模块支持torch.npu和torch_npu.npu两种调用方式，功能一致。

**表1** torch_npu.npu API

| API名称 | 说明 |
| --- | --- |
| [（beta）torch_npu.npu.get_npu_overflow_flag](（beta）torch_npu-npu-get_npu_overflow_flag.md) | 检测NPU计算过程中是否有数值溢出。 |
| [（beta）torch_npu.npu.clear_npu_overflow_flag](（beta）torch_npu-npu-clear_npu_overflow_flag.md) | 对NPU溢出检测进行清零。 |
| [torch_npu.npu.enable_deterministic_with_backward](torch_npu-npu-enable_deterministic_with_backward.md) | 开启“确定性”功能。 |
| [torch_npu.npu.disable_deterministic_with_backward](torch_npu-npu-disable_deterministic_with_backward.md) | 关闭“确定性”功能。 |
| [torch_npu.npu.matmul.allow_hf32](torch_npu-npu-matmul-allow_hf32.md) | matmul类算子开启对hf32类型的支持。 |
| [torch_npu.npu.conv.allow_hf32](torch_npu-npu-conv-allow_hf32.md) | conv类算子开启支持hf32类型能力。 |
| [torch_npu.npu.matmul.cube_math_type](torch_npu-npu-matmul-cubeMathType.md) | 设置或查询matmul类算子的Cube计算类型。 |
| [（beta）torch_npu.npu.set_option](（beta）torch_npu-npu-set_option.md) | 详细使用需参见《PyTorch 训练模型迁移调优指南》中的“<a href="https://gitcode.com/Ascend/docs/blob/master/FrameworkPTAdapter/26.0.0/zh/pytorch_model_migration_fine_tuning/config_op_comp_opts.md">设置算子编译选项</a>”章节。 |
| [（beta）torch_npu.npu.config.allow_internal_format](（beta）torch_npu-npu-config-allow_internal_format.md) | 控制是否使用私有格式，设置为True时允许使用私有格式，设置为False时，不允许申请任何私有格式的Tensor，避免了适配层出现私有格式流通。 |
| [（beta）torch_npu.npu.stress_detect](（beta）torch_npu-npu-stress_detect.md) | 提供在线精度检测接口，供模型调用。 |
| [（beta）torch_npu.npu.stop_device](（beta）torch_npu-npu-stop_device.md) | 停止对应device上的计算，对于没有执行的计算进行清除，后续在此device上执行计算会报错。 |
| [（beta）torch_npu.npu.restart_device](（beta）torch_npu-npu-restart_device.md) | 恢复对应device上的状态，后续在此device上可继续进行计算。 |
| [（beta）torch_npu.npu.check_uce_in_memory](（beta）torch_npu-npu-check_uce_in_memory.md) | 提供故障内存地址类型检测接口，供MindCluster进行故障恢复策略的决策。 |
| [torch_npu.npu.SyncLaunchStream](torch_npu-npu-SyncLaunchStream.md) | 创建一条同步下发NPUStream，在该流上下发的任务不再使用taskqueue异步下发。 |
| [（beta）torch_npu.npu.utils.is_support_inf_nan](（beta）torch_npu-npu-utils-is_support_inf_nan.md) | 判断当前使用的溢出检测模式。 |
| [（beta）torch_npu.npu.utils.npu_check_overflow](（beta）torch_npu-npu-utils-npu_check_overflow.md) | 检测梯度是否溢出。 |
| [（beta）torch_npu.npu.Event().recorded_time()](torch_npu-npu-Event()-recorded_time-().md) | 获取NPU Event对象在设备上被记录的时间。 |
| [（beta）torch_npu.npu.set_dump](（beta）torch_npu-npu-set_dump.md) | 传入配置文件来配置dump参数。 |
| [（beta）torch_npu.npu.init_dump](（beta）torch_npu-npu-init_dump.md) | 初始化dump配置，是dump流程的起始接口。 |
| [（beta）torch_npu.npu.finalize_dump](（beta）torch_npu-npu-finalize_dump.md) | 结束模型数据Dump，关闭Dump开关并停止采集。 |
| [（beta）torch_npu.npu.set_compile_mode](（beta）torch_npu-npu-set_compile_mode.md) | 设置是否开启JIT编译。 |
| [（beta）torch_npu.npu.is_jit_compile_false](（beta）torch_npu-npu-is_jit_compile_false.md) | 确认JIT编译模式是否被禁用，如果被禁用，返回True，否则返回False。 |
| [（beta）torch_npu.npu.set_mm_bmm_format_nd](（beta）torch_npu-npu-set_mm_bmm_format_nd.md) | 设置线性module里面的mm和bmm算子是否使用ND格式。 |
| [（beta）torch_npu.npu.get_mm_bmm_format_nd](（beta）torch_npu-npu-get_mm_bmm_format_nd.md) | 确认线性module里面的mm和bmm算子是否已启用ND格式，如果启用了ND，返回True，否则返回False。 |
| [torch_npu.npu.ExternalEvent](torch_npu-npu-ExternalEvent.md) | ExternalEvent是AscendCL Event的封装。 |
| [torch_npu.npu.ExternalEvent().record()](torch_npu-npu-ExternalEvent().record().md) | 在指定Stream上记录Event事件。 |
| [torch_npu.npu.ExternalEvent().reset()](torch_npu-npu-ExternalEvent().reset().md) | 复位一个Event，Event复用场景，用于复位因record任务完成置位的标志位。 |
| [torch_npu.npu.ExternalEvent().wait()](torch_npu-npu-ExternalEvent().wait().md) | 阻塞指定Stream的运行，直到指定的Event完成，仅支持单个Stream等待单个Event的场景。 |
| [torch_npu.npu.graph_task_group_begin](torch_npu-npu-graph_task_group_begin.md) | NPUGraph场景下，用于标记任务组起始位置。 |
| [torch_npu.npu.graph_task_group_end](torch_npu-npu-graph_task_group_end.md) | NPUGraph场景下，用于标记任务组结束位置。 |
| [torch_npu.npu.graph_task_update_begin](torch_npu-npu-graph_task_update_begin.md) | NPUGraph场景下，用于标记待更新任务的起始。 |
| [torch_npu.npu.graph_task_update_end](torch_npu-npu-graph_task_update_end.md) | NPUGraph场景下，用于标记待更新任务的结束。 |
| [（beta）torch_npu.npu.obfuscation_initialize](（beta）torch_npu-npu-obfuscation_initialize.md) | 该接口用于完成PMCC（Privacy and Model Confidential Computing）模型混淆引擎的资源初始化，即与PMCC混淆引擎CA（普通OS中的Client Application）建立socket连接，对CA、TA（TEE OS中的Trusted Application）进行初始化，并返回socket连接符。 |
| [（beta）torch_npu.npu.obfuscation_finalize](（beta）torch_npu-npu-obfuscation_finalize.md) | 该接口用于完成PMCC（Privacy and Model Confidential Computing）模型混淆引擎的资源释放，即与PMCC混淆引擎CA（普通OS中的Client Application）断开socket连接。 |
| [（beta）torch_npu.npu.obfuscation_calculate](（beta）torch_npu-npu-obfuscation_calculate.md) | 该接口用于将张量x和配置参数（如param）发送至PMCC（Privacy and Model Confidential Computing）混淆引擎。 |
| [（beta）torch_npu.npu.aclnn.version](（beta）torch_npu-npu-aclnn-version.md) | 预留的aclnn算子版本查询接口，当前返回None。|
| [torch_npu.npu.aclnn.allow_hf32](torch_npu-npu-aclnn-allow_hf32.md) | 设置或查询Conv类算子是否支持hf32。 |
| [torch_npu.npu.set_op_timeout_ms](torch_npu-npu-set_op_timeout_ms.md) | 该接口用于设置NPU上算子的执行超时时间，单位为毫秒（ms）。 |
| [torch_npu.npu.set_deterministic_level](torch_npu-npu-set_deterministic_level.md) | 该接口用于控制CANN侧确定性计算等级，具体为重新配置CANN侧参数，参数详细说明可见：aclSysParamOpt。 |
| [torch_npu.npu.use_compatible_impl](torch_npu-npu-use_compatible_impl.md) | 该接口用于控制算子API的实现是否与PyTorch社区完全对齐。 |
| [torch_npu.npu.are_compatible_impl_enabled](torch_npu-npu-are_compatible_impl_enabled.md) | 该接口用于查询torch_npu.npu.use_compatible_impl的配置情况，查看算子API的实现是否与社区完全对齐。 |
| [（beta）torch_npu.npu.set_task_queue_enable](（beta）torch_npu-npu-set_task_queue_enable.md) | 该接口用于在运行时动态设置TaskQueue优化等级，无需重启进程。 |
| [（beta）torch_npu.npu.get_task_queue_enable](（beta）torch_npu-npu-get_task_queue_enable.md) | 该接口返回当前生效的TaskQueue优化等级。 |
| [（beta）torch_npu.npu.mark_device_stopped](（beta）torch_npu-npu-mark_device_stopped.md) | 该接口需要由调用方在通过C接口torch_npu_stop_device停止设备后调用，可同步异常处理的强制停止标志和所有NPU进程组的HCCL watchdog状态。 |

**表2** AMP API

| API名称 | 说明 |
| --- | --- |
| [（beta）torch_npu.npu.get_amp_supported_dtype](（beta）torch_npu-npu-get_amp_supported_dtype.md) | 获取NPU设备支持的数据类型，该设备可能支持不止一种数据类型。 |
| [（beta）torch_npu.npu.is_autocast_enabled](（beta）torch_npu-npu-is_autocast_enabled.md) | 确认autocast是否已启用。 |
| [（beta）torch_npu.npu.set_autocast_enabled](（beta）torch_npu-npu-set_autocast_enabled.md) | 在设备上开启或关闭AMP。 |
| [（beta）torch_npu.npu.get_autocast_dtype](（beta）torch_npu-npu-get_autocast_dtype.md) | 在AMP场景获取设备支持的数据类型，该dtype由torch_npu.npu.set_autocast_dtype设置，若未设置则使用默认数据类型torch.float16。 |
| [（beta）torch_npu.npu.set_autocast_dtype](（beta）torch_npu-npu-set_autocast_dtype.md) | 设置设备在AMP场景支持的数据类型。 |

**表3** Random Number Generator API

<a name="table7835196103611"></a>
<table><thead align="left"><tr id="zh-cn_topic_0000001788617484_row835974815375"><th class="cellrowborder" valign="top" width="38.76%" id="mcps1.2.3.1.1"><p id="zh-cn_topic_0000001788617484_p435984813370"><a name="zh-cn_topic_0000001788617484_p435984813370"></a><a name="zh-cn_topic_0000001788617484_p435984813370"></a>API名称</p>
</th>
<th class="cellrowborder" valign="top" width="61.24000000000001%" id="mcps1.2.3.1.2"><p id="zh-cn_topic_0000001788617484_p113431258183712"><a name="zh-cn_topic_0000001788617484_p113431258183712"></a><a name="zh-cn_topic_0000001788617484_p113431258183712"></a>说明</p>
</th>
</tr>
</thead>
<tbody><tr id="zh-cn_topic_0000001788617484_row1616454104711"><td class="cellrowborder" valign="top" width="38.76%" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001788617484_p16616105411477"><a name="zh-cn_topic_0000001788617484_p16616105411477"></a><a name="zh-cn_topic_0000001788617484_p16616105411477"></a>（<span id="zh-cn_topic_0000001788617484_ph168289415199"><a name="zh-cn_topic_0000001788617484_ph168289415199"></a><a name="zh-cn_topic_0000001788617484_ph168289415199"></a>beta</span>）torch_npu.npu.get_rng_state</p>
</td>
<td class="cellrowborder" rowspan="9" valign="top" width="61.24000000000001%" headers="mcps1.2.3.1.2 "><p id="zh-cn_topic_0000001788617484_p45278137545"><a name="zh-cn_topic_0000001788617484_p45278137545"></a><a name="zh-cn_topic_0000001788617484_p45278137545"></a>TorchNPU提供随机数相关的部分接口，具体可参考<a href="https://gitcode.com/Ascend/pytorch/blob/v2.15.0-26.3.0/docs/zh/api/native_api/pytorch_2-15-0/torch-cuda.md">torch.cuda</a>。</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001788617484_row1661655484720"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001788617484_p116160540479"><a name="zh-cn_topic_0000001788617484_p116160540479"></a><a name="zh-cn_topic_0000001788617484_p116160540479"></a>（<span id="zh-cn_topic_0000001788617484_ph81516268336"><a name="zh-cn_topic_0000001788617484_ph81516268336"></a><a name="zh-cn_topic_0000001788617484_ph81516268336"></a>beta</span>）torch_npu.npu.set_rng_state</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001788617484_row126167543473"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001788617484_p11616195434714"><a name="zh-cn_topic_0000001788617484_p11616195434714"></a><a name="zh-cn_topic_0000001788617484_p11616195434714"></a>（<span id="zh-cn_topic_0000001788617484_ph4272112818331"><a name="zh-cn_topic_0000001788617484_ph4272112818331"></a><a name="zh-cn_topic_0000001788617484_ph4272112818331"></a>beta</span>）torch_npu.npu.get_rng_state_all</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001788617484_row10616185434716"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001788617484_p261675474716"><a name="zh-cn_topic_0000001788617484_p261675474716"></a><a name="zh-cn_topic_0000001788617484_p261675474716"></a>（<span id="zh-cn_topic_0000001788617484_ph166121030133313"><a name="zh-cn_topic_0000001788617484_ph166121030133313"></a><a name="zh-cn_topic_0000001788617484_ph166121030133313"></a>beta</span>）torch_npu.npu.set_rng_state_all</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001788617484_row3616135494714"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001788617484_p19616105410475"><a name="zh-cn_topic_0000001788617484_p19616105410475"></a><a name="zh-cn_topic_0000001788617484_p19616105410475"></a>（<span id="zh-cn_topic_0000001788617484_ph10518103217339"><a name="zh-cn_topic_0000001788617484_ph10518103217339"></a><a name="zh-cn_topic_0000001788617484_ph10518103217339"></a>beta</span>）torch_npu.npu.manual_seed</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001788617484_row15616155411472"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001788617484_p13616254184720"><a name="zh-cn_topic_0000001788617484_p13616254184720"></a><a name="zh-cn_topic_0000001788617484_p13616254184720"></a>（<span id="zh-cn_topic_0000001788617484_ph151451035113319"><a name="zh-cn_topic_0000001788617484_ph151451035113319"></a><a name="zh-cn_topic_0000001788617484_ph151451035113319"></a>beta</span>）torch_npu.npu.manual_seed_all</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001788617484_row12616854134712"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001788617484_p461635474710"><a name="zh-cn_topic_0000001788617484_p461635474710"></a><a name="zh-cn_topic_0000001788617484_p461635474710"></a>（<span id="zh-cn_topic_0000001788617484_ph1734073763311"><a name="zh-cn_topic_0000001788617484_ph1734073763311"></a><a name="zh-cn_topic_0000001788617484_ph1734073763311"></a>beta</span>）torch_npu.npu.seed</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001788617484_row18616135418478"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001788617484_p166169540471"><a name="zh-cn_topic_0000001788617484_p166169540471"></a><a name="zh-cn_topic_0000001788617484_p166169540471"></a>（<span id="zh-cn_topic_0000001788617484_ph19137173903319"><a name="zh-cn_topic_0000001788617484_ph19137173903319"></a><a name="zh-cn_topic_0000001788617484_ph19137173903319"></a>beta</span>）torch_npu.npu.seed_all</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001788617484_row661675419475"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001788617484_p96165545476"><a name="zh-cn_topic_0000001788617484_p96165545476"></a><a name="zh-cn_topic_0000001788617484_p96165545476"></a>（<span id="zh-cn_topic_0000001788617484_ph1394313404331"><a name="zh-cn_topic_0000001788617484_ph1394313404331"></a><a name="zh-cn_topic_0000001788617484_ph1394313404331"></a>beta</span>）torch_npu.npu.initial_seed</p>
</td>
</tr>
</tbody>
</table>

**表4** NPU device API

<a name="table14367204362414"></a>
<table><thead align="left"><tr id="zh-cn_topic_0000001835217389_row1888615477417"><th class="cellrowborder" valign="top" width="54.559999999999995%" id="mcps1.2.3.1.1"><p id="zh-cn_topic_0000001835217389_p188634764114"><a name="zh-cn_topic_0000001835217389_p188634764114"></a><a name="zh-cn_topic_0000001835217389_p188634764114"></a>API名称</p>
</th>
<th class="cellrowborder" valign="top" width="45.440000000000005%" id="mcps1.2.3.1.2"><p id="zh-cn_topic_0000001835217389_p188862474415"><a name="zh-cn_topic_0000001835217389_p188862474415"></a><a name="zh-cn_topic_0000001835217389_p188862474415"></a>说明</p>
</th>
</tr>
</thead>
<tbody><tr id="zh-cn_topic_0000001835217389_row939163412547"><td class="cellrowborder" valign="top" width="54.559999999999995%" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001835217389_p13919348541"><a name="zh-cn_topic_0000001835217389_p13919348541"></a><a name="zh-cn_topic_0000001835217389_p13919348541"></a>（<span id="zh-cn_topic_0000001835217389_ph168289415199"><a name="zh-cn_topic_0000001835217389_ph168289415199"></a><a name="zh-cn_topic_0000001835217389_ph168289415199"></a>beta</span>）torch_npu.npu.is_initialized</p>
</td>
<td class="cellrowborder" rowspan="11" valign="top" width="45.440000000000005%" headers="mcps1.2.3.1.2 "><p id="zh-cn_topic_0000001835217389_p20972816174218"><a name="zh-cn_topic_0000001835217389_p20972816174218"></a><a name="zh-cn_topic_0000001835217389_p20972816174218"></a>TorchNPU提供设备相关的部分接口，具体可参考<a href="https://gitcode.com/Ascend/pytorch/blob/v2.15.0-26.3.0/docs/zh/api/native_api/pytorch_2-15-0/torch-cuda.md">torch.cuda</a>。</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001835217389_row13391173465410"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001835217389_p173915341547"><a name="zh-cn_topic_0000001835217389_p173915341547"></a><a name="zh-cn_topic_0000001835217389_p173915341547"></a>（<span id="zh-cn_topic_0000001835217389_ph1943317523417"><a name="zh-cn_topic_0000001835217389_ph1943317523417"></a><a name="zh-cn_topic_0000001835217389_ph1943317523417"></a>beta</span>）torch_npu.npu.init</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001835217389_row17391173465415"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001835217389_p0391173495420"><a name="zh-cn_topic_0000001835217389_p0391173495420"></a><a name="zh-cn_topic_0000001835217389_p0391173495420"></a>（<span id="zh-cn_topic_0000001835217389_ph351513733413"><a name="zh-cn_topic_0000001835217389_ph351513733413"></a><a name="zh-cn_topic_0000001835217389_ph351513733413"></a>beta</span>）torch_npu.npu.get_device_name</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001835217389_row939118343543"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001835217389_p15391534165418"><a name="zh-cn_topic_0000001835217389_p15391534165418"></a><a name="zh-cn_topic_0000001835217389_p15391534165418"></a>（<span id="zh-cn_topic_0000001835217389_ph718317101345"><a name="zh-cn_topic_0000001835217389_ph718317101345"></a><a name="zh-cn_topic_0000001835217389_ph718317101345"></a>beta</span>）torch_npu.npu.can_device_access_peer</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001835217389_row539173445416"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001835217389_p23911634165410"><a name="zh-cn_topic_0000001835217389_p23911634165410"></a><a name="zh-cn_topic_0000001835217389_p23911634165410"></a>（<span id="zh-cn_topic_0000001835217389_ph9238212103412"><a name="zh-cn_topic_0000001835217389_ph9238212103412"></a><a name="zh-cn_topic_0000001835217389_ph9238212103412"></a>beta</span>）torch_npu.npu.get_device_properties</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001835217389_row1139193417545"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001835217389_p133913348548"><a name="zh-cn_topic_0000001835217389_p133913348548"></a><a name="zh-cn_topic_0000001835217389_p133913348548"></a>（<span id="zh-cn_topic_0000001835217389_ph310411493415"><a name="zh-cn_topic_0000001835217389_ph310411493415"></a><a name="zh-cn_topic_0000001835217389_ph310411493415"></a>beta</span>）torch_npu.npu.device_of</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001835217389_row19391103416545"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001835217389_p20391153411547"><a name="zh-cn_topic_0000001835217389_p20391153411547"></a><a name="zh-cn_topic_0000001835217389_p20391153411547"></a>（<span id="zh-cn_topic_0000001835217389_ph171181816173418"><a name="zh-cn_topic_0000001835217389_ph171181816173418"></a><a name="zh-cn_topic_0000001835217389_ph171181816173418"></a>beta</span>）torch_npu.npu.current_blas_handle</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001835217389_row1739173414545"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001835217389_p239173495417"><a name="zh-cn_topic_0000001835217389_p239173495417"></a><a name="zh-cn_topic_0000001835217389_p239173495417"></a>（<span id="zh-cn_topic_0000001835217389_ph1024311813418"><a name="zh-cn_topic_0000001835217389_ph1024311813418"></a><a name="zh-cn_topic_0000001835217389_ph1024311813418"></a>beta</span>）torch_npu.npu.set_stream</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001835217389_row13391163465411"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001835217389_p33911343541"><a name="zh-cn_topic_0000001835217389_p33911343541"></a><a name="zh-cn_topic_0000001835217389_p33911343541"></a>（<span id="zh-cn_topic_0000001835217389_ph43843205344"><a name="zh-cn_topic_0000001835217389_ph43843205344"></a><a name="zh-cn_topic_0000001835217389_ph43843205344"></a>beta</span>）torch_npu.npu.set_sync_debug_mode</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001835217389_row73912034125411"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001835217389_p173918344543"><a name="zh-cn_topic_0000001835217389_p173918344543"></a><a name="zh-cn_topic_0000001835217389_p173918344543"></a>（<span id="zh-cn_topic_0000001835217389_ph15373102263415"><a name="zh-cn_topic_0000001835217389_ph15373102263415"></a><a name="zh-cn_topic_0000001835217389_ph15373102263415"></a>beta</span>）torch_npu.npu.get_sync_debug_mode</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001835217389_row19886154310548"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001835217389_p1688617434546"><a name="zh-cn_topic_0000001835217389_p1688617434546"></a><a name="zh-cn_topic_0000001835217389_p1688617434546"></a>（<span id="zh-cn_topic_0000001835217389_ph94981924173410"><a name="zh-cn_topic_0000001835217389_ph94981924173410"></a><a name="zh-cn_topic_0000001835217389_ph94981924173410"></a>beta</span>）torch_npu.npu.utilization</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001835217389_row16363129161417"><td class="cellrowborder" valign="top" width="54.559999999999995%" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001835217389_p83919341546"><a name="zh-cn_topic_0000001835217389_p83919341546"></a><a name="zh-cn_topic_0000001835217389_p83919341546"></a>（<span id="zh-cn_topic_0000001835217389_ph871092653413"><a name="zh-cn_topic_0000001835217389_ph871092653413"></a><a name="zh-cn_topic_0000001835217389_ph871092653413"></a>beta</span>）torch_npu.npu.get_device_capability</p>
</td>
<td class="cellrowborder" valign="top" width="45.440000000000005%" headers="mcps1.2.3.1.2 "><p id="zh-cn_topic_0000001835217389_p1036412951413"><a name="zh-cn_topic_0000001835217389_p1036412951413"></a><a name="zh-cn_topic_0000001835217389_p1036412951413"></a>预留接口，暂不支持，接口默认返回None。</p>
</td>
</tr>
</tbody>
</table>

**表5** Memory management API

<a name="table1766013612371"></a>
<table><thead align="left"><tr id="zh-cn_topic_0000001863035964_row1357083844218"><th class="cellrowborder" valign="top" width="63.61%" id="mcps1.2.3.1.1"><p id="zh-cn_topic_0000001863035964_p1757053818424"><a name="zh-cn_topic_0000001863035964_p1757053818424"></a><a name="zh-cn_topic_0000001863035964_p1757053818424"></a>API名称</p>
</th>
<th class="cellrowborder" valign="top" width="36.39%" id="mcps1.2.3.1.2"><p id="zh-cn_topic_0000001863035964_p2057018381424"><a name="zh-cn_topic_0000001863035964_p2057018381424"></a><a name="zh-cn_topic_0000001863035964_p2057018381424"></a>说明</p>
</th>
</tr>
</thead>
<tbody><tr id="zh-cn_topic_0000001863035964_row12860101605513"><td class="cellrowborder" valign="top" width="63.61%" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001863035964_p486019163553"><a name="zh-cn_topic_0000001863035964_p486019163553"></a><a name="zh-cn_topic_0000001863035964_p486019163553"></a>（<span id="zh-cn_topic_0000001863035964_ph168289415199"><a name="zh-cn_topic_0000001863035964_ph168289415199"></a><a name="zh-cn_topic_0000001863035964_ph168289415199"></a>beta</span>）torch_npu.npu.caching_allocator_alloc</p>
</td>
<td class="cellrowborder" rowspan="18" valign="top" width="36.39%" headers="mcps1.2.3.1.2 "><p id="zh-cn_topic_0000001863035964_p6146131084320"><a name="zh-cn_topic_0000001863035964_p6146131084320"></a><a name="zh-cn_topic_0000001863035964_p6146131084320"></a>TorchNPU提供内存管理相关的部分接口，具体可参考<a href="https://gitcode.com/Ascend/pytorch/blob/v2.15.0-26.3.0/docs/zh/api/native_api/pytorch_2-15-0/torch-cuda.md">torch.cuda</a>。</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001863035964_row0860131635519"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001863035964_p19860111610554"><a name="zh-cn_topic_0000001863035964_p19860111610554"></a><a name="zh-cn_topic_0000001863035964_p19860111610554"></a>（<span id="zh-cn_topic_0000001863035964_ph1545853943420"><a name="zh-cn_topic_0000001863035964_ph1545853943420"></a><a name="zh-cn_topic_0000001863035964_ph1545853943420"></a>beta</span>）torch_npu.npu.caching_allocator_delete</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001863035964_row1486071645519"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001863035964_p1886031615519"><a name="zh-cn_topic_0000001863035964_p1886031615519"></a><a name="zh-cn_topic_0000001863035964_p1886031615519"></a>（<span id="zh-cn_topic_0000001863035964_ph62311441113420"><a name="zh-cn_topic_0000001863035964_ph62311441113420"></a><a name="zh-cn_topic_0000001863035964_ph62311441113420"></a>beta</span>）torch_npu.npu.set_per_process_memory_fraction</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001863035964_row12860161610554"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001863035964_p4860151635519"><a name="zh-cn_topic_0000001863035964_p4860151635519"></a><a name="zh-cn_topic_0000001863035964_p4860151635519"></a>（<span id="zh-cn_topic_0000001863035964_ph78914314341"><a name="zh-cn_topic_0000001863035964_ph78914314341"></a><a name="zh-cn_topic_0000001863035964_ph78914314341"></a>beta</span>）torch_npu.npu.empty_cache</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001863035964_row38601116185513"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001863035964_p9860516115513"><a name="zh-cn_topic_0000001863035964_p9860516115513"></a><a name="zh-cn_topic_0000001863035964_p9860516115513"></a>（<span id="zh-cn_topic_0000001863035964_ph11300154553410"><a name="zh-cn_topic_0000001863035964_ph11300154553410"></a><a name="zh-cn_topic_0000001863035964_ph11300154553410"></a>beta</span>）torch_npu.npu.memory_stats</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001863035964_row1186031665513"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001863035964_p10860316205512"><a name="zh-cn_topic_0000001863035964_p10860316205512"></a><a name="zh-cn_topic_0000001863035964_p10860316205512"></a>（<span id="zh-cn_topic_0000001863035964_ph111981047103411"><a name="zh-cn_topic_0000001863035964_ph111981047103411"></a><a name="zh-cn_topic_0000001863035964_ph111981047103411"></a>beta</span>）torch_npu.npu.memory_stats_as_nested_dict</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001863035964_row16860116135518"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001863035964_p88601416155512"><a name="zh-cn_topic_0000001863035964_p88601416155512"></a><a name="zh-cn_topic_0000001863035964_p88601416155512"></a>（<span id="zh-cn_topic_0000001863035964_ph12169174953412"><a name="zh-cn_topic_0000001863035964_ph12169174953412"></a><a name="zh-cn_topic_0000001863035964_ph12169174953412"></a>beta</span>）torch_npu.npu.reset_accumulated_memory_stats</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001863035964_row68601916145518"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001863035964_p4860141675510"><a name="zh-cn_topic_0000001863035964_p4860141675510"></a><a name="zh-cn_topic_0000001863035964_p4860141675510"></a>（<span id="zh-cn_topic_0000001863035964_ph678145115340"><a name="zh-cn_topic_0000001863035964_ph678145115340"></a><a name="zh-cn_topic_0000001863035964_ph678145115340"></a>beta</span>）torch_npu.npu.reset_peak_memory_stats</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001863035964_row3860716175511"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001863035964_p178604162559"><a name="zh-cn_topic_0000001863035964_p178604162559"></a><a name="zh-cn_topic_0000001863035964_p178604162559"></a>（<span id="zh-cn_topic_0000001863035964_ph59721052153419"><a name="zh-cn_topic_0000001863035964_ph59721052153419"></a><a name="zh-cn_topic_0000001863035964_ph59721052153419"></a>beta</span>）torch_npu.npu.reset_max_memory_allocated</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001863035964_row886012165551"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001863035964_p1786031612559"><a name="zh-cn_topic_0000001863035964_p1786031612559"></a><a name="zh-cn_topic_0000001863035964_p1786031612559"></a>（<span id="zh-cn_topic_0000001863035964_ph1373115517349"><a name="zh-cn_topic_0000001863035964_ph1373115517349"></a><a name="zh-cn_topic_0000001863035964_ph1373115517349"></a>beta</span>）torch_npu.npu.reset_max_memory_cached</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001863035964_row286091645515"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001863035964_p9860111655513"><a name="zh-cn_topic_0000001863035964_p9860111655513"></a><a name="zh-cn_topic_0000001863035964_p9860111655513"></a>（<span id="zh-cn_topic_0000001863035964_ph0844859143419"><a name="zh-cn_topic_0000001863035964_ph0844859143419"></a><a name="zh-cn_topic_0000001863035964_ph0844859143419"></a>beta</span>）torch_npu.npu.memory_allocated</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001863035964_row286071611551"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001863035964_p10860101655517"><a name="zh-cn_topic_0000001863035964_p10860101655517"></a><a name="zh-cn_topic_0000001863035964_p10860101655517"></a>（<span id="zh-cn_topic_0000001863035964_ph128776112351"><a name="zh-cn_topic_0000001863035964_ph128776112351"></a><a name="zh-cn_topic_0000001863035964_ph128776112351"></a>beta</span>）torch_npu.npu.max_memory_allocated</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001863035964_row78608164553"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001863035964_p18603168555"><a name="zh-cn_topic_0000001863035964_p18603168555"></a><a name="zh-cn_topic_0000001863035964_p18603168555"></a>（<span id="zh-cn_topic_0000001863035964_ph2032720410358"><a name="zh-cn_topic_0000001863035964_ph2032720410358"></a><a name="zh-cn_topic_0000001863035964_ph2032720410358"></a>beta</span>）torch_npu.npu.memory_reserved</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001863035964_row1686071675513"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001863035964_p5860121613559"><a name="zh-cn_topic_0000001863035964_p5860121613559"></a><a name="zh-cn_topic_0000001863035964_p5860121613559"></a>（<span id="zh-cn_topic_0000001863035964_ph3247476355"><a name="zh-cn_topic_0000001863035964_ph3247476355"></a><a name="zh-cn_topic_0000001863035964_ph3247476355"></a>beta</span>）torch_npu.npu.max_memory_reserved</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001863035964_row1486051675515"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001863035964_p48601516195510"><a name="zh-cn_topic_0000001863035964_p48601516195510"></a><a name="zh-cn_topic_0000001863035964_p48601516195510"></a>（<span id="zh-cn_topic_0000001863035964_ph6190189103516"><a name="zh-cn_topic_0000001863035964_ph6190189103516"></a><a name="zh-cn_topic_0000001863035964_ph6190189103516"></a>beta</span>）torch_npu.npu.memory_cached</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001863035964_row0860416105516"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001863035964_p15860151685516"><a name="zh-cn_topic_0000001863035964_p15860151685516"></a><a name="zh-cn_topic_0000001863035964_p15860151685516"></a>（<span id="zh-cn_topic_0000001863035964_ph188631121350"><a name="zh-cn_topic_0000001863035964_ph188631121350"></a><a name="zh-cn_topic_0000001863035964_ph188631121350"></a>beta</span>）torch_npu.npu.max_memory_cached</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001863035964_row186031675517"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001863035964_p486041618550"><a name="zh-cn_topic_0000001863035964_p486041618550"></a><a name="zh-cn_topic_0000001863035964_p486041618550"></a>（<span id="zh-cn_topic_0000001863035964_ph844815154352"><a name="zh-cn_topic_0000001863035964_ph844815154352"></a><a name="zh-cn_topic_0000001863035964_ph844815154352"></a>beta</span>）torch_npu.npu.memory_snapshot</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001863035964_row10860101635512"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001863035964_p1486012165555"><a name="zh-cn_topic_0000001863035964_p1486012165555"></a><a name="zh-cn_topic_0000001863035964_p1486012165555"></a>（<span id="zh-cn_topic_0000001863035964_ph34464179352"><a name="zh-cn_topic_0000001863035964_ph34464179352"></a><a name="zh-cn_topic_0000001863035964_ph34464179352"></a>beta</span>）torch_npu.npu.memory_summary</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001863035964_row10860101635518"><td class="cellrowborder" width="63.61%" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001863035964_p1486012165556"><a name="zh-cn_topic_0000001863035964_p1486012165556"></a><a name="zh-cn_topic_0000001863035964_p1486012165556"></a><a href="torch_npu-npu-empty_virt_addr_cache.md">torch_npu.npu.empty_virt_addr_cache</a></p>
</td>
<td class="cellrowborder" valign="top" width="36.39%" headers="mcps1.2.3.1.2 "><p id="p26648741511"><a name="p26648741511"></a><a name="p26648741511"></a>轻量化的缓存释放接口，对应于torch.npu.empty_cache。只释放虚拟内存，解除空闲内存段的虚拟地址映射，保留物理内存供后续复用。需启用expandable_segments。</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001863035964_row1933424017243"><td class="cellrowborder" valign="top" width="63.61%" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001863035964_p7819165411224"><a name="zh-cn_topic_0000001863035964_p7819165411224"></a><a name="zh-cn_topic_0000001863035964_p7819165411224"></a>torch_npu.npu.NPUPluggableAllocator</p>
</td>
<td class="cellrowborder" valign="top" width="36.39%" headers="mcps1.2.3.1.2 "><p id="zh-cn_topic_0000001863035964_p172891387259"><a name="zh-cn_topic_0000001863035964_p172891387259"></a><a name="zh-cn_topic_0000001863035964_p172891387259"></a>从so文件加载的NPU内存分配器。该接口涉及高危操作，使用请参考<a href="torch-npu-npu-NPUPluggableAllocator.md">torch_npu.npu.NPUPluggableAllocator</a>。</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001863035964_row12478193618244"><td class="cellrowborder" valign="top" width="63.61%" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001863035964_p681913541224"><a name="zh-cn_topic_0000001863035964_p681913541224"></a><a name="zh-cn_topic_0000001863035964_p681913541224"></a>torch_npu.npu.change_current_allocator</p>
</td>
<td class="cellrowborder" valign="top" width="36.39%" headers="mcps1.2.3.1.2 "><p id="zh-cn_topic_0000001863035964_p75031810165517"><a name="zh-cn_topic_0000001863035964_p75031810165517"></a><a name="zh-cn_topic_0000001863035964_p75031810165517"></a>更改使用的内存分配器。该接口涉及高危操作，使用请参考<a href="torch-npu-npu-change_current_allocator.md">torch_npu.npu.change_current_allocator</a>。</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001863035964_row10860101635520"><td class="cellrowborder" width="63.61%" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001863035964_p1486012165527"><a name="zh-cn_topic_0000001863035964_p1486012165527"></a><a name="zh-cn_topic_0000001863035964_p1486012165527"></a><a href="torch_npu-npu-host_empty_cache.md">torch_npu.npu.host_empty_cache</a></p>
</td>
<td class="cellrowborder" valign="top" width="36.39%" headers="mcps1.2.3.1.2 "><p id="p26648741511"><a name="p26648741511"></a><a name="p26648741511"></a>释放当前由缓存持有的所有未占用的Host物理内存。</p>
</td>
</tr>
</tbody>
</table>

**表6** AOE API

| API名称 | 说明 |
| --- | --- |
| [（beta）torch_npu.npu.set_aoe](（beta）torch_npu-npu-set_aoe.md) | 启用AOE（Ascend Optimization Engine，昇腾调优引擎）调优。 |

**表7** Profiler API

| API名称 | 说明 |
| --- | --- |
| [torch_npu.npu.mstx](torch_npu-npu-mstx.md) | 获取MSTX打点接口对象，用于在Profiler性能分析中标记自定义打点事件，支持标记瞬时事件与区间事件。 |
| [torch_npu.npu.mstx.mark](torch_npu-npu-mstx-mark.md) | 标记瞬时事件。 |
| [torch_npu.npu.mstx.range_push](torch_npu-npu-mstx-range_push.md) | 标识打点开始，线程级。 |
| [torch_npu.npu.mstx.range_pop](torch_npu-npu-mstx-range_pop.md) | 标识打点结束，线程级。 |
| [torch_npu.npu.mstx.range_start](torch_npu-npu-mstx-range_start.md) | 标识打点开始，进程级。 |
| [torch_npu.npu.mstx.range_end](torch_npu-npu-mstx-range_end.md) | 标识打点结束，进程级。 |
| [torch_npu.npu.mstx.annotate](torch_npu-npu-mstx-annotate.md) | API级别的打点，可自定义选择目标代码段或目标函数进行耗时采集。 |
| [torch_npu.npu.mstx.mstx_range](torch_npu-npu-mstx-mstx_range.md) | mstx_range装饰器，用来采集被装饰函数的range执行耗时。 |

**表8** torch_npu Storage API

<a name="table15668753173210"></a>
<table><thead align="left"><tr id="zh-cn_topic_0000001835257369_row12327105314411"><th class="cellrowborder" valign="top" width="55.25%" id="mcps1.2.3.1.1"><p id="zh-cn_topic_0000001835257369_p43277535444"><a name="zh-cn_topic_0000001835257369_p43277535444"></a><a name="zh-cn_topic_0000001835257369_p43277535444"></a>API名称</p>
</th>
<th class="cellrowborder" valign="top" width="44.75%" id="mcps1.2.3.1.2"><p id="zh-cn_topic_0000001835257369_p11327125394418"><a name="zh-cn_topic_0000001835257369_p11327125394418"></a><a name="zh-cn_topic_0000001835257369_p11327125394418"></a>说明</p>
</th>
</tr>
</thead>
<tbody><tr id="zh-cn_topic_0000001835257369_row16495752115611"><td class="cellrowborder" valign="top" width="55.25%" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001835257369_p7524101655810"><a name="zh-cn_topic_0000001835257369_p7524101655810"></a><a name="zh-cn_topic_0000001835257369_p7524101655810"></a>torch_npu.npu.BoolStorage</p>
</td>
<td class="cellrowborder" rowspan="9" valign="top" width="44.75%" headers="mcps1.2.3.1.2 "><p id="zh-cn_topic_0000001835257369_p8060118"><a name="zh-cn_topic_0000001835257369_p8060118"></a><a name="zh-cn_topic_0000001835257369_p8060118"></a>功能和调用方式与torch.Storage相同，具体请参考<a href="https://pytorch.org/docs/stable/storage.html#" target="_blank" rel="noopener noreferrer">https://pytorch.org/docs/stable/storage.html#</a>。</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001835257369_row134951052155613"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001835257369_p16191172114583"><a name="zh-cn_topic_0000001835257369_p16191172114583"></a><a name="zh-cn_topic_0000001835257369_p16191172114583"></a>torch_npu.npu.ByteStorage</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001835257369_row10495145210565"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001835257369_p9495175211563"><a name="zh-cn_topic_0000001835257369_p9495175211563"></a><a name="zh-cn_topic_0000001835257369_p9495175211563"></a>torch_npu.npu.ShortStorage</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001835257369_row17495195275616"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001835257369_p8495252135612"><a name="zh-cn_topic_0000001835257369_p8495252135612"></a><a name="zh-cn_topic_0000001835257369_p8495252135612"></a>torch_npu.npu.LongStorage</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001835257369_row18006055911"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001835257369_p07506945914"><a name="zh-cn_topic_0000001835257369_p07506945914"></a><a name="zh-cn_topic_0000001835257369_p07506945914"></a>torch_npu.npu.IntStorage</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001835257369_row14341175718581"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001835257369_p03411057145811"><a name="zh-cn_topic_0000001835257369_p03411057145811"></a><a name="zh-cn_topic_0000001835257369_p03411057145811"></a>torch_npu.npu.HalfStorage</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001835257369_row14341115716584"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001835257369_p734119575584"><a name="zh-cn_topic_0000001835257369_p734119575584"></a><a name="zh-cn_topic_0000001835257369_p734119575584"></a>torch_npu.npu.CharStorage</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001835257369_row149709474586"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001835257369_p69703478581"><a name="zh-cn_topic_0000001835257369_p69703478581"></a><a name="zh-cn_topic_0000001835257369_p69703478581"></a>torch_npu.npu.DoubleStorage</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001835257369_row5813195115817"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="zh-cn_topic_0000001835257369_p9813125165810"><a name="zh-cn_topic_0000001835257369_p9813125165810"></a><a name="zh-cn_topic_0000001835257369_p9813125165810"></a>torch_npu.npu.FloatStorage</p>
</td>
</tr>
</tbody>
</table>

**表9** NPU Tensor API（beta）

<a name="table1576442216332"></a>
<table><thead align="left"><tr id="zh-cn_topic_0000001835257345_row74720376177"><th class="cellrowborder" valign="top" width="26.75%" id="mcps1.2.5.1.1"><p id="zh-cn_topic_0000001835257345_p18161141918211"><a name="zh-cn_topic_0000001835257345_p18161141918211"></a><a name="zh-cn_topic_0000001835257345_p18161141918211"></a>PyTorch原生API名称</p>
</th>
<th class="cellrowborder" valign="top" width="30.349999999999998%" id="mcps1.2.5.1.2"><p id="zh-cn_topic_0000001835257345_p3164023235"><a name="zh-cn_topic_0000001835257345_p3164023235"></a><a name="zh-cn_topic_0000001835257345_p3164023235"></a>NPU形式名称</p>
</th>
<th class="cellrowborder" valign="top" width="6.22%" id="mcps1.2.5.1.3"><p id="zh-cn_topic_0000001835257345_p216112194214"><a name="zh-cn_topic_0000001835257345_p216112194214"></a><a name="zh-cn_topic_0000001835257345_p216112194214"></a>是否支持</p>
</th>
<th class="cellrowborder" valign="top" width="36.68%" id="mcps1.2.5.1.4"><p id="zh-cn_topic_0000001835257345_p151413620217"><a name="zh-cn_topic_0000001835257345_p151413620217"></a><a name="zh-cn_topic_0000001835257345_p151413620217"></a>参考链接</p>
</th>
</tr>
</thead>
<tbody><tr id="zh-cn_topic_0000001835257345_row16728461210"><td class="cellrowborder" valign="top" width="26.75%" headers="mcps1.2.5.1.1 "><p id="zh-cn_topic_0000001835257345_p137218461814"><a name="zh-cn_topic_0000001835257345_p137218461814"></a><a name="zh-cn_topic_0000001835257345_p137218461814"></a>torch.cuda.DoubleTensor</p>
</td>
<td class="cellrowborder" valign="top" width="30.349999999999998%" headers="mcps1.2.5.1.2 "><p id="zh-cn_topic_0000001835257345_p1996044910114"><a name="zh-cn_topic_0000001835257345_p1996044910114"></a><a name="zh-cn_topic_0000001835257345_p1996044910114"></a>torch_npu.npu.DoubleTensor</p>
</td>
<td class="cellrowborder" valign="top" width="6.22%" headers="mcps1.2.5.1.3 "><p id="zh-cn_topic_0000001835257345_p27215465118"><a name="zh-cn_topic_0000001835257345_p27215465118"></a><a name="zh-cn_topic_0000001835257345_p27215465118"></a>是</p>
</td>
<td class="cellrowborder" rowspan="9" valign="top" width="36.68%" headers="mcps1.2.5.1.4 "><p id="zh-cn_topic_0000001835257345_p225252418262"><a name="zh-cn_topic_0000001835257345_p225252418262"></a><a name="zh-cn_topic_0000001835257345_p225252418262"></a><a href="https://pytorch.org/docs/stable/tensors.html#data-types" target="_blank" rel="noopener noreferrer">https://pytorch.org/docs/stable/tensors.html#data-types</a></p>
</td>
</tr>
<tr id="zh-cn_topic_0000001835257345_row47210461517"><td class="cellrowborder" valign="top" headers="mcps1.2.5.1.1 "><p id="zh-cn_topic_0000001835257345_p4725461314"><a name="zh-cn_topic_0000001835257345_p4725461314"></a><a name="zh-cn_topic_0000001835257345_p4725461314"></a>torch.cuda.ShortTensor</p>
</td>
<td class="cellrowborder" valign="top" headers="mcps1.2.5.1.2 "><p id="zh-cn_topic_0000001835257345_p49600493114"><a name="zh-cn_topic_0000001835257345_p49600493114"></a><a name="zh-cn_topic_0000001835257345_p49600493114"></a>torch_npu.npu.ShortTensor</p>
</td>
<td class="cellrowborder" valign="top" headers="mcps1.2.5.1.3 "><p id="zh-cn_topic_0000001835257345_p772146719"><a name="zh-cn_topic_0000001835257345_p772146719"></a><a name="zh-cn_topic_0000001835257345_p772146719"></a>是</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001835257345_row19728461116"><td class="cellrowborder" valign="top" headers="mcps1.2.5.1.1 "><p id="zh-cn_topic_0000001835257345_p19728461012"><a name="zh-cn_topic_0000001835257345_p19728461012"></a><a name="zh-cn_topic_0000001835257345_p19728461012"></a>torch.cuda.CharTensor</p>
</td>
<td class="cellrowborder" valign="top" headers="mcps1.2.5.1.2 "><p id="zh-cn_topic_0000001835257345_p109609491714"><a name="zh-cn_topic_0000001835257345_p109609491714"></a><a name="zh-cn_topic_0000001835257345_p109609491714"></a>torch_npu.npu.CharTensor</p>
</td>
<td class="cellrowborder" valign="top" headers="mcps1.2.5.1.3 "><p id="zh-cn_topic_0000001835257345_p8724460120"><a name="zh-cn_topic_0000001835257345_p8724460120"></a><a name="zh-cn_topic_0000001835257345_p8724460120"></a>是</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001835257345_row47317466110"><td class="cellrowborder" valign="top" headers="mcps1.2.5.1.1 "><p id="zh-cn_topic_0000001835257345_p1873154618118"><a name="zh-cn_topic_0000001835257345_p1873154618118"></a><a name="zh-cn_topic_0000001835257345_p1873154618118"></a>torch.cuda.ByteTensor</p>
</td>
<td class="cellrowborder" valign="top" headers="mcps1.2.5.1.2 "><p id="zh-cn_topic_0000001835257345_p1896013491711"><a name="zh-cn_topic_0000001835257345_p1896013491711"></a><a name="zh-cn_topic_0000001835257345_p1896013491711"></a>torch_npu.npu.ByteTensor</p>
</td>
<td class="cellrowborder" valign="top" headers="mcps1.2.5.1.3 "><p id="zh-cn_topic_0000001835257345_p11739461719"><a name="zh-cn_topic_0000001835257345_p11739461719"></a><a name="zh-cn_topic_0000001835257345_p11739461719"></a>是</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001835257345_row1509152312215"><td class="cellrowborder" valign="top" headers="mcps1.2.5.1.1 "><p id="zh-cn_topic_0000001835257345_p5471124912115"><a name="zh-cn_topic_0000001835257345_p5471124912115"></a><a name="zh-cn_topic_0000001835257345_p5471124912115"></a>torch.cuda.FloatTensor</p>
</td>
<td class="cellrowborder" valign="top" headers="mcps1.2.5.1.2 "><p id="zh-cn_topic_0000001835257345_p195091923112118"><a name="zh-cn_topic_0000001835257345_p195091923112118"></a><a name="zh-cn_topic_0000001835257345_p195091923112118"></a>torch_npu.npu.FloatTensor</p>
</td>
<td class="cellrowborder" valign="top" headers="mcps1.2.5.1.3 "><p id="zh-cn_topic_0000001835257345_p155091223162115"><a name="zh-cn_topic_0000001835257345_p155091223162115"></a><a name="zh-cn_topic_0000001835257345_p155091223162115"></a>是</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001835257345_row16510192372120"><td class="cellrowborder" valign="top" headers="mcps1.2.5.1.1 "><p id="zh-cn_topic_0000001835257345_p8471144914219"><a name="zh-cn_topic_0000001835257345_p8471144914219"></a><a name="zh-cn_topic_0000001835257345_p8471144914219"></a>torch.cuda.HalfTensor</p>
</td>
<td class="cellrowborder" valign="top" headers="mcps1.2.5.1.2 "><p id="zh-cn_topic_0000001835257345_p155102231215"><a name="zh-cn_topic_0000001835257345_p155102231215"></a><a name="zh-cn_topic_0000001835257345_p155102231215"></a>torch_npu.npu.HalfTensor</p>
</td>
<td class="cellrowborder" valign="top" headers="mcps1.2.5.1.3 "><p id="zh-cn_topic_0000001835257345_p951012235213"><a name="zh-cn_topic_0000001835257345_p951012235213"></a><a name="zh-cn_topic_0000001835257345_p951012235213"></a>是</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001835257345_row17861230162113"><td class="cellrowborder" valign="top" headers="mcps1.2.5.1.1 "><p id="zh-cn_topic_0000001835257345_p9584195616219"><a name="zh-cn_topic_0000001835257345_p9584195616219"></a><a name="zh-cn_topic_0000001835257345_p9584195616219"></a>torch.cuda.IntTensor</p>
</td>
<td class="cellrowborder" valign="top" headers="mcps1.2.5.1.2 "><p id="zh-cn_topic_0000001835257345_p158615305219"><a name="zh-cn_topic_0000001835257345_p158615305219"></a><a name="zh-cn_topic_0000001835257345_p158615305219"></a>torch_npu.npu.IntTensor</p>
</td>
<td class="cellrowborder" valign="top" headers="mcps1.2.5.1.3 "><p id="zh-cn_topic_0000001835257345_p5861530152110"><a name="zh-cn_topic_0000001835257345_p5861530152110"></a><a name="zh-cn_topic_0000001835257345_p5861530152110"></a>是</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001835257345_row8752162662111"><td class="cellrowborder" valign="top" headers="mcps1.2.5.1.1 "><p id="zh-cn_topic_0000001835257345_p95841156132111"><a name="zh-cn_topic_0000001835257345_p95841156132111"></a><a name="zh-cn_topic_0000001835257345_p95841156132111"></a>torch.cuda.BoolTensor</p>
</td>
<td class="cellrowborder" valign="top" headers="mcps1.2.5.1.2 "><p id="zh-cn_topic_0000001835257345_p1575212662118"><a name="zh-cn_topic_0000001835257345_p1575212662118"></a><a name="zh-cn_topic_0000001835257345_p1575212662118"></a>torch_npu.npu.BoolTensor</p>
</td>
<td class="cellrowborder" valign="top" headers="mcps1.2.5.1.3 "><p id="zh-cn_topic_0000001835257345_p13752162642116"><a name="zh-cn_topic_0000001835257345_p13752162642116"></a><a name="zh-cn_topic_0000001835257345_p13752162642116"></a>是</p>
</td>
</tr>
<tr id="zh-cn_topic_0000001835257345_row97533261212"><td class="cellrowborder" valign="top" headers="mcps1.2.5.1.1 "><p id="zh-cn_topic_0000001835257345_p6753182613210"><a name="zh-cn_topic_0000001835257345_p6753182613210"></a><a name="zh-cn_topic_0000001835257345_p6753182613210"></a>torch.cuda.LongTensor</p>
</td>
<td class="cellrowborder" valign="top" headers="mcps1.2.5.1.2 "><p id="zh-cn_topic_0000001835257345_p775314269219"><a name="zh-cn_topic_0000001835257345_p775314269219"></a><a name="zh-cn_topic_0000001835257345_p775314269219"></a>torch_npu.npu.LongTensor</p>
</td>
<td class="cellrowborder" valign="top" headers="mcps1.2.5.1.3 "><p id="zh-cn_topic_0000001835257345_p975372632115"><a name="zh-cn_topic_0000001835257345_p975372632115"></a><a name="zh-cn_topic_0000001835257345_p975372632115"></a>是</p>
</td>
</tr>
</tbody>
</table>
