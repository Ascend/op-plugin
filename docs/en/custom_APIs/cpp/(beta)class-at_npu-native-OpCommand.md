# (beta) class at_npu::native::OpCommand

## Supported Products

<!-- npu="910" id1 -->
- <term>Atlas training products</term>: Supported
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id3 -->
<!-- npu="310p" id4 -->
- <term>Atlas inference products</term>: Supported
<!-- end id4 -->

## Function

`OpCommand` is a class that encapsulates the calls to underlying operators and implements the related functions for calling operators on NPU devices.

## Definition File

`torch_npu/csrc/framework/OpCommand.h`

## Member Functions

- **at_npu::native::OpCommand::OpCommand()**

    Constructs an `OpCommand` object.

- **at_npu::native::OpCommand::\~OpCommand()**

    Destroys the `OpCommand` object.

- **at_npu::native::OpCommand& at_npu::native::OpCommand::Name(const string& name)**

    Sets the name of the operator to execute. The return type is `OpCommand&`.

    **`name`** (`string`): Operator name.

- **at_npu::native::OpCommand& at_npu::native::OpCommand::SetCustomHandler(PROC_FUNC func)**

    Sets a custom handler for `OpCommand`. The return type is `OpCommand&`.

    **`func`** (`PROC_FUNC`): Custom handler.

- **at_npu::native::OpCommand& at_npu::native::OpCommand::DynamicInputReg(DynamicInputRegFunc func, DyNumAndIndex num_and_index)**

    Registers a dynamic input method for `OpCommand`. The return type is `OpCommand&`.

    **`func`** (`DynamicInputRegFunc`): Dynamic input method to register.

    **`num_and_index`** (`DyNumAndIndex`): Identifier to register.

- **at_npu::native::OpCommand& at_npu::native::OpCommand::Expect(UnifiedResult unified_result)**

    Sets the expected result format for `OpCommand`. The return type is `OpCommand&`.

    **`unified_result`** (`UnifiedResult`): Expected result, including its type, shape, and definition state.

- **at_npu::native::OpCommand& at_npu::native::OpCommand::Input()**

    Creates an empty input for `OpCommand`. The return type is `OpCommand&`.

- **at_npu::native::OpCommand& at_npu::native::OpCommand::Input(const at::Tensor& input, const string& descName = "", const c10::optional\<aclFormat>& sensitive_format = c10::nullopt, const string& realData = "")**

    Adds a tensor input to `OpCommand`. The tensor must be contiguous. The return type is `OpCommand&`.

    **`input`** (`Tensor`): Input tensor. It must be contiguous.

    **`descName`** (`string`): Name description.

    **`sensitive_format`** (`aclFormat`): Optional. Specific format requirement.

    **`realData`** (`string`): Actual data type.

- **at_npu::native::OpCommand& at_npu::native::OpCommand::InputWithoutContiguous(const at::Tensor& input, const string& descName = "", const string& realData = "")**

    Adds a tensor input to `OpCommand` without requiring contiguity. The return type is `OpCommand&`.

    **`input`** (`Tensor`): Input tensor.

    **`descName`** (`string`): Name description.

    **`realData`** (`string`): Actual data type.

- **template \<typename T> at_npu::native::OpCommand& at_npu::native::OpCommand::Input(const c10::ArrayRef\<T>& dimListRef, at::IntArrayRef realShape, at::ScalarType toType, CompileType compileType = CompileType::MEMORY_HOST_COMPILE_DEPENDENT, const string& realDtype = "", const string& descName = "")**

    Adds an array input to `OpCommand`. The array is usually provided on the CPU side, and the implementation performs H2D transfer. The return type is `OpCommand&`.

    **`dimListRef`** (`ArrayRef`): Input array.

    **`realShape`** (`IntArrayRef`): Input shape.

    **`toType`** (`ScalarType`): Target type.

    **`compileType`** (`CompileType`): Compilation type.

    **`realDtype`** (`string`): The actual data type.

    **`descName`** (`string`): Name description.

- **at_npu::native::OpCommand& at_npu::native::OpCommand::Input(const c10::IntArrayRef& dimListRef, at::ScalarType toType = at::kLong, CompileType compileType = CompileType::MEMORY_HOST_COMPILE_DEPENDENT, const string& realDtype = "", const string& descName = "")**

    Adds an integer array input to `OpCommand`. The array is usually provided on the CPU side, and the implementation performs H2D transfer. The return type is `OpCommand&`.

    **`dimListRef`** (`IntArrayRef`): Input integer array.

    **`toType`** (`ScalarType`): Target type.

    **`compileType`** (`CompileType`): Compilation type.

    **`realDtype`** (`string`): The actual data type.

    **`descName`** (`string`): Name description.

- **at_npu::native::OpCommand& at_npu::native::OpCommand::Input(const c10::ArrayRef\<double>& dimListRef, at::IntArrayRef realShape, at::ScalarType toType = at::kDouble, CompileType compileType = CompileType::MEMORY_HOST_COMPILE_DEPENDENT, const string& realDtype = "")**

    Adds a floating-point array input to `OpCommand`. The array is usually provided on the CPU side, and the implementation performs H2D transfer. The return type is `OpCommand&`.

    **`dimListRef`** (`ArrayRef`): Input floating-point array.

    **`realShape`** (`IntArrayRef`): Input shape.

    **`toType`** (`ScalarType`): Target type.

    **`compileType`** (`CompileType`): Compilation type.

    **`realDtype`** (`string`): The actual data type.

- **at_npu::native::OpCommand& at_npu::native::OpCommand::Input(const c10::Scalar& input, const at::ScalarType type, CompileType compileType = CompileType::MEMORY_HOST_COMPILE_INDEPENDENT)**

    Adds a scalar input to `OpCommand`. The implementation performs H2D transfer. The return type is `OpCommand&`.

    **`input`** (`Scalar`): Input scalar reference.

    **`type`** (`ScalarType`): Target type.

    **`compileType`** (`CompileType`): Compilation type.

- **at_npu::native::OpCommand& at_npu::native::OpCommand::Inputs(const at::TensorList& inputs)**

    Adds a tensor list input to `OpCommand`. The return type is `OpCommand&`.

    **`inputs`** (`TensorList`): Input tensor list reference.

- **at_npu::native::OpCommand& at_npu::native::OpCommand::InputScalarToNPUTensor(const c10::Scalar& input, const at::ScalarType type)**

    Adds a scalar input to `OpCommand`. The return type is `OpCommand&`.

    **`input`** (`Scalar`): Input scalar reference.

    **`type`** (`ScalarType`): Target type.

- **at_npu::native::OpCommand& at_npu::native::OpCommand::Output(at::Tensor& output, const string& descName = "", const c10::optional\<aclFormat>& sensitive_format = c10::nullopt, const string& realType = "")**

    Adds a tensor output to `OpCommand`. The return type is `OpCommand&`.

    **`output`** (`Tensor`): Output tensor reference.

    **`descName`** (`string`): Name description.

    **`sensitive_format`** (`aclFormat`): Optional. Specific format requirement.

    **`realType`** (`string`): The actual data type.

- **template \<typename dataType> at_npu::native::OpCommand& at_npu::native::OpCommand::Attr(const string& name, dataType value)**

    Sets an attribute for `OpCommand`. The return type is `OpCommand&`.

    **`name`** (`string`): Constant reference to the attribute name.

    **`value`** (`dataType`): Attribute value.

- **template \<typename dataType> at_npu::native::OpCommand& at_npu::native::OpCommand::Attr(const string& name, dataType value, bool cond)**

    Sets an attribute for `OpCommand` when `cond` is `true`. The return type is `OpCommand&`.

    **`name`** (`string`): Constant reference to the attribute name.

    **`value`** (`dataType`): Attribute value.

    **`cond`** (`bool`): Condition that determines whether to set the attribute. If `false`, the attribute is not set.

- **void at_npu::native::OpCommand::Run()**

    Executes the operator configured by `OpCommand`.

- **at_npu::native::OpCommand& at_npu::native::OpCommand::Sync(c10::SmallVector<int64_t, N\>& sync_index)**

    Sets the synchronization indices for `OpCommand`. The return type is `OpCommand&`.

    **`sync_index`** (`SmallVector<int64_t, N>`): Reference to the indices to synchronize.

- **at_npu::native::OpCommand& at_npu::native::OpCommand::Sync()**

    Synchronizes `OpCommand` and waits until the stream completes.
