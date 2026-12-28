# (beta) at_npu::native::npu_dropout_gen_mask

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

Generates a random mask based on the probability `p` during training, which is used to set elements to zero.

## Definition File

third_party/op-plugin/op_plugin/include/ops.h

## Prototype

```cpp
at::Tensor npu_dropout_gen_mask(const at::Tensor &self, at::IntArrayRef size, double p, int64_t seed, int64_t offset, c10::optional<bool> parallel, c10::optional<bool> sync);
```

## Parameters

- **`self`** (`Tensor`): The input tensor.
- **`size`** (`IntArrayRef`): The shape of the tensor to which the mask will be applied. The number of elements is calculated by multiplying across dimensions, then rounded up to 128-bit alignment, with every 8 bits packed into one uint8 element.
- **`p`** (`double`): The probability of setting an element to zero, with a value range of [0, 1].
- **`seed`** (`int64_t`): The seed for the random number, affects the generated random number sequence.
- **`offset`** (`int64_t`): The offset of the random number, affecting the position of the generated random number sequence.
- **`parallel`** (`bool`): Optional. Generates masks on the secondary stream when `true`; uses the current stream when `false`. Defaults to `true` if not specified.
- **`sync`** (`bool`): Optional. Defaults to `false` if not specified. This parameter is read only when `parallel` is `true`. If set to `true`, synchronizes the original computation stream; if set to `false`, no such synchronization is performed.
