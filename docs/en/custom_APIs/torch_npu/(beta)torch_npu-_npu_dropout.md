# (beta) torch\_npu.\_npu\_dropout

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term>: Supported
<!-- end id3 -->
<!-- npu="310p" id4 -->
- <term>Atlas inference products</term>: Supported
<!-- end id4 -->
<!-- npu="910" id5 -->
- <term>Atlas training products</term>: Supported
<!-- end id5 -->

## Function

- This API generates a dropout mask based on the seed and offset of the default NPU random number generator, and there is no need to pass in a seed when calling it.
- This API performs the dropout operation during the training process: it randomly sets elements in the input tensor to zero with probability p, and scales the elements that are not set to zero by 1/(1-p) to keep the expected value unchanged.

## Prototype

```python
torch_npu._npu_dropout(self, p) -> (Tensor, Tensor)
```

## Parameters

- **`self`** (`Tensor`): Required. Input tensor. Supported data types are `torch.float16`, `torch.float32`, and `torch.bfloat16`. Shapes from 0 to 8 dimensions are supported.
- **`p`** (`float`): Required. Drop probability, value range \[0, 1\].

## Return Values

- **`out`** (`Tensor`): The output result after dropout, with the same shape and dtype as the input `self`.
- **`mask`** (`Tensor`): A randomly generated mask tensor with dtype `torch.uint8`, used for backpropagation.

## Constraints

- This API supports inference and training scenarios.
- This API supports single-operator mode.

<!-- npu="950" id6 -->
- On Ascend 950PR&950DT products, this API supports graph mode calls.
<!-- end id6 -->

## Example

Example applies dropout on NPU tensors, and the API returns the computation result and the corresponding mask.

- Single-operator call

    ```python
    import torch
    import torch_npu
    input = torch.tensor([1.,2.,3.,4.]).npu()
    prob = 0.3
    output, mask = torch_npu._npu_dropout(input, prob)
    ```

<!-- npu="950" id7 -->
- Graph mode invocation: (Only applicable to Ascend 950PR&950DT products)

    ```python
    import torch
    import torch_npu
    import torchair


    class Model(torch.nn.Module):
        def forward(self, x):
            return torch_npu._npu_dropout(x, 0.9)


    model = torch.compile(Model().npu(), backend=torchair.get_npu_backend())
    x = torch.randn(4, 8, 16, device="npu")
    output, mask = model(x)
    print(output.shape, mask.shape)
    ```
<!-- end id7 -->
