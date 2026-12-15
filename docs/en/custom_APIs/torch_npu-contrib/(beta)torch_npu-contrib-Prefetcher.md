# (beta) torch_npu.contrib.Prefetcher

## Supported Products

<!-- npu="A3" id1 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2 -->
<!-- npu="310p" id3 -->
- <term>Atlas inference products</term>: Supported
<!-- end id3 -->
<!-- npu="910" id4 -->
- <term>Atlas training products</term>: Supported
<!-- end id4 -->

## Prototype

```python
torch_npu.contrib.Prefetcher(loader, stream=None)
```

## Function

Provides a data prefetcher on NPU devices. It is mainly used to optimize the data loading process and improve training efficiency.

## Parameters

- **`loader`** (`torch.utils.data.DataLoader or DataLoader-like iterator`): Required. Preprocessed input data.
- **`stream`** (`torch.npu.Stream`): Optional. The default value is `None`. Due to NPU memory management constraints, specify a stream to prevent memory leaks if the prefetcher is initialized repeatedly during training. If the prefetcher is initialized only once, omit this parameter. A stream is created automatically.

## Member Functions

The `next()` method returns the next batch of `(input, target)`. After the data loader is exhausted, it returns `(None, None)`.

## Example

```python
>>> import torch
>>> import torch_npu
>>> from torch_npu.contrib import Prefetcher
>>> # Create DataLoader
>>> dataset = torch.utils.data.TensorDataset(torch.randn(100, 3, 224, 224), torch.randint(0, 10, (100,)))
>>> loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)
>>> # Initialize Prefetcher (only initialize once, no need to specify stream)
>>> prefetcher = Prefetcher(loader)
>>> # Iteratively fetch data
>>> input, target = prefetcher.next()
>>> while input is not None:
...     # Perform training operations on input and target
...     input, target = prefetcher.next()
>>> # When reinitializing the Prefetcher (for example, for multi-epoch training), specify the stream to prevent memory leaks
>>> stream = torch.npu.Stream()
>>> for epoch in range(10):
...     prefetcher = Prefetcher(loader, stream=stream)
...     input, target = prefetcher.next()
...     while input is not None:
...         # Perform training operations on input and target
...         input, target = prefetcher.next()
```
