# torch\_npu.npu\_top\_k\_top\_p\_sample

## Supported Products

<!-- npu="A3" id1 -->
- <term>Atlas A3 products</term>: Supported
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 products</term>: Supported
<!-- end id2 -->

## Function

- Description
  Performs topK, topP, and minP sampling computations based on the input logit tensor `logits`, sampling parameters (`top_k`, `top_p`, `min_ps`), and random sampling weight distribution `q`. It outputs the index of the maximum logit value for each batch (`logits_select_idx`) and the logit distribution after topK and topP sampling (`logits_top_kp_select`).

  The operator includes 4 sampling algorithms that can be enabled individually, while the upstream and downstream processing relationships remain unchanged (from the original input to the final output): topK sampling, topP sampling, minP saliency sampling, no sampling / exponential sampling / multinomial random sampling. Currently, the following 12 computing scenarios are supported, as shown in the table below.

  | Computation Scenario| Top-K Sampling| Top-P Sampling| Min-P Sampling| Subsequent Processing|Remarks|
  | :-------:| :------:|:-------:|:-------:|:-------:|:-------:|
  |Argmax sampling|×|×|×|None|Selects the maximum logit value and its corresponding index for each batch in `logits`. The result is assigned to `logits_select_idx[batch, 1]`.|
  |Top-K sampling|√|×|×|None|None|
  |Top-P sampling|×|√|×|None|None|
  |qSample sampling|×|×|×|qSample|Performs exponential sampling on each batch in `logits` using `q[i]`, and sets the maximum value and its index as `logits_select_idx[batch, 1]`.|
  |Top-K-Top-P sampling|√|√|×|None|None|
  |Top-K-qSample sampling|√|×|×|qSample|None|
  |Top-K-multiNomial sampling|√|×|×|multiNomial|None|
  |topK-minP-multiNomial sampling|√|×|√|multiNomial|None|
  |topP-qSample sampling|×|√|×|qSample|None|
  |topK-topP-qSample sampling|√|√|×|qSample|Standard configuration used by the vLLM framework.|
  |topK-topP-multiNomial sampling|√|√|×|multiNomial|`min_ps` is an invalid value, but multinomial sampling is still performed.|
  |topK-topP-minP-multinomial sampling|√|√|√|multinomial|SGLang framework standard complete functionality|

- Formulas:
  The input `logits` is a logit tensor of shape `[batch, voc_size]`, where each batch corresponds to one input sequence and `voc_size` represents the uniform vocabulary size of each batch.<br>
  Each row in `logits` (`logits[batch][:]`) undergoes a different computation scenario determined by the corresponding `top_k[batch]`, `top_p[batch]`, `q[batch, :]`, and `min_ps[batch]`.<br>
  In the following descriptions, `b` and `v` represent the indices along the `batch` and `voc_size` dimensions, respectively.

  Top-K sampling
  1. A segmented topK merge sort is performed based on the segment length `v`. The topK results of block `{s-1}` are used to pre-filter the input of block `{s}`, progressively updating the topK results for each batch and reducing redundant data and computation.
  2. top_k[batch] corresponds to the k value sampled for the current batch, with a valid range of `1 <= top_k[batch] <= min(voc_size[batch], ks_max)` (`ks_max` defaults to `1024`). If top_k[batch] exceeds the valid range, the topK sampling stage for the current batch is skipped, and the sorting for the current batch is also skipped, with the input logits[batch] passed directly to the next module.<br>

  * The detailed computation process is as follows.

  * Determine whether to perform topK sampling based on the relationship between the input `top_k[b]` and `ks_max`.

  | Parameter| ≤ | Valid Range| Invalid Range|
  | :-------:| :------:|:-------:|:-------:|
  |top_k[b]|Skip topK sampling|1≤top_k≤min(voc_size,ks_max), perform topK sampling|top_k>min(voc_size,ks_max), skip topK sampling|

  * Divide the current batch into multiple segments and compute `top_k_value[b]` in a rolling manner:

    $$
    top\_k\_value[b] = {Max(top\_k[b])}_{s=1}^{\left \lceil \frac{S}{v} \right \rceil }\left \{ top\_k\_value[b]\left \{s-1 \right \} \cup \left \{ logits[b][v] \ge top\_k\_min[b][s-1] \right \} \right \}\\
    Card(top\_k\_value[b])=top\_k[b]
    $$
    Where:
    $$
    top\_k\_min[b][s] = Min(top\_k\_value[b]\left \{ s \right \})
    $$
    `v` is the fixed segment length for the rolling topK computation:

    $$
    v=8*ks\_max
    $$
    The value range of `ks_max` is [1, 1024] with a default value of `1024`, and it must be rounded up to a multiple of 8.

  * Generate the mask required for topK filtering:

    $$
    top\_k\_mask = sorted\_value>top\_k\_value
    $$

  * Sets the parts below the threshold to the default invalid value `defLogit` through a mask:

    $$
    sorted\_value[b][v]=
    \begin{cases}
    -inf & \text{top\_k\_mask[b][v]=true} \\
    sorted\_value[b][v] & \text{top\_k\_mask[b][v]=false} &
    \end{cases}
    $$

  * Here, `defLogit` depends on the input parameter attribute `Attr.optional.Bool.input_is_logits`, which controls the normalization between the input logits and the output `logits_top_kp_select`: 
    $$
    \text{defLogit} =
      \begin{cases}
      -inf, & \text{inputIsLogits} = \text{True} \\
      0, & \text{inputIsLogits} = \text{False}
      \end{cases}
    $$

  Top-P sampling

  * Normalize the sorted results if the input constraint attribute `Attr.optional.Bool.input_is_logits` is set to `True`, which is `False` by default.

    $$
    \text{logits\_sortProb} =
    \begin{cases}
    \text{softmax}(\text{logits\_sort}), & \text{inputIsLogits} = \text{True} \\
    \text{logits\_sort}, & \text{inputIsLogits} = \text{False}
    \end{cases}
    $$

  * According to the value of the input `top_p[b]`, the processing strategy of this module is as follows.

  | Parameter| ≤ | Valid Range| Invalid Range|
  | :-------:| :------:|:-------:|:-------:|
  |`top_p[b]`|Retain one token with the maximum logit value.|If `0< top_p <1`, perform topP sampling.|If `top_p ≥ 1`, skip topP sampling.|

  * If regular topP sampling is performed and the preceding topK stage has already produced sorted results, the cumulative probabilities are computed based on the topK output, and sampling is truncated according to `top_p`.

    $$
    topPMask[b] =
    \begin{cases}
    0, & \sum_{\text{topKMask}[b]}^{} \text{logits\_sortProb}[b][*] > p[b] \\
    1, & \sum_{\text{topKMask}[b]}^{} \text{logits\_sortProb}[b][*] \leq p[b]
    \end{cases}
    $$

  * If the regular top-p sampling is performed, but the preceding top-k step is skipped, then compute the top-p mask:

    $$
    topPMask[b] =
    \begin{cases}
    topKMask[b][0:GuessK], & \sum_{\text{GuessK}}^{} probValue[b][*] \ge p[b] \\
    probSum[b][v] \le 1 - p[b], & \text{others}
    \end{cases}
    $$

  * Sets the positions that need to be filtered to the default invalid value `defLogit` to obtain `logits_sort`, denoted as $sortedValue[b][v]$:

    $$
    sortedValue[b][v] =
    \begin{cases}
    defLogit & \quad \text{topPMask}[b][v] = \text{false} \\
    logits\_sortProb[b][v] & \quad \text{topPMask}[b][v] = \text{true}
    \end{cases}
    $$

  * Take the top K elements from each row of the filtered $sortedValue[b][v]$, find the original indices of these elements in the input, and consolidate them into `logits_idx`:

    $$
    logitsIdx[b][v] = Index(sortedValue[b][v] \in Logits)
    $$

  * Traverse the input `logits` according to the order of `logits_idx` to extract elements, and fill the remaining positions with `defLogit` to obtain `logitsSortMasked`.

    $$
    \text{logitsSortMasked}[b, \text{:Len}(\text{logitsIdx}[b][:])] = \text{Logits}[b, \text{logitsIdx}[b][:]]
    $$
    $$
    \text{logitsSortMasked}[b, \text{Len}(\text{logitsIdx}[b][:])\text{:}] = \text{defLogit}
    $$

  * (SGLang framework update supported) Directly use the truncated `sortedValue` as `logitsSortMasked`:

    $$
    logitsSortMasked[b,:] = sortedValue[b]
    $$

  minP sampling

  * If `min_ps[b] ∈ (0, 1)`, perform minP sampling.

    $$
    \text{logitsMax}[b] = \text{Max}(\text{logitsSortMasked}[b])
    $$
    $$
    \text{minPThd} = \text{logitsMax}[b] * \text{minPs}[b]
    $$
    $$
    \text{minPMask}[b] =
    \begin{cases}
    0, & \text{logitsSortMasked}[b] < \text{minPThd} \\
    1, & \text{logitsSortMasked}[b] \geq \text{minPThd}
    \end{cases}
    $$
    $$
    \text{logitsSortMasked}[b,:] =
    \begin{cases}
    \text{defLogit}, & \text{minPMask}[b] = 0 \\
    \text{logitsSortMasked}[b,:], & \text{minPMask}[b] = 1
    \end{cases}
    $$

  * In other cases:

    $$
    \text{logitsSortMasked}[b, :] =
    \begin{cases}
        \text{logitsSortMasked}[b, :], & \text{if } minPs[b] \leq 0 \\
        \max(\text{logitsSortMasked}[b, :]), & \text{if } minPs[b] \geq 1
    \end{cases}
    $$
    When `min_ps[b] ≥ 1`, only 1 token with the maximum logit value is retained for each batch, and all other positions are filled with `defLogit`.

  Optional output

  * If the input parameter attribute `Attr.Bool.is_need_logits=True`, the `logitsIndexMasked` after topK-topP-minP joint sampling will be used to perform `logits_top_kp_select` output.

    $$
    \text{logitsIndex}[b][v] = \text{Index}(\text{logitsSortMasked}[b][v] \in \text{Logits})
    $$
    $$
    \text{logitsIndexMasked}[b,:] = \text{logitsIndex}[b,:] * \text{topKMask}[b] * \text{topPMask}[b] * \text{minPMask}[b]
    $$
    If the topK, topP, or minP sampling stage is skipped, its corresponding mask is set to all ones.

  * `logitsIndexMasked` is then used to perform a select operation on the input `logits`, extracting the high-frequency tokens to generate the `logits_top_kp_select` output.

    $$
    \text{logitstopKpSelect}[b][v] =
    \begin{cases}
    \text{logits}[b][v], & \text{if } logitsIndexMasked[b,v] = \text{True} \\
    \text{defLogit}, & \text{if } logitsIndexMasked[b,v] = \text{False}
    \end{cases}
    $$

  Subsequent Processing

  * The input to this stage is `logitsSortMasked`, which is the combined result of the preceding topK, topP, and minP sampling stages.

  * `logitsSortMasked` must satisfy $\text{logitsSortMasked} \in (0,1)$. Configure the input constraint attribute `Attr.optional.Bool.input_is_logits` according to the actual input `logits`:

    $$
    \text{inputIsLogits} =
    \begin{cases}
    True, & \text{Logits} \notin [0,1] \\
    False, & \text{Logits} \in [0,1]
    \end{cases}
    $$
    Ensure that
    $$
    \text{probs}[b] = \text{logitsSortMasked}[b, :]
    $$
    Next, there are three modes: `None`, `qSample`, and `multiNomial`, which are controlled by passing parameters to constrain the attribute `Attr.optional.Str.post_sample`.

  * None

  * For each batch, apply `Argmax` directly to obtain the maximum element and its index, and the result is output through `gatherOut`.
    $$
    \text{logitsSelectIdx}[b] = \text{LogitsIdx}[b]\left[\text{ArgMax}(\text{probs}[b][:])\right]
    $$

  * qSample

  * First, perform exponential-distribution sampling on `probs`:

    $$
    qCnt = \text{Sum}(\text{minPMask} == 1)
    $$
    $$
    \text{probsOpt}[b] = \frac{\text{probs}[b]}{q[b, :qCnt] + \text{eps}}
    $$

  * Then, generate the output through `Argmax` and `GatherOut`:

    $$
    \text{logitsSelectIdx}[b] = \text{LogitsIdx}[b][\text{ArgMax}(\text{probsOpt}[b][:])]
    $$

  * multiNomial

  * Perform multiNomial random sampling without replacement based on the probability values in `logitsSortMasked`. One sample is selected for each batch, and the sampled result is used as the output of the current batch:

    $$
    \text{sampleIdx}[b] = \text{multiNomial}(\text{logitsSortMasked}[b,:], \text{numSamples}=1, \text{seed}[b], \text{offset}[b])
    $$
    $$
    \text{logitsSelectIdx}[b] = \text{LogitsIdx}[b][\text{sampleIdx}[b]]
    $$

  * This sampling process is based on aclnnMultinomial. For reference, see [aclnnMultinomial](https://gitcode.com/cann/ops-math/blob/master/random/stateless_sample_multinomial/docs/aclnnMultinomial.md).

  * When `post_sample="multiNomial"`, the sampled seed and offset are provided by the NPU random number generator. If `generator` is not passed, the default NPU random number generator is used.

## Prototype

```python
torch_npu.npu_top_k_top_p_sample(logits, top_k, top_p, q=None, eps=1e-8, is_need_logits=False, top_k_guess=32, min_ps=None, ks_max=1024, input_is_logits=True, post_sample='qSample', generator=None) -> (Tensor, Tensor)
```

## Parameters

- **`logits`** (`Tensor`): Required. Input logit tensor to be sampled. Currently, 2D tensors are supported, and the vocabulary dimension is fixed as the last dimension. The data type can be `torch.float16`, `torch.bfloat16`, or `torch.float32`. The data layout can be ND. Non-contiguous tensors are supported.
- **`top_k`** (`Tensor`): Required. K value for sampling in each batch. The valid range is `1 <= top_k[batch] <= min(voc_size[batch], ks_max)` (`ks_max` defaults to `1024`). Values outside this range will skip topK. Currently, only 1D is supported. The data type can be `torch.int32`, the data layout can be $ND$, and non-contiguous tensors are supported.
- **`top_p`** (`Tensor`): Required. `p` value used for sampling each batch. The valid range is `0 < top\_p[batch] < 1`. Currently, 1D tensors are supported. The data type and data layout match those of `logits`. Non-contiguous tensors are supported.
    - In all cases, the topP output for each batch retains at least 1 token.
    - When `top_p[batch] ≤ 0`, only 1 token with the maximum logit value is retained for the current batch.
    - When `top_p[batch]` falls within the valid range (0, 1), standard topP sampling is performed for the current batch.
    - When p>=1, skip the topP step of the corresponding batch, extract the information of the entire batch, and generate a ones mask as output.
- **`min_ps`** (`Tensor`): Optional. minP threshold for each batch, with shape `[batch]`. If the threshold is less than or equal to `0`, filtering is skipped. If it is greater than `0` and less than `1`, minP filtering is performed. If it is greater than or equal to `1`, only the token with the highest probability is retained. The data type is the same as that of `logits`. The data layout is $ND$, and non-contiguous tensors are supported. The default value is `None`, which skips minP filtering.

- **`q`** (`Tensor`): Optional. Provided only when `post_sample="qSample"` for the exponential distribution sampling matrix. Its shape is the same as `logits`, with data type `torch.float32`, data layout $ND$, and supports non-contiguous tensors. The default value is `None`, in which case the `qSample` mode directly selects the token with the highest filtered probability.

- **`eps`** (`float`): Optional. Prevents division by zero during softmax and weighted sampling. The default value is `1e-8`.
- **`is_need_logits`** (`bool`): Optional. Specifies whether to output `logits_top_kp_select`. Default value: `False`.
- **`top_k_guess`** (`int`): Optional. Enabled only when `top_k` is an invalid value for the current batch. It is applicable for accelerated topP sampling that skips the topK stage (`top_k_guess` topP accelerated sampling). The value range is `top_k_guess > 0` with a default value of `32`, which is used for direct index filtering based on `top_k_guess` during accelerated topP sampling. If a non-positive value is passed, the `top_k_guess` stage is skipped, and the standard cumsum-based topP implementation is used directly to perform full-sorting topP sampling for the current batch, maintaining baseline performance.
- **`ks_max`** (`int`): Optional. Constrains the upper limit of legal top_k[batch] values allowed in topK sampling, affecting the conditions for skipping topK sampling. Any non-zero positive integer can be passed. Valid values are integers between [1, 1024], and any value greater than 1024 will automatically be set to 1024.
- **`input_is_logits`** (`bool`): Optional. Specifies whether the input `logits` are normalized before topP and subsequent steps, and determines the default invalid logit type for the optional output `logits_top_kp_select`. `logits` represents unnormalized raw values, whereas normalized values are defined as `probs`. The effects of this parameter value are as follows:
    - When this parameter is set to `True`, the values in the input `logits` are not guaranteed to be within the `[0, 1]` interval. Since the `logits` are unnormalized, softmax processing is applied to the input before topP sampling and subsequent steps. The default invalid logit value in `logits_top_kp_select` is `defLogit = -inf`.
    - When this parameter is set to `False`, all elements in the input `logits` are guaranteed to be within the `[0, 1]` interval. Since the input `logits` are already normalized, subsequent steps such as topP sampling directly use the results of the preceding stage to avoid gradient smoothing. The default invalid logit value in `logits_top_kp_select` is `defLogit = 0`.
- **`post_sample`** (`str`): Optional. Specifies the processing method after topK, topP, and minP filtering.
  - `"qSample"` (default): Uses `q` for exponential sampling. If `q=None` is passed, the token with the highest probability is selected directly.
  - `"multiNomial"`: Perform multinomial sampling according to the filtered probabilities. The example uses `q=None` and controls the random sequence through `generator`.
- **`generator`** (`Generator`): Optional. The default value is `None`. Used for the `multiNomial` mode, and the seed can be set to reproduce sampling results.

## Return Values

- **`logits_select_idx`** (`Tensor`): Indicates the position index in the input `logits` of the element with the maximum logit value, `max(probs_opt[batch, :])`, for each batch after the topK-topP sampling computation process. The data type can be `torch.int64`. The data layout can be ND.
- **`logits_top_kp_select`** (`Tensor`): Filtering result for high-frequency tokens in the original input `logits`, obtained by applying the mask generated through topK-topP-minP sampling. This output is computed and transferred only when `is_need_logits` is set to `True`. Otherwise, an empty tensor of the corresponding size is returned. The data type can be `torch.float32`. The data layout can be `ND`.

## Constraints

- This API can be used in inference scenarios.
- Graph mode is not currently supported by this API.
- The shape of `logits_top_kp_select` matches `logits`. When `q` is passed in 'qSample' mode, the shape of `q` also matches `logits`.
- The first dimension of `logits` is the batch size, and the lengths of `top_k`, `top_p`, and `logits_select_idx` are all equal to the batch size. Currently, `logits` can only be 2-dimensional, and `top_k`, `top_p`, and `logits_select_idx` must be 1-dimensional non-empty tensors. `logits`, `top_k`, and `top_p` do not allow empty tensors as inputs. If a module needs to be skipped, the inputs must be set according to the corresponding rules.
- If you need to skip the topK module individually, please pass in a tensor of `[batch]` size, with each element set to an invalid value.
- If $1024 < top\_k[batch] < voc\_size[batch]$, all valid elements in the current batch are selected and the topK stage is skipped.
- If you need to skip the topP module individually, pass in a tensor of `[batch]` size, with each element being ≥1 or ≤0.
- To skip only the sample module, use its default value or set `q` to `None`. To enable the sample module, you must provide a tensor with the corresponding shape.

## Example

```python
# Construct Top-K and Top-P thresholds for each batch, and obtain the sampled position indices and the filtered logits.
import numpy as np
import torch
import torch_npu
logits = torch.from_numpy(np.random.uniform(-2, 2, size=[2, 4])).type(torch.float16).npu()
top_ks = torch.from_numpy(np.random.uniform(1, 2, size=[2, ])).type(torch.int32).npu()
top_ps = torch.from_numpy(np.random.uniform(0.4, 0.5, size=[2, ])).type(torch.float16).npu()
q = None
min_ps = torch.from_numpy(np.random.uniform(0.1, 0.5, size=[2, ])).type(torch.float16).npu()
post_sample = 'multiNomial'
if post_sample == "multiNomial":
    generator_npu = torch.Generator(device="npu")
    generator_npu.manual_seed(1)
else:
    generator_npu = None
npu_out_index, logits_top_kp_select = torch_npu.npu_top_k_top_p_sample(logits, top_ks, top_ps, q=q, eps=1e-8, is_need_logits=True, top_k_guess=32, min_ps=min_ps, ks_max=1024, input_is_logits=True, post_sample=post_sample, generator=generator_npu)

print(npu_out_index)
print(logits_top_kp_select)
```
