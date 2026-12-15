# Random Number Generator

This document describes the random number-related APIs provided by TorchNPU's Random Number Generator, covering APIs such as reading the random number state and setting the random seed, suitable for users who need to use random number functions.

**Table 1** Random number generator APIs

<a name="table859713546477"></a>
<table><thead align="left"><tr id="row835974815375"><th class="cellrowborder" valign="top" width="38.76%" id="mcps1.2.3.1.1"><p id="p435984813370"><a name="p435984813370"></a><a name="p435984813370"></a>API</p>
</th>
<th class="cellrowborder" valign="top" width="61.24000000000001%" id="mcps1.2.3.1.2"><p id="p113431258183712"><a name="p113431258183712"></a><a name="p113431258183712"></a>Description</p>
</th>
</tr>
</thead>
<tbody><tr id="row1616454104711"><td class="cellrowborder" valign="top" width="38.76%" headers="mcps1.2.3.1.1 "><p id="p16616105411477"><a name="p16616105411477"></a><a name="p16616105411477"></a>(<span id="ph168289415199"><a name="ph168289415199"></a><a name="ph168289415199"></a>beta</span>) torch_npu.npu.get_rng_state</p>
</td>
<td class="cellrowborder" rowspan="9" valign="top" width="61.24000000000001%" headers="mcps1.2.3.1.2 "><p id="p45278137545"><a name="p45278137545"></a><a name="p45278137545"></a>TorchNPU provides some APIs related to random numbers, for details refer to <a href="https://gitcode.com/Ascend/pytorch/blob/master/docs/en/api/native_api/pytorch_2-14-0/torch-cuda.md">torch.cuda</a>.</p>
</td>
</tr>
<tr id="row1661655484720"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="p116160540479"><a name="p116160540479"></a><a name="p116160540479"></a>(<span id="ph81516268336"><a name="ph81516268336"></a><a name="ph81516268336"></a>beta</span>) torch_npu.npu.set_rng_state</p>
</td>
</tr>
<tr id="row126167543473"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="p11616195434714"><a name="p11616195434714"></a><a name="p11616195434714"></a>(<span id="ph4272112818331"><a name="ph4272112818331"></a><a name="ph4272112818331"></a>beta</span>) torch_npu.npu.get_rng_state_all</p>
</td>
</tr>
<tr id="row10616185434716"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="p261675474716"><a name="p261675474716"></a><a name="p261675474716"></a>(<span id="ph166121030133313"><a name="ph166121030133313"></a><a name="ph166121030133313"></a>beta</span>) torch_npu.npu.set_rng_state_all</p>
</td>
</tr>
<tr id="row3616135494714"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="p19616105410475"><a name="p19616105410475"></a><a name="p19616105410475"></a>(<span id="ph10518103217339"><a name="ph10518103217339"></a><a name="ph10518103217339"></a>beta</span>) torch_npu.npu.manual_seed</p>
</td>
</tr>
<tr id="row15616155411472"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="p13616254184720"><a name="p13616254184720"></a><a name="p13616254184720"></a>(<span id="ph151451035113319"><a name="ph151451035113319"></a><a name="ph151451035113319"></a>beta</span>) torch_npu.npu.manual_seed_all</p>
</td>
</tr>
<tr id="row12616854134712"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="p461635474710"><a name="p461635474710"></a><a name="p461635474710"></a>(<span id="ph1734073763311"><a name="ph1734073763311"></a><a name="ph1734073763311"></a>beta</span>) torch_npu.npu.seed</p>
</td>
</tr>
<tr id="row18616135418478"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="p166169540471"><a name="p166169540471"></a><a name="p166169540471"></a>(<span id="ph19137173903319"><a name="ph19137173903319"></a><a name="ph19137173903319"></a>beta</span>) torch_npu.npu.seed_all</p>
</td>
</tr>
<tr id="row661675419475"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="p96165545476"><a name="p96165545476"></a><a name="p96165545476"></a>(<span id="ph1394313404331"><a name="ph1394313404331"></a><a name="ph1394313404331"></a>beta</span>) torch_npu.npu.initial_seed</p>
</td>
</tr>
</tbody>
</table>
