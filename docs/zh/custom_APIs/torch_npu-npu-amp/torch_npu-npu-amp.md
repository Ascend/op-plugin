# torch_npu.npu.amp

本文档介绍torch_npu.npu.amp模块提供的接口，涵盖autocast、GradScaler、custom_fwd、custom_bwd四个接口的说明，并给出torch.amp参考链接，适用于使用TorchNPU进行amp相关开发的用户。

**表1** torch_npu.npu.amp API

<a name="table13485145255617"></a>
<table><thead align="left"><tr id="row12327105314411"><th class="cellrowborder" valign="top" width="55.25%" id="mcps1.2.3.1.1"><p id="p43277535444"><a name="p43277535444"></a><a name="p43277535444"></a>API名称</p>
</th>
<th class="cellrowborder" valign="top" width="44.75%" id="mcps1.2.3.1.2"><p id="p11327125394418"><a name="p11327125394418"></a><a name="p11327125394418"></a>说明</p>
</th>
</tr>
</thead>
<tbody><tr id="row16495752115611"><td class="cellrowborder" valign="top" width="55.25%" headers="mcps1.2.3.1.1 "><p id="p104952529563"><a name="p104952529563"></a><a name="p104952529563"></a>torch_npu.npu.amp.autocast</p>
</td>
<td class="cellrowborder" rowspan="4" valign="top" width="44.75%" headers="mcps1.2.3.1.2 "><p id="p8060118"><a name="p8060118"></a><a name="p8060118"></a>TorchNPU提供自动混合精度相关的部分接口，具体可参考<a href="https://gitcode.com/Ascend/pytorch/blob/v2.15.0-26.3.0/docs/zh/api/native_api/pytorch_2-15-0/torch-amp.md">torch.amp</a>。</p>
</td>
</tr>
<tr id="row134951052155613"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="p164952525569"><a name="p164952525569"></a><a name="p164952525569"></a>torch_npu.npu.amp.GradScaler</p>
</td>
</tr>
<tr id="row10495145210565"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="p9495175211563"><a name="p9495175211563"></a><a name="p9495175211563"></a>torch_npu.npu.amp.custom_fwd</p>
</td>
</tr>
<tr id="row17495195275616"><td class="cellrowborder" valign="top" headers="mcps1.2.3.1.1 "><p id="p8495252135612"><a name="p8495252135612"></a><a name="p8495252135612"></a>torch_npu.npu.amp.custom_bwd</p>
</td>
</tr>
</tbody>
</table>
