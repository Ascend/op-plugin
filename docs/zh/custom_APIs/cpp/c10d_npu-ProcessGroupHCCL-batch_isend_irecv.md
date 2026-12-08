# c10d_npu::ProcessGroupHCCL::batch_isend_irecv

## 产品支持情况

<!-- npu="A3" id1 -->
- <term> Atlas A3训练系列产品</term>：支持
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term> Atlas A2训练系列产品</term>：支持
<!-- end id2 -->

## 功能说明

批量提交异步发送和接收操作，并返回一个代表整批操作的Work对象。

## 定义文件

torch_npu/csrc/distributed/ProcessGroupHCCL.hpp

## 函数原型

```cpp
c10::intrusive_ptr<c10d::Work> batch_isend_irecv(std::vector<std::string>& op_type, std::vector<at::Tensor>& tensors, std::vector<int64_t> remote_rank_list)
```

## 参数说明

- **op_type** (`std::vector<std::string>&`)：必选参数，表示操作序列，向量中每个元素为isend或irecv，用于指定对应Tensor的通信操作类型。
- **tensors** (`std::vector<at::Tensor>&`)：必选参数，表示用于发送或接收的Tensor本身，数量与op_type保持一致。
- **remote_rank_list** (`std::vector<int64_t>`)：必选参数，各操作对端在当前进程组内的rank，取值范围为`[0, 进程组大小)`，元素数量与`op_type`一致。

## 返回值说明

`c10::intrusive_ptr<c10d::Work>`

表示所有的isend和irecv任务，因为是异步操作的，所以将work返回，当进行Tensor读取时，需要先执行`work->wait()`，保证batch_isend_irecv完成。

## 约束说明

无
