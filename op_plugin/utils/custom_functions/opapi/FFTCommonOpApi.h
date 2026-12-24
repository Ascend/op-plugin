// Copyright (c) 2025 Huawei Technologies Co., Ltd
// All rights reserved.
//
// Licensed under the BSD 3-Clause License  (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// https://opensource.org/licenses/BSD-3-Clause
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef __TORCH_NPU_OP_PLUGIN_UTILS_FFT_COMMON_OP_API__
#define __TORCH_NPU_OP_PLUGIN_UTILS_FFT_COMMON_OP_API__

#include <atomic>
#include <list>
#include <memory>
#include <mutex>
#include <utility>
#include <ATen/record_function.h>
#include "torch_npu/csrc/core/npu/NPUMacros.h"
#include "torch_npu/csrc/core/npu/register/OptionsManager.h"
#include "op_plugin/utils/op_api_common.h"
#include "fft_plan_op_api.h"
#include "AsdSipNpuOpApi.h"

namespace op_api {
// For torch_npu._C
TORCH_NPU_API void setFFTPlanCapacity(int64_t maxSize);
TORCH_NPU_API int64_t getFFTPlanCapacity();
TORCH_NPU_API int64_t getFFTPlanSize();
TORCH_NPU_API void clearFFTPlanCache();

// For FFTc2cKernelNpuOpApi.cpp
FFTPlanItem get_plan(int64_t prb_size, bool is_forward, PlanMode plan_mode, at::ScalarType scalar_dtype);

// For EXEC_ASDSIP_FFT_NPU_CMD
AsdSipFftHandleLeasePtr getHandle(const FFTParam& param);

struct AsdSipFftTensorArg {
  at::Tensor owner;
  TensorStructPtr meta;
};

struct AsdSipFftExecResources {
  AsdSipFftHandleLeasePtr handleLease;
  AsdSipFftHandlePtr handleState;
  std::unique_ptr<AsdSipFftTensorArg> inputArg;
  std::unique_ptr<AsdSipFftTensorArg> outputArg;
  c10::DeviceIndex deviceIndex = -1;
  std::unique_ptr<at::Tensor> workspaceTensor;
  void* workspaceAddr = nullptr;
  aclTensor* inputAcl = nullptr;
  aclTensor* outputAcl = nullptr;
  // Holds resources when device completion cannot be confirmed.
  std::shared_ptr<AsdSipFftExecResources> keepAliveOnFailure;
  ~AsdSipFftExecResources();
};

using AsdSipFftExecResourcesPtr = std::shared_ptr<AsdSipFftExecResources>;

AsdSipFftExecResourcesPtr MakeAsdSipFftExecResources(
    AsdSipFftHandleLeasePtr handleLease,
    AsdSipFftTensorArg inputArg,
    AsdSipFftTensorArg outputArg,
    c10::DeviceIndex deviceIndex);

int ExecAsdSipFft(
    void* fftExecAddr,
    const char* fftExecName,
    const AsdSipFftExecResourcesPtr& resources,
    const c10_npu::NPUStream& stream);

struct FFTCacheKey {
  bool isAsdSip;
  FFTParam fftParam;
  PlanKey planKey;
};
struct FFTCacheValue {
  AsdSipFftHandlePtr handleState;
  FFTPlanItem plan;
};

inline bool operator==(const FFTCacheKey& one, const FFTCacheKey& other) {
  if (one.isAsdSip != other.isAsdSip) {
    return false;
  }
  if (one.isAsdSip) {
    return one.fftParam == other.fftParam;
  }
  return one.planKey == other.planKey;
}

class FFTMixCache {
 public:
  using FFTPair = std::pair<FFTCacheKey, FFTCacheValue>;
  FFTMixCache(int64_t c);
  FFTCacheValue get(const FFTCacheKey& cacheKey, AsdSipFftHandleLeasePtr* lease = nullptr);
  void setCapacity(int64_t maxSize);
  int64_t getCapacity();
  int64_t getSize();
  void clear();

 private:
  void addToRetired(std::list<FFTPair>&& evicted);
  void reclaimRetiredHandles();
  void drainRetiredHandlesSync();

  int64_t capacity;
  std::list<FFTPair> list{};
  std::mutex fftMutex;
  std::mutex retiredMutex;
  std::mutex reclaimMutex;
  std::atomic<size_t> retiredCount{0};
  std::list<AsdSipFftHandlePtr> retiredHandles;
};

} // namespace op_api

#define DO_ASDSIP_COMPATIBILITY(asdSipApi, originCallExpression)                     \
  do {                                                                               \
    static const auto opApiFuncAddr = GetAsdSipApiFuncAddr("asdFftExec" #asdSipApi); \
    if (opApiFuncAddr == nullptr) {                                                  \
      ASCEND_LOGW(                                                                   \
          "%s not in %s, or %s not found. Will call %s",                             \
          #asdSipApi,                                                                \
          GetAsdSipApiLibName(),                                                     \
          GetAsdSipApiLibName(),                                                     \
          #originCallExpression);                                                    \
      return originCallExpression;                                                   \
    }                                                                                \
  } while (0)

/**
 * 异步调用npu执行, 无返回值.
 * 提交时冻结布局元数据、持有输入输出存储并分配独立 workspace；配置与执行在回调内完成。
 */
#define EXEC_ASDSIP_FFT_NPU_CMD(fftExecApi, inData, outData, fftParam)                             \
  do {                                                                                             \
    at::Tensor sip_in_tensor = (inData);                                                           \
    at::Tensor sip_out_tensor = (outData);                                                         \
    auto sip_fft_param = (fftParam);                                                               \
    sip_fft_param.deviceIndex = sip_in_tensor.device().index();                                    \
    auto sip_in_meta = ::CopyTypeV2(sip_in_tensor);                                                \
    auto sip_out_meta = ::CopyTypeV2(sip_out_tensor);                                              \
    op_api::AsdSipFftTensorArg sip_input_arg{std::move(sip_in_tensor), std::move(sip_in_meta)};    \
    op_api::AsdSipFftTensorArg sip_output_arg{std::move(sip_out_tensor), std::move(sip_out_meta)}; \
    c10_npu::NPUGuard sip_device_guard(sip_fft_param.deviceIndex);                                 \
    at_npu::native::SetDeterministic();                                                            \
    auto sip_handle_lease = op_api::getHandle(sip_fft_param);                                      \
    auto sip_stream = c10_npu::getCurrentNPUStream(sip_fft_param.deviceIndex);                     \
    auto sip_resources = op_api::MakeAsdSipFftExecResources(                                       \
        std::move(sip_handle_lease), std::move(sip_input_arg), std::move(sip_output_arg),          \
        sip_fft_param.deviceIndex);                                                                \
    static const auto asdFftExec = GetAsdSipApiFuncAddr("asdFftExec" #fftExecApi);                \
    auto sip_call = [sip_resources, sip_stream]() mutable -> int {                                 \
      return op_api::ExecAsdSipFft(                                                                \
          asdFftExec, "asdFftExec" #fftExecApi, sip_resources, sip_stream);                        \
    };                                                                                             \
    if (c10_npu::option::OptionsManager::CheckForceUncached()) {                                   \
      /* Uncached tensor destruction drains the host queue; keep it off the consumer thread. */ \
      TORCH_CHECK(sip_stream.stream() != nullptr, "Failed to drain the NPU task queue",           \
                  OPS_ERROR(ErrCode::INTERNAL));                                                   \
      RECORD_FUNCTION("asdFftExec" #fftExecApi, std::vector<c10::IValue>({}));                      \
      sip_call();                                                                                  \
    } else {                                                                                       \
      at_npu::native::OpCommand::RunOpApiV2("asdFftExec" #fftExecApi, sip_call);                   \
    }                                                                                              \
  } while (false)

#endif //  __TORCH_NPU_OP_PLUGIN_UTILS_FFT_COMMON_OP_API__
