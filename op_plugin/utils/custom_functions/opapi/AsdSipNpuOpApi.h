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

#ifndef __TORCH_NPU_OP_PLUGIN_UTILS_ASD_SIP_NPU_OP_API__
#define __TORCH_NPU_OP_PLUGIN_UTILS_ASD_SIP_NPU_OP_API__

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <fstream>
#include <dlfcn.h>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>
#include <list>
#include <ATen/Tensor.h>
#include "op_plugin/utils/op_api_common.h"
#include "torch_npu/csrc/core/npu/NPUGuard.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "torch_npu/csrc/framework/utils/OpPreparation.h"
#include "third_party/acl/inc/acl/acl_rt.h"

constexpr int TENSOR_FORMAT_ND = 2;
constexpr int FFT_FAILED = 1;
constexpr size_t MAX_SVECTOR_SIZE = 256;
constexpr size_t DEFAULT_SVECTOR_SIZE = 48;

template <class T, std::size_t MAX_SIZE = DEFAULT_SVECTOR_SIZE>
class SVector {
 public:
  constexpr SVector() : size_(0) {
    static_assert(MAX_SIZE > 0 && MAX_SIZE <= MAX_SVECTOR_SIZE);
    for (std::size_t i = 0; i < MAX_SIZE; ++i) {
      storage_[i] = T{};
    }
  }

 private:
  T storage_[MAX_SIZE + 1];
  std::size_t size_{0};
};

typedef struct {
  int dtype;
  int format;
  SVector<int64_t> dims;
  SVector<int64_t> strides;
  int64_t offset;
} MkiTensorDesc;
typedef struct {
  MkiTensorDesc desc;
  void* data = nullptr;
  size_t dataSize = 0;
  void* hostData = nullptr;
} MkiTensor;

enum asdFftType {
  ASCEND_FFT_C2C = 0x10,
  ASCEND_FFT_C2R = 0x11,
  ASCEND_FFT_R2C = 0x12,
  ASCEND_STFT_C2C = 0x20,
  ASCEND_STFT_C2R = 0x21,
  ASCEND_STFT_R2C = 0x22
};

enum asdFftDirection {
  ASCEND_FFT_FORWARD = 0x10,
  ASCEND_FFT_BACKWARD = 0x11,
};

enum asdFft1dDimType {
  ASCEND_FFT_HORIZONTAL = 0x10,
  ASCEND_FFT_VERTICAL = 0x11,
};

typedef MkiTensor (*_asdCreateTensor)(
    void* data,
    void* hostData,
    std::vector<int64_t> dims,
    int dtype,
    int format,
    int size);

typedef void* asdFftHandle;
typedef int (*_asdFftCreate)(asdFftHandle& handle);
typedef int (*_asdFftDestroy)(asdFftHandle handle);
typedef int (*_asdFftSetStream)(asdFftHandle handle, void* stream);
typedef int (*_asdFftGetWorkspaceSize)(asdFftHandle handle, size_t& workSize);
typedef int (*_asdFftSetWorkspace)(asdFftHandle handle, void* workspace);
typedef int (*_asdFftMakePlan1D)(
    asdFftHandle handle,
    int64_t fftSize,
    asdFftType fftType,
    asdFftDirection direction,
    int64_t batchSize,
    asdFft1dDimType dimType);
typedef int (*_asdFftMakePlan2D)(
    asdFftHandle handle,
    int64_t fftSizeX,
    int64_t fftSizeY,
    asdFftType fftType,
    asdFftDirection direction,
    int32_t batchSize);

using FftExecApiFunc = int (*)(
    asdFftHandle handle,
    const aclTensor* inData,
    const aclTensor* outData);

#define GET_SIP_API_FUNC(apiName) \
  reinterpret_cast<_##apiName>(GetAsdSipApiFuncAddr(#apiName))

inline const char* GetAsdSipApiLibName(void) {
  return "libasdsip.so";
}

inline void* GetAsdSipApiFuncAddr(const char* apiName) {
  static auto opApiHandler = dlopen(GetAsdSipApiLibName(), RTLD_LAZY);
  if (opApiHandler == nullptr) {
    ASCEND_LOGW(
        "dlopen %s failed, error:%s.", GetAsdSipApiLibName(), dlerror());
    return nullptr;
  }

  auto funcAddr = dlsym(opApiHandler, apiName);
  if (funcAddr == nullptr) {
    ASCEND_LOGW(
        "dlsym %s from %s failed, error:%s.",
        apiName,
        GetAsdSipApiLibName(),
        dlerror());
  }

  return funcAddr;
}

// Serializes all libasdsip calls process-wide; never acquire the FFT cache lock inside it.
inline std::mutex& GetAsdSipFftExecMutex() {
  static std::mutex asdSipFftExecMutex;
  return asdSipFftExecMutex;
}

// MKI::TensorDType is same with aclDataType;
inline int ConvertDataType(const at::ScalarType scalarType) {
  return int(
      at_npu::native::OpPreparation::convert_to_acl_data_type(scalarType));
}

inline MkiTensor ConvertMkiTensor(const at::Tensor& at_tensor) {
  if (!at_tensor.defined()) {
    TORCH_CHECK(false, "at_tensor not defined!", OPS_ERROR(ErrCode::PARAM));
  }

  TORCH_CHECK(
      torch_npu::utils::is_npu(at_tensor),
      "Expected all tensors to be on the same device. "
      "Expected NPU tensor, please check whether the input tensor device is correct.",
      OPS_ERROR(ErrCode::TYPE));

  TORCH_CHECK(
      at_tensor.is_contiguous(),
      "Expected tensor is contiguous",
      OPS_ERROR(ErrCode::PARAM));

  static const auto asdCreateTensor = GET_SIP_API_FUNC(asdCreateTensor);
  if (asdCreateTensor == nullptr) {
    TORCH_CHECK(
        false, "Invalid asdCreateTensor API!", OPS_ERROR(ErrCode::VALUE));
  }

  int dtype = ConvertDataType(at_tensor.scalar_type());
  auto sip_tensor = asdCreateTensor(
      const_cast<void*>(at_tensor.storage().data()),
      nullptr,
      at_tensor.sizes().vec(),
      dtype,
      TENSOR_FORMAT_ND,
      at_tensor.storage().nbytes());
  return sip_tensor;
}

inline int asdSipFftCreate(asdFftHandle& handle) {
  static const auto asdFftCreate = GET_SIP_API_FUNC(asdFftCreate);
  if (asdFftCreate == nullptr) {
    return FFT_FAILED;
  }
  return asdFftCreate(handle);
}

inline int asdSipFftDestroy(asdFftHandle handle) {
  static const auto asdFftDestroy = GET_SIP_API_FUNC(asdFftDestroy);
  if (asdFftDestroy == nullptr) {
    return FFT_FAILED;
  }
  return asdFftDestroy(handle);
}

inline int asdSipFftSetStream(asdFftHandle handle, void* stream) {
  static const auto asdFftSetStream = GET_SIP_API_FUNC(asdFftSetStream);
  if (asdFftSetStream == nullptr) {
    return FFT_FAILED;
  }
  return asdFftSetStream(handle, stream);
}

inline int asdSipFftGetWorkspaceSize(asdFftHandle handle, size_t& workSize) {
  static const auto asdFftGetWorkspaceSize =
      GET_SIP_API_FUNC(asdFftGetWorkspaceSize);
  if (asdFftGetWorkspaceSize == nullptr) {
    return FFT_FAILED;
  }
  return asdFftGetWorkspaceSize(handle, workSize);
}

inline int asdSipFftSetWorkspace(asdFftHandle handle, void* workspace) {
  static const auto asdFftSetWorkspace = GET_SIP_API_FUNC(asdFftSetWorkspace);
  if (asdFftSetWorkspace == nullptr) {
    return FFT_FAILED;
  }
  return asdFftSetWorkspace(handle, workspace);
}

inline int asdSipFftMakePlan1D(
    asdFftHandle handle,
    int64_t fftSize,
    asdFftType fftType,
    asdFftDirection direction,
    int64_t batchSize,
    asdFft1dDimType dimType) {
  static const auto asdFftMakePlan1D = GET_SIP_API_FUNC(asdFftMakePlan1D);
  if (asdFftMakePlan1D == nullptr) {
    return FFT_FAILED;
  }
  return asdFftMakePlan1D(
      handle, fftSize, fftType, direction, batchSize, dimType);
}

inline int asdSipFftMakePlan2D(
    asdFftHandle handle,
    int64_t fftSizeX,
    int64_t fftSizeY,
    asdFftType fftType,
    asdFftDirection direction,
    int64_t batchSize) {
  static const auto asdFftMakePlan2D = GET_SIP_API_FUNC(asdFftMakePlan2D);
  if (asdFftMakePlan2D == nullptr) {
    return FFT_FAILED;
  }
  return asdFftMakePlan2D(
      handle, fftSizeX, fftSizeY, fftType, direction, batchSize);
}

struct AsdSipFftCompletionRecord {
  aclrtEvent event = nullptr;
  c10::DeviceIndex deviceIndex = -1;
  // True until device completion of the recorded event has been observed.
  bool pending = true;

  ~AsdSipFftCompletionRecord() {
    try {
      if (event != nullptr) {
        c10_npu::NPUGuard guard(deviceIndex);
        const int ret = aclrtDestroyEvent(event);
        if (ret != 0) {
          ASCEND_LOGE("aclrtDestroyEvent failed, ret=%d.", ret);
        }
      }
    } catch (...) {
      ASCEND_LOGE("Release FFT completion event failed.");
    }
  }
};

using AsdSipFftCompletionRecordPtr = std::shared_ptr<AsdSipFftCompletionRecord>;

struct AsdSipFftHandleState {
  asdFftHandle handle = nullptr;
  size_t workspaceSize = 0;
  c10::DeviceIndex deviceIndex = -1;
  // Distinct streams this handle has executed on; completion events are recorded on them
  // once the handle retires, and the destructor synchronizes them on the fallback path.
  std::vector<void*> streams;
  mutable std::mutex lifecycleMutex;
  std::condition_variable hostIdle;
  size_t pendingHost = 0;
  bool retired = false;
  bool failed = false;
  // True when completion events cannot cover every execution (graph capture, missing query
  // API, or event recording failure); the destructor then synchronizes streams.
  bool untrackedWork = false;
  // One completion event per recorded stream; populated when the handle retires.
  std::vector<AsdSipFftCompletionRecordPtr> completionEvents;

  void retire() {
    std::lock_guard<std::mutex> lock(lifecycleMutex);
    retired = true;
  }

  // Must be called with the ASDSIP exec mutex held.
  void recordStream(void* stream) {
    if (std::find(streams.begin(), streams.end(), stream) == streams.end()) {
      streams.push_back(stream);
    }
  }

  // Returns false when a stream cannot be synchronized; device work may still be in flight,
  // so the handle and its plan memory are kept.
  bool waitForStreams() {
    for (void* stream : streams) {
      int syncRet = aclrtSynchronizeStream(stream);
      if (syncRet != 0) {
        ASCEND_LOGE("aclrtSynchronizeStream failed, ret=%d; keep the FFT handle and its plan memory.", syncRet);
        return false;
      }
    }
    return true;
  }

  ~AsdSipFftHandleState() {
    if (handle == nullptr) {
      return;
    }
    {
      std::lock_guard<std::mutex> lock(lifecycleMutex);
      if (pendingHost != 0 || failed) {
        ASCEND_LOGE("Keep FFT handle whose host or device completion is unconfirmed.");
        return;
      }
    }
    try {
      std::unique_ptr<c10_npu::NPUGuard> deviceGuard;
      if (deviceIndex >= 0) {
        deviceGuard = std::make_unique<c10_npu::NPUGuard>(deviceIndex);
      }
      // asdSipFftDestroy frees the plan's device memory without waiting for the device,
      // so the handle is destroyed only after every stream it executed on has completed.
      if (!waitForStreams()) {
        return;
      }
      std::lock_guard<std::mutex> execLock(GetAsdSipFftExecMutex());
      int destroyRet = asdSipFftDestroy(handle);
      if (destroyRet != 0) {
        ASCEND_LOGE("asdSipFftDestroy failed when releasing FFT handle, ret=%d.", destroyRet);
      }
    } catch (const std::exception& e) {
      ASCEND_LOGE("Release FFT handle failed: %s.", e.what());
    } catch (...) {
      ASCEND_LOGE("Release FFT handle failed with unknown error.");
    }
  }
};

using AsdSipFftHandlePtr = std::shared_ptr<AsdSipFftHandleState>;

struct AsdSipFftHandleLease;
using AsdSipFftHandleLeasePtr = std::shared_ptr<AsdSipFftHandleLease>;
AsdSipFftHandleLeasePtr AcquireFftHandleLease(const AsdSipFftHandlePtr& state);

struct AsdSipFftHandleLease {
  AsdSipFftHandlePtr state;
  std::atomic<bool> active{false};

  void finish() {
    if (active.exchange(false)) {
      {
        std::lock_guard<std::mutex> lock(state->lifecycleMutex);
        --state->pendingHost;
      }
      state->hostIdle.notify_all();
    }
  }

  ~AsdSipFftHandleLease() {
    finish();
  }

 private:
  explicit AsdSipFftHandleLease(AsdSipFftHandlePtr handleState) : state(std::move(handleState)) {}
  friend AsdSipFftHandleLeasePtr AcquireFftHandleLease(const AsdSipFftHandlePtr& state);
};

inline AsdSipFftHandleLeasePtr AcquireFftHandleLease(const AsdSipFftHandlePtr& state) {
  auto lease = AsdSipFftHandleLeasePtr(new AsdSipFftHandleLease(state));
  {
    std::lock_guard<std::mutex> lock(state->lifecycleMutex);
    if (state->retired || state->handle == nullptr) {
      return nullptr;
    }
    ++state->pendingHost;
    lease->active.store(true, std::memory_order_release);
  }
  return lease;
}

struct FFTParam {
  int64_t fftXSize = 0;
  int64_t fftYSize = 0;
  asdFftType fftType = asdFftType::ASCEND_FFT_C2C;
  asdFftDirection direction = asdFftDirection::ASCEND_FFT_FORWARD;
  int64_t batchSize = 0;
  asdFft1dDimType dimType = asdFft1dDimType::ASCEND_FFT_HORIZONTAL;
  c10::DeviceIndex deviceIndex = -1;
};

inline bool operator==(const FFTParam& one, const FFTParam& other) {
  return one.fftXSize == other.fftXSize && one.fftYSize == other.fftYSize &&
      one.fftType == other.fftType && one.direction == other.direction &&
      one.batchSize == other.batchSize && one.dimType == other.dimType &&
      one.deviceIndex == other.deviceIndex;
}

inline AsdSipFftHandlePtr createHandle(const FFTParam& param) {
  c10::DeviceIndex deviceIndex = param.deviceIndex >= 0 ? param.deviceIndex : c10_npu::current_device();
  std::unique_ptr<c10_npu::NPUGuard> deviceGuard;
  if (param.deviceIndex >= 0) {
    deviceGuard = std::make_unique<c10_npu::NPUGuard>(param.deviceIndex);
  }
  std::lock_guard<std::mutex> execLock(GetAsdSipFftExecMutex());
  auto state = std::make_shared<AsdSipFftHandleState>();
  state->deviceIndex = deviceIndex;
  asdFftHandle rawHandle = nullptr;
  int ret = asdSipFftCreate(rawHandle);
  TORCH_CHECK(ret == 0, "asdSipFftCreate failed, ret=", ret, OPS_ERROR(ErrCode::INTERNAL));
  if (param.fftYSize == 0) {
    ret = asdSipFftMakePlan1D(
        rawHandle,
        param.fftXSize,
        param.fftType,
        param.direction,
        param.batchSize,
        param.dimType);
    if (ret != 0) {
      int destroyRet = asdSipFftDestroy(rawHandle);
      if (destroyRet != 0) {
        ASCEND_LOGE("asdSipFftDestroy failed after asdSipFftMakePlan1D failure, ret=%d.", destroyRet);
      }
      TORCH_CHECK(false, "asdSipFftMakePlan1D failed, ret=", ret, OPS_ERROR(ErrCode::INTERNAL));
    }
  } else {
    ret = asdSipFftMakePlan2D(
        rawHandle,
        param.fftXSize,
        param.fftYSize,
        param.fftType,
        param.direction,
        static_cast<int32_t>(param.batchSize));
    if (ret != 0) {
      int destroyRet = asdSipFftDestroy(rawHandle);
      if (destroyRet != 0) {
        ASCEND_LOGE("asdSipFftDestroy failed after asdSipFftMakePlan2D failure, ret=%d.", destroyRet);
      }
      TORCH_CHECK(false, "asdSipFftMakePlan2D failed, ret=", ret, OPS_ERROR(ErrCode::INTERNAL));
    }
  }
  ret = asdSipFftGetWorkspaceSize(rawHandle, state->workspaceSize);
  if (ret != 0) {
    int destroyRet = asdSipFftDestroy(rawHandle);
    if (destroyRet != 0) {
      ASCEND_LOGE("asdSipFftDestroy failed after asdSipFftGetWorkspaceSize failure, ret=%d.", destroyRet);
    }
    TORCH_CHECK(false, "asdSipFftGetWorkspaceSize failed, ret=", ret, OPS_ERROR(ErrCode::INTERNAL));
  }
  state->handle = rawHandle;
  return state;
}

#endif //  __TORCH_NPU_OP_PLUGIN_UTILS_ASD_SIP_NPU_OP_API__
