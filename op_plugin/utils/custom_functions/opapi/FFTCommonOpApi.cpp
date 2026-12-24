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

#include <algorithm>
#include <cstdint>
#include <exception>
#include <limits>
#include "torch_npu/csrc/core/npu/interface/AclInterface.h"
#include "torch_npu/csrc/core/npu/NPUGraphsUtils.h"
#include "op_plugin/utils/custom_functions/opapi/FFTCommonOpApi.h"
#include "third_party/acl/inc/acl/acl_rt.h"

namespace op_api {

namespace {
constexpr size_t kFftWorkspaceAlign = 512;

FFTMixCache& GetFFTMixCache() {
  // Process-lifetime cache: static teardown must not call into libasdsip after CANN shutdown.
  static FFTMixCache* fftCache = new FFTMixCache(10);
  return *fftCache;
}

// Allocate before enqueue: caching-allocator OOM retry can wait for the host task queue.
void AllocateWorkspace(AsdSipFftExecResources& resources, size_t workspaceSize) {
  TORCH_CHECK(
      workspaceSize <= std::numeric_limits<size_t>::max() - (kFftWorkspaceAlign - 1),
      "ASDSIP FFT workspace size overflow: ",
      workspaceSize,
      OPS_ERROR(ErrCode::VALUE));
  resources.workspaceTensor = std::make_unique<at::Tensor>(
      at_npu::native::OpPreparation::unsafe_empty_workspace(workspaceSize + (kFftWorkspaceAlign - 1)));
  void* rawPtr = const_cast<void*>(resources.workspaceTensor->storage().data());
  std::uintptr_t aligned = (reinterpret_cast<std::uintptr_t>(rawPtr) + (kFftWorkspaceAlign - 1)) &
      ~static_cast<std::uintptr_t>(kFftWorkspaceAlign - 1);
  resources.workspaceAddr = reinterpret_cast<void*>(aligned);
}
} // namespace

AsdSipFftExecResources::~AsdSipFftExecResources() {
  try {
    std::unique_ptr<c10_npu::NPUGuard> deviceGuard;
    if (deviceIndex >= 0) {
      deviceGuard = std::make_unique<c10_npu::NPUGuard>(deviceIndex);
    }
    if (inputAcl != nullptr) {
      ::Release(inputAcl);
      inputAcl = nullptr;
    }
    if (outputAcl != nullptr) {
      ::Release(outputAcl);
      outputAcl = nullptr;
    }
    workspaceTensor.reset();
    workspaceAddr = nullptr;
    inputArg.reset();
    outputArg.reset();
    handleState.reset();
    handleLease.reset();
  } catch (const std::exception& e) {
    ASCEND_LOGE("Release ASDSIP FFT resources failed: %s.", e.what());
  } catch (...) {
    ASCEND_LOGE("Release ASDSIP FFT resources failed with unknown error.");
  }
}

AsdSipFftExecResourcesPtr MakeAsdSipFftExecResources(
    AsdSipFftHandleLeasePtr handleLease,
    AsdSipFftTensorArg inputArg,
    AsdSipFftTensorArg outputArg,
    c10::DeviceIndex deviceIndex) {
  auto resources = std::make_shared<AsdSipFftExecResources>();
  resources->handleLease = std::move(handleLease);
  resources->handleState = resources->handleLease->state;
  resources->inputArg = std::make_unique<AsdSipFftTensorArg>(std::move(inputArg));
  resources->outputArg = std::make_unique<AsdSipFftTensorArg>(std::move(outputArg));
  resources->deviceIndex = deviceIndex;
  if (resources->handleState->workspaceSize != 0) {
    AllocateWorkspace(*resources, resources->handleState->workspaceSize);
  }
  return resources;
}

FFTMixCache::FFTMixCache(int64_t c) : capacity(c) {}

void FFTMixCache::addToRetired(std::list<FFTPair>&& evicted) {
  std::lock_guard<std::mutex> lock(retiredMutex);
  for (auto& pair : evicted) {
    auto& state = pair.second.handleState;
    if (!state) {
      continue;
    }
    state->retire();
    retiredHandles.push_back(state);
  }
  retiredCount.store(retiredHandles.size(), std::memory_order_release);
}

namespace {

void MarkUntrackedWork(const AsdSipFftHandlePtr& state) noexcept {
  try {
    std::lock_guard<std::mutex> lock(state->lifecycleMutex);
    state->untrackedWork = true;
  } catch (...) {
    ASCEND_LOGE("Failed to mark FFT handle as untracked.");
  }
}

void CleanCompletedEvents(const AsdSipFftHandlePtr& state) noexcept {
  try {
    std::vector<AsdSipFftCompletionRecordPtr> events;
    {
      std::lock_guard<std::mutex> lock(state->lifecycleMutex);
      events = state->completionEvents;
    }
    if (events.empty()) {
      return;
    }
    c10_npu::NPUGuard guard(state->deviceIndex);
    for (const auto& record : events) {
      if (!record->pending) {
        continue;
      }
      c10_npu::acl::aclrtEventRecordedStatus status =
          c10_npu::acl::ACL_EVENT_RECORDED_STATUS_NOT_READY;
      const int ret = c10_npu::acl::AclQueryEventRecordedStatus(record->event, &status);
      if (ret == 0 && status == c10_npu::acl::ACL_EVENT_RECORDED_STATUS_COMPLETE) {
        record->pending = false;
      } else if (ret != 0) {
        ASCEND_LOGE("Query FFT completion event failed, ret=%d; keep the pending state.", ret);
      }
    }
  } catch (const std::exception& e) {
    ASCEND_LOGE("Query FFT completion events failed: %s.", e.what());
  } catch (...) {
    ASCEND_LOGE("Query FFT completion events failed.");
  }
}

// Records one completion event per stream the handle executed on, once the handle is
// retired and all host-side submissions are done. A failure falls back to the
// destructor's stream synchronization.
void EnsureCompletionEvents(const AsdSipFftHandlePtr& state) noexcept {
  try {
    std::vector<void*> streams;
    {
      std::lock_guard<std::mutex> lock(state->lifecycleMutex);
      if (!state->retired || state->pendingHost != 0 || state->failed || state->untrackedWork ||
          state->handle == nullptr || !state->completionEvents.empty()) {
        return;
      }
      streams = state->streams;
    }
    if (streams.empty()) {
      return;
    }
    c10_npu::NPUGuard guard(state->deviceIndex);
    std::vector<AsdSipFftCompletionRecordPtr> records;
    records.reserve(streams.size());
    for (void* stream : streams) {
      auto record = std::make_shared<AsdSipFftCompletionRecord>();
      record->deviceIndex = state->deviceIndex;
      int ret = c10_npu::acl::AclrtCreateEventWithFlag(&record->event, ACL_EVENT_SYNC);
      if (ret == 0) {
        ret = aclrtRecordEvent(record->event, stream);
      }
      if (ret != 0) {
        ASCEND_LOGE("Record FFT completion event failed, ret=%d; fall back to stream synchronization.", ret);
        MarkUntrackedWork(state);
        return;
      }
      records.push_back(std::move(record));
    }
    std::lock_guard<std::mutex> lock(state->lifecycleMutex);
    state->completionEvents = std::move(records);
  } catch (const std::exception& e) {
    ASCEND_LOGE("Record FFT completion events failed: %s; fall back to stream synchronization.", e.what());
    MarkUntrackedWork(state);
  } catch (...) {
    ASCEND_LOGE("Record FFT completion events failed; fall back to stream synchronization.");
    MarkUntrackedWork(state);
  }
}

bool DestroyCompletedRetiredHandle(const AsdSipFftHandlePtr& state, bool blocking = false) {
  std::vector<AsdSipFftCompletionRecordPtr> events;
  {
    std::unique_lock<std::mutex> lock(state->lifecycleMutex, std::defer_lock);
    if (blocking) {
      lock.lock();
    } else if (!lock.try_lock()) {
      return false;
    }
    if (!state->retired || state->pendingHost != 0 || state->failed || state->untrackedWork ||
        state->handle == nullptr) {
      return false;
    }
    events = state->completionEvents;
  }
  // All completion events must be observed complete before the plan memory is freed.
  for (const auto& record : events) {
    if (record->pending) {
      return false;
    }
  }
  c10_npu::NPUGuard guard(state->deviceIndex);
  std::unique_lock<std::mutex> execLock(GetAsdSipFftExecMutex(), std::defer_lock);
  if (blocking) {
    execLock.lock();
  } else if (!execLock.try_lock()) {
    return false;
  }
  std::unique_lock<std::mutex> lock(state->lifecycleMutex, std::defer_lock);
  if (blocking) {
    lock.lock();
  } else if (!lock.try_lock()) {
    return false;
  }
  if (!state->retired || state->pendingHost != 0 || state->failed || state->untrackedWork ||
      state->handle == nullptr) {
    return false;
  }
  const int ret = asdSipFftDestroy(state->handle);
  if (ret != 0) {
    state->failed = true;
    ASCEND_LOGE("asdSipFftDestroy failed, ret=%d.", ret);
    return false;
  }
  state->handle = nullptr;
  return true;
}

} // namespace

void FFTMixCache::reclaimRetiredHandles() {
  if (retiredCount.load(std::memory_order_acquire) == 0) {
    return;
  }
  std::unique_lock<std::mutex> reclaimLock(reclaimMutex, std::try_to_lock);
  if (!reclaimLock.owns_lock()) {
    return;
  }
  std::list<AsdSipFftHandlePtr> candidates;
  {
    std::lock_guard<std::mutex> lock(retiredMutex);
    candidates.swap(retiredHandles);
    retiredCount.store(0, std::memory_order_release);
  }
  std::list<AsdSipFftHandlePtr> remaining;
  try {
    for (auto it = candidates.begin(); it != candidates.end();) {
      auto state = *it;
      bool destroyed = false;
      {
        std::lock_guard<std::mutex> lock(state->lifecycleMutex);
        if (state->failed) {
          // A failed destroy is never retried; drop the handle so it is not rescanned.
          it = candidates.erase(it);
          continue;
        }
      }
      try {
        EnsureCompletionEvents(state);
        CleanCompletedEvents(state);
        bool hasUntrackedWork = false;
        {
          std::lock_guard<std::mutex> lock(state->lifecycleMutex);
          destroyed = state->handle == nullptr;
          hasUntrackedWork = state->untrackedWork;
        }
        // Handles with capture/untracked work are released through shared_ptr and
        // the destructor's stream synchronization, matching the baseline behavior.
        if (hasUntrackedWork) {
          destroyed = true;
        } else if (!destroyed) {
          destroyed = DestroyCompletedRetiredHandle(state);
        }
      } catch (...) {
        destroyed = false;
      }
      if (!destroyed) {
        remaining.push_back(state);
      }
      it = candidates.erase(it);
    }
  } catch (const std::exception& e) {
    ASCEND_LOGE("Reclaim retired FFT handles interrupted: %s.", e.what());
  } catch (...) {
    ASCEND_LOGE("Reclaim retired FFT handles interrupted.");
  }
  {
    std::lock_guard<std::mutex> lock(retiredMutex);
    retiredHandles.splice(retiredHandles.end(), remaining);
    retiredHandles.splice(retiredHandles.end(), candidates);
    retiredCount.store(retiredHandles.size(), std::memory_order_release);
  }
}

void FFTMixCache::drainRetiredHandlesSync() {
  std::list<AsdSipFftHandlePtr> candidates;
  {
    std::lock_guard<std::mutex> reclaimLock(reclaimMutex);
    std::lock_guard<std::mutex> lock(retiredMutex);
    candidates.swap(retiredHandles);
    retiredCount.store(0, std::memory_order_release);
  }
  std::list<AsdSipFftHandlePtr> keep;
  try {
    for (auto it = candidates.begin(); it != candidates.end();) {
      auto state = *it;
      bool destroyed = false;
      {
        std::lock_guard<std::mutex> lock(state->lifecycleMutex);
        if (state->failed) {
          // A failed destroy is never retried; drop the handle so it is not rescanned.
          it = candidates.erase(it);
          continue;
        }
      }
      try {
        {
          std::unique_lock<std::mutex> lock(state->lifecycleMutex);
          state->hostIdle.wait(lock, [&state] { return state->pendingHost == 0; });
        }
        EnsureCompletionEvents(state);
        bool hasUntrackedWork = false;
        {
          std::lock_guard<std::mutex> lock(state->lifecycleMutex);
          hasUntrackedWork = state->untrackedWork;
        }
        if (hasUntrackedWork) {
          // Rely on shared_ptr release plus the destructor's stream synchronization.
          destroyed = true;
          it = candidates.erase(it);
          continue;
        }
        c10_npu::NPUGuard guard(state->deviceIndex);
        std::vector<AsdSipFftCompletionRecordPtr> events;
        {
          std::lock_guard<std::mutex> lock(state->lifecycleMutex);
          events = state->completionEvents;
        }
        bool syncOk = true;
        for (const auto& record : events) {
          if (!record->pending) {
            continue;
          }
          const int ret = aclrtSynchronizeEvent(record->event);
          if (ret != 0) {
            syncOk = false;
            ASCEND_LOGE("aclrtSynchronizeEvent failed during clear, ret=%d.", ret);
            break;
          }
          record->pending = false;
        }
        if (!syncOk) {
          std::lock_guard<std::mutex> lock(state->lifecycleMutex);
          state->failed = true;
        } else {
          {
            std::lock_guard<std::mutex> lock(state->lifecycleMutex);
            destroyed = state->handle == nullptr;
          }
          if (!destroyed) {
            destroyed = DestroyCompletedRetiredHandle(state, true);
          }
        }
      } catch (...) {
        destroyed = false;
      }
      if (!destroyed) {
        keep.push_back(state);
      }
      it = candidates.erase(it);
    }
  } catch (const std::exception& e) {
    ASCEND_LOGE("Drain retired FFT handles interrupted: %s.", e.what());
  } catch (...) {
    ASCEND_LOGE("Drain retired FFT handles interrupted.");
  }
  {
    std::lock_guard<std::mutex> lock(retiredMutex);
    retiredHandles.splice(retiredHandles.end(), keep);
    retiredHandles.splice(retiredHandles.end(), candidates);
    retiredCount.store(retiredHandles.size(), std::memory_order_release);
  }
}

FFTCacheValue FFTMixCache::get(const FFTCacheKey& cacheKey, AsdSipFftHandleLeasePtr* lease) {
  FFTCacheValue value;
  bool found = false;
  {
    std::lock_guard<std::mutex> guard(fftMutex);
    auto match_key = [&cacheKey](const FFTPair& pair) { return pair.first == cacheKey; };
    auto it = std::find_if(list.begin(), list.end(), match_key);
    if (it != list.end()) {
      list.splice(list.end(), list, it);
      value = list.back().second;
      if (lease != nullptr) {
        *lease = AcquireFftHandleLease(value.handleState);
      }
      found = true;
    }
  }

  std::list<FFTPair> evicted;
  FFTCacheValue unused;
  if (!found) {
    // Plan creation and losing concurrent plans are kept outside fftMutex.
    if (cacheKey.isAsdSip) {
      value.handleState = createHandle(cacheKey.fftParam);
    } else {
      PlanKey planKey = cacheKey.planKey;
      value.plan = make_plan(planKey);
    }
    {
      std::lock_guard<std::mutex> guard(fftMutex);
      auto match_key = [&cacheKey](const FFTPair& pair) { return pair.first == cacheKey; };
      auto it = std::find_if(list.begin(), list.end(), match_key);
      if (it != list.end()) {
        list.splice(list.end(), list, it);
        unused = std::move(value);
        value = list.back().second;
      } else if (capacity > 0) {
        while (static_cast<int64_t>(list.size()) >= capacity && !list.empty()) {
          evicted.splice(evicted.end(), list, list.begin());
        }
        list.push_back(std::make_pair(cacheKey, value));
      }
      if (lease != nullptr) {
        *lease = AcquireFftHandleLease(value.handleState);
      }
    }
  }
  if (!evicted.empty()) {
    addToRetired(std::move(evicted));
  }
  if (lease != nullptr || !found) {
    reclaimRetiredHandles();
  }
  return value;
}

void FFTMixCache::setCapacity(int64_t maxSize) {
  std::list<FFTPair> evicted;
  {
    std::lock_guard<std::mutex> guard(fftMutex);
    if (capacity == maxSize) {
      return;
    }

    capacity = maxSize;
    while (static_cast<int64_t>(list.size()) > capacity && !list.empty()) {
      evicted.push_back(list.front());
      list.pop_front();
    }
  }
  addToRetired(std::move(evicted));
  reclaimRetiredHandles();
}

int64_t FFTMixCache::getCapacity() {
  std::lock_guard<std::mutex> guard(fftMutex);
  return capacity;
}

int64_t FFTMixCache::getSize() {
  std::lock_guard<std::mutex> guard(fftMutex);
  return static_cast<int64_t>(list.size());
}

void FFTMixCache::clear() {
  std::list<FFTPair> evicted;
  {
    std::lock_guard<std::mutex> guard(fftMutex);
    evicted.swap(list);
  }
  addToRetired(std::move(evicted));
  drainRetiredHandlesSync();
}

void setFFTPlanCapacity(int64_t maxSize) {
  if (maxSize < 1 || maxSize > 99) {
    return;
  }

  GetFFTMixCache().setCapacity(maxSize);
}

int64_t getFFTPlanCapacity() {
  return GetFFTMixCache().getCapacity();
}

int64_t getFFTPlanSize() {
  return GetFFTMixCache().getSize();
}

void clearFFTPlanCache() {
  GetFFTMixCache().clear();
}

FFTPlanItem get_plan(int64_t prb_size, bool is_forward, PlanMode plan_mode, at::ScalarType scalar_dtype) {
  FFTCacheKey cacheKey;
  cacheKey.isAsdSip = false;
  cacheKey.planKey.prb_size = prb_size;
  cacheKey.planKey.is_forward = is_forward;
  cacheKey.planKey.plan_mode = plan_mode;
  cacheKey.planKey.scalar_dtype = scalar_dtype;
  return GetFFTMixCache().get(cacheKey).plan;
}

AsdSipFftHandleLeasePtr getHandle(const FFTParam& param) {
  FFTCacheKey cacheKey;
  cacheKey.isAsdSip = true;
  cacheKey.fftParam = param;
  AsdSipFftHandleLeasePtr lease;
  GetFFTMixCache().get(cacheKey, &lease);
  return lease;
}

int ExecAsdSipFft(
    void* fftExecAddr,
    const char* fftExecName,
    const AsdSipFftExecResourcesPtr& resources,
    const c10_npu::NPUStream& stream) {
  TORCH_CHECK(
      fftExecAddr != nullptr,
      "Invalid ",
      fftExecName,
      " API!",
      OPS_ERROR(ErrCode::VALUE));
  TORCH_CHECK(
      resources != nullptr && resources->handleState != nullptr && resources->handleState->handle != nullptr &&
          resources->inputArg != nullptr && resources->outputArg != nullptr &&
          resources->inputArg->meta != nullptr && resources->outputArg->meta != nullptr,
      "Invalid ASDSIP FFT execution resources!",
      OPS_ERROR(ErrCode::INTERNAL));
  TORCH_CHECK(
      resources->deviceIndex >= 0 && stream.device_index() == resources->deviceIndex,
      "ASDSIP FFT stream device mismatch!",
      OPS_ERROR(ErrCode::PARAM));

  // Bind the callback thread's device and current stream to the submit-side stream.
  c10_npu::NPUStreamGuard streamGuard(stream.unwrap());
  const aclrtStream rawStream = stream.stream(false);

  resources->inputAcl = ::ConvertTypeV2(resources->inputArg->meta);
  TORCH_CHECK(resources->inputAcl != nullptr, "aclCreateTensor failed for FFT input", OPS_ERROR(ErrCode::INTERNAL));
  resources->outputAcl = ::ConvertTypeV2(resources->outputArg->meta);
  TORCH_CHECK(resources->outputAcl != nullptr, "aclCreateTensor failed for FFT output", OPS_ERROR(ErrCode::INTERNAL));

  auto& handleState = resources->handleState;
  static const bool eventQueryAvailable = c10_npu::acl::IsExistQueryEventRecordedStatus();
  // The stream guard above makes the submit stream current, so query its capture status.
  const bool capturing = c10_npu::currentStreamCaptureStatusMayInitCtx() != c10_npu::CaptureStatus::None;
  if (!eventQueryAvailable || capturing) {
    MarkUntrackedWork(handleState);
  }

  bool submitted = false;
  try {
    int ret = 0;
    {
      std::lock_guard<std::mutex> execLock(GetAsdSipFftExecMutex());
      handleState->recordStream(rawStream);
      asdFftHandle handle = handleState->handle;
      ret = asdSipFftSetStream(handle, rawStream);
      TORCH_CHECK(ret == 0, "asdSipFftSetStream failed, ret=", ret, OPS_ERROR(ErrCode::INTERNAL));
      ret = asdSipFftSetWorkspace(handle, resources->workspaceAddr);
      TORCH_CHECK(ret == 0, "asdSipFftSetWorkspace failed, ret=", ret, OPS_ERROR(ErrCode::INTERNAL));

      FftExecApiFunc fftExecApiFunc = reinterpret_cast<FftExecApiFunc>(fftExecAddr);
      submitted = true;
      ret = fftExecApiFunc(handle, resources->inputAcl, resources->outputAcl);
    }
    TORCH_CHECK(ret == 0, "call ", fftExecName, " failed, ret=", ret, OPS_ERROR(ErrCode::INTERNAL));
  } catch (...) {
    if (submitted && !capturing) {
      const int syncRet = aclrtSynchronizeStream(rawStream);
      if (syncRet != 0) {
        std::lock_guard<std::mutex> lock(handleState->lifecycleMutex);
        handleState->failed = true;
        resources->keepAliveOnFailure = resources;
        ASCEND_LOGE("Cannot confirm FFT completion, ret=%d; keep the execution resources.", syncRet);
      }
    }
    resources->handleLease->finish();
    throw;
  }
  resources->handleLease->finish();
  return 0;
}

} // namespace op_api
