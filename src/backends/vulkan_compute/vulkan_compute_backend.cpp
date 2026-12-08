// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 OpsiClear Research

#include "litejpeg/vulkan_compute_backend.hpp"

#include "backends/vulkan_compute/generated/vulkan_decode_spv.hpp"
#include "core/arena.hpp"
#include "core/parser.hpp"
#include "core/scan_description.hpp"
#include "entropy/arith_decode.hpp"
#include "entropy/scalar_decode.hpp"
#include "kernels/common/scan_workspace.hpp"
#include "litejpeg/litejpeg.hpp"
#include "platform/dynlib.hpp"
#include "platform/fast_copy.hpp"
#include "runtime/decoder_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <shared_mutex>
#include <span>

#if defined(_WIN32) && defined(_M_IX86)
#define LITEJPEG_VK_CALL __stdcall
#else
#define LITEJPEG_VK_CALL
#endif

namespace litejpeg {
namespace {

// ---------------------------------------------------------------------------
// Minimal zero-dependency Vulkan 1.0 ABI declarations
// ---------------------------------------------------------------------------

using VkFlags = uint32_t;
using VkBool32 = uint32_t;
using VkDeviceSize = uint64_t;
using VkResult = int32_t;

using VkInstance = struct VkInstance_T*;
using VkPhysicalDevice = struct VkPhysicalDevice_T*;
using VkDevice = struct VkDevice_T*;
using VkQueue = struct VkQueue_T*;
using VkCommandBuffer = struct VkCommandBuffer_T*;

using VkDeviceMemory = uint64_t;
using VkBuffer = uint64_t;
using VkShaderModule = uint64_t;
using VkDescriptorSetLayout = uint64_t;
using VkPipelineLayout = uint64_t;
using VkPipeline = uint64_t;
using VkDescriptorPool = uint64_t;
using VkDescriptorSet = uint64_t;
using VkCommandPool = uint64_t;
using VkFence = uint64_t;
using VkPipelineCache = uint64_t;

constexpr VkResult kVkSuccess = 0;
constexpr VkDeviceSize kVkWholeSize = ~VkDeviceSize{0};
constexpr uint32_t kVkApiVersion10 = (1u << 22);

constexpr VkFlags kVkQueueComputeBit = 0x00000002u;
constexpr VkFlags kVkBufferUsageTransferSrcBit = 0x00000001u;
constexpr VkFlags kVkBufferUsageTransferDstBit = 0x00000002u;
constexpr VkFlags kVkBufferUsageStorageBufferBit = 0x00000020u;
constexpr VkFlags kVkMemDevLocalBit = 0x00000001u;
constexpr VkFlags kVkMemHostVisibleBit = 0x00000002u;
constexpr VkFlags kVkMemHostCoherentBit = 0x00000004u;
constexpr VkFlags kVkMemHostCachedBit = 0x00000008u;
constexpr VkFlags kVkShaderStageComputeBit = 0x00000020u;
constexpr uint32_t kVkDescriptorTypeStorageBuffer = 7u;
constexpr VkFlags kVkCommandPoolCreateResetCmdBit = 0x00000002u;
constexpr VkFlags kVkCmdBufUsageOneTimeSubmitBit = 0x00000001u;
constexpr uint32_t kVkPipelineBindPointCompute = 1u;

constexpr VkFlags kVkStageTransferBit = 0x00001000u;
constexpr VkFlags kVkStageComputeShaderBit = 0x00000800u;

constexpr VkFlags kVkAccessShaderReadBit = 0x00000020u;
constexpr VkFlags kVkAccessShaderWriteBit = 0x00000040u;
constexpr VkFlags kVkAccessTransferReadBit = 0x00000800u;
constexpr VkFlags kVkAccessTransferWriteBit = 0x00001000u;

struct VkApplicationInfo {
    uint32_t sType;
    const void* pNext;
    const char* pApplicationName;
    uint32_t applicationVersion;
    const char* pEngineName;
    uint32_t engineVersion;
    uint32_t apiVersion;
};

struct VkInstanceCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    const VkApplicationInfo* pApplicationInfo;
    uint32_t enabledLayerCount;
    const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char* const* ppEnabledExtensionNames;
};

struct VkExtent3D {
    uint32_t width;
    uint32_t height;
    uint32_t depth;
};

struct VkQueueFamilyProperties {
    VkFlags queueFlags;
    uint32_t queueCount;
    uint32_t timestampValidBits;
    VkExtent3D minImageTransferGranularity;
};
static_assert(sizeof(VkQueueFamilyProperties) == 24);

struct VkPhysicalDeviceProperties {
    uint32_t apiVersion;
    uint32_t driverVersion;
    uint32_t vendorID;
    uint32_t deviceID;
    uint32_t deviceType;
    char deviceName[256];
    uint8_t pipelineCacheUUID[16];
    uint32_t pad_;
    uint64_t limits_and_sparse[128];
};

struct VkMemoryType {
    VkFlags propertyFlags;
    uint32_t heapIndex;
};

struct VkMemoryHeap {
    VkDeviceSize size;
    VkFlags flags;
    uint32_t pad_;
};

struct VkPhysicalDeviceMemoryProperties {
    uint32_t memoryTypeCount;
    VkMemoryType memoryTypes[32];
    uint32_t memoryHeapCount;
    VkMemoryHeap memoryHeaps[16];
};
static_assert(sizeof(VkPhysicalDeviceMemoryProperties) == 520);
static_assert(offsetof(VkPhysicalDeviceProperties, limits_and_sparse) == 296);

struct VkDeviceQueueCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t queueFamilyIndex;
    uint32_t queueCount;
    const float* pQueuePriorities;
};

struct VkDeviceCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t queueCreateInfoCount;
    const VkDeviceQueueCreateInfo* pQueueCreateInfos;
    uint32_t enabledLayerCount;
    const char* const* ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char* const* ppEnabledExtensionNames;
    const void* pEnabledFeatures;
};

struct VkMemoryRequirements {
    VkDeviceSize size;
    VkDeviceSize alignment;
    uint32_t memoryTypeBits;
    uint32_t pad_;
};
static_assert(sizeof(VkMemoryRequirements) == 24);

struct VkBufferCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    VkDeviceSize size;
    VkFlags usage;
    uint32_t sharingMode;
    uint32_t queueFamilyIndexCount;
    const uint32_t* pQueueFamilyIndices;
};

struct VkMemoryAllocateInfo {
    uint32_t sType;
    const void* pNext;
    VkDeviceSize allocationSize;
    uint32_t memoryTypeIndex;
};

struct VkShaderModuleCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    size_t codeSize;
    const uint32_t* pCode;
};

struct VkDescriptorSetLayoutBinding {
    uint32_t binding;
    uint32_t descriptorType;
    uint32_t descriptorCount;
    VkFlags stageFlags;
    const void* pImmutableSamplers;
};

struct VkDescriptorSetLayoutCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t bindingCount;
    const VkDescriptorSetLayoutBinding* pBindings;
};

struct VkPushConstantRange {
    VkFlags stageFlags;
    uint32_t offset;
    uint32_t size;
};

struct VkPipelineLayoutCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t setLayoutCount;
    const VkDescriptorSetLayout* pSetLayouts;
    uint32_t pushConstantRangeCount;
    const VkPushConstantRange* pPushConstantRanges;
};

struct VkPipelineShaderStageCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    VkFlags stage;
    VkShaderModule module;
    const char* pName;
    const void* pSpecializationInfo;
};

struct VkComputePipelineCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    VkPipelineShaderStageCreateInfo stage;
    VkPipelineLayout layout;
    VkPipeline basePipelineHandle;
    int32_t basePipelineIndex;
};

struct VkDescriptorPoolSize {
    uint32_t type;
    uint32_t descriptorCount;
};

struct VkDescriptorPoolCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t maxSets;
    uint32_t poolSizeCount;
    const VkDescriptorPoolSize* pPoolSizes;
};

struct VkDescriptorSetAllocateInfo {
    uint32_t sType;
    const void* pNext;
    VkDescriptorPool descriptorPool;
    uint32_t descriptorSetCount;
    const VkDescriptorSetLayout* pSetLayouts;
};

struct VkDescriptorBufferInfo {
    VkBuffer buffer;
    VkDeviceSize offset;
    VkDeviceSize range;
};

struct VkWriteDescriptorSet {
    uint32_t sType;
    const void* pNext;
    VkDescriptorSet dstSet;
    uint32_t dstBinding;
    uint32_t dstArrayElement;
    uint32_t descriptorCount;
    uint32_t descriptorType;
    const void* pImageInfo;
    const VkDescriptorBufferInfo* pBufferInfo;
    const void* pTexelBufferView;
};

struct VkCommandPoolCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    uint32_t queueFamilyIndex;
};

struct VkCommandBufferAllocateInfo {
    uint32_t sType;
    const void* pNext;
    VkCommandPool commandPool;
    uint32_t level;
    uint32_t commandBufferCount;
};

struct VkCommandBufferBeginInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
    const void* pInheritanceInfo;
};

struct VkBufferCopy {
    VkDeviceSize srcOffset;
    VkDeviceSize dstOffset;
    VkDeviceSize size;
};

struct VkMemoryBarrier {
    uint32_t sType;
    const void* pNext;
    VkFlags srcAccessMask;
    VkFlags dstAccessMask;
};

struct VkFenceCreateInfo {
    uint32_t sType;
    const void* pNext;
    VkFlags flags;
};

struct VkSubmitInfo {
    uint32_t sType;
    const void* pNext;
    uint32_t waitSemaphoreCount;
    const uint64_t* pWaitSemaphores;
    const VkFlags* pWaitDstStageMask;
    uint32_t commandBufferCount;
    const VkCommandBuffer* pCommandBuffers;
    uint32_t signalSemaphoreCount;
    const uint64_t* pSignalSemaphores;
};

using PFN_vkVoidFunction = void (LITEJPEG_VK_CALL*)(void);
using PFN_vkGetInstanceProcAddr = PFN_vkVoidFunction (LITEJPEG_VK_CALL*)(VkInstance, const char*);
using PFN_vkGetDeviceProcAddr = PFN_vkVoidFunction (LITEJPEG_VK_CALL*)(VkDevice, const char*);
using PFN_vkCreateInstance = VkResult (LITEJPEG_VK_CALL*)(const VkInstanceCreateInfo*, const void*, VkInstance*);
using PFN_vkDestroyInstance = void (LITEJPEG_VK_CALL*)(VkInstance, const void*);
using PFN_vkEnumeratePhysicalDevices = VkResult (LITEJPEG_VK_CALL*)(VkInstance, uint32_t*, VkPhysicalDevice*);
using PFN_vkGetPhysicalDeviceProperties = void (LITEJPEG_VK_CALL*)(VkPhysicalDevice, VkPhysicalDeviceProperties*);
using PFN_vkGetPhysicalDeviceMemoryProperties = void (LITEJPEG_VK_CALL*)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*);
using PFN_vkGetPhysicalDeviceQueueFamilyProperties = void (LITEJPEG_VK_CALL*)(VkPhysicalDevice, uint32_t*, VkQueueFamilyProperties*);
using PFN_vkCreateDevice = VkResult (LITEJPEG_VK_CALL*)(VkPhysicalDevice, const VkDeviceCreateInfo*, const void*, VkDevice*);
using PFN_vkDestroyDevice = void (LITEJPEG_VK_CALL*)(VkDevice, const void*);
using PFN_vkGetDeviceQueue = void (LITEJPEG_VK_CALL*)(VkDevice, uint32_t, uint32_t, VkQueue*);
using PFN_vkQueueSubmit = VkResult (LITEJPEG_VK_CALL*)(VkQueue, uint32_t, const VkSubmitInfo*, VkFence);
using PFN_vkQueueWaitIdle = VkResult (LITEJPEG_VK_CALL*)(VkQueue);
using PFN_vkAllocateMemory = VkResult (LITEJPEG_VK_CALL*)(VkDevice, const VkMemoryAllocateInfo*, const void*, VkDeviceMemory*);
using PFN_vkFreeMemory = void (LITEJPEG_VK_CALL*)(VkDevice, VkDeviceMemory, const void*);
using PFN_vkMapMemory = VkResult (LITEJPEG_VK_CALL*)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void**);
using PFN_vkUnmapMemory = void (LITEJPEG_VK_CALL*)(VkDevice, VkDeviceMemory);
using PFN_vkCreateBuffer = VkResult (LITEJPEG_VK_CALL*)(VkDevice, const VkBufferCreateInfo*, const void*, VkBuffer*);
using PFN_vkDestroyBuffer = void (LITEJPEG_VK_CALL*)(VkDevice, VkBuffer, const void*);
using PFN_vkGetBufferMemoryRequirements = void (LITEJPEG_VK_CALL*)(VkDevice, VkBuffer, VkMemoryRequirements*);
using PFN_vkBindBufferMemory = VkResult (LITEJPEG_VK_CALL*)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize);
using PFN_vkCreateShaderModule = VkResult (LITEJPEG_VK_CALL*)(VkDevice, const VkShaderModuleCreateInfo*, const void*, VkShaderModule*);
using PFN_vkDestroyShaderModule = void (LITEJPEG_VK_CALL*)(VkDevice, VkShaderModule, const void*);
using PFN_vkCreateDescriptorSetLayout = VkResult (LITEJPEG_VK_CALL*)(VkDevice, const VkDescriptorSetLayoutCreateInfo*, const void*, VkDescriptorSetLayout*);
using PFN_vkDestroyDescriptorSetLayout = void (LITEJPEG_VK_CALL*)(VkDevice, VkDescriptorSetLayout, const void*);
using PFN_vkCreatePipelineLayout = VkResult (LITEJPEG_VK_CALL*)(VkDevice, const VkPipelineLayoutCreateInfo*, const void*, VkPipelineLayout*);
using PFN_vkDestroyPipelineLayout = void (LITEJPEG_VK_CALL*)(VkDevice, VkPipelineLayout, const void*);
using PFN_vkCreateComputePipelines = VkResult (LITEJPEG_VK_CALL*)(VkDevice, VkPipelineCache, uint32_t, const VkComputePipelineCreateInfo*, const void*, VkPipeline*);
using PFN_vkDestroyPipeline = void (LITEJPEG_VK_CALL*)(VkDevice, VkPipeline, const void*);
using PFN_vkCreateDescriptorPool = VkResult (LITEJPEG_VK_CALL*)(VkDevice, const VkDescriptorPoolCreateInfo*, const void*, VkDescriptorPool*);
using PFN_vkDestroyDescriptorPool = void (LITEJPEG_VK_CALL*)(VkDevice, VkDescriptorPool, const void*);
using PFN_vkResetDescriptorPool = VkResult (LITEJPEG_VK_CALL*)(VkDevice, VkDescriptorPool, VkFlags);
using PFN_vkAllocateDescriptorSets = VkResult (LITEJPEG_VK_CALL*)(VkDevice, const VkDescriptorSetAllocateInfo*, VkDescriptorSet*);
using PFN_vkUpdateDescriptorSets = void (LITEJPEG_VK_CALL*)(VkDevice, uint32_t, const VkWriteDescriptorSet*, uint32_t, const void*);
using PFN_vkCreateCommandPool = VkResult (LITEJPEG_VK_CALL*)(VkDevice, const VkCommandPoolCreateInfo*, const void*, VkCommandPool*);
using PFN_vkDestroyCommandPool = void (LITEJPEG_VK_CALL*)(VkDevice, VkCommandPool, const void*);
using PFN_vkResetCommandPool = VkResult (LITEJPEG_VK_CALL*)(VkDevice, VkCommandPool, VkFlags);
using PFN_vkAllocateCommandBuffers = VkResult (LITEJPEG_VK_CALL*)(VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer*);
using PFN_vkBeginCommandBuffer = VkResult (LITEJPEG_VK_CALL*)(VkCommandBuffer, const VkCommandBufferBeginInfo*);
using PFN_vkEndCommandBuffer = VkResult (LITEJPEG_VK_CALL*)(VkCommandBuffer);
using PFN_vkCmdBindPipeline = void (LITEJPEG_VK_CALL*)(VkCommandBuffer, uint32_t, VkPipeline);
using PFN_vkCmdBindDescriptorSets = void (LITEJPEG_VK_CALL*)(VkCommandBuffer, uint32_t, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet*, uint32_t, const uint32_t*);
using PFN_vkCmdPushConstants = void (LITEJPEG_VK_CALL*)(VkCommandBuffer, VkPipelineLayout, VkFlags, uint32_t, uint32_t, const void*);
using PFN_vkCmdDispatch = void (LITEJPEG_VK_CALL*)(VkCommandBuffer, uint32_t, uint32_t, uint32_t);
using PFN_vkCmdPipelineBarrier = void (LITEJPEG_VK_CALL*)(VkCommandBuffer, VkFlags, VkFlags, VkFlags, uint32_t, const VkMemoryBarrier*, uint32_t, const void*, uint32_t, const void*);
using PFN_vkCmdCopyBuffer = void (LITEJPEG_VK_CALL*)(VkCommandBuffer, VkBuffer, VkBuffer, uint32_t, const VkBufferCopy*);
using PFN_vkCreateFence = VkResult (LITEJPEG_VK_CALL*)(VkDevice, const VkFenceCreateInfo*, const void*, VkFence*);
using PFN_vkDestroyFence = void (LITEJPEG_VK_CALL*)(VkDevice, VkFence, const void*);
using PFN_vkResetFences = VkResult (LITEJPEG_VK_CALL*)(VkDevice, uint32_t, const VkFence*);
using PFN_vkWaitForFences = VkResult (LITEJPEG_VK_CALL*)(VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t);

template<class Fn>
inline bool load_vk_fn(PFN_vkVoidFunction raw, Fn& out) noexcept {
    static_assert(sizeof(Fn) == sizeof(PFN_vkVoidFunction));
    if (!raw) return false;
    std::memcpy(&out, &raw, sizeof(out));
    return true;
}

struct VkDriver {
    detail::DynLib lib;
    PFN_vkGetInstanceProcAddr get_instance_proc = nullptr;
    PFN_vkCreateInstance create_instance = nullptr;
    PFN_vkDestroyInstance destroy_instance = nullptr;
    PFN_vkEnumeratePhysicalDevices enum_phys_devs = nullptr;
    PFN_vkGetPhysicalDeviceProperties get_phys_props = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties get_phys_mem = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties get_queue_props = nullptr;
    PFN_vkCreateDevice create_device = nullptr;
    PFN_vkGetDeviceProcAddr get_device_proc = nullptr;

    PFN_vkDestroyDevice destroy_device = nullptr;
    PFN_vkGetDeviceQueue get_queue = nullptr;
    PFN_vkQueueSubmit queue_submit = nullptr;
    PFN_vkQueueWaitIdle queue_wait_idle = nullptr;
    PFN_vkAllocateMemory alloc_mem = nullptr;
    PFN_vkFreeMemory free_mem = nullptr;
    PFN_vkMapMemory map_mem = nullptr;
    PFN_vkUnmapMemory unmap_mem = nullptr;
    PFN_vkCreateBuffer create_buf = nullptr;
    PFN_vkDestroyBuffer destroy_buf = nullptr;
    PFN_vkGetBufferMemoryRequirements get_buf_reqs = nullptr;
    PFN_vkBindBufferMemory bind_buf = nullptr;
    PFN_vkCreateShaderModule create_shader = nullptr;
    PFN_vkDestroyShaderModule destroy_shader = nullptr;
    PFN_vkCreateDescriptorSetLayout create_dsl = nullptr;
    PFN_vkDestroyDescriptorSetLayout destroy_dsl = nullptr;
    PFN_vkCreatePipelineLayout create_pl = nullptr;
    PFN_vkDestroyPipelineLayout destroy_pl = nullptr;
    PFN_vkCreateComputePipelines create_pipes = nullptr;
    PFN_vkDestroyPipeline destroy_pipe = nullptr;
    PFN_vkCreateDescriptorPool create_dp = nullptr;
    PFN_vkDestroyDescriptorPool destroy_dp = nullptr;
    PFN_vkResetDescriptorPool reset_dp = nullptr;
    PFN_vkAllocateDescriptorSets alloc_ds = nullptr;
    PFN_vkUpdateDescriptorSets update_ds = nullptr;
    PFN_vkCreateCommandPool create_cp = nullptr;
    PFN_vkDestroyCommandPool destroy_cp = nullptr;
    PFN_vkResetCommandPool reset_cp = nullptr;
    PFN_vkAllocateCommandBuffers alloc_cb = nullptr;
    PFN_vkBeginCommandBuffer begin_cb = nullptr;
    PFN_vkEndCommandBuffer end_cb = nullptr;
    PFN_vkCmdBindPipeline cmd_bind_pipe = nullptr;
    PFN_vkCmdBindDescriptorSets cmd_bind_ds = nullptr;
    PFN_vkCmdPushConstants cmd_push_const = nullptr;
    PFN_vkCmdDispatch cmd_dispatch = nullptr;
    PFN_vkCmdPipelineBarrier cmd_barrier = nullptr;
    PFN_vkCmdCopyBuffer cmd_copy_buf = nullptr;
    PFN_vkCreateFence create_fence = nullptr;
    PFN_vkDestroyFence destroy_fence = nullptr;
    PFN_vkResetFences reset_fences = nullptr;
    PFN_vkWaitForFences wait_fences = nullptr;

    bool open_loader() noexcept {
#if defined(_WIN32)
        static const char* const kLibs[] = {"vulkan-1.dll"};
#elif defined(__APPLE__)
        static const char* const kLibs[] = {"libvulkan.1.dylib", "libMoltenVK.dylib"};
#else
        static const char* const kLibs[] = {"libvulkan.so.1", "libvulkan.so"};
#endif
        if (!lib.try_open_any(kLibs) || !lib.bind(get_instance_proc, "vkGetInstanceProcAddr")) return false;
        return load_vk_fn(get_instance_proc(nullptr, "vkCreateInstance"), create_instance);
    }

    bool load_instance(VkInstance inst) noexcept {
        return load_vk_fn(get_instance_proc(inst, "vkDestroyInstance"), destroy_instance) &&
               load_vk_fn(get_instance_proc(inst, "vkEnumeratePhysicalDevices"), enum_phys_devs) &&
               load_vk_fn(get_instance_proc(inst, "vkGetPhysicalDeviceProperties"), get_phys_props) &&
               load_vk_fn(get_instance_proc(inst, "vkGetPhysicalDeviceMemoryProperties"), get_phys_mem) &&
               load_vk_fn(get_instance_proc(inst, "vkGetPhysicalDeviceQueueFamilyProperties"), get_queue_props) &&
               load_vk_fn(get_instance_proc(inst, "vkCreateDevice"), create_device) &&
               load_vk_fn(get_instance_proc(inst, "vkGetDeviceProcAddr"), get_device_proc);
    }

    bool load_device(VkDevice dev) noexcept {
        auto dev_fn = [&](const char* name, auto& out) noexcept {
            return load_vk_fn(get_device_proc(dev, name), out);
        };
        return dev_fn("vkDestroyDevice", destroy_device) &&
               dev_fn("vkGetDeviceQueue", get_queue) &&
               dev_fn("vkQueueSubmit", queue_submit) &&
               dev_fn("vkQueueWaitIdle", queue_wait_idle) &&
               dev_fn("vkAllocateMemory", alloc_mem) &&
               dev_fn("vkFreeMemory", free_mem) &&
               dev_fn("vkMapMemory", map_mem) &&
               dev_fn("vkUnmapMemory", unmap_mem) &&
               dev_fn("vkCreateBuffer", create_buf) &&
               dev_fn("vkDestroyBuffer", destroy_buf) &&
               dev_fn("vkGetBufferMemoryRequirements", get_buf_reqs) &&
               dev_fn("vkBindBufferMemory", bind_buf) &&
               dev_fn("vkCreateShaderModule", create_shader) &&
               dev_fn("vkDestroyShaderModule", destroy_shader) &&
               dev_fn("vkCreateDescriptorSetLayout", create_dsl) &&
               dev_fn("vkDestroyDescriptorSetLayout", destroy_dsl) &&
               dev_fn("vkCreatePipelineLayout", create_pl) &&
               dev_fn("vkDestroyPipelineLayout", destroy_pl) &&
               dev_fn("vkCreateComputePipelines", create_pipes) &&
               dev_fn("vkDestroyPipeline", destroy_pipe) &&
               dev_fn("vkCreateDescriptorPool", create_dp) &&
               dev_fn("vkDestroyDescriptorPool", destroy_dp) &&
               dev_fn("vkResetDescriptorPool", reset_dp) &&
               dev_fn("vkAllocateDescriptorSets", alloc_ds) &&
               dev_fn("vkUpdateDescriptorSets", update_ds) &&
               dev_fn("vkCreateCommandPool", create_cp) &&
               dev_fn("vkDestroyCommandPool", destroy_cp) &&
               dev_fn("vkResetCommandPool", reset_cp) &&
               dev_fn("vkAllocateCommandBuffers", alloc_cb) &&
               dev_fn("vkBeginCommandBuffer", begin_cb) &&
               dev_fn("vkEndCommandBuffer", end_cb) &&
               dev_fn("vkCmdBindPipeline", cmd_bind_pipe) &&
               dev_fn("vkCmdBindDescriptorSets", cmd_bind_ds) &&
               dev_fn("vkCmdPushConstants", cmd_push_const) &&
               dev_fn("vkCmdDispatch", cmd_dispatch) &&
               dev_fn("vkCmdPipelineBarrier", cmd_barrier) &&
               dev_fn("vkCmdCopyBuffer", cmd_copy_buf) &&
               dev_fn("vkCreateFence", create_fence) &&
               dev_fn("vkDestroyFence", destroy_fence) &&
               dev_fn("vkResetFences", reset_fences) &&
               dev_fn("vkWaitForFences", wait_fences);
    }
};

// ---------------------------------------------------------------------------
// Checked math & support validation helpers
// ---------------------------------------------------------------------------

inline bool checked_add(size_t a, size_t b, size_t& out) noexcept {
    if (b > (std::numeric_limits<size_t>::max)() - a) return false;
    out = a + b;
    return true;
}

inline bool checked_mul(size_t a, size_t b, size_t& out) noexcept {
    if (a != 0u && b > (std::numeric_limits<size_t>::max)() / a) return false;
    out = a * b;
    return true;
}

inline bool rectangle_bounds(size_t pitch, size_t row_bytes, size_t height, size_t& extent) noexcept {
    if (!row_bytes || !height || pitch < row_bytes) return false;
    size_t tail = 0;
    if (!checked_mul(height - 1u, pitch, tail) || !checked_add(tail, row_bytes, extent)) return false;
    return true;
}

inline bool is_supported_vulkan_format(PixelFormat fmt) noexcept {
    switch (fmt) {
        case PixelFormat::RGB24:
        case PixelFormat::BGR24:
        case PixelFormat::RGBA32:
        case PixelFormat::BGRA32:
        case PixelFormat::Gray8:
        case PixelFormat::PlanarYCbCr8:
        case PixelFormat::NV12:
        case PixelFormat::NV21:
            return true;
        case PixelFormat::CMYK32:
        case PixelFormat::RGB48:
        case PixelFormat::Gray16:
            return false;
    }
    return false;
}

inline bool supports_vulkan_params(const ImageInfo& info, const DecodeOptions& opt, OutputKind out_kind) noexcept {
    if (info.precision != 8u || info.width == 0u || info.height == 0u || info.is_lossless) return false;
    if (opt.idct != IdctMode::ISlow) return false;
    if (opt.scale != ScaleFactor::Scale1_1 && opt.scale != ScaleFactor::Scale1_2) return false;
    if (opt.auto_orient && info.exif_orientation >= 2u && info.exif_orientation <= 8u) return false;
    if (!is_supported_vulkan_format(opt.format)) return false;

    const bool planar = opt.format == PixelFormat::PlanarYCbCr8;
    const bool semi = layout_detail::semi_planar(opt.format);
    if (info.num_components == 1u) {
        if (planar) return false;
    } else if (info.num_components == 3u) {
        if (info.color_space == ColorSpace::Rgb) {
            if (planar || semi) return false;
        } else if (info.color_space != ColorSpace::YCbCr) {
            return false;
        }
    } else {
        return false;
    }

    kernels::common::CompScalePlan plan[4]{};
    kernels::common::compute_scale_plan(info, opt.scale, plan);
    const uint32_t scale_den = static_cast<uint32_t>(opt.scale);
    const uint32_t scaled_w = static_cast<uint32_t>(layout_detail::ceil_div(info.width, scale_den));
    const uint32_t scaled_h = static_cast<uint32_t>(layout_detail::ceil_div(info.height, scale_den));

    for (uint8_t c = 0u; c < info.num_components; ++c) {
        if (plan[c].dct_size != 8u && plan[c].dct_size != 4u) return false;
        if (plan[c].eff_h_upsample > 2u || plan[c].eff_v_upsample > 2u) return false;
    }
    if (info.num_components == 3u) {
        if (info.components[0].h_samp != info.max_h_samp || info.components[0].v_samp != info.max_v_samp) {
            return false;
        }
        const auto& cb = plan[1];
        const auto& cr = plan[2];
        if (cb.eff_h_upsample != cr.eff_h_upsample || cb.eff_v_upsample != cr.eff_v_upsample ||
            cb.comp_out_w != cr.comp_out_w || cb.comp_out_h != cr.comp_out_h) {
            return false;
        }
        if (planar && out_kind == OutputKind::Device && scale_den == 2u) {
            if (info.max_h_samp != info.components[1].h_samp * 2u && info.max_h_samp != info.components[1].h_samp) {
                return false;
            }
            if (info.max_v_samp != info.components[1].v_samp * 2u && info.max_v_samp != info.components[1].v_samp) {
                return false;
            }
        }
        if (cb.comp_out_w * cb.eff_h_upsample < scaled_w || cb.comp_out_h * cb.eff_v_upsample < scaled_h) {
            return false;
        }
    }
    return true;
}

struct VulkanBuf {
    VkBuffer buffer = 0;
    VkDeviceMemory memory = 0;
    size_t logical_bytes = 0;
    size_t capacity = 0;
    void* mapped = nullptr;
};

struct OwnedDeviceAlloc {
    VkBuffer buffer = 0;
    VkDeviceMemory memory = 0;
    size_t logical_bytes = 0;
    size_t alloc_bytes = 0;
};

struct OwnedPinnedAlloc {
    void* mapped = nullptr;
    VkBuffer buffer = 0;
    VkDeviceMemory memory = 0;
    size_t bytes = 0;
};

struct HostCopyPlane {
    uint8_t* dst = nullptr;
    size_t dst_stride = 0;
    size_t src_offset = 0;
    size_t row_bytes = 0;
    uint32_t height = 0;
};

struct CompGpuJob {
    uint32_t coeffs_word_off = 0;
    uint32_t quants_word_off = 0;
    uint32_t planar_word_off = 0;
    uint32_t bh = 0;
    uint32_t mbh = 0;
    uint32_t bv = 0;
    uint32_t dct = 8;
    uint32_t cw = 0;
    uint32_t ch = 0;
};

struct GpuJobRecord {
    size_t item_index = 0;
    uint8_t active_comps = 0;
    CompGpuJob comps[3]{};

    VkBuffer dev_dst_buffer = 0;
    uint32_t dst_word_off = 0;
    uint32_t tot_w = 0;
    uint32_t out_p = 0;
    uint32_t out_w = 0;
    uint32_t out_h = 0;
    uint32_t roi_x = 0;
    uint32_t roi_y = 0;
    uint32_t p1_off = 0;
    uint32_t p1_p = 0;
    uint32_t p2_off = 0;
    uint32_t flags = 0;
    PixelFormat format = PixelFormat::RGB24;

    bool is_host = true;
    bool concealed = false;
    uint8_t plane_count = 0;
    size_t readback_byte_off = 0;
    size_t readback_bytes = 0;
    HostCopyPlane copy_planes[3]{};
};

} // namespace

struct VulkanComputeBackend::Impl {
    static inline std::shared_mutex lifetime;

    std::mutex work;
    VkDriver vk{};
    VulkanComputeRuntimeInfo info{};
    bool auto_selected_device = false;

    VkInstance instance = nullptr;
    VkPhysicalDevice phys_dev = nullptr;
    VkDevice device = nullptr;
    VkQueue compute_queue = nullptr;
    VkPhysicalDeviceMemoryProperties mem_props{};

    VkShaderModule idct_shader = 0;
    VkShaderModule color_shader = 0;
    VkDescriptorSetLayout dsl = 0;
    VkPipelineLayout pipe_layout = 0;
    VkPipeline idct_pipe = 0;
    VkPipeline color_pipe = 0;

    struct Bank {
        VkCommandPool cmd_pool = 0;
        VkCommandBuffer cmd = nullptr;
        VkFence fence = 0;
        VkDescriptorPool desc_pool = 0;
        VkDescriptorSet* desc_sets = nullptr;
        uint32_t desc_cap = 0;

        VulkanBuf stage_up{};
        VulkanBuf dev_coeffs{};
        VulkanBuf dev_quants{};
        VulkanBuf dev_planar{};
        VulkanBuf dev_dst{};
        VulkanBuf stage_down{};

        GpuJobRecord* jobs = nullptr;
        size_t job_cap = 0;
        size_t gpu_job_count = 0;
        size_t readback_bytes = 0;

        bool in_flight = false;
        bool gpu_submitted = false;
        bool is_host = false;
        std::span<BatchItem> host_items{};
        std::span<DeviceSurface> dev_dsts{};
        std::span<DecodeResult> dev_results{};
        std::span<DeviceBatchItem> dev_items{};
    } banks[2]{};

    uint32_t async_head = 0;
    uint32_t async_count = 0;

    LeasedArena parser_arena{default_allocator(), MemoryPolicy{128ULL << 20, 0u, false}};
    OwnedDeviceAlloc* owned_device = nullptr;
    size_t owned_device_count = 0;
    size_t owned_device_cap = 0;

    OwnedPinnedAlloc* owned_pinned = nullptr;
    size_t owned_pinned_count = 0;
    size_t owned_pinned_cap = 0;

    ~Impl() noexcept {
        shutdown();
    }

    uint32_t find_memory_type(uint32_t type_bits, VkFlags preferred, VkFlags required) const noexcept {
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const VkFlags flags = (pass == 0u) ? preferred : required;
            for (uint32_t i = 0u; i < mem_props.memoryTypeCount; ++i) {
                if ((type_bits & (1u << i)) != 0u &&
                    (mem_props.memoryTypes[i].propertyFlags & flags) == flags) {
                    return i;
                }
            }
        }
        return UINT32_MAX;
    }

    void destroy_buf(VulkanBuf& b) noexcept {
        if (!device) return;
        if (b.mapped && b.memory) {
            vk.unmap_mem(device, b.memory);
            b.mapped = nullptr;
        }
        if (b.buffer) {
            vk.destroy_buf(device, b.buffer, nullptr);
            b.buffer = 0;
        }
        if (b.memory) {
            vk.free_mem(device, b.memory, nullptr);
            b.memory = 0;
        }
        b.logical_bytes = 0;
        b.capacity = 0;
    }

    bool alloc_buf(size_t size, VkFlags usage, VkFlags pref_mem, VkFlags req_mem,
                   bool map, VulkanBuf& out) noexcept {
        size_t rounded = (std::max<size_t>)(64u, (size + 63u) & ~size_t{63u});
        if (rounded < size) rounded = size;
        VkBufferCreateInfo bci{};
        bci.sType = 12u;
        bci.size = static_cast<VkDeviceSize>(rounded);
        bci.usage = usage;
        bci.sharingMode = 0u;
        VkBuffer buf = 0;
        if (vk.create_buf(device, &bci, nullptr, &buf) != kVkSuccess || !buf) return false;

        VkMemoryRequirements reqs{};
        vk.get_buf_reqs(device, buf, &reqs);
        const uint32_t mem_idx = find_memory_type(reqs.memoryTypeBits, pref_mem, req_mem);
        if (mem_idx == UINT32_MAX) {
            vk.destroy_buf(device, buf, nullptr);
            return false;
        }
        VkMemoryAllocateInfo mai{};
        mai.sType = 5u;
        mai.allocationSize = reqs.size;
        mai.memoryTypeIndex = mem_idx;
        VkDeviceMemory mem = 0;
        if (vk.alloc_mem(device, &mai, nullptr, &mem) != kVkSuccess || !mem) {
            vk.destroy_buf(device, buf, nullptr);
            return false;
        }
        if (vk.bind_buf(device, buf, mem, 0u) != kVkSuccess) {
            vk.free_mem(device, mem, nullptr);
            vk.destroy_buf(device, buf, nullptr);
            return false;
        }
        void* mapped = nullptr;
        if (map && vk.map_mem(device, mem, 0u, kVkWholeSize, 0u, &mapped) != kVkSuccess) {
            vk.free_mem(device, mem, nullptr);
            vk.destroy_buf(device, buf, nullptr);
            return false;
        }
        out.buffer = buf;
        out.memory = mem;
        out.logical_bytes = size;
        out.capacity = rounded;
        out.mapped = mapped;
        return true;
    }

    bool reserve_buf(VulkanBuf& b, size_t needed, VkFlags usage, VkFlags pref_mem,
                     VkFlags req_mem, bool map) noexcept {
        const size_t min_bytes = (std::max<size_t>)(64u, needed);
        if (b.buffer && b.capacity >= min_bytes) {
            b.logical_bytes = min_bytes;
            return true;
        }
        size_t grow = min_bytes;
        if (b.capacity != 0u && b.capacity <= (std::numeric_limits<size_t>::max)() / 2u) {
            grow = (std::max)(grow, b.capacity * 2u);
        }
        destroy_buf(b);
        return alloc_buf(grow, usage, pref_mem, req_mem, map, b);
    }

    bool reserve_bank_jobs(Bank& b, size_t count) noexcept {
        if (count <= b.job_cap) return true;
        auto* next = new (std::nothrow) GpuJobRecord[count]{};
        if (!next) return false;
        delete[] b.jobs;
        b.jobs = next;
        b.job_cap = count;
        return true;
    }

    bool reserve_bank_descriptors(Bank& b, uint32_t needed_sets) noexcept {
        const uint32_t count = (std::max)(1u, needed_sets);
        if (!b.desc_pool || b.desc_cap < count) {
            if (b.desc_pool) {
                vk.destroy_dp(device, b.desc_pool, nullptr);
                b.desc_pool = 0;
            }
            const uint32_t cap = (std::max)(count, (std::max)(b.desc_cap * 2u, 64u));
            delete[] b.desc_sets;
            b.desc_sets = nullptr;
            b.desc_cap = 0;
            VkDescriptorPoolSize pool_size{};
            pool_size.type = kVkDescriptorTypeStorageBuffer;
            pool_size.descriptorCount = cap * 4u;

            VkDescriptorPoolCreateInfo dpci{};
            dpci.sType = 33u;
            dpci.maxSets = cap;
            dpci.poolSizeCount = 1u;
            dpci.pPoolSizes = &pool_size;
            if (vk.create_dp(device, &dpci, nullptr, &b.desc_pool) != kVkSuccess || !b.desc_pool) {
                return false;
            }
            b.desc_sets = new (std::nothrow) VkDescriptorSet[cap]{};
            if (!b.desc_sets) {
                vk.destroy_dp(device, b.desc_pool, nullptr);
                b.desc_pool = 0;
                return false;
            }
            b.desc_cap = cap;
        }
        return vk.reset_dp(device, b.desc_pool, 0u) == kVkSuccess;
    }

    bool initialize(VulkanComputeConfig cfg) noexcept {
        if (!vk.open_loader()) return false;

        VkApplicationInfo app{};
        app.sType = 0u;
        app.pApplicationName = "liteJpeg";
        app.applicationVersion = 1u;
        app.pEngineName = "liteJpeg";
        app.engineVersion = 1u;
        app.apiVersion = kVkApiVersion10;

        VkInstanceCreateInfo ici{};
        ici.sType = 1u;
        ici.pApplicationInfo = &app;
        if (vk.create_instance(&ici, nullptr, &instance) != kVkSuccess || !instance) {
            shutdown();
            return false;
        }
        if (!vk.load_instance(instance)) {
            shutdown();
            return false;
        }

        uint32_t dev_count = 0u;
        if (vk.enum_phys_devs(instance, &dev_count, nullptr) != kVkSuccess || dev_count == 0u) {
            shutdown();
            return false;
        }
        auto* devs = new (std::nothrow) VkPhysicalDevice[dev_count]{};
        if (!devs) {
            shutdown();
            return false;
        }
        if (vk.enum_phys_devs(instance, &dev_count, devs) != kVkSuccess || dev_count == 0u) {
            delete[] devs;
            shutdown();
            return false;
        }

        auto find_compute_queue = [&](VkPhysicalDevice pd, uint32_t& qf) noexcept -> bool {
            uint32_t qcount = 0u;
            vk.get_queue_props(pd, &qcount, nullptr);
            if (qcount == 0u) return false;
            auto* qprops = new (std::nothrow) VkQueueFamilyProperties[qcount]{};
            if (!qprops) return false;
            vk.get_queue_props(pd, &qcount, qprops);
            bool found = false;
            for (uint32_t i = 0u; i < qcount; ++i) {
                if ((qprops[i].queueFlags & kVkQueueComputeBit) != 0u && qprops[i].queueCount > 0u) {
                    qf = i;
                    found = true;
                    break;
                }
            }
            delete[] qprops;
            return found;
        };

        int chosen_idx = -1;
        uint32_t chosen_qf = 0u;
        VkPhysicalDeviceProperties chosen_props{};

        if (cfg.device_id >= 0) {
            if (static_cast<uint32_t>(cfg.device_id) < dev_count &&
                find_compute_queue(devs[cfg.device_id], chosen_qf)) {
                chosen_idx = cfg.device_id;
                vk.get_phys_props(devs[chosen_idx], &chosen_props);
            }
        } else {
            auto_selected_device = true;
            for (uint32_t pass = 0u; pass < 2u && chosen_idx < 0; ++pass) {
                const bool want_discrete = (pass == 0u) && cfg.prefer_discrete;
                for (uint32_t i = 0u; i < dev_count; ++i) {
                    VkPhysicalDeviceProperties p{};
                    vk.get_phys_props(devs[i], &p);
                    if (want_discrete && p.deviceType != 2u) continue;
                    uint32_t qf = 0u;
                    if (!find_compute_queue(devs[i], qf)) continue;
                    chosen_idx = static_cast<int>(i);
                    chosen_qf = qf;
                    chosen_props = p;
                    break;
                }
            }
        }

        if (chosen_idx < 0) {
            delete[] devs;
            shutdown();
            return false;
        }
        phys_dev = devs[chosen_idx];
        delete[] devs;
        vk.get_phys_mem(phys_dev, &mem_props);

        const float priority = 1.0f;
        VkDeviceQueueCreateInfo dqci{};
        dqci.sType = 2u;
        dqci.queueFamilyIndex = chosen_qf;
        dqci.queueCount = 1u;
        dqci.pQueuePriorities = &priority;

        VkDeviceCreateInfo dci{};
        dci.sType = 3u;
        dci.queueCreateInfoCount = 1u;
        dci.pQueueCreateInfos = &dqci;
        if (vk.create_device(phys_dev, &dci, nullptr, &device) != kVkSuccess || !device ||
            !vk.load_device(device)) {
            shutdown();
            return false;
        }
        vk.get_queue(device, chosen_qf, 0u, &compute_queue);
        if (!compute_queue) {
            shutdown();
            return false;
        }

        auto create_shader_mod = [&](std::span<const uint32_t> spv, VkShaderModule& out) noexcept {
            VkShaderModuleCreateInfo smci{};
            smci.sType = 16u;
            smci.codeSize = spv.size() * sizeof(uint32_t);
            smci.pCode = spv.data();
            return vk.create_shader(device, &smci, nullptr, &out) == kVkSuccess && out != 0;
        };
        if (!create_shader_mod(vulkan_spv::kIdctIslowSpv, idct_shader) ||
            !create_shader_mod(vulkan_spv::kColorPackSpv, color_shader)) {
            shutdown();
            return false;
        }

        VkDescriptorSetLayoutBinding bindings[4]{};
        for (uint32_t i = 0u; i < 4u; ++i) {
            bindings[i].binding = i;
            bindings[i].descriptorType = kVkDescriptorTypeStorageBuffer;
            bindings[i].descriptorCount = 1u;
            bindings[i].stageFlags = kVkShaderStageComputeBit;
        }
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = 32u;
        dslci.bindingCount = 4u;
        dslci.pBindings = bindings;
        if (vk.create_dsl(device, &dslci, nullptr, &dsl) != kVkSuccess || !dsl) {
            shutdown();
            return false;
        }

        VkPushConstantRange pc_range{};
        pc_range.stageFlags = kVkShaderStageComputeBit;
        pc_range.offset = 0u;
        pc_range.size = 80u;
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = 30u;
        plci.setLayoutCount = 1u;
        plci.pSetLayouts = &dsl;
        plci.pushConstantRangeCount = 1u;
        plci.pPushConstantRanges = &pc_range;
        if (vk.create_pl(device, &plci, nullptr, &pipe_layout) != kVkSuccess || !pipe_layout) {
            shutdown();
            return false;
        }

        VkComputePipelineCreateInfo pipe_ci[2]{};
        pipe_ci[0].sType = 29u;
        pipe_ci[0].stage.sType = 18u;
        pipe_ci[0].stage.stage = kVkShaderStageComputeBit;
        pipe_ci[0].stage.module = idct_shader;
        pipe_ci[0].stage.pName = "main";
        pipe_ci[0].layout = pipe_layout;
        pipe_ci[0].basePipelineIndex = -1;

        pipe_ci[1].sType = 29u;
        pipe_ci[1].stage.sType = 18u;
        pipe_ci[1].stage.stage = kVkShaderStageComputeBit;
        pipe_ci[1].stage.module = color_shader;
        pipe_ci[1].stage.pName = "main";
        pipe_ci[1].layout = pipe_layout;
        pipe_ci[1].basePipelineIndex = -1;

        VkPipeline pipes[2]{};
        if (vk.create_pipes(device, 0u, 2u, pipe_ci, nullptr, pipes) != kVkSuccess || !pipes[0] || !pipes[1]) {
            shutdown();
            return false;
        }
        idct_pipe = pipes[0];
        color_pipe = pipes[1];

        for (Bank& b : banks) {
            VkCommandPoolCreateInfo cpci{};
            cpci.sType = 39u;
            cpci.flags = kVkCommandPoolCreateResetCmdBit;
            cpci.queueFamilyIndex = chosen_qf;
            if (vk.create_cp(device, &cpci, nullptr, &b.cmd_pool) != kVkSuccess || !b.cmd_pool) {
                shutdown();
                return false;
            }
            VkCommandBufferAllocateInfo cbai{};
            cbai.sType = 40u;
            cbai.commandPool = b.cmd_pool;
            cbai.level = 0u;
            cbai.commandBufferCount = 1u;
            if (vk.alloc_cb(device, &cbai, &b.cmd) != kVkSuccess || !b.cmd) {
                shutdown();
                return false;
            }
            VkFenceCreateInfo fci{};
            fci.sType = 8u;
            if (vk.create_fence(device, &fci, nullptr, &b.fence) != kVkSuccess || !b.fence) {
                shutdown();
                return false;
            }
        }

        info.available = true;
        info.device_id = chosen_idx;
        info.api_version = chosen_props.apiVersion;
        info.driver_version = chosen_props.driverVersion;
        info.vendor_id = chosen_props.vendorID;
        info.device_type = chosen_props.deviceType;
        info.compute_queue_family = chosen_qf;
        std::memcpy(info.device_name, chosen_props.deviceName, sizeof(info.device_name));
        info.device_name[sizeof(info.device_name) - 1u] = '\0';
        return true;
    }

    void shutdown() noexcept {
        if (device) {
            if (compute_queue) vk.queue_wait_idle(compute_queue);
            for (Bank& b : banks) {
                destroy_buf(b.stage_up);
                destroy_buf(b.dev_coeffs);
                destroy_buf(b.dev_quants);
                destroy_buf(b.dev_planar);
                destroy_buf(b.dev_dst);
                destroy_buf(b.stage_down);
                if (b.desc_pool) {
                    vk.destroy_dp(device, b.desc_pool, nullptr);
                    b.desc_pool = 0;
                }
                delete[] b.desc_sets;
                b.desc_sets = nullptr;
                delete[] b.jobs;
                b.jobs = nullptr;
                if (b.fence) {
                    vk.destroy_fence(device, b.fence, nullptr);
                    b.fence = 0;
                }
                if (b.cmd_pool) {
                    vk.destroy_cp(device, b.cmd_pool, nullptr);
                    b.cmd_pool = 0;
                }
                b.cmd = nullptr;
            }
            for (size_t i = 0u; i < owned_device_count; ++i) {
                if (owned_device[i].buffer) vk.destroy_buf(device, owned_device[i].buffer, nullptr);
                if (owned_device[i].memory) vk.free_mem(device, owned_device[i].memory, nullptr);
            }
            for (size_t i = 0u; i < owned_pinned_count; ++i) {
                if (owned_pinned[i].mapped && owned_pinned[i].memory) {
                    vk.unmap_mem(device, owned_pinned[i].memory);
                }
                if (owned_pinned[i].buffer) vk.destroy_buf(device, owned_pinned[i].buffer, nullptr);
                if (owned_pinned[i].memory) vk.free_mem(device, owned_pinned[i].memory, nullptr);
            }
            if (idct_pipe) vk.destroy_pipe(device, idct_pipe, nullptr);
            if (color_pipe) vk.destroy_pipe(device, color_pipe, nullptr);
            if (pipe_layout) vk.destroy_pl(device, pipe_layout, nullptr);
            if (dsl) vk.destroy_dsl(device, dsl, nullptr);
            if (idct_shader) vk.destroy_shader(device, idct_shader, nullptr);
            if (color_shader) vk.destroy_shader(device, color_shader, nullptr);
            vk.destroy_device(device, nullptr);
            device = nullptr;
        }
        delete[] owned_device;
        owned_device = nullptr;
        owned_device_count = 0u;
        owned_device_cap = 0u;
        delete[] owned_pinned;
        owned_pinned = nullptr;
        owned_pinned_count = 0u;
        owned_pinned_cap = 0u;

        if (instance && vk.destroy_instance) {
            vk.destroy_instance(instance, nullptr);
            instance = nullptr;
        }
        info.available = false;
        compute_queue = nullptr;
        phys_dev = nullptr;
        idct_pipe = 0;
        color_pipe = 0;
        pipe_layout = 0;
        dsl = 0;
        idct_shader = 0;
        color_shader = 0;
        vk.lib.close();
    }

    const OwnedDeviceAlloc* find_owned_device(uint64_t handle) const noexcept {
        const VkBuffer b = static_cast<VkBuffer>(handle);
        if (!b) return nullptr;
        for (size_t i = 0u; i < owned_device_count; ++i) {
            if (owned_device[i].buffer == b) return &owned_device[i];
        }
        return nullptr;
    }

    bool find_owned_pinned(const void* ptr, size_t bytes, VkBuffer& out_buf, size_t& out_off) const noexcept {
        if (!ptr || !bytes) return false;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
        for (size_t i = 0u; i < owned_pinned_count; ++i) {
            const uintptr_t base = reinterpret_cast<uintptr_t>(owned_pinned[i].mapped);
            if (addr >= base && addr - base <= owned_pinned[i].bytes &&
                bytes <= owned_pinned[i].bytes - (addr - base)) {
                out_buf = owned_pinned[i].buffer;
                out_off = static_cast<size_t>(addr - base);
                return true;
            }
        }
        return false;
    }

    template<class T>
    static bool grow_owned_table(T*& arr, size_t& count, size_t& cap) noexcept {
        if (count < cap) return true;
        const size_t next_cap = cap ? cap * 2u : 16u;
        auto* next = new (std::nothrow) T[next_cap]{};
        if (!next) return false;
        if (count) std::memcpy(next, arr, count * sizeof(T));
        delete[] arr;
        arr = next;
        cap = next_cap;
        return true;
    }

    template<class T, class Fn>
    static T access(Impl* const& slot, T fallback, Fn fn) noexcept {
        std::shared_lock<std::shared_mutex> live(lifetime);
        if (!slot) return fallback;
        std::lock_guard<std::mutex> lock(slot->work);
        if (!slot->info.available) return fallback;
        return fn(*slot);
    }

    void write_descriptor_set(VkDescriptorSet set, VkBuffer coeffs, VkBuffer quants,
                              VkBuffer planar, VkBuffer dst) noexcept {
        const VkBuffer bufs[4]{coeffs, quants, planar, dst};
        VkDescriptorBufferInfo buf_infos[4]{};
        VkWriteDescriptorSet writes[4]{};
        for (uint32_t i = 0u; i < 4u; ++i) {
            buf_infos[i].buffer = bufs[i];
            buf_infos[i].offset = 0u;
            buf_infos[i].range = kVkWholeSize;
            writes[i].sType = 35u;
            writes[i].dstSet = set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1u;
            writes[i].descriptorType = kVkDescriptorTypeStorageBuffer;
            writes[i].pBufferInfo = &buf_infos[i];
        }
        vk.update_ds(device, 4u, writes, 0u, nullptr);
    }

    bool submit_one_cmd(Bank& b) noexcept {
        VkSubmitInfo si{};
        si.sType = 4u;
        si.commandBufferCount = 1u;
        si.pCommandBuffers = &b.cmd;
        return vk.reset_fences(device, 1u, &b.fence) == kVkSuccess &&
               vk.queue_submit(compute_queue, 1u, &si, b.fence) == kVkSuccess;
    }

    bool wait_fence(Bank& b) noexcept {
        return vk.wait_fences(device, 1u, &b.fence, 1u, (std::numeric_limits<uint64_t>::max)()) == kVkSuccess;
    }

    bool finish_bank(Bank& b) noexcept {
        if (!b.in_flight) return false;
        bool ok = true;
        if (b.gpu_submitted) {
            ok = wait_fence(b);
        }
        if (ok && b.is_host) {
            const uint8_t* mapped = static_cast<const uint8_t*>(b.stage_down.mapped);
            for (size_t i = 0u; i < b.gpu_job_count; ++i) {
                const GpuJobRecord& j = b.jobs[i];
                for (uint8_t p = 0u; p < j.plane_count; ++p) {
                    const HostCopyPlane& cp = j.copy_planes[p];
                    detail::copy_rows_streaming(cp.dst, cp.dst_stride,
                                                mapped + j.readback_byte_off + cp.src_offset,
                                                cp.row_bytes, cp.row_bytes, cp.height, false);
                }
                DecodeResult& res = b.host_items[j.item_index].result;
                res.actual_backend = BackendId::VulkanCompute;
                res.output = {j.concealed ? OutputValidity::CompleteConcealedFrame : OutputValidity::CompleteFullFrame,
                              j.out_h, j.out_h};
            }
        } else if (ok && !b.is_host) {
            for (size_t i = 0u; i < b.gpu_job_count; ++i) {
                const GpuJobRecord& j = b.jobs[i];
                DecodeResult& res = !b.dev_results.empty() ? b.dev_results[j.item_index]
                                                           : b.dev_items[j.item_index].result;
                res.actual_backend = BackendId::VulkanCompute;
                res.output = {j.concealed ? OutputValidity::CompleteConcealedFrame : OutputValidity::CompleteFullFrame,
                              j.out_h, j.out_h};
            }
        } else if (!ok) {
            if (b.is_host) {
                for (size_t i = 0u; i < b.gpu_job_count; ++i) {
                    b.host_items[b.jobs[i].item_index].result.code = ErrorCode::DeviceLost;
                }
            } else {
                for (size_t i = 0u; i < b.gpu_job_count; ++i) {
                    DecodeResult& res = !b.dev_results.empty() ? b.dev_results[b.jobs[i].item_index]
                                                               : b.dev_items[b.jobs[i].item_index].result;
                    res.code = ErrorCode::DeviceLost;
                }
            }
        }
        b.in_flight = false;
        b.gpu_submitted = false;
        b.gpu_job_count = 0u;
        b.readback_bytes = 0u;
        b.host_items = {};
        b.dev_dsts = {};
        b.dev_results = {};
        b.dev_items = {};
        return ok;
    }

    bool wait_oldest_async() noexcept {
        if (async_count == 0u) return false;
        Bank& b = banks[async_head];
        const bool ok = finish_bank(b);
        async_head = (async_head + 1u) & 1u;
        --async_count;
        return ok;
    }

    bool wait_async_kind(bool want_host) noexcept {
        if (async_count == 0u) return false;
        if (banks[async_head].is_host != want_host) return false;
        return wait_oldest_async();
    }

    void drain_all_async() noexcept {
        while (async_count > 0u) {
            wait_oldest_async();
        }
    }

    bool copy_rect(VkBuffer dst_buf, size_t dst_base_off, size_t dst_pitch,
                   VkBuffer src_buf, size_t src_base_off, size_t src_pitch,
                   size_t width_bytes, size_t height) noexcept {
        if (width_bytes == 0u || height == 0u) return true;
        Bank& b = banks[0];
        const size_t region_count = (dst_pitch == width_bytes && src_pitch == width_bytes) ? 1u : height;
        auto* regions = new (std::nothrow) VkBufferCopy[region_count]{};
        if (!regions) return false;
        if (region_count == 1u) {
            regions[0].srcOffset = static_cast<VkDeviceSize>(src_base_off);
            regions[0].dstOffset = static_cast<VkDeviceSize>(dst_base_off);
            regions[0].size = static_cast<VkDeviceSize>(width_bytes * height);
        } else {
            for (size_t y = 0u; y < height; ++y) {
                regions[y].srcOffset = static_cast<VkDeviceSize>(src_base_off + y * src_pitch);
                regions[y].dstOffset = static_cast<VkDeviceSize>(dst_base_off + y * dst_pitch);
                regions[y].size = static_cast<VkDeviceSize>(width_bytes);
            }
        }
        bool ok = vk.reset_cp(device, b.cmd_pool, 0u) == kVkSuccess;
        if (ok) {
            VkCommandBufferBeginInfo cbbi{};
            cbbi.sType = 42u;
            cbbi.flags = kVkCmdBufUsageOneTimeSubmitBit;
            ok = vk.begin_cb(b.cmd, &cbbi) == kVkSuccess;
        }
        if (ok) {
            vk.cmd_copy_buf(b.cmd, src_buf, dst_buf, static_cast<uint32_t>(region_count), regions);
            ok = vk.end_cb(b.cmd) == kVkSuccess && submit_one_cmd(b) && wait_fence(b);
        }
        delete[] regions;
        return ok;
    }

    bool launch_bank_batch(Bank& b, bool is_host,
                           std::span<BatchItem> host_items,
                           std::span<DeviceBatchItem> dev_items,
                           std::span<const std::span<const uint8_t>> dev_srcs,
                           std::span<DeviceSurface> dev_dsts,
                           const DecodeOptions& dev_opt,
                           std::span<DecodeResult> dev_results,
                           IExecutor* exec) noexcept {
        (void)exec;
        const size_t n = is_host ? host_items.size() :
                         (!dev_items.empty() ? dev_items.size() : dev_srcs.size());
        if (n == 0u) {
            b.in_flight = true;
            b.gpu_submitted = false;
            b.is_host = is_host;
            b.gpu_job_count = 0u;
            b.readback_bytes = 0u;
            b.host_items = host_items;
            b.dev_dsts = dev_dsts;
            b.dev_results = dev_results;
            b.dev_items = dev_items;
            return true;
        }
        if (!reserve_bank_jobs(b, n)) return false;

        b.gpu_job_count = 0u;
        b.readback_bytes = 0u;
        b.is_host = is_host;
        b.host_items = host_items;
        b.dev_dsts = dev_dsts;
        b.dev_results = dev_results;
        b.dev_items = dev_items;

        ArenaLeaseGuard lease(parser_arena);
        if (!parser_arena.begin_managed_lease(0u)) return false;

        struct ParsedJobData {
            ParsedFrame frame{};
            ComponentCoeffs coeffs[4]{};
            kernels::common::CompScalePlan plan[4]{};
            size_t item_idx = 0;
            size_t coeffs_word_off[3]{};
            size_t quants_word_off[3]{};
            size_t planar_word_off[3]{};
            uint32_t dct[3]{};
            uint32_t planar_stride[3]{};
            size_t dst_byte_off = 0;
            size_t dst_bytes_alloc = 0;
        };

        auto* pjobs = new (std::nothrow) ParsedJobData[n]{};
        if (!pjobs) return false;
        size_t ready_count = 0u;

        size_t total_coeffs_bytes = 0u;
        size_t total_quants_bytes = 0u;
        size_t total_planar_bytes = 0u;
        size_t total_dst_bytes = 0u;

        auto fail_item = [&](size_t idx, DecodeResult r) noexcept {
            r.actual_backend = BackendId::Scalar;
            if (is_host) host_items[idx].result = r;
            else if (!dev_results.empty()) dev_results[idx] = r;
            else dev_items[idx].result = r;
        };

        for (size_t i = 0u; i < n; ++i) {
            const std::span<const uint8_t> src = is_host ? host_items[i].src :
                (!dev_items.empty() ? dev_items[i].src : dev_srcs[i]);
            const DecodeOptions& raw_opt = is_host ? host_items[i].opt :
                (!dev_items.empty() ? dev_items[i].opt : dev_opt);
            DecodeOptions opt = raw_opt;
            if (is_host) opt.format = host_items[i].dst.format;
            else opt.format = !dev_items.empty() ? dev_items[i].dst.format : dev_dsts[i].format;

            DecodeResult dr = runtime_detail::validate_decode_options(opt);
            if (!dr.ok()) {
                fail_item(i, dr);
                continue;
            }
            if (src.size() < 2u || src[0] != 0xFFu || src[1] != 0xD8u) {
                fail_item(i, DecodeResult{ErrorCode::InvalidHeader});
                continue;
            }

            ParsedJobData& pj = pjobs[ready_count];
            pj.frame = {};
            dr = parse_jpeg_frame(src, opt, parser_arena, pj.frame);
            if (!dr.ok()) {
                fail_item(i, dr);
                continue;
            }
            ImageInfo& image = pj.frame.info;
            const uint32_t sden = static_cast<uint32_t>(opt.scale);
            image.scaled_width = static_cast<uint32_t>(layout_detail::ceil_div(image.width, sden));
            image.scaled_height = static_cast<uint32_t>(layout_detail::ceil_div(image.height, sden));
            if (opt.region.empty() && (opt.region.x != 0u || opt.region.y != 0u)) {
                fail_item(i, {ErrorCode::InvalidArgument});
                continue;
            }
            if (!supports_vulkan_params(image, opt, is_host ? OutputKind::Host : OutputKind::Device)) {
                fail_item(i, {ErrorCode::UnsupportedFeature});
                continue;
            }

            kernels::common::compute_scale_plan(image, opt.scale, pj.plan);
            dr = runtime_detail::validate_output_geometry(image, pj.plan, opt.scale,
                                                          is_host ? &host_items[i].dst : nullptr);
            if (!dr.ok()) {
                fail_item(i, dr);
                continue;
            }

            if (is_host) {
                HostSurface dst_copy = host_items[i].dst;
                dr = runtime_detail::validate_host_surface(image, pj.plan, opt, dst_copy);
                if (!dr.ok()) {
                    fail_item(i, dr);
                    continue;
                }
                host_items[i].dst = dst_copy;
                host_items[i].info = image;
            } else {
                const DeviceSurface& ds = !dev_items.empty() ? dev_items[i].dst : dev_dsts[i];
                if (!dev_items.empty()) dev_items[i].info = image;
                const uint32_t out_w = opt.region.empty() ? image.scaled_width : opt.region.width;
                const uint32_t out_h = opt.region.empty() ? image.scaled_height : opt.region.height;
                if (!opt.region.empty()) {
                    if (opt.region.x > image.scaled_width || out_w > image.scaled_width - opt.region.x ||
                        opt.region.y > image.scaled_height || out_h > image.scaled_height - opt.region.y) {
                        fail_item(i, {ErrorCode::InvalidArgument});
                        continue;
                    }
                    if (layout_detail::semi_planar(opt.format) && ((opt.region.x | opt.region.y) & 1u) != 0u) {
                        fail_item(i, {ErrorCode::InvalidArgument});
                        continue;
                    }
                }
                if (ds.handle_type != DeviceHandleType::VulkanBuffer || !ds.handle ||
                    ds.format != opt.format || ds.width != out_w || ds.height != out_h ||
                    (ds.device_id != static_cast<uint64_t>(info.device_id) &&
                     !(auto_selected_device && ds.device_id == 0u))) {
                    fail_item(i, {ErrorCode::InvalidArgument});
                    continue;
                }
                const OwnedDeviceAlloc* owned = find_owned_device(ds.handle);
                if (!owned) {
                    fail_item(i, {ErrorCode::InvalidArgument});
                    continue;
                }
                const uint32_t bpp = pixel_format_sample_bytes(opt.format);
                const size_t p0_row = static_cast<size_t>(out_w) * bpp;
                const size_t p0_stride = ds.pitch_bytes ? static_cast<size_t>(ds.pitch_bytes) : p0_row;
                if (p0_stride < p0_row) {
                    fail_item(i, {ErrorCode::InvalidArgument});
                    continue;
                }
                size_t need_bytes = 0u;
                if (opt.format == PixelFormat::PlanarYCbCr8) {
                    const uint32_t dct_ch = 8u / sden;
                    const uint32_t h_rat = (image.max_h_samp * (8u / sden)) / (image.components[1].h_samp * dct_ch);
                    const uint32_t v_rat = (image.max_v_samp * (8u / sden)) / (image.components[1].v_samp * dct_ch);
                    if (!opt.region.empty() && ((opt.region.x % h_rat) != 0u || (opt.region.y % v_rat) != 0u)) {
                        fail_item(i, {ErrorCode::InvalidArgument});
                        continue;
                    }
                    const uint32_t c_w = (h_rat == 1u) ? out_w : (out_w + 1u) / 2u;
                    const uint32_t c_h = (v_rat == 1u) ? out_h : (out_h + 1u) / 2u;
                    const size_t c_stride = static_cast<size_t>(layout_detail::ceil_div(uint64_t{p0_stride} * c_w, out_w));
                    const size_t p1_off = p0_stride * out_h;
                    const size_t p2_off = p1_off + c_stride * c_h;
                    need_bytes = p2_off + (c_h - 1u) * c_stride + c_w;
                } else if (layout_detail::semi_planar(opt.format)) {
                    const uint32_t uv_w = (out_w + 1u) & ~1u;
                    const uint32_t uv_h = (out_h + 1u) / 2u;
                    const size_t uv_stride = (std::max)(p0_stride, static_cast<size_t>(uv_w));
                    const size_t p1_off = p0_stride * out_h;
                    need_bytes = p1_off + (uv_h - 1u) * uv_stride + uv_w;
                } else {
                    need_bytes = (out_h - 1u) * p0_stride + p0_row;
                }
                if (need_bytes > owned->logical_bytes) {
                    fail_item(i, {ErrorCode::OutputBufferTooSmall});
                    continue;
                }
            }

            if (opt.is_cancelled()) {
                fail_item(i, {ErrorCode::Cancelled});
                continue;
            }

            // Allocate quantized coefficient blocks and decode entropy scans
            bool coeff_ok = true;
            bool limit_hit = false;
            size_t item_coeff_bytes = 0u;
            for (uint8_t c = 0u; c < image.num_components; ++c) {
                const auto& comp = image.components[c];
                pj.coeffs[c].blocks_h = comp.blocks_h;
                pj.coeffs[c].blocks_v = comp.blocks_v;
                pj.coeffs[c].mcu_blocks_h = comp.mcu_blocks_h;
                pj.coeffs[c].mcu_blocks_v = comp.mcu_blocks_v;
                const size_t total_blk = static_cast<size_t>(comp.mcu_blocks_h) * comp.mcu_blocks_v;
                if (total_blk > (std::numeric_limits<size_t>::max)() / (64u * sizeof(int16_t))) {
                    coeff_ok = false;
                    break;
                }
                const size_t comp_bytes = total_blk * 64u * sizeof(int16_t);
                if (!checked_add(item_coeff_bytes, comp_bytes, item_coeff_bytes)) {
                    coeff_ok = false;
                    break;
                }
                if (opt.limits.max_memory_bytes && item_coeff_bytes > opt.limits.max_memory_bytes) {
                    limit_hit = true;
                    break;
                }
                int16_t* blk = parser_arena.alloc_array<int16_t>(total_blk * 64u, 64u);
                if (!blk) {
                    coeff_ok = false;
                    break;
                }
                std::memset(blk, 0, comp_bytes);
                pj.coeffs[c].blocks = blk;
            }
            if (limit_hit) {
                fail_item(i, DecodeResult{ErrorCode::LimitExceeded});
                continue;
            }
            if (!coeff_ok) {
                fail_item(i, DecodeResult{ErrorCode::OutOfMemory});
                continue;
            }

            bool concealed = false;
            dr = pj.frame.info.is_arithmetic
                 ? decode_scans_arithmetic(src, pj.frame, opt, pj.coeffs, concealed, nullptr)
                 : decode_scans_scalar(src, pj.frame, opt, pj.coeffs, concealed, nullptr);
            dr.warnings |= pj.frame.warnings;
            if (!dr.ok()) {
                fail_item(i, dr);
                continue;
            }

            const bool y_only_gray = (opt.format == PixelFormat::Gray8 && image.color_space != ColorSpace::Rgb);
            const uint8_t active_comps = y_only_gray ? 1u : image.num_components;
            const bool dev_planar = !is_host && opt.format == PixelFormat::PlanarYCbCr8;

            GpuJobRecord& job = b.jobs[b.gpu_job_count];
            job = {};
            job.item_index = i;
            job.active_comps = active_comps;
            job.is_host = is_host;
            job.concealed = concealed;
            job.format = opt.format;

            const uint32_t out_w = opt.region.empty() ? image.scaled_width : opt.region.width;
            const uint32_t out_h = opt.region.empty() ? image.scaled_height : opt.region.height;
            job.out_w = out_w;
            job.out_h = out_h;
            job.roi_x = opt.region.empty() ? 0u : opt.region.x;
            job.roi_y = opt.region.empty() ? 0u : opt.region.y;

            for (uint8_t c = 0u; c < active_comps; ++c) {
                const auto& cc = pj.coeffs[c];
                const size_t c_bytes = static_cast<size_t>(cc.mcu_blocks_h) * cc.mcu_blocks_v * 64u * sizeof(int16_t);
                const size_t q_bytes = 64u * sizeof(uint16_t);
                const uint32_t dct = dev_planar ? (8u / sden) : pj.plan[c].dct_size;
                const uint32_t p_stride = static_cast<uint32_t>(cc.blocks_h) * dct;
                const uint32_t p_rows = static_cast<uint32_t>(cc.blocks_v) * dct;
                const size_t p_bytes = static_cast<size_t>(p_stride) * p_rows;

                pj.dct[c] = dct;
                pj.planar_stride[c] = p_stride;
                pj.coeffs_word_off[c] = total_coeffs_bytes / 4u;
                pj.quants_word_off[c] = total_quants_bytes / 4u;
                pj.planar_word_off[c] = total_planar_bytes / 4u;

                CompGpuJob& cg = job.comps[c];
                cg.coeffs_word_off = static_cast<uint32_t>(pj.coeffs_word_off[c]);
                cg.quants_word_off = static_cast<uint32_t>(pj.quants_word_off[c]);
                cg.planar_word_off = static_cast<uint32_t>(pj.planar_word_off[c]);
                cg.bh = cc.blocks_h;
                cg.mbh = cc.mcu_blocks_h;
                cg.bv = cc.blocks_v;
                cg.dct = dct;
                cg.cw = dev_planar ? layout_detail::component_extent(image.width, image.components[c].h_samp,
                                                                     image.max_h_samp, dct)
                                   : pj.plan[c].comp_out_w;
                cg.ch = dev_planar ? layout_detail::component_extent(image.height, image.components[c].v_samp,
                                                                     image.max_v_samp, dct)
                                   : pj.plan[c].comp_out_h;

                total_coeffs_bytes += c_bytes;
                total_quants_bytes += q_bytes;
                total_planar_bytes += p_bytes;
            }

            uint32_t h_rat = 1u;
            uint32_t v_rat = 1u;
            if (image.num_components == 3u && active_comps == 3u) {
                const uint32_t dct_ch = job.comps[1].dct;
                h_rat = (image.max_h_samp * (8u / sden)) / (image.components[1].h_samp * dct_ch);
                v_rat = (image.max_v_samp * (8u / sden)) / (image.components[1].v_samp * dct_ch);
            }
            const uint32_t ch_w = active_comps == 3u ? job.comps[1].cw : 1u;
            const bool fancy = (opt.upsample == UpsampleMode::Fancy) && (opt.scale != ScaleFactor::Scale1_8) &&
                               !(h_rat == 2u && ch_w <= 2u);
            job.flags = (fancy ? 1u : 0u) | ((h_rat & 3u) << 1u) | ((v_rat & 3u) << 3u) |
                        (image.num_components == 1u ? 32u : 0u) |
                        ((image.num_components == 3u && image.color_space == ColorSpace::Rgb) ? 64u : 0u);

            if (is_host) {
                const HostSurface& hs = host_items[i].dst;
                const uint32_t bpp = pixel_format_sample_bytes(opt.format);
                job.out_p = out_w * bpp;
                job.dst_word_off = static_cast<uint32_t>(total_dst_bytes / 4u);
                job.readback_byte_off = total_dst_bytes;

                size_t img_bytes = 0u;
                if (opt.format == PixelFormat::PlanarYCbCr8) {
                    const uint32_t c_w = (h_rat == 1u) ? out_w : (out_w + 1u) / 2u;
                    const uint32_t c_h = (v_rat == 1u) ? out_h : (out_h + 1u) / 2u;
                    const size_t y_bytes = static_cast<size_t>(out_w) * out_h;
                    const size_t c_bytes = static_cast<size_t>(c_w) * c_h;
                    job.p1_off = static_cast<uint32_t>(y_bytes);
                    job.p1_p = c_w;
                    job.p2_off = static_cast<uint32_t>(y_bytes + c_bytes);
                    img_bytes = y_bytes + 2u * c_bytes;
                    job.plane_count = 3u;
                    job.copy_planes[0] = {hs.planes[0].data, hs.planes[0].stride_bytes, 0u, out_w, out_h};
                    job.copy_planes[1] = {hs.planes[1].data, hs.planes[1].stride_bytes, y_bytes, c_w, c_h};
                    job.copy_planes[2] = {hs.planes[2].data, hs.planes[2].stride_bytes, y_bytes + c_bytes, c_w, c_h};
                } else if (layout_detail::semi_planar(opt.format)) {
                    const uint32_t uv_w = (out_w + 1u) & ~1u;
                    const uint32_t uv_h = (out_h + 1u) / 2u;
                    const size_t y_bytes = static_cast<size_t>(out_w) * out_h;
                    const size_t uv_bytes = static_cast<size_t>(uv_w) * uv_h;
                    job.p1_off = static_cast<uint32_t>(y_bytes);
                    job.p1_p = uv_w;
                    job.p2_off = static_cast<uint32_t>(y_bytes + uv_bytes);
                    img_bytes = y_bytes + uv_bytes;
                    job.plane_count = 2u;
                    job.copy_planes[0] = {hs.planes[0].data, hs.planes[0].stride_bytes, 0u, out_w, out_h};
                    job.copy_planes[1] = {hs.planes[1].data, hs.planes[1].stride_bytes, y_bytes, uv_w, uv_h};
                } else {
                    img_bytes = static_cast<size_t>(job.out_p) * out_h;
                    job.plane_count = 1u;
                    job.copy_planes[0] = {hs.planes[0].data, hs.planes[0].stride_bytes, 0u, job.out_p, out_h};
                }
                const size_t img_aligned = (img_bytes + 3u) & ~size_t{3u};
                job.tot_w = static_cast<uint32_t>(img_aligned / 4u);
                job.readback_bytes = img_bytes;
                pj.dst_byte_off = total_dst_bytes;
                pj.dst_bytes_alloc = img_aligned;
                total_dst_bytes += img_aligned;
            } else {
                const DeviceSurface& ds = !dev_items.empty() ? dev_items[i].dst : dev_dsts[i];
                const uint32_t bpp = pixel_format_sample_bytes(opt.format);
                const size_t p0_row = static_cast<size_t>(out_w) * bpp;
                const size_t p0_stride = ds.pitch_bytes ? static_cast<size_t>(ds.pitch_bytes) : p0_row;
                job.dev_dst_buffer = static_cast<VkBuffer>(ds.handle);
                job.dst_word_off = 0u;
                job.out_p = static_cast<uint32_t>(p0_stride);

                size_t need_bytes = 0u;
                if (opt.format == PixelFormat::PlanarYCbCr8) {
                    const uint32_t c_w = (h_rat == 1u) ? out_w : (out_w + 1u) / 2u;
                    const uint32_t c_h = (v_rat == 1u) ? out_h : (out_h + 1u) / 2u;
                    const size_t c_stride = static_cast<size_t>(layout_detail::ceil_div(uint64_t{p0_stride} * c_w, out_w));
                    const size_t p1_off = p0_stride * out_h;
                    const size_t p2_off = p1_off + c_stride * c_h;
                    job.p1_off = static_cast<uint32_t>(p1_off);
                    job.p1_p = static_cast<uint32_t>(c_stride);
                    job.p2_off = static_cast<uint32_t>(p2_off);
                    need_bytes = p2_off + (c_h - 1u) * c_stride + c_w;
                } else if (layout_detail::semi_planar(opt.format)) {
                    const uint32_t uv_w = (out_w + 1u) & ~1u;
                    const uint32_t uv_h = (out_h + 1u) / 2u;
                    const size_t uv_stride = (std::max)(p0_stride, static_cast<size_t>(uv_w));
                    const size_t p1_off = p0_stride * out_h;
                    job.p1_off = static_cast<uint32_t>(p1_off);
                    job.p1_p = static_cast<uint32_t>(uv_stride);
                    job.p2_off = static_cast<uint32_t>(p1_off + uv_stride * uv_h);
                    need_bytes = p1_off + (uv_h - 1u) * uv_stride + uv_w;
                } else {
                    need_bytes = (out_h - 1u) * p0_stride + p0_row;
                }
                job.tot_w = static_cast<uint32_t>((need_bytes + 3u) / 4u);
            }

            if (is_host) host_items[i].result = dr;
            else if (!dev_results.empty()) dev_results[i] = dr;
            else dev_items[i].result = dr;

            pj.item_idx = i;
            ++ready_count;
            ++b.gpu_job_count;
        }

        if (b.gpu_job_count == 0u) {
            delete[] pjobs;
            b.in_flight = true;
            b.gpu_submitted = false;
            return true;
        }

        const size_t upload_bytes = total_coeffs_bytes + total_quants_bytes;
        const VkFlags ssbo_usage = kVkBufferUsageStorageBufferBit | kVkBufferUsageTransferSrcBit | kVkBufferUsageTransferDstBit;
        const VkFlags stage_pref = kVkMemHostVisibleBit | kVkMemHostCoherentBit | kVkMemHostCachedBit;
        const VkFlags stage_req = kVkMemHostVisibleBit | kVkMemHostCoherentBit;
        const VkFlags dev_pref = kVkMemDevLocalBit;
        const VkFlags dev_req = 0u;

        bool gpu_ok =
            reserve_buf(b.stage_up, upload_bytes, kVkBufferUsageTransferSrcBit, stage_pref, stage_req, true) &&
            reserve_buf(b.dev_coeffs, total_coeffs_bytes, ssbo_usage, dev_pref, dev_req, false) &&
            reserve_buf(b.dev_quants, total_quants_bytes, ssbo_usage, dev_pref, dev_req, false) &&
            reserve_buf(b.dev_planar, total_planar_bytes, ssbo_usage, dev_pref, dev_req, false);
        if (gpu_ok && is_host) {
            gpu_ok = reserve_buf(b.dev_dst, total_dst_bytes, ssbo_usage, dev_pref, dev_req, false) &&
                     reserve_buf(b.stage_down, total_dst_bytes, kVkBufferUsageTransferDstBit, stage_pref, stage_req, true);
            b.readback_bytes = total_dst_bytes;
        }
        const uint32_t needed_sets = is_host ? 1u : static_cast<uint32_t>(b.gpu_job_count);
        gpu_ok = gpu_ok && reserve_bank_descriptors(b, needed_sets);

        if (!gpu_ok) {
            for (size_t i = 0u; i < b.gpu_job_count; ++i) fail_item(b.jobs[i].item_index, DecodeResult{ErrorCode::OutOfMemory});
            delete[] pjobs;
            return false;
        }

        uint8_t* up = static_cast<uint8_t*>(b.stage_up.mapped);
        for (size_t ji = 0u; ji < ready_count; ++ji) {
            const ParsedJobData& pj = pjobs[ji];
            const GpuJobRecord& j = b.jobs[ji];
            for (uint8_t c = 0u; c < j.active_comps; ++c) {
                const auto& cc = pj.coeffs[c];
                const size_t c_bytes = static_cast<size_t>(cc.mcu_blocks_h) * cc.mcu_blocks_v * 64u * sizeof(int16_t);
                std::memcpy(up + size_t{j.comps[c].coeffs_word_off} * 4u, cc.blocks, c_bytes);
                std::memcpy(up + total_coeffs_bytes + size_t{j.comps[c].quants_word_off} * 4u,
                            pj.frame.comp_latched_q[c].values, 64u * sizeof(uint16_t));
            }
        }
        delete[] pjobs;

        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = 34u;
        dsai.descriptorPool = b.desc_pool;
        dsai.descriptorSetCount = needed_sets;
        auto* layouts = new (std::nothrow) VkDescriptorSetLayout[needed_sets]{};
        if (!layouts) {
            for (size_t i = 0u; i < b.gpu_job_count; ++i) fail_item(b.jobs[i].item_index, DecodeResult{ErrorCode::OutOfMemory});
            return false;
        }
        for (uint32_t k = 0u; k < needed_sets; ++k) layouts[k] = dsl;
        dsai.pSetLayouts = layouts;
        const VkResult ds_res = vk.alloc_ds(device, &dsai, b.desc_sets);
        delete[] layouts;
        if (ds_res != kVkSuccess) {
            for (size_t i = 0u; i < b.gpu_job_count; ++i) fail_item(b.jobs[i].item_index, DecodeResult{ErrorCode::DeviceLost});
            return false;
        }

        if (is_host) {
            write_descriptor_set(b.desc_sets[0], b.dev_coeffs.buffer, b.dev_quants.buffer,
                                 b.dev_planar.buffer, b.dev_dst.buffer);
        } else {
            for (size_t ji = 0u; ji < b.gpu_job_count; ++ji) {
                write_descriptor_set(b.desc_sets[ji], b.dev_coeffs.buffer, b.dev_quants.buffer,
                                     b.dev_planar.buffer, b.jobs[ji].dev_dst_buffer);
            }
        }

        bool rec_ok = vk.reset_cp(device, b.cmd_pool, 0u) == kVkSuccess;
        if (rec_ok) {
            VkCommandBufferBeginInfo cbbi{};
            cbbi.sType = 42u;
            cbbi.flags = kVkCmdBufUsageOneTimeSubmitBit;
            rec_ok = vk.begin_cb(b.cmd, &cbbi) == kVkSuccess;
        }
        if (rec_ok) {
            if (total_coeffs_bytes > 0u) {
                VkBufferCopy rc{};
                rc.srcOffset = 0u;
                rc.dstOffset = 0u;
                rc.size = static_cast<VkDeviceSize>(total_coeffs_bytes);
                vk.cmd_copy_buf(b.cmd, b.stage_up.buffer, b.dev_coeffs.buffer, 1u, &rc);
            }
            if (total_quants_bytes > 0u) {
                VkBufferCopy rq{};
                rq.srcOffset = static_cast<VkDeviceSize>(total_coeffs_bytes);
                rq.dstOffset = 0u;
                rq.size = static_cast<VkDeviceSize>(total_quants_bytes);
                vk.cmd_copy_buf(b.cmd, b.stage_up.buffer, b.dev_quants.buffer, 1u, &rq);
            }
            {
                VkMemoryBarrier mb{};
                mb.sType = 46u;
                mb.srcAccessMask = kVkAccessTransferWriteBit;
                mb.dstAccessMask = kVkAccessShaderReadBit;
                vk.cmd_barrier(b.cmd, kVkStageTransferBit, kVkStageComputeShaderBit, 0u, 1u, &mb, 0u, nullptr, 0u, nullptr);
            }

            vk.cmd_bind_pipe(b.cmd, kVkPipelineBindPointCompute, idct_pipe);
            if (is_host) {
                vk.cmd_bind_ds(b.cmd, kVkPipelineBindPointCompute, pipe_layout, 0u, 1u, &b.desc_sets[0], 0u, nullptr);
            }
            for (size_t ji = 0u; ji < b.gpu_job_count; ++ji) {
                const GpuJobRecord& j = b.jobs[ji];
                if (!is_host) {
                    vk.cmd_bind_ds(b.cmd, kVkPipelineBindPointCompute, pipe_layout, 0u, 1u, &b.desc_sets[ji], 0u, nullptr);
                }
                for (uint8_t c = 0u; c < j.active_comps; ++c) {
                    const CompGpuJob& cg = j.comps[c];
                    const uint32_t total_blocks = cg.bh * cg.bv;
                    if (total_blocks == 0u) continue;
                    const uint32_t pc_idct[8]{
                        cg.coeffs_word_off, cg.quants_word_off, cg.planar_word_off,
                        cg.bh, cg.mbh, cg.bv, cg.dct, 0u
                    };
                    vk.cmd_push_const(b.cmd, pipe_layout, kVkShaderStageComputeBit, 0u, 32u, pc_idct);
                    vk.cmd_dispatch(b.cmd, (total_blocks + 7u) / 8u, 1u, 1u);
                }
            }

            {
                VkMemoryBarrier mb{};
                mb.sType = 46u;
                mb.srcAccessMask = kVkAccessShaderWriteBit;
                mb.dstAccessMask = kVkAccessShaderReadBit | kVkAccessShaderWriteBit;
                vk.cmd_barrier(b.cmd, kVkStageComputeShaderBit, kVkStageComputeShaderBit, 0u, 1u, &mb, 0u, nullptr, 0u, nullptr);
            }

            vk.cmd_bind_pipe(b.cmd, kVkPipelineBindPointCompute, color_pipe);
            if (is_host) {
                vk.cmd_bind_ds(b.cmd, kVkPipelineBindPointCompute, pipe_layout, 0u, 1u, &b.desc_sets[0], 0u, nullptr);
            }
            for (size_t ji = 0u; ji < b.gpu_job_count; ++ji) {
                const GpuJobRecord& j = b.jobs[ji];
                if (!is_host) {
                    vk.cmd_bind_ds(b.cmd, kVkPipelineBindPointCompute, pipe_layout, 0u, 1u, &b.desc_sets[ji], 0u, nullptr);
                }
                const bool has_c = (j.active_comps == 3u);
                const uint32_t pc_color[20]{
                    j.dst_word_off,
                    j.tot_w,
                    j.out_p,
                    j.out_w,
                    j.out_h,
                    j.roi_x,
                    j.roi_y,
                    j.comps[0].planar_word_off,
                    j.comps[0].bh * j.comps[0].dct,
                    has_c ? j.comps[1].planar_word_off : 0u,
                    has_c ? (j.comps[1].bh * j.comps[1].dct) : 1u,
                    has_c ? j.comps[2].planar_word_off : 0u,
                    has_c ? (j.comps[2].bh * j.comps[2].dct) : 1u,
                    has_c ? j.comps[1].cw : 1u,
                    has_c ? j.comps[1].ch : 1u,
                    static_cast<uint32_t>(j.format),
                    j.flags,
                    j.p1_off,
                    j.p1_p,
                    j.p2_off
                };
                vk.cmd_push_const(b.cmd, pipe_layout, kVkShaderStageComputeBit, 0u, 80u, pc_color);
                vk.cmd_dispatch(b.cmd, (j.tot_w + 63u) / 64u, 1u, 1u);
            }

            if (is_host && total_dst_bytes > 0u) {
                VkMemoryBarrier mb{};
                mb.sType = 46u;
                mb.srcAccessMask = kVkAccessShaderWriteBit;
                mb.dstAccessMask = kVkAccessTransferReadBit;
                vk.cmd_barrier(b.cmd, kVkStageComputeShaderBit, kVkStageTransferBit, 0u, 1u, &mb, 0u, nullptr, 0u, nullptr);

                VkBufferCopy rb{};
                rb.srcOffset = 0u;
                rb.dstOffset = 0u;
                rb.size = static_cast<VkDeviceSize>(total_dst_bytes);
                vk.cmd_copy_buf(b.cmd, b.dev_dst.buffer, b.stage_down.buffer, 1u, &rb);
            }

            rec_ok = vk.end_cb(b.cmd) == kVkSuccess && submit_one_cmd(b);
        }

        if (!rec_ok) {
            for (size_t i = 0u; i < b.gpu_job_count; ++i) fail_item(b.jobs[i].item_index, DecodeResult{ErrorCode::DeviceLost});
            b.in_flight = false;
            b.gpu_submitted = false;
            return false;
        }

        b.in_flight = true;
        b.gpu_submitted = true;
        return true;
    }
};

// ---------------------------------------------------------------------------
// VulkanComputeBackend public methods
// ---------------------------------------------------------------------------

VulkanComputeBackend::VulkanComputeBackend(VulkanComputeConfig cfg) noexcept {
    auto* p = new (std::nothrow) Impl();
    if (!p) return;
    if (!p->initialize(cfg)) {
        delete p;
        return;
    }
    impl_ = p;
}

VulkanComputeBackend::~VulkanComputeBackend() noexcept {
    close();
}

void VulkanComputeBackend::close() noexcept {
    Impl* doomed = nullptr;
    {
        std::unique_lock<std::shared_mutex> live(Impl::lifetime);
        if (!impl_) return;
        doomed = impl_;
        impl_ = nullptr;
    }
    delete doomed;
}

bool VulkanComputeBackend::is_available() const noexcept {
    return Impl::access(impl_, false, [](Impl& p) noexcept { return p.info.available; });
}

VulkanComputeRuntimeInfo VulkanComputeBackend::runtime_info() const noexcept {
    return Impl::access(impl_, VulkanComputeRuntimeInfo{}, [](Impl& p) noexcept { return p.info; });
}

BackendTier VulkanComputeBackend::tier() const noexcept {
    return BackendTier::GpuCompute;
}

BackendId VulkanComputeBackend::id() const noexcept {
    return BackendId::VulkanCompute;
}

bool VulkanComputeBackend::supports(const ImageInfo& info, const DecodeOptions& opt,
                                    OutputKind out_kind) const noexcept {
    return Impl::access(impl_, false, [&](Impl& p) noexcept {
        return p.info.available && supports_vulkan_params(info, opt, out_kind);
    });
}

BackendCostEstimate VulkanComputeBackend::estimate_cost(const ImageInfo& info, const DecodeOptions& opt,
                                                        OutputKind out_kind, size_t batch_size,
                                                        RoutePolicy policy) const noexcept {
    (void)policy;
    if (!supports(info, opt, out_kind)) return BackendCostEstimate{};
    const double mp = (static_cast<double>(info.width) * static_cast<double>(info.height)) / 1e6;
    double est_us = 0.0;
    if (out_kind == OutputKind::Device) {
        est_us = mp * 350.0 + 40.0;
    } else if (batch_size >= 4u) {
        est_us = mp * 1200.0 + 80.0;
    } else {
        est_us = mp * 4500.0 + 350.0;
    }
    return BackendCostEstimate{true, est_us, 0u, 0u};
}

DecodeResult VulkanComputeBackend::decode_surface(std::span<const uint8_t> src, const ImageInfo& info,
                                                  const DecodeOptions& opt, OutputSurface& dst) noexcept {
    (void)info;
    return Impl::access(impl_, DecodeResult{ErrorCode::BackendUnavailable, 0u, BackendId::VulkanCompute},
                        [&](Impl& p) noexcept -> DecodeResult {
        p.drain_all_async();
        switch (dst.kind) {
            case OutputKind::Host: {
                BatchItem item{};
                item.src = src;
                item.dst = dst.host;
                item.opt = opt;
                if (!p.launch_bank_batch(p.banks[0], true, {&item, 1u}, {}, {}, {}, {}, {}, nullptr)) {
                    if (item.result.ok()) item.result.code = ErrorCode::DeviceLost;
                    return item.result;
                }
                p.finish_bank(p.banks[0]);
                if (item.result.ok()) dst.host = item.dst;
                return item.result;
            }
            case OutputKind::Device: {
                DeviceBatchItem item{};
                item.src = src;
                item.dst = dst.device;
                item.opt = opt;
                if (!p.launch_bank_batch(p.banks[0], false, {}, {&item, 1u}, {}, {}, {}, {}, nullptr)) {
                    if (item.result.ok()) item.result.code = ErrorCode::DeviceLost;
                    return item.result;
                }
                p.finish_bank(p.banks[0]);
                return item.result;
            }
        }
        return {ErrorCode::InvalidArgument, 0u, BackendId::VulkanCompute};
    });
}

bool VulkanComputeBackend::decode_batch_host(std::span<BatchItem> items) noexcept {
    return decode_batch_host(items, nullptr);
}

namespace {
template<class Span>
size_t compute_chunk_count(const Span& items, size_t start) noexcept {
    constexpr size_t kMaxChunkBytes = 192ULL << 20;
    size_t sum = 0u;
    size_t i = start;
    while (i < items.size()) {
        uint32_t w = 0u, h = 0u;
        if constexpr (std::is_same_v<typename Span::value_type, BatchItem>) {
            w = items[i].dst.planes[0].width;
            h = items[i].dst.planes[0].height;
        } else if constexpr (std::is_same_v<typename Span::value_type, DeviceBatchItem>) {
            w = items[i].dst.width;
            h = items[i].dst.height;
        } else {
            w = items[i].width;
            h = items[i].height;
        }
        size_t est = 16ULL << 20;
        if (w && h) {
            const size_t px = static_cast<size_t>(w) * h;
            est = (px <= (std::numeric_limits<size_t>::max)() / 6u) ? (px * 6u) : kMaxChunkBytes;
        }
        if (i > start && sum + est > kMaxChunkBytes) break;
        sum += est;
        ++i;
    }
    return i - start;
}
} // namespace

bool VulkanComputeBackend::decode_batch_host(std::span<BatchItem> items, IExecutor* exec) noexcept {
    return Impl::access(impl_, false, [&](Impl& p) noexcept {
        p.drain_all_async();
        for (size_t off = 0u; off < items.size();) {
            const size_t cnt = compute_chunk_count(items, off);
            if (!p.launch_bank_batch(p.banks[0], true, items.subspan(off, cnt), {}, {}, {}, {}, {}, exec) ||
                !p.finish_bank(p.banks[0])) {
                return false;
            }
            off += cnt;
        }
        return true;
    });
}

bool VulkanComputeBackend::decode_batch_device(std::span<DeviceBatchItem> items) noexcept {
    return Impl::access(impl_, false, [&](Impl& p) noexcept {
        p.drain_all_async();
        for (size_t off = 0u; off < items.size();) {
            const size_t cnt = compute_chunk_count(items, off);
            if (!p.launch_bank_batch(p.banks[0], false, {}, items.subspan(off, cnt), {}, {}, {}, {}, nullptr) ||
                !p.finish_bank(p.banks[0])) {
                return false;
            }
            off += cnt;
        }
        return true;
    });
}

bool VulkanComputeBackend::decode_batch_device(std::span<const std::span<const uint8_t>> srcs,
                                               std::span<DeviceSurface> dsts, const DecodeOptions& opt,
                                               std::span<DecodeResult> results) noexcept {
    if (srcs.size() != dsts.size() || srcs.size() != results.size()) return false;
    return Impl::access(impl_, false, [&](Impl& p) noexcept {
        p.drain_all_async();
        for (size_t off = 0u; off < srcs.size();) {
            const size_t cnt = compute_chunk_count(dsts, off);
            if (!p.launch_bank_batch(p.banks[0], false, {}, {}, srcs.subspan(off, cnt),
                                     dsts.subspan(off, cnt), opt, results.subspan(off, cnt), nullptr) ||
                !p.finish_bank(p.banks[0])) {
                return false;
            }
            off += cnt;
        }
        return true;
    });
}

bool VulkanComputeBackend::submit_batch_host_async(std::span<BatchItem> items, IExecutor* exec) noexcept {
    return Impl::access(impl_, false, [&](Impl& p) noexcept {
        if (p.async_count >= 2u && !p.wait_oldest_async()) return false;
        const uint32_t slot = (p.async_head + p.async_count) & 1u;
        if (!p.launch_bank_batch(p.banks[slot], true, items, {}, {}, {}, {}, {}, exec)) return false;
        ++p.async_count;
        return true;
    });
}

bool VulkanComputeBackend::wait_batch_host_async() noexcept {
    return Impl::access(impl_, false, [](Impl& p) noexcept { return p.wait_async_kind(true); });
}

bool VulkanComputeBackend::submit_batch_device_async(std::span<const std::span<const uint8_t>> srcs,
                                                     std::span<DeviceSurface> dsts, const DecodeOptions& opt,
                                                     std::span<DecodeResult> results,
                                                     void* queue_stream) noexcept {
    (void)queue_stream;
    if (srcs.size() != dsts.size() || srcs.size() != results.size()) return false;
    return Impl::access(impl_, false, [&](Impl& p) noexcept {
        if (p.async_count >= 2u && !p.wait_oldest_async()) return false;
        const uint32_t slot = (p.async_head + p.async_count) & 1u;
        if (!p.launch_bank_batch(p.banks[slot], false, {}, {}, srcs, dsts, opt, results, nullptr)) return false;
        ++p.async_count;
        return true;
    });
}

bool VulkanComputeBackend::wait_batch_device_async() noexcept {
    return Impl::access(impl_, false, [](Impl& p) noexcept { return p.wait_async_kind(false); });
}

bool VulkanComputeBackend::synchronize() noexcept {
    return Impl::access(impl_, false, [](Impl& p) noexcept {
        p.drain_all_async();
        return p.vk.queue_wait_idle(p.compute_queue) == kVkSuccess;
    });
}

uint64_t VulkanComputeBackend::alloc_device(size_t bytes) noexcept {
    if (!bytes) return 0u;
    return Impl::access(impl_, uint64_t{0}, [&](Impl& p) noexcept -> uint64_t {
        if (!Impl::grow_owned_table(p.owned_device, p.owned_device_count, p.owned_device_cap)) return 0u;
        const size_t rounded = (bytes + 3u) & ~size_t{3u};
        if (rounded < bytes) return 0u;
        VulkanBuf vb{};
        const VkFlags usage = kVkBufferUsageStorageBufferBit | kVkBufferUsageTransferSrcBit | kVkBufferUsageTransferDstBit;
        if (!p.alloc_buf(rounded, usage, kVkMemDevLocalBit, 0u, false, vb)) return 0u;
        p.owned_device[p.owned_device_count++] = {vb.buffer, vb.memory, bytes, rounded};
        return static_cast<uint64_t>(vb.buffer);
    });
}

void VulkanComputeBackend::free_device(uint64_t dev_ptr) noexcept {
    if (!dev_ptr) return;
    Impl::access(impl_, false, [&](Impl& p) noexcept {
        const VkBuffer b = static_cast<VkBuffer>(dev_ptr);
        for (size_t i = 0u; i < p.owned_device_count; ++i) {
            if (p.owned_device[i].buffer != b) continue;
            p.drain_all_async();
            if (p.compute_queue) p.vk.queue_wait_idle(p.compute_queue);
            p.vk.destroy_buf(p.device, p.owned_device[i].buffer, nullptr);
            p.vk.free_mem(p.device, p.owned_device[i].memory, nullptr);
            p.owned_device[i] = p.owned_device[--p.owned_device_count];
            return true;
        }
        return false;
    });
}

void* VulkanComputeBackend::alloc_pinned_host(size_t bytes) noexcept {
    if (!bytes) return nullptr;
    return Impl::access(impl_, static_cast<void*>(nullptr), [&](Impl& p) noexcept -> void* {
        if (!Impl::grow_owned_table(p.owned_pinned, p.owned_pinned_count, p.owned_pinned_cap)) return nullptr;
        VulkanBuf vb{};
        const VkFlags usage = kVkBufferUsageTransferSrcBit | kVkBufferUsageTransferDstBit;
        const VkFlags pref = kVkMemHostVisibleBit | kVkMemHostCoherentBit | kVkMemHostCachedBit;
        const VkFlags req = kVkMemHostVisibleBit | kVkMemHostCoherentBit;
        if (!p.alloc_buf(bytes, usage, pref, req, true, vb)) return nullptr;
        p.owned_pinned[p.owned_pinned_count++] = {vb.mapped, vb.buffer, vb.memory, bytes};
        return vb.mapped;
    });
}

void VulkanComputeBackend::free_pinned_host(void* host_ptr) noexcept {
    if (!host_ptr) return;
    Impl::access(impl_, false, [&](Impl& p) noexcept {
        for (size_t i = 0u; i < p.owned_pinned_count; ++i) {
            if (p.owned_pinned[i].mapped != host_ptr) continue;
            p.drain_all_async();
            if (p.compute_queue) p.vk.queue_wait_idle(p.compute_queue);
            p.vk.unmap_mem(p.device, p.owned_pinned[i].memory);
            p.vk.destroy_buf(p.device, p.owned_pinned[i].buffer, nullptr);
            p.vk.free_mem(p.device, p.owned_pinned[i].memory, nullptr);
            p.owned_pinned[i] = p.owned_pinned[--p.owned_pinned_count];
            return true;
        }
        return false;
    });
}

bool VulkanComputeBackend::copy_device_to_host(void* host_dst, size_t host_pitch,
                                                uint64_t dev_src, size_t dev_pitch,
                                                size_t width_bytes, size_t height) noexcept {
    size_t host_ext = 0u, dev_ext = 0u;
    if (!host_dst || !dev_src || !rectangle_bounds(host_pitch, width_bytes, height, host_ext) ||
        !rectangle_bounds(dev_pitch, width_bytes, height, dev_ext)) {
        return false;
    }
    return Impl::access(impl_, false, [&](Impl& p) noexcept {
        p.drain_all_async();
        const OwnedDeviceAlloc* src_alloc = p.find_owned_device(dev_src);
        if (!src_alloc || dev_ext > src_alloc->logical_bytes) return false;
        VkBuffer pinned_buf = 0;
        size_t pinned_off = 0u;
        if (p.find_owned_pinned(host_dst, host_ext, pinned_buf, pinned_off)) {
            return p.copy_rect(pinned_buf, pinned_off, host_pitch,
                               src_alloc->buffer, 0u, dev_pitch, width_bytes, height);
        }
        size_t pack_bytes = 0u;
        if (!checked_mul(width_bytes, height, pack_bytes)) return false;
        VulkanBuf& stage = p.banks[0].stage_down;
        const VkFlags pref = kVkMemHostVisibleBit | kVkMemHostCoherentBit | kVkMemHostCachedBit;
        const VkFlags req = kVkMemHostVisibleBit | kVkMemHostCoherentBit;
        if (!p.reserve_buf(stage, pack_bytes, kVkBufferUsageTransferDstBit, pref, req, true)) return false;
        if (!p.copy_rect(stage.buffer, 0u, width_bytes, src_alloc->buffer, 0u, dev_pitch, width_bytes, height)) {
            return false;
        }
        detail::copy_rows_streaming(static_cast<uint8_t*>(host_dst), host_pitch,
                                    static_cast<const uint8_t*>(stage.mapped), width_bytes,
                                    width_bytes, height, pack_bytes >= (4ULL << 20));
        return true;
    });
}

bool VulkanComputeBackend::copy_host_to_device(uint64_t dev_dst, size_t dev_pitch,
                                                const void* host_src, size_t host_pitch,
                                                size_t width_bytes, size_t height,
                                                void* queue_stream) noexcept {
    (void)queue_stream;
    size_t dev_ext = 0u, host_ext = 0u;
    if (!dev_dst || !host_src || !rectangle_bounds(dev_pitch, width_bytes, height, dev_ext) ||
        !rectangle_bounds(host_pitch, width_bytes, height, host_ext)) {
        return false;
    }
    return Impl::access(impl_, false, [&](Impl& p) noexcept {
        p.drain_all_async();
        const OwnedDeviceAlloc* dst_alloc = p.find_owned_device(dev_dst);
        if (!dst_alloc || dev_ext > dst_alloc->logical_bytes) return false;
        VkBuffer pinned_buf = 0;
        size_t pinned_off = 0u;
        if (p.find_owned_pinned(host_src, host_ext, pinned_buf, pinned_off)) {
            return p.copy_rect(dst_alloc->buffer, 0u, dev_pitch,
                               pinned_buf, pinned_off, host_pitch, width_bytes, height);
        }
        size_t pack_bytes = 0u;
        if (!checked_mul(width_bytes, height, pack_bytes)) return false;
        VulkanBuf& stage = p.banks[0].stage_up;
        const VkFlags pref = kVkMemHostVisibleBit | kVkMemHostCoherentBit | kVkMemHostCachedBit;
        const VkFlags req = kVkMemHostVisibleBit | kVkMemHostCoherentBit;
        if (!p.reserve_buf(stage, pack_bytes, kVkBufferUsageTransferSrcBit, pref, req, true)) return false;
        detail::copy_rows_streaming(static_cast<uint8_t*>(stage.mapped), width_bytes,
                                    static_cast<const uint8_t*>(host_src), host_pitch,
                                    width_bytes, height, false);
        return p.copy_rect(dst_alloc->buffer, 0u, dev_pitch, stage.buffer, 0u, width_bytes, width_bytes, height);
    });
}

bool VulkanComputeBackend::copy_device_to_device(uint64_t dev_dst, size_t dst_pitch,
                                                  uint64_t dev_src, size_t src_pitch,
                                                  size_t width_bytes, size_t height,
                                                  void* queue_stream) noexcept {
    (void)queue_stream;
    size_t dst_ext = 0u, src_ext = 0u;
    if (!dev_dst || !dev_src || !rectangle_bounds(dst_pitch, width_bytes, height, dst_ext) ||
        !rectangle_bounds(src_pitch, width_bytes, height, src_ext)) {
        return false;
    }
    return Impl::access(impl_, false, [&](Impl& p) noexcept {
        p.drain_all_async();
        const OwnedDeviceAlloc* dst_alloc = p.find_owned_device(dev_dst);
        const OwnedDeviceAlloc* src_alloc = p.find_owned_device(dev_src);
        if (!dst_alloc || !src_alloc || dst_ext > dst_alloc->logical_bytes || src_ext > src_alloc->logical_bytes) {
            return false;
        }
        return p.copy_rect(dst_alloc->buffer, 0u, dst_pitch,
                           src_alloc->buffer, 0u, src_pitch, width_bytes, height);
    });
}

} // namespace litejpeg

#undef LITEJPEG_VK_CALL
