/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2020 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#include <rex/assert.h>
#include <rex/math.h>
#include "gpu/xenos/host/vulkan/api.h"
#include "gpu/xenos/host/deferred_stream.h"

// TEMP GPU cost attribution: MW_SKIP=letters skips recording those GPU jobs.
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <cstdio>
#include <string>
// TEMP diagnostics: files in /tmp (macOS/Linux) or %TEMP% (Windows).
inline std::string MwDiagPath(const char* name) {
#ifdef _WIN32
  const char* tmp = std::getenv("TEMP");
  return std::string(tmp ? tmp : ".") + "\\" + name;
#else
  return std::string("/tmp/") + name;
#endif
}
inline std::FILE* MwDiagOpen(const char* name, const char* mode) {
  const std::string path = MwDiagPath(name);
#ifdef _WIN32
  std::FILE* f = nullptr;
  return fopen_s(&f, path.c_str(), mode) == 0 ? f : nullptr;
#else
  return std::fopen(path.c_str(), mode);
#endif
}
// Reads mw_skip (letters) at most every 250 ms so experiments toggle live in one session.
inline bool MwSkip(char c) {
  static char flags[32] = {};
  static std::chrono::steady_clock::time_point next{};
  auto now = std::chrono::steady_clock::now();
  if (now >= next) {
    next = now + std::chrono::milliseconds(250);
    flags[0] = 0;
    if (FILE* f = MwDiagOpen("mw_skip", "r")) {
      size_t n = std::fread(flags, 1, sizeof(flags) - 1, f);
      flags[n] = 0;
      std::fclose(f);
    }
  }
  return std::strchr(flags, c) != nullptr;
}

namespace rex::gpu::vulkan {

class VulkanCommandProcessor;

class DeferredCommandBuffer {
 public:
  DeferredCommandBuffer(const VulkanCommandProcessor& command_processor,
                        size_t initial_size_bytes = size_t{1024} * 1024);

  void Reset();
  void Execute(VkCommandBuffer command_buffer);

  struct Streams {
    std::vector<uintmax_t> main;
    std::vector<uintmax_t> hoisted;
  };
  void TakeStreams(Streams& streams) {
    command_stream_.Vector().swap(streams.main);
    hoisted_stream_.Vector().swap(streams.hoisted);
    Reset();
  }
  void ExecuteStreams(VkCommandBuffer command_buffer, const Streams& streams) const {
    ExecuteStream(command_buffer, streams.main.data(), streams.main.size(), streams.hoisted.data());
  }

  // DP mac port: a tile-based GPU (Apple, through MoltenVK) loads and stores
  // the whole render area of every render pass, and the render target cache's
  // framebuffers are as tall as the EDRAM - 2048 rows for a 720-row image,
  // up to 8192 for narrow ones. When a tracked pass ends, its recorded render
  // area is shrunk to the bottom-right corner of everything drawn in it (the
  // dynamic scissor and viewport of each draw, further bounded by
  // SetNextDrawMaxY, and the clear rectangles). Call right after the
  // CmdVkBeginRendering / CmdVkBeginRenderPass of a pass whose draws all use
  // the dynamic scissor and viewport.
  // owned_max_y: rows the pass's render targets own (UINT32_MAX if unknown), the least a pass
  // that begins with a clear keeps.
  void TrackRenderAreaOfLastBegin(u32 owned_max_y = UINT32_MAX);
  // For the render area tracking, the row (exclusive) below which the next
  // draw changes nothing that is ever read, if known.
  void SetNextDrawMaxY(uint32_t max_y) { next_draw_max_y_ = max_y; }

  size_t CmdHoistPoint();
  void SetWritingHoisted(bool hoisted) {
    write_stream_ = hoisted ? &hoisted_stream_ : &command_stream_;
  }
  size_t GetHoistedStreamSize() const { return hoisted_stream_.Size(); }
  void TruncateHoistedStream(size_t size) {
    REX_ASSERT(size <= hoisted_stream_.Size());
    hoisted_stream_.Resize(size);
  }
  void ExtendHoistPoint(size_t hoist_point);

  // render_pass_begin->pNext must be null.
  void CmdVkBeginRenderPass(const VkRenderPassBeginInfo* render_pass_begin,
                            VkSubpassContents contents) {
    REX_ASSERT(render_pass_begin->pNext == nullptr);
    FinishRenderAreaTracking();
    size_t arguments_size = sizeof(ArgsVkBeginRenderPass);
    u32 clear_value_count = render_pass_begin->clearValueCount;
    size_t clear_values_offset = 0;
    if (clear_value_count) {
      arguments_size = rex::RoundUpPow2(arguments_size, alignof(VkClearValue));
      clear_values_offset = arguments_size;
      arguments_size += sizeof(VkClearValue) * clear_value_count;
    }
    u8* args_ptr = reinterpret_cast<u8*>(WriteCommand(Command::kVkBeginRenderPass, arguments_size));
    auto& args = *reinterpret_cast<ArgsVkBeginRenderPass*>(args_ptr);
    args.render_pass = render_pass_begin->renderPass;
    args.framebuffer = render_pass_begin->framebuffer;
    args.render_area = render_pass_begin->renderArea;
    args.clear_value_count = clear_value_count;
    args.contents = contents;
    if (clear_value_count) {
      std::memcpy(args_ptr + clear_values_offset, render_pass_begin->pClearValues,
                  sizeof(VkClearValue) * clear_value_count);
    }
    last_begin_args_offset_ =
        size_t(reinterpret_cast<uintmax_t*>(args_ptr) - command_stream_.Data());
    last_begin_is_dynamic_rendering_ = false;
    // Render pass load ops live in the VkRenderPass; clear values mean some attachment clears.
    last_begin_has_clear_ = render_pass_begin->clearValueCount != 0;
  }

  void CmdVkBindDescriptorSets(VkPipelineBindPoint pipeline_bind_point, VkPipelineLayout layout,
                               u32 first_set, u32 descriptor_set_count,
                               const VkDescriptorSet* descriptor_sets, u32 dynamic_offset_count,
                               const u32* dynamic_offsets) {
    size_t arguments_size =
        rex::RoundUpPow2(sizeof(ArgsVkBindDescriptorSets), alignof(VkDescriptorSet));
    size_t descriptor_sets_offset = arguments_size;
    arguments_size += sizeof(VkDescriptorSet) * descriptor_set_count;
    size_t dynamic_offsets_offset = 0;
    if (dynamic_offset_count) {
      arguments_size = rex::RoundUpPow2(arguments_size, alignof(u32));
      dynamic_offsets_offset = arguments_size;
      arguments_size += sizeof(u32) * dynamic_offset_count;
    }
    u8* args_ptr =
        reinterpret_cast<u8*>(WriteCommand(Command::kVkBindDescriptorSets, arguments_size));
    auto& args = *reinterpret_cast<ArgsVkBindDescriptorSets*>(args_ptr);
    args.pipeline_bind_point = pipeline_bind_point;
    args.layout = layout;
    args.first_set = first_set;
    args.descriptor_set_count = descriptor_set_count;
    args.dynamic_offset_count = dynamic_offset_count;
    std::memcpy(args_ptr + descriptor_sets_offset, static_cast<const void*>(descriptor_sets),
                sizeof(VkDescriptorSet) * descriptor_set_count);
    if (dynamic_offset_count) {
      std::memcpy(args_ptr + dynamic_offsets_offset, dynamic_offsets,
                  sizeof(u32) * dynamic_offset_count);
    }
  }

  void CmdVkBindIndexBuffer(VkBuffer buffer, VkDeviceSize offset, VkIndexType index_type) {
    auto& args = *reinterpret_cast<ArgsVkBindIndexBuffer*>(
        WriteCommand(Command::kVkBindIndexBuffer, sizeof(ArgsVkBindIndexBuffer)));
    args.buffer = buffer;
    args.offset = offset;
    args.index_type = index_type;
  }

  void CmdVkBindPipeline(VkPipelineBindPoint pipeline_bind_point, VkPipeline pipeline) {
    auto& args = *reinterpret_cast<ArgsVkBindPipeline*>(
        WriteCommand(Command::kVkBindPipeline, sizeof(ArgsVkBindPipeline)));
    args.pipeline_bind_point = pipeline_bind_point;
    args.pipeline = pipeline;
  }

  void CmdVkBindVertexBuffers(u32 first_binding, u32 binding_count, const VkBuffer* buffers,
                              const VkDeviceSize* offsets) {
    size_t arguments_size = rex::RoundUpPow2(sizeof(ArgsVkBindVertexBuffers), alignof(VkBuffer));
    size_t buffers_offset = arguments_size;
    arguments_size =
        rex::RoundUpPow2(arguments_size + sizeof(VkBuffer) * binding_count, alignof(VkDeviceSize));
    size_t offsets_offset = arguments_size;
    arguments_size += sizeof(VkDeviceSize) * binding_count;
    u8* args_ptr =
        reinterpret_cast<u8*>(WriteCommand(Command::kVkBindVertexBuffers, arguments_size));
    auto& args = *reinterpret_cast<ArgsVkBindVertexBuffers*>(args_ptr);
    args.first_binding = first_binding;
    args.binding_count = binding_count;
    std::memcpy(args_ptr + buffers_offset, static_cast<const void*>(buffers),
                sizeof(VkBuffer) * binding_count);
    std::memcpy(args_ptr + offsets_offset, offsets, sizeof(VkDeviceSize) * binding_count);
  }

  void CmdVkClearAttachmentsEmplace(u32 attachment_count, VkClearAttachment*& attachments_out,
                                    u32 rect_count, VkClearRect*& rects_out) {
    size_t arguments_size =
        rex::RoundUpPow2(sizeof(ArgsVkClearAttachments), alignof(VkClearAttachment));
    size_t attachments_offset = arguments_size;
    arguments_size = rex::RoundUpPow2(arguments_size + sizeof(VkClearAttachment) * attachment_count,
                                      alignof(VkClearRect));
    size_t rects_offset = arguments_size;
    arguments_size += sizeof(VkClearRect) * rect_count;
    u8* args_ptr =
        reinterpret_cast<u8*>(WriteCommand(Command::kVkClearAttachments, arguments_size));
    auto& args = *reinterpret_cast<ArgsVkClearAttachments*>(args_ptr);
    args.attachment_count = attachment_count;
    args.rect_count = rect_count;
    attachments_out = reinterpret_cast<VkClearAttachment*>(args_ptr + attachments_offset);
    rects_out = reinterpret_cast<VkClearRect*>(args_ptr + rects_offset);
    if (render_area_tracking_) {
      // The caller fills the rectangles after this returns - read them when
      // the pass ends.
      tracked_clear_rects_.emplace_back(
          size_t(args_ptr - reinterpret_cast<uint8_t*>(command_stream_.Data())) + rects_offset,
          rect_count);
    }
  }
  void CmdVkClearAttachments(u32 attachment_count, const VkClearAttachment* attachments,
                             u32 rect_count, const VkClearRect* rects) {
    VkClearAttachment* attachments_arg;
    VkClearRect* rects_arg;
    CmdVkClearAttachmentsEmplace(attachment_count, attachments_arg, rect_count, rects_arg);
    std::memcpy(attachments_arg, attachments, sizeof(VkClearAttachment) * attachment_count);
    std::memcpy(rects_arg, rects, sizeof(VkClearRect) * rect_count);
  }

  VkImageSubresourceRange* CmdVkClearColorImageEmplace(VkImage image, VkImageLayout image_layout,
                                                       const VkClearColorValue* color,
                                                       u32 range_count) {
    const size_t header_size =
        rex::RoundUpPow2(sizeof(ArgsVkClearColorImage), alignof(VkImageSubresourceRange));
    u8* args_ptr = reinterpret_cast<u8*>(WriteCommand(
        Command::kVkClearColorImage, header_size + sizeof(VkImageSubresourceRange) * range_count));
    auto& args = *reinterpret_cast<ArgsVkClearColorImage*>(args_ptr);
    args.image = image;
    args.image_layout = image_layout;
    args.color = *color;
    args.range_count = range_count;
    return reinterpret_cast<VkImageSubresourceRange*>(args_ptr + header_size);
  }
  void CmdVkClearColorImage(VkImage image, VkImageLayout image_layout,
                            const VkClearColorValue* color, u32 range_count,
                            const VkImageSubresourceRange* ranges) {
    std::memcpy(CmdVkClearColorImageEmplace(image, image_layout, color, range_count), ranges,
                sizeof(VkImageSubresourceRange) * range_count);
  }

  VkBufferCopy* CmdVkCopyBufferEmplace(VkBuffer src_buffer, VkBuffer dst_buffer, u32 region_count) {
    const size_t header_size = rex::RoundUpPow2(sizeof(ArgsVkCopyBuffer), alignof(VkBufferCopy));
    u8* args_ptr = reinterpret_cast<u8*>(
        WriteCommand(Command::kVkCopyBuffer, header_size + sizeof(VkBufferCopy) * region_count));
    auto& args = *reinterpret_cast<ArgsVkCopyBuffer*>(args_ptr);
    args.src_buffer = src_buffer;
    args.dst_buffer = dst_buffer;
    args.region_count = region_count;
    return reinterpret_cast<VkBufferCopy*>(args_ptr + header_size);
  }
  void CmdVkCopyBuffer(VkBuffer src_buffer, VkBuffer dst_buffer, u32 region_count,
                       const VkBufferCopy* regions) {
    std::memcpy(CmdVkCopyBufferEmplace(src_buffer, dst_buffer, region_count), regions,
                sizeof(VkBufferCopy) * region_count);
  }

  void CmdVkBeginQuery(VkQueryPool query_pool, u32 query, VkQueryControlFlags flags) {
    auto& args = *reinterpret_cast<ArgsVkBeginQuery*>(
        WriteCommand(Command::kVkBeginQuery, sizeof(ArgsVkBeginQuery)));
    args.query_pool = query_pool;
    args.query = query;
    args.flags = flags;
  }

  VkBufferImageCopy* CmdVkCopyBufferToImageEmplace(VkBuffer src_buffer, VkImage dst_image,
                                                   VkImageLayout dst_image_layout,
                                                   u32 region_count) {
    const size_t header_size =
        rex::RoundUpPow2(sizeof(ArgsVkCopyBufferToImage), alignof(VkBufferImageCopy));
    u8* args_ptr = reinterpret_cast<u8*>(WriteCommand(
        Command::kVkCopyBufferToImage, header_size + sizeof(VkBufferImageCopy) * region_count));
    auto& args = *reinterpret_cast<ArgsVkCopyBufferToImage*>(args_ptr);
    args.src_buffer = src_buffer;
    args.dst_image = dst_image;
    args.dst_image_layout = dst_image_layout;
    args.region_count = region_count;
    return reinterpret_cast<VkBufferImageCopy*>(args_ptr + header_size);
  }
  void CmdVkCopyBufferToImage(VkBuffer src_buffer, VkImage dst_image,
                              VkImageLayout dst_image_layout, u32 region_count,
                              const VkBufferImageCopy* regions) {
    std::memcpy(
        CmdVkCopyBufferToImageEmplace(src_buffer, dst_image, dst_image_layout, region_count),
        regions, sizeof(VkBufferImageCopy) * region_count);
  }

  void CmdVkCopyImageToBuffer(VkImage src_image, VkImageLayout src_image_layout,
                              VkBuffer dst_buffer, u32 region_count,
                              const VkBufferImageCopy* regions) {
    const size_t header_size =
        rex::RoundUpPow2(sizeof(ArgsVkCopyImageToBuffer), alignof(VkBufferImageCopy));
    u8* args_ptr = reinterpret_cast<u8*>(WriteCommand(
        Command::kVkCopyImageToBuffer, header_size + sizeof(VkBufferImageCopy) * region_count));
    auto& args = *reinterpret_cast<ArgsVkCopyImageToBuffer*>(args_ptr);
    args.src_image = src_image;
    args.src_image_layout = src_image_layout;
    args.dst_buffer = dst_buffer;
    args.region_count = region_count;
    std::memcpy(args_ptr + header_size, regions, sizeof(VkBufferImageCopy) * region_count);
  }

  void CmdVkCopyImage(VkImage src_image, VkImageLayout src_image_layout, VkImage dst_image,
                      VkImageLayout dst_image_layout, u32 region_count,
                      const VkImageCopy* regions) {
    const size_t header_size = rex::RoundUpPow2(sizeof(ArgsVkCopyImage), alignof(VkImageCopy));
    u8* args_ptr = reinterpret_cast<u8*>(
        WriteCommand(Command::kVkCopyImage, header_size + sizeof(VkImageCopy) * region_count));
    auto& args = *reinterpret_cast<ArgsVkCopyImage*>(args_ptr);
    args.src_image = src_image;
    args.src_image_layout = src_image_layout;
    args.dst_image = dst_image;
    args.dst_image_layout = dst_image_layout;
    args.region_count = region_count;
    std::memcpy(args_ptr + header_size, regions, sizeof(VkImageCopy) * region_count);
  }

  void CmdVkCopyQueryPoolResults(VkQueryPool query_pool, u32 first_query, u32 query_count,
                                 VkBuffer dst_buffer, VkDeviceSize dst_offset, VkDeviceSize stride,
                                 VkQueryResultFlags flags) {
    auto& args = *reinterpret_cast<ArgsVkCopyQueryPoolResults*>(
        WriteCommand(Command::kVkCopyQueryPoolResults, sizeof(ArgsVkCopyQueryPoolResults)));
    args.query_pool = query_pool;
    args.first_query = first_query;
    args.query_count = query_count;
    args.dst_buffer = dst_buffer;
    args.dst_offset = dst_offset;
    args.stride = stride;
    args.flags = flags;
  }

  void CmdVkDispatch(u32 group_count_x, u32 group_count_y, u32 group_count_z) {
    auto& args = *reinterpret_cast<ArgsVkDispatch*>(
        WriteCommand(Command::kVkDispatch, sizeof(ArgsVkDispatch)));
    args.group_count_x = group_count_x;
    args.group_count_y = group_count_y;
    args.group_count_z = group_count_z;
  }

  void CmdVkDraw(u32 vertex_count, u32 instance_count, u32 first_vertex, u32 first_instance) {
    auto& args = *reinterpret_cast<ArgsVkDraw*>(WriteCommand(Command::kVkDraw, sizeof(ArgsVkDraw)));
    args.vertex_count = vertex_count;
    args.instance_count = instance_count;
    args.first_vertex = first_vertex;
    args.first_instance = first_instance;
    ExtendTrackedRenderAreaByDraw();
  }

  void CmdVkDrawIndexed(u32 index_count, u32 instance_count, u32 first_index, i32 vertex_offset,
                        u32 first_instance) {
    auto& args = *reinterpret_cast<ArgsVkDrawIndexed*>(
        WriteCommand(Command::kVkDrawIndexed, sizeof(ArgsVkDrawIndexed)));
    args.index_count = index_count;
    args.instance_count = instance_count;
    args.first_index = first_index;
    args.vertex_offset = vertex_offset;
    args.first_instance = first_instance;
    ExtendTrackedRenderAreaByDraw();
  }

  void CmdVkEndQuery(VkQueryPool query_pool, u32 query) {
    auto& args = *reinterpret_cast<ArgsVkEndQuery*>(
        WriteCommand(Command::kVkEndQuery, sizeof(ArgsVkEndQuery)));
    args.query_pool = query_pool;
    args.query = query;
  }

  void CmdVkEndRenderPass() {
    FinishRenderAreaTracking();
    WriteCommand(Command::kVkEndRenderPass, 0);
  }

  // Requires VK_KHR_dynamic_rendering or Vulkan 1.3.
  void CmdVkBeginRendering(const VkRenderingInfo* rendering_info);
  void CmdVkEndRendering() {
    FinishRenderAreaTracking();
    WriteCommand(Command::kVkEndRendering, 0);
  }

  void CmdVkResetQueryPool(VkQueryPool query_pool, u32 first_query, u32 query_count) {
    auto& args = *reinterpret_cast<ArgsVkResetQueryPool*>(
        WriteCommand(Command::kVkResetQueryPool, sizeof(ArgsVkResetQueryPool)));
    args.query_pool = query_pool;
    args.first_query = first_query;
    args.query_count = query_count;
  }

  // pNext of all barriers must be null.
  void CmdVkPipelineBarrier(VkPipelineStageFlags src_stage_mask,
                            VkPipelineStageFlags dst_stage_mask, VkDependencyFlags dependency_flags,
                            u32 memory_barrier_count, const VkMemoryBarrier* memory_barriers,
                            u32 buffer_memory_barrier_count,
                            const VkBufferMemoryBarrier* buffer_memory_barriers,
                            u32 image_memory_barrier_count,
                            const VkImageMemoryBarrier* image_memory_barriers);

  void CmdVkPushConstants(VkPipelineLayout layout, VkShaderStageFlags stage_flags, u32 offset,
                          u32 size, const void* values) {
    u8* args_ptr = reinterpret_cast<u8*>(
        WriteCommand(Command::kVkPushConstants, sizeof(ArgsVkPushConstants) + size));
    auto& args = *reinterpret_cast<ArgsVkPushConstants*>(args_ptr);
    args.layout = layout;
    args.stage_flags = stage_flags;
    args.offset = offset;
    args.size = size;
    std::memcpy(args_ptr + sizeof(ArgsVkPushConstants), values, size);
  }

  void CmdVkSetBlendConstants(const f32* blend_constants) {
    auto& args = *reinterpret_cast<ArgsVkSetBlendConstants*>(
        WriteCommand(Command::kVkSetBlendConstants, sizeof(ArgsVkSetBlendConstants)));
    std::memcpy(args.blend_constants, blend_constants, sizeof(f32) * 4);
  }

  void CmdVkSetDepthBias(f32 depth_bias_constant_factor, f32 depth_bias_clamp,
                         f32 depth_bias_slope_factor) {
    auto& args = *reinterpret_cast<ArgsVkSetDepthBias*>(
        WriteCommand(Command::kVkSetDepthBias, sizeof(ArgsVkSetDepthBias)));
    args.depth_bias_constant_factor = depth_bias_constant_factor;
    args.depth_bias_clamp = depth_bias_clamp;
    args.depth_bias_slope_factor = depth_bias_slope_factor;
  }

  void CmdVkSetScissor(u32 first_scissor, u32 scissor_count, const VkRect2D* scissors) {
    const size_t header_size = rex::RoundUpPow2(sizeof(ArgsVkSetScissor), alignof(VkRect2D));
    u8* args_ptr = reinterpret_cast<u8*>(
        WriteCommand(Command::kVkSetScissor, header_size + sizeof(VkRect2D) * scissor_count));
    auto& args = *reinterpret_cast<ArgsVkSetScissor*>(args_ptr);
    args.first_scissor = first_scissor;
    args.scissor_count = scissor_count;
    std::memcpy(args_ptr + header_size, scissors, sizeof(VkRect2D) * scissor_count);
    if (first_scissor == 0 && scissor_count) {
      current_scissor_ = scissors[0];
      current_scissor_known_ = true;
    }
  }

  void CmdVkSetStencilCompareMask(VkStencilFaceFlags face_mask, u32 compare_mask) {
    auto& args = *reinterpret_cast<ArgsVkSetStencilMaskReference*>(
        WriteCommand(Command::kVkSetStencilCompareMask, sizeof(ArgsVkSetStencilMaskReference)));
    args.face_mask = face_mask;
    args.mask_reference = compare_mask;
  }

  void CmdVkSetStencilReference(VkStencilFaceFlags face_mask, u32 reference) {
    auto& args = *reinterpret_cast<ArgsVkSetStencilMaskReference*>(
        WriteCommand(Command::kVkSetStencilReference, sizeof(ArgsVkSetStencilMaskReference)));
    args.face_mask = face_mask;
    args.mask_reference = reference;
  }

  void CmdVkSetStencilWriteMask(VkStencilFaceFlags face_mask, u32 write_mask) {
    auto& args = *reinterpret_cast<ArgsVkSetStencilMaskReference*>(
        WriteCommand(Command::kVkSetStencilWriteMask, sizeof(ArgsVkSetStencilMaskReference)));
    args.face_mask = face_mask;
    args.mask_reference = write_mask;
  }

  void CmdVkSetViewport(u32 first_viewport, u32 viewport_count, const VkViewport* viewports) {
    const size_t header_size = rex::RoundUpPow2(sizeof(ArgsVkSetViewport), alignof(VkViewport));
    u8* args_ptr = reinterpret_cast<u8*>(
        WriteCommand(Command::kVkSetViewport, header_size + sizeof(VkViewport) * viewport_count));
    auto& args = *reinterpret_cast<ArgsVkSetViewport*>(args_ptr);
    args.first_viewport = first_viewport;
    args.viewport_count = viewport_count;
    std::memcpy(args_ptr + header_size, viewports, sizeof(VkViewport) * viewport_count);
    if (first_viewport == 0 && viewport_count) {
      current_viewport_ = viewports[0];
      current_viewport_known_ = true;
    }
  }

 private:
  enum class Command : u8 {
    kVkBeginRenderPass,
    kVkBeginQuery,
    kVkBindDescriptorSets,
    kVkBindIndexBuffer,
    kVkBindPipeline,
    kVkBindVertexBuffers,
    kVkClearAttachments,
    kVkClearColorImage,
    kVkCopyBuffer,
    kVkCopyBufferToImage,
    kVkCopyImageToBuffer,
    kVkCopyImage,
    kVkCopyQueryPoolResults,
    kVkDispatch,
    kVkDraw,
    kVkDrawIndexed,
    kVkEndQuery,
    kVkEndRenderPass,
    kVkBeginRendering,
    kVkEndRendering,
    kVkPipelineBarrier,
    kVkPushConstants,
    kVkResetQueryPool,
    kVkSetBlendConstants,
    kVkSetDepthBias,
    kVkSetScissor,
    kVkSetStencilCompareMask,
    kVkSetStencilReference,
    kVkSetStencilWriteMask,
    kVkSetViewport,
    kHoistedCommands,
  };

  using Stream = gpu::DeferredStream<Command>;
  using CommandHeader = Stream::Header;
  static constexpr size_t kCommandHeaderSizeElements = Stream::kHeaderSizeElements;

  struct ArgsVkBeginRenderPass {
    VkRenderPass render_pass;
    VkFramebuffer framebuffer;
    VkRect2D render_area;
    u32 clear_value_count;
    VkSubpassContents contents;
    // Followed by aligned optional VkClearValue[].
    static_assert(alignof(VkClearValue) <= alignof(uintmax_t));
  };

  struct ArgsVkBeginRendering {
    VkRenderingFlags flags;
    VkRect2D render_area;
    u32 layer_count;
    u32 view_mask;
    u32 color_attachment_count;
    bool has_depth_attachment;
    bool has_stencil_attachment;
    // Followed by a VkRenderingAttachmentInfo per color, then depth and stencil if present.
    static_assert(alignof(VkRenderingAttachmentInfo) <= alignof(uintmax_t));
  };

  struct ArgsVkBeginQuery {
    VkQueryPool query_pool;
    u32 query;
    VkQueryControlFlags flags;
  };

  struct ArgsVkBindDescriptorSets {
    VkPipelineBindPoint pipeline_bind_point;
    VkPipelineLayout layout;
    u32 first_set;
    u32 descriptor_set_count;
    u32 dynamic_offset_count;
    // Followed by aligned VkDescriptorSet[], optional uint32_t[].
    static_assert(alignof(VkDescriptorSet) <= alignof(uintmax_t));
  };

  struct ArgsVkBindIndexBuffer {
    VkBuffer buffer;
    VkDeviceSize offset;
    VkIndexType index_type;
  };

  struct ArgsVkBindPipeline {
    VkPipelineBindPoint pipeline_bind_point;
    VkPipeline pipeline;
  };

  struct ArgsVkBindVertexBuffers {
    u32 first_binding;
    u32 binding_count;
    // Followed by aligned VkBuffer[], VkDeviceSize[].
    static_assert(alignof(VkBuffer) <= alignof(uintmax_t));
    static_assert(alignof(VkDeviceSize) <= alignof(uintmax_t));
  };

  struct ArgsVkClearAttachments {
    u32 attachment_count;
    u32 rect_count;
    // Followed by aligned VkClearAttachment[], VkClearRect[].
    static_assert(alignof(VkClearAttachment) <= alignof(uintmax_t));
    static_assert(alignof(VkClearRect) <= alignof(uintmax_t));
  };

  struct ArgsVkClearColorImage {
    VkImage image;
    VkImageLayout image_layout;
    VkClearColorValue color;
    u32 range_count;
    // Followed by aligned VkImageSubresourceRange[].
    static_assert(alignof(VkImageSubresourceRange) <= alignof(uintmax_t));
  };

  struct ArgsVkCopyBuffer {
    VkBuffer src_buffer;
    VkBuffer dst_buffer;
    u32 region_count;
    // Followed by aligned VkBufferCopy[].
    static_assert(alignof(VkBufferCopy) <= alignof(uintmax_t));
  };

  struct ArgsVkCopyImageToBuffer {
    VkImage src_image;
    VkImageLayout src_image_layout;
    VkBuffer dst_buffer;
    u32 region_count;
    // Followed by aligned VkBufferImageCopy[].
  };

  struct ArgsVkCopyBufferToImage {
    VkBuffer src_buffer;
    VkImage dst_image;
    VkImageLayout dst_image_layout;
    u32 region_count;
    // Followed by aligned VkBufferImageCopy[].
    static_assert(alignof(VkBufferImageCopy) <= alignof(uintmax_t));
  };

  struct ArgsVkCopyImage {
    VkImage src_image;
    VkImageLayout src_image_layout;
    VkImage dst_image;
    VkImageLayout dst_image_layout;
    u32 region_count;
    // Followed by aligned VkImageCopy[].
    static_assert(alignof(VkImageCopy) <= alignof(uintmax_t));
  };

  struct ArgsVkCopyQueryPoolResults {
    VkQueryPool query_pool;
    u32 first_query;
    u32 query_count;
    VkBuffer dst_buffer;
    VkDeviceSize dst_offset;
    VkDeviceSize stride;
    VkQueryResultFlags flags;
  };

  struct ArgsVkDispatch {
    u32 group_count_x;
    u32 group_count_y;
    u32 group_count_z;
  };

  struct ArgsVkDraw {
    u32 vertex_count;
    u32 instance_count;
    u32 first_vertex;
    u32 first_instance;
  };

  struct ArgsVkDrawIndexed {
    u32 index_count;
    u32 instance_count;
    u32 first_index;
    i32 vertex_offset;
    u32 first_instance;
  };

  struct ArgsVkEndQuery {
    VkQueryPool query_pool;
    u32 query;
  };

  struct ArgsVkResetQueryPool {
    VkQueryPool query_pool;
    u32 first_query;
    u32 query_count;
  };

  struct ArgsVkPipelineBarrier {
    VkPipelineStageFlags src_stage_mask;
    VkPipelineStageFlags dst_stage_mask;
    VkDependencyFlags dependency_flags;
    u32 memory_barrier_count;
    u32 buffer_memory_barrier_count;
    u32 image_memory_barrier_count;
    // Followed by aligned optional memory, buffer memory and image memory barrier arrays.
    static_assert(alignof(VkMemoryBarrier) <= alignof(uintmax_t));
    static_assert(alignof(VkBufferMemoryBarrier) <= alignof(uintmax_t));
    static_assert(alignof(VkImageMemoryBarrier) <= alignof(uintmax_t));
  };

  struct ArgsVkPushConstants {
    VkPipelineLayout layout;
    VkShaderStageFlags stage_flags;
    u32 offset;
    u32 size;
    // Followed by `size` bytes of values.
  };

  struct ArgsVkSetBlendConstants {
    f32 blend_constants[4];
  };

  struct ArgsVkSetDepthBias {
    f32 depth_bias_constant_factor;
    f32 depth_bias_clamp;
    f32 depth_bias_slope_factor;
  };

  struct ArgsVkSetScissor {
    u32 first_scissor;
    u32 scissor_count;
    // Followed by aligned VkRect2D[].
    static_assert(alignof(VkRect2D) <= alignof(uintmax_t));
  };

  struct ArgsVkSetStencilMaskReference {
    VkStencilFaceFlags face_mask;
    u32 mask_reference;
  };

  struct ArgsHoistedCommands {
    size_t begin;
    size_t end;
  };

  struct ArgsVkSetViewport {
    u32 first_viewport;
    u32 viewport_count;
    // Followed by aligned VkViewport[].
    static_assert(alignof(VkViewport) <= alignof(uintmax_t));
  };

  void* WriteCommand(Command command, size_t arguments_size_bytes);
  void ExecuteStream(VkCommandBuffer command_buffer, const uintmax_t* stream,
                     size_t stream_remaining, const uintmax_t* hoisted_stream) const;

  // Render area tracking (TrackRenderAreaOfLastBegin).
  VkRect2D& RenderAreaOfLastBegin();
  void ExtendTrackedRenderArea(const VkRect2D& rect) {
    tracked_right_ = std::max(tracked_right_, uint32_t(rect.offset.x) + rect.extent.width);
    tracked_bottom_ = std::max(tracked_bottom_, uint32_t(rect.offset.y) + rect.extent.height);
  }
  void ExtendTrackedRenderAreaByDraw() {
    uint32_t draw_max_y = next_draw_max_y_;
    next_draw_max_y_ = UINT32_MAX;
    if (!render_area_tracking_) {
      return;
    }
    if (!current_scissor_known_ || !current_viewport_known_) {
      tracked_right_ = tracked_render_area_limit_.width;
      tracked_bottom_ = tracked_render_area_limit_.height;
      return;
    }
    // Primitives are also clipped to the viewport - rounded out, plus a pixel
    // for line rasterization.
    float viewport_right = current_viewport_.x + std::max(current_viewport_.width, 0.0f);
    float viewport_bottom = current_viewport_.y + std::max(current_viewport_.height, 0.0f);
    uint32_t right = uint32_t(current_scissor_.offset.x) + current_scissor_.extent.width;
    uint32_t bottom = uint32_t(current_scissor_.offset.y) + current_scissor_.extent.height;
    if (viewport_right < float(right)) {
      right = uint32_t(std::max(std::ceil(viewport_right), 0.0f)) + 1;
    }
    if (viewport_bottom < float(bottom)) {
      bottom = uint32_t(std::max(std::ceil(viewport_bottom), 0.0f)) + 1;
    }
    tracked_right_ = std::max(tracked_right_, right);
    tracked_bottom_ = std::max(tracked_bottom_, std::min(bottom, draw_max_y));
  }
  void FinishRenderAreaTracking();

  const VulkanCommandProcessor& command_processor_;

  /** uintmax_t elements give uint64_t and pointer alignment to all structures. */
  Stream command_stream_;
  Stream hoisted_stream_;
  Stream* write_stream_ = &command_stream_;

  // Offsets are in command_stream_ elements, except for the clear rectangles
  // (bytes), since the stream may be reallocated while a pass is recorded.
  size_t last_begin_args_offset_ = SIZE_MAX;
  bool last_begin_is_dynamic_rendering_ = false;
  bool last_begin_has_clear_ = false;
  bool render_area_tracking_ = false;
  VkExtent2D tracked_render_area_limit_ = {};
  uint32_t tracked_right_ = 0;
  uint32_t tracked_bottom_ = 0;
  std::vector<std::pair<size_t, uint32_t>> tracked_clear_rects_;
  VkRect2D current_scissor_ = {};
  bool current_scissor_known_ = false;
  VkViewport current_viewport_ = {};
  bool current_viewport_known_ = false;
  uint32_t next_draw_max_y_ = UINT32_MAX;
};

}  // namespace rex::gpu::vulkan
