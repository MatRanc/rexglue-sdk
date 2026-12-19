/**
 * @file        gpu/xenos/host/vulkan/vulkan_settings.h
 * @brief       Settings of the Vulkan driver
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <string>

#include <rex/platform.h>
#include <rex/setting.h>
#include <rex/types.h>

namespace rex::gpu::vulkan {

/** The Vulkan graphics driver owns one. */
class VulkanSettings : public SettingOwner {
 public:
  VulkanSettings() : SettingOwner("gpu.vulkan") {}

  REX_SETTING(i32, device, -1, "Physical device index, -1 selects automatically", Range{-1, 15},
              kStartupOnly);
  REX_SETTING(bool, readback_resolve, false, "Read render to texture results on the CPU");
  REX_SETTING(u32, readback_resolve_max_bytes, 0,
              "Skip CPU readback for resolves larger than this many bytes (0 = no limit). Lets "
              "titles keep small lighting/exposure readbacks while skipping full-screen scene RTs");
  REX_SETTING(u32, readback_resolve_min_bytes, 0,
              "Skip CPU readback for resolves smaller than this many bytes (0 = no limit). With "
              "the max, narrows readback to the resolve sizes a title's CPU actually reads");
  REX_SETTING(bool, store_pipeline_cache, true,
              "Persist Vulkan driver pipeline cache (.vkpc) under app.cache_root to speed up "
              "subsequent launches and reduce compilation stutters",
              kRestart);
  REX_SETTING(bool, readback_memexport, false,
              "Read data written by memory export in shaders on the CPU");
  REX_SETTING(u32, readback_memexport_max_bytes, 0,
              "Skip CPU readback for memexport draws larger than this many bytes (0 = no limit). "
              "Lets titles keep small CPU-read memexports while skipping large GPU-only ones");
  REX_SETTING(bool, async_skip_incomplete_frames, true,
              "When async shader compilation is enabled, skip presenting frames that used "
              "placeholder pipelines to avoid visible flashing");
  REX_SETTING(bool, submit_on_primary_buffer_end, true,
              "Submit command buffer when PM4 primary buffer ends");
  REX_SETTING(bool, hoist_shared_memory_uploads, true,
              "Record shared memory uploads before the current render pass when no draw in it has "
              "read the uploaded pages, instead of ending the render pass for every upload");
  REX_SETTING(bool, direct_resolve_ignore_aliases, false,
              "Resolve straight into the target texture even when other textures share its memory, "
              "without updating guest memory for them. Faster; wrong for titles that read one "
              "aliased render target through another");
  REX_SETTING(bool, hoist_texture_loads, true,
              "Untile textures before the current render pass when no draw in it has sampled them, "
              "instead of ending the render pass for every texture load");
  REX_SETTING(bool, tight_render_area, true,
              "Shrink each render target cache render pass to the area its draws and clears touch "
              "instead of the whole EDRAM-sized framebuffer (tile-based GPUs load and store the "
              "whole render area of every pass)");
  REX_SETTING(bool, fold_clears_into_transfers, true,
              "When a render target with a deferred clear receives ownership transfers, begin the "
              "transfer pass with LOAD_OP_CLEAR instead of a separate clear render pass");
  REX_SETTING(bool, threaded_submission, true,
              "Record Vulkan command buffers from deferred commands and submit them on a dedicated "
              "thread instead of the GPU command processor thread",
              kRestart);
  REX_SETTING(bool, dynamic_rendering, true,
              "Use VK_KHR_dynamic_rendering when the device supports it, render passes otherwise");
  REX_SETTING(i32, pipeline_creation_threads, -1,
              "Number of pipeline creation threads for async pipeline creation, -1 for auto",
              Range{-1, 32}, kRestart);
  REX_SETTING(bool, tessellation_wireframe, false, "Render tessellation as wireframe");
  REX_SETTING(bool, force_expand_point_sprites_in_vs, false,
              "Force point sprite expansion in the vertex shader, even when geometry shaders are "
              "available",
              kStartupOnly);
  REX_SETTING(bool, force_expand_rectangle_lists_in_vs, false,
              "Force rectangle list expansion in the vertex shader, even when geometry shaders "
              "are available",
              kStartupOnly);
  REX_SETTING(bool, force_convert_quad_lists_to_triangle_lists, false,
              "Force quad list conversion to triangle lists in primitive processing, even when "
              "geometry shaders are available",
              kStartupOnly);
  REX_SETTING(std::string, render_target_path, "", "Render target implementation path",
              kStartupOnly);
  REX_SETTING(bool, sparse_shared_memory, true, "Use sparse shared memory", kRestart);
  REX_SETTING(bool, spirv_pixel_shader_no_contraction, true,
              "Keep the NoContraction decoration (no fused multiply-add) on pixel shader "
              "arithmetic. false lets the host compiler fuse multiplies and adds in pixel shaders, "
              "faster on GPUs where the decoration disables fast paths (Apple GPUs via MoltenVK); "
              "vertex shaders always keep it for position invariance");
  REX_SETTING(bool, cube_map_edge_filtering_off, false,
              "Sample cube maps without edge filtering across faces");
  REX_SETTING(bool, require_geometry_shader, !REX_PLATFORM_MAC,
              "Require geometryShader support, disable to allow the fallback primitive emulation "
              "paths",
              kStartupOnly);
  REX_SETTING(bool, require_fill_mode_non_solid, !REX_PLATFORM_MAC,
              "Require fillModeNonSolid support, disable to allow the fallback to solid fill for "
              "line and point polygon modes",
              kStartupOnly);
  REX_SETTING(bool, log_debug_messages, true, "Log Vulkan debug messages");
  REX_SETTING(bool, log_draw_prim_types, false,
              "Log a per-primitive-type draw count every 5 seconds (diagnostic)");
  REX_SETTING(bool, log_perf_stats, false,
              "Log GPU frame, render-pass, memexport, and resolve readback stats every 5 seconds "
              "(diagnostic)");
  REX_SETTING(bool, render_pass_clear, true, "Clear render pass during presentation");
  REX_SETTING(i32, frame_blend_percent, 0,
              "With an FXAA swap effect, mix this percent of the previous output into each frame "
              "(cheap temporal smoothing: less shimmer and one-frame flashes, some ghosting)",
              Range{0, 90});
  REX_SETTING(i32, frame_soften_percent, 0,
              "With an FXAA swap effect, mix this percent of a 3x3 blur into each frame "
              "(softer image, less aliasing and texture shimmer)",
              Range{0, 100});
  REX_SETTING(i32, film_grain_percent, 0,
              "With an FXAA swap effect, add animated film grain (hides banding)", Range{0, 100});
  REX_SETTING(bool, low_latency_present, false,
              "Ask for 2 swapchain images instead of 3: one less frame queued for the display "
              "(less input lag with vsync), at the risk of more missed refreshes",
              kRestart);
  REX_SETTING(bool, pace_capped_frames, true,
              "With vsync and gpu.xenos.guest_fps_limit, show every frame for the same number of "
              "display refreshes (2 at 30 fps on 60 Hz) instead of whenever it is ready, which "
              "judders. Needs VK_GOOGLE_display_timing");
  REX_SETTING(bool, allow_present_mode_immediate, true, "Allow immediate present mode (no vsync)");
  REX_SETTING(bool, allow_present_mode_mailbox, true,
              "Allow mailbox present mode (triple buffering)");
  REX_SETTING(bool, allow_present_mode_fifo_relaxed, true, "Allow FIFO relaxed present mode");
  REX_SETTING(bool, validation, false, "Enable Vulkan validation layers", kStartupOnly);
  REX_SETTING(bool, prefer_geometry_shader, true,
              "Prefer physical devices supporting geometryShader when selecting automatically",
              kStartupOnly);
  REX_SETTING(bool, prefer_fragment_stores_and_atomics, true,
              "Prefer physical devices supporting fragmentStoresAndAtomics when selecting "
              "automatically",
              kStartupOnly);
  REX_SETTING(bool, prefer_vertex_pipeline_stores_and_atomics, true,
              "Prefer physical devices supporting vertexPipelineStoresAndAtomics when selecting "
              "automatically",
              kStartupOnly);
  REX_SETTING(bool, prefer_fill_mode_non_solid, true,
              "Prefer physical devices supporting fillModeNonSolid when selecting automatically",
              kStartupOnly);
};

}  // namespace rex::gpu::vulkan
