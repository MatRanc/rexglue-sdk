/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <utility>

#include <rex/assert.h>
#include <rex/bit.h>
#include <rex/logging/log_category.h>
#include <rex/math.h>
#include <rex/platform/perf.h>
#include <rex/xenos/texture.h>
#include "gpu/xenos/vulkan/command_processor.h"
#include "gpu/xenos/vulkan/deferred_command_buffer.h"
#include "gpu/xenos/vulkan/texture_cache.h"
#include <rex/math.h>
#include "gpu/xenos/host/vulkan/vulkan_mem_alloc.h"
#include "gpu/xenos/host/vulkan/ui_sampler.h"
#include "gpu/xenos/host/vulkan/vulkan_objects.h"

namespace rex::gpu::vulkan {

namespace shaders {
#include "../shaders/vulkan_spirv/texture_load_128bpb_cs.h"
#include "../shaders/vulkan_spirv/texture_load_128bpb_scaled_cs.h"
#include "../shaders/vulkan_spirv/texture_load_16bpb_cs.h"
#include "../shaders/vulkan_spirv/texture_load_16bpb_scaled_cs.h"
#include "../shaders/vulkan_spirv/texture_load_32bpb_cs.h"
#include "../shaders/vulkan_spirv/texture_load_32bpb_scaled_cs.h"
#include "../shaders/vulkan_spirv/texture_load_64bpb_cs.h"
#include "../shaders/vulkan_spirv/texture_load_64bpb_scaled_cs.h"
#include "../shaders/vulkan_spirv/texture_load_8bpb_cs.h"
#include "../shaders/vulkan_spirv/texture_load_8bpb_scaled_cs.h"
#include "../shaders/vulkan_spirv/texture_load_bgrg8_rgb8_cs.h"
#include "../shaders/vulkan_spirv/texture_load_ctx1_cs.h"
#include "../shaders/vulkan_spirv/texture_load_depth_float_cs.h"
#include "../shaders/vulkan_spirv/texture_load_depth_float_scaled_cs.h"
#include "../shaders/vulkan_spirv/texture_load_depth_unorm_cs.h"
#include "../shaders/vulkan_spirv/texture_load_depth_unorm_scaled_cs.h"
#include "../shaders/vulkan_spirv/texture_load_dxn_rg8_cs.h"
#include "../shaders/vulkan_spirv/texture_load_dxt1_rgba8_cs.h"
#include "../shaders/vulkan_spirv/texture_load_dxt3_rgba8_cs.h"
#include "../shaders/vulkan_spirv/texture_load_dxt3a_cs.h"
#include "../shaders/vulkan_spirv/texture_load_dxt3aas1111_argb4_cs.h"
#include "../shaders/vulkan_spirv/texture_load_dxt5_rgba8_cs.h"
#include "../shaders/vulkan_spirv/texture_load_dxt5a_r8_cs.h"
#include "../shaders/vulkan_spirv/texture_load_gbgr8_rgb8_cs.h"
#include "../shaders/vulkan_spirv/texture_load_r10g11b11_rgba16_cs.h"
#include "../shaders/vulkan_spirv/texture_load_r10g11b11_rgba16_scaled_cs.h"
#include "../shaders/vulkan_spirv/texture_load_r10g11b11_rgba16_snorm_cs.h"
#include "../shaders/vulkan_spirv/texture_load_r10g11b11_rgba16_snorm_scaled_cs.h"
#include "../shaders/vulkan_spirv/texture_load_r11g11b10_rgba16_cs.h"
#include "../shaders/vulkan_spirv/texture_load_r11g11b10_rgba16_scaled_cs.h"
#include "../shaders/vulkan_spirv/texture_load_r11g11b10_rgba16_snorm_cs.h"
#include "../shaders/vulkan_spirv/texture_load_r11g11b10_rgba16_snorm_scaled_cs.h"
#include "../shaders/vulkan_spirv/texture_load_r16_snorm_float_cs.h"
#include "../shaders/vulkan_spirv/texture_load_r16_snorm_float_scaled_cs.h"
#include "../shaders/vulkan_spirv/texture_load_r16_unorm_float_cs.h"
#include "../shaders/vulkan_spirv/texture_load_r16_unorm_float_scaled_cs.h"
#include "../shaders/vulkan_spirv/texture_load_r4g4b4a4_a4r4g4b4_cs.h"
#include "../shaders/vulkan_spirv/texture_load_r4g4b4a4_a4r4g4b4_scaled_cs.h"
#include "../shaders/vulkan_spirv/texture_load_r4g4b4a4_rgba8_cs.h"
#include "../shaders/vulkan_spirv/texture_load_r4g4b4a4_rgba8_scaled_cs.h"
#include "../shaders/vulkan_spirv/texture_load_r5g5b5a1_b5g5r5a1_cs.h"
#include "../shaders/vulkan_spirv/texture_load_r5g5b5a1_b5g5r5a1_scaled_cs.h"
#include "../shaders/vulkan_spirv/texture_load_r5g5b6_b5g6r5_swizzle_rbga_cs.h"
#include "../shaders/vulkan_spirv/texture_load_r5g5b6_b5g6r5_swizzle_rbga_scaled_cs.h"
#include "../shaders/vulkan_spirv/texture_load_r5g6b5_b5g6r5_cs.h"
#include "../shaders/vulkan_spirv/texture_load_r5g6b5_b5g6r5_scaled_cs.h"
#include "../shaders/vulkan_spirv/texture_load_r5g6b5_rgba8_cs.h"
#include "../shaders/vulkan_spirv/texture_load_r5g6b5_rgba8_scaled_cs.h"
#include "../shaders/vulkan_spirv/texture_load_rg16_snorm_float_cs.h"
#include "../shaders/vulkan_spirv/texture_load_rg16_snorm_float_scaled_cs.h"
#include "../shaders/vulkan_spirv/texture_load_rg16_unorm_float_cs.h"
#include "../shaders/vulkan_spirv/texture_load_rg16_unorm_float_scaled_cs.h"
#include "../shaders/vulkan_spirv/texture_load_rgba16_snorm_float_cs.h"
#include "../shaders/vulkan_spirv/texture_load_rgba16_snorm_float_scaled_cs.h"
#include "../shaders/vulkan_spirv/texture_load_rgba16_unorm_float_cs.h"
#include "../shaders/vulkan_spirv/texture_load_rgba16_unorm_float_scaled_cs.h"
}  // namespace shaders

namespace {

// Invalid fetch constant reads sample 0 in all channels.
constexpr VkFormat kInvalidTextureFetchFallbackFormat = VK_FORMAT_R8G8B8A8_UNORM;
const VkClearColorValue kInvalidTextureFetchFallbackColor = {{0.0f, 0.0f, 0.0f, 0.0f}};

}  // namespace

static_assert(VK_FORMAT_UNDEFINED == static_cast<VkFormat>(0),
              "Assuming that skipping a VkFormat in an initializer results in "
              "VK_FORMAT_UNDEFINED");
const VulkanTextureCache::HostFormatPair VulkanTextureCache::kBestHostFormats[64] = {
    // k_1_REVERSE
    {{kLoadShaderIndexUnknown}, {kLoadShaderIndexUnknown}, xenos::REXGPU_SWIZZLE_RRRR},
    // k_1
    {{kLoadShaderIndexUnknown}, {kLoadShaderIndexUnknown}, xenos::REXGPU_SWIZZLE_RRRR},
    // k_8
    {{kLoadShaderIndex8bpb, VK_FORMAT_R8_UNORM},
     {kLoadShaderIndex8bpb, VK_FORMAT_R8_SNORM},
     xenos::REXGPU_SWIZZLE_RRRR,
     true},
    // k_1_5_5_5, red and blue swapped in the load shader.
    {{kLoadShaderIndexR5G5B5A1ToB5G5R5A1, VK_FORMAT_A1R5G5B5_UNORM_PACK16},
     {kLoadShaderIndexUnknown},
     xenos::REXGPU_SWIZZLE_RGBA},
    // k_5_6_5, red and blue swapped in the load shader.
    {{kLoadShaderIndexR5G6B5ToB5G6R5, VK_FORMAT_R5G6B5_UNORM_PACK16},
     {kLoadShaderIndexUnknown},
     xenos::REXGPU_SWIZZLE_RGBB},
    // k_6_5_5, host green bits in blue and blue bits in green.
    {{kLoadShaderIndexR5G5B6ToB5G6R5WithRBGASwizzle, VK_FORMAT_R5G6B5_UNORM_PACK16},
     {kLoadShaderIndexUnknown},
     REXGPU_SWIZZLE(R, B, G, G)},
    // k_8_8_8_8
    {{kLoadShaderIndex32bpb, VK_FORMAT_R8G8B8A8_UNORM},
     {kLoadShaderIndex32bpb, VK_FORMAT_R8G8B8A8_SNORM},
     xenos::REXGPU_SWIZZLE_RGBA,
     true},
    // k_2_10_10_10, no signed variant.
    {{kLoadShaderIndex32bpb, VK_FORMAT_A2B10G10R10_UNORM_PACK32},
     {kLoadShaderIndexUnknown},
     xenos::REXGPU_SWIZZLE_RGBA},
    // k_8_A
    {{kLoadShaderIndex8bpb, VK_FORMAT_R8_UNORM},
     {kLoadShaderIndex8bpb, VK_FORMAT_R8_SNORM},
     xenos::REXGPU_SWIZZLE_RRRR,
     true},
    // k_8_B
    {{kLoadShaderIndexUnknown}, {kLoadShaderIndexUnknown}, xenos::REXGPU_SWIZZLE_RRRR},
    // k_8_8
    {{kLoadShaderIndex16bpb, VK_FORMAT_R8G8_UNORM},
     {kLoadShaderIndex16bpb, VK_FORMAT_R8G8_SNORM},
     xenos::REXGPU_SWIZZLE_RGGG,
     true},
    // k_Cr_Y1_Cb_Y0_REP, VK_FORMAT_G8B8G8R8_422_UNORM is optional, no signed variant.
    {{kLoadShaderIndex32bpb, VK_FORMAT_G8B8G8R8_422_UNORM, true},
     {kLoadShaderIndexUnknown},
     xenos::REXGPU_SWIZZLE_RGBB},
    // k_Y1_Cr_Y0_Cb_REP, VK_FORMAT_B8G8R8G8_422_UNORM is optional, no signed variant.
    {{kLoadShaderIndex32bpb, VK_FORMAT_B8G8R8G8_422_UNORM, true},
     {kLoadShaderIndexUnknown},
     xenos::REXGPU_SWIZZLE_RGBB},
    // k_16_16_EDRAM, not usable as a texture, has -32...32 range.
    {{kLoadShaderIndexUnknown}, {kLoadShaderIndexUnknown}, xenos::REXGPU_SWIZZLE_RGGG},
    // k_8_8_8_8_A
    {{kLoadShaderIndexUnknown}, {kLoadShaderIndexUnknown}, xenos::REXGPU_SWIZZLE_RGBA},
    // k_4_4_4_4, components swapped in the load shader.
    {{kLoadShaderIndexRGBA4ToARGB4, VK_FORMAT_B4G4R4A4_UNORM_PACK16},
     {kLoadShaderIndexUnknown},
     xenos::REXGPU_SWIZZLE_RGBA},
    // k_10_11_11, float16 without filterable RGBA16 UNORM.
    {{kLoadShaderIndexR11G11B10ToRGBA16, VK_FORMAT_R16G16B16A16_UNORM},
     {kLoadShaderIndexR11G11B10ToRGBA16SNorm, VK_FORMAT_R16G16B16A16_SNORM},
     xenos::REXGPU_SWIZZLE_RGBB},
    // k_11_11_10, float16 without filterable RGBA16 UNORM.
    {{kLoadShaderIndexR10G11B11ToRGBA16, VK_FORMAT_R16G16B16A16_UNORM},
     {kLoadShaderIndexR10G11B11ToRGBA16SNorm, VK_FORMAT_R16G16B16A16_SNORM},
     xenos::REXGPU_SWIZZLE_RGBB},
    // k_DXT1, VK_FORMAT_BC1_RGBA_UNORM_BLOCK is optional.
    {{kLoadShaderIndex64bpb, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, true},
     {kLoadShaderIndexUnknown},
     xenos::REXGPU_SWIZZLE_RGBA},
    // k_DXT2_3, VK_FORMAT_BC2_UNORM_BLOCK is optional.
    {{kLoadShaderIndex128bpb, VK_FORMAT_BC2_UNORM_BLOCK, true},
     {kLoadShaderIndexUnknown},
     xenos::REXGPU_SWIZZLE_RGBA},
    // k_DXT4_5, VK_FORMAT_BC3_UNORM_BLOCK is optional.
    {{kLoadShaderIndex128bpb, VK_FORMAT_BC3_UNORM_BLOCK, true},
     {kLoadShaderIndexUnknown},
     xenos::REXGPU_SWIZZLE_RGBA},
    // k_16_16_16_16_EDRAM, not usable as a texture, has -32...32 range.
    {{kLoadShaderIndexUnknown}, {kLoadShaderIndexUnknown}, xenos::REXGPU_SWIZZLE_RGBA},
    // k_24_8, signed and unsigned share the R32 float descriptor path.
    {{kLoadShaderIndexDepthUnorm, VK_FORMAT_R32_SFLOAT},
     {kLoadShaderIndexDepthUnorm, VK_FORMAT_R32_SFLOAT},
     xenos::REXGPU_SWIZZLE_RRRR,
     true},
    // k_24_8_FLOAT, signed and unsigned share the R32 float descriptor path.
    {{kLoadShaderIndexDepthFloat, VK_FORMAT_R32_SFLOAT},
     {kLoadShaderIndexDepthFloat, VK_FORMAT_R32_SFLOAT},
     xenos::REXGPU_SWIZZLE_RRRR,
     true},
    // k_16, VK_FORMAT_R16_UNORM and VK_FORMAT_R16_SNORM are optional.
    {{kLoadShaderIndex16bpb, VK_FORMAT_R16_UNORM},
     {kLoadShaderIndex16bpb, VK_FORMAT_R16_SNORM},
     xenos::REXGPU_SWIZZLE_RRRR,
     true},
    // k_16_16, VK_FORMAT_R16G16_UNORM and VK_FORMAT_R16G16_SNORM are optional.
    {{kLoadShaderIndex32bpb, VK_FORMAT_R16G16_UNORM},
     {kLoadShaderIndex32bpb, VK_FORMAT_R16G16_SNORM},
     xenos::REXGPU_SWIZZLE_RGGG,
     true},
    // k_16_16_16_16, VK_FORMAT_R16G16B16A16_UNORM and VK_FORMAT_R16G16B16A16_SNORM are optional.
    {{kLoadShaderIndex64bpb, VK_FORMAT_R16G16B16A16_UNORM},
     {kLoadShaderIndex64bpb, VK_FORMAT_R16G16B16A16_SNORM},
     xenos::REXGPU_SWIZZLE_RGBA,
     true},
    // k_16_EXPAND
    {{kLoadShaderIndex16bpb, VK_FORMAT_R16_SFLOAT},
     {kLoadShaderIndex16bpb, VK_FORMAT_R16_SFLOAT},
     xenos::REXGPU_SWIZZLE_RRRR,
     true},
    // k_16_16_EXPAND
    {{kLoadShaderIndex32bpb, VK_FORMAT_R16G16_SFLOAT},
     {kLoadShaderIndex32bpb, VK_FORMAT_R16G16_SFLOAT},
     xenos::REXGPU_SWIZZLE_RGGG,
     true},
    // k_16_16_16_16_EXPAND
    {{kLoadShaderIndex64bpb, VK_FORMAT_R16G16B16A16_SFLOAT},
     {kLoadShaderIndex64bpb, VK_FORMAT_R16G16B16A16_SFLOAT},
     xenos::REXGPU_SWIZZLE_RGBA,
     true},
    // k_16_FLOAT
    {{kLoadShaderIndex16bpb, VK_FORMAT_R16_SFLOAT},
     {kLoadShaderIndex16bpb, VK_FORMAT_R16_SFLOAT},
     xenos::REXGPU_SWIZZLE_RRRR,
     true},
    // k_16_16_FLOAT
    {{kLoadShaderIndex32bpb, VK_FORMAT_R16G16_SFLOAT},
     {kLoadShaderIndex32bpb, VK_FORMAT_R16G16_SFLOAT},
     xenos::REXGPU_SWIZZLE_RGGG,
     true},
    // k_16_16_16_16_FLOAT
    {{kLoadShaderIndex64bpb, VK_FORMAT_R16G16B16A16_SFLOAT},
     {kLoadShaderIndex64bpb, VK_FORMAT_R16G16B16A16_SFLOAT},
     xenos::REXGPU_SWIZZLE_RGBA,
     true},
    // k_32
    {{kLoadShaderIndexUnknown}, {kLoadShaderIndexUnknown}, xenos::REXGPU_SWIZZLE_RRRR},
    // k_32_32
    {{kLoadShaderIndexUnknown}, {kLoadShaderIndexUnknown}, xenos::REXGPU_SWIZZLE_RGGG},
    // k_32_32_32_32
    {{kLoadShaderIndexUnknown}, {kLoadShaderIndexUnknown}, xenos::REXGPU_SWIZZLE_RGBA},
    // k_32_FLOAT
    {{kLoadShaderIndex32bpb, VK_FORMAT_R32_SFLOAT},
     {kLoadShaderIndex32bpb, VK_FORMAT_R32_SFLOAT},
     xenos::REXGPU_SWIZZLE_RRRR,
     true},
    // k_32_32_FLOAT
    {{kLoadShaderIndex64bpb, VK_FORMAT_R32G32_SFLOAT},
     {kLoadShaderIndex64bpb, VK_FORMAT_R32G32_SFLOAT},
     xenos::REXGPU_SWIZZLE_RGGG,
     true},
    // k_32_32_32_32_FLOAT
    {{kLoadShaderIndex128bpb, VK_FORMAT_R32G32B32A32_SFLOAT},
     {kLoadShaderIndex128bpb, VK_FORMAT_R32G32B32A32_SFLOAT},
     xenos::REXGPU_SWIZZLE_RGBA,
     true},
    // k_32_AS_8
    {{kLoadShaderIndexUnknown}, {kLoadShaderIndexUnknown}, xenos::REXGPU_SWIZZLE_RRRR},
    // k_32_AS_8_8
    {{kLoadShaderIndexUnknown}, {kLoadShaderIndexUnknown}, xenos::REXGPU_SWIZZLE_RGGG},
    // k_16_MPEG
    {{kLoadShaderIndexUnknown}, {kLoadShaderIndexUnknown}, xenos::REXGPU_SWIZZLE_RRRR},
    // k_16_16_MPEG
    {{kLoadShaderIndexUnknown}, {kLoadShaderIndexUnknown}, xenos::REXGPU_SWIZZLE_RGGG},
    // k_8_INTERLACED
    {{kLoadShaderIndexUnknown}, {kLoadShaderIndexUnknown}, xenos::REXGPU_SWIZZLE_RRRR},
    // k_32_AS_8_INTERLACED
    {{kLoadShaderIndexUnknown}, {kLoadShaderIndexUnknown}, xenos::REXGPU_SWIZZLE_RRRR},
    // k_32_AS_8_8_INTERLACED
    {{kLoadShaderIndexUnknown}, {kLoadShaderIndexUnknown}, xenos::REXGPU_SWIZZLE_RGGG},
    // k_16_INTERLACED
    {{kLoadShaderIndexUnknown}, {kLoadShaderIndexUnknown}, xenos::REXGPU_SWIZZLE_RRRR},
    // k_16_MPEG_INTERLACED
    {{kLoadShaderIndexUnknown}, {kLoadShaderIndexUnknown}, xenos::REXGPU_SWIZZLE_RRRR},
    // k_16_16_MPEG_INTERLACED
    {{kLoadShaderIndexUnknown}, {kLoadShaderIndexUnknown}, xenos::REXGPU_SWIZZLE_RGGG},
    // k_DXN, VK_FORMAT_BC5_UNORM_BLOCK is optional.
    {{kLoadShaderIndex128bpb, VK_FORMAT_BC5_UNORM_BLOCK, true},
     {kLoadShaderIndexUnknown},
     xenos::REXGPU_SWIZZLE_RGGG},
    // k_8_8_8_8_AS_16_16_16_16
    {{kLoadShaderIndex32bpb, VK_FORMAT_R8G8B8A8_UNORM},
     {kLoadShaderIndex32bpb, VK_FORMAT_R8G8B8A8_SNORM},
     xenos::REXGPU_SWIZZLE_RGBA,
     true},
    // k_DXT1_AS_16_16_16_16, VK_FORMAT_BC1_RGBA_UNORM_BLOCK is optional.
    {{kLoadShaderIndex64bpb, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, true},
     {kLoadShaderIndexUnknown},
     xenos::REXGPU_SWIZZLE_RGBA},
    // k_DXT2_3_AS_16_16_16_16, VK_FORMAT_BC2_UNORM_BLOCK is optional.
    {{kLoadShaderIndex128bpb, VK_FORMAT_BC2_UNORM_BLOCK, true},
     {kLoadShaderIndexUnknown},
     xenos::REXGPU_SWIZZLE_RGBA},
    // k_DXT4_5_AS_16_16_16_16, VK_FORMAT_BC3_UNORM_BLOCK is optional.
    {{kLoadShaderIndex128bpb, VK_FORMAT_BC3_UNORM_BLOCK, true},
     {kLoadShaderIndexUnknown},
     xenos::REXGPU_SWIZZLE_RGBA},
    // k_2_10_10_10_AS_16_16_16_16, no signed variant.
    {{kLoadShaderIndex32bpb, VK_FORMAT_A2B10G10R10_UNORM_PACK32},
     {kLoadShaderIndexUnknown},
     xenos::REXGPU_SWIZZLE_RGBA},
    // k_10_11_11_AS_16_16_16_16, float16 without filterable RGBA16 UNORM.
    {{kLoadShaderIndexR11G11B10ToRGBA16, VK_FORMAT_R16G16B16A16_UNORM},
     {kLoadShaderIndexR11G11B10ToRGBA16SNorm, VK_FORMAT_R16G16B16A16_SNORM},
     xenos::REXGPU_SWIZZLE_RGBB},
    // k_11_11_10_AS_16_16_16_16, float16 without filterable RGBA16 UNORM.
    {{kLoadShaderIndexR10G11B11ToRGBA16, VK_FORMAT_R16G16B16A16_UNORM},
     {kLoadShaderIndexR10G11B11ToRGBA16SNorm, VK_FORMAT_R16G16B16A16_SNORM},
     xenos::REXGPU_SWIZZLE_RGBB},
    // k_32_32_32_FLOAT
    {{kLoadShaderIndexUnknown}, {kLoadShaderIndexUnknown}, xenos::REXGPU_SWIZZLE_RGBB},
    // k_DXT3A
    {{kLoadShaderIndexDXT3A, VK_FORMAT_R8_UNORM},
     {kLoadShaderIndexUnknown},
     xenos::REXGPU_SWIZZLE_RRRR},
    // k_DXT5A, VK_FORMAT_BC4_UNORM_BLOCK is optional.
    {{kLoadShaderIndex64bpb, VK_FORMAT_BC4_UNORM_BLOCK, true},
     {kLoadShaderIndexUnknown},
     xenos::REXGPU_SWIZZLE_RRRR},
    // k_CTX1
    {{kLoadShaderIndexCTX1, VK_FORMAT_R8G8_UNORM},
     {kLoadShaderIndexUnknown},
     xenos::REXGPU_SWIZZLE_RGGG},
    // k_DXT3A_AS_1_1_1_1
    {{kLoadShaderIndexDXT3AAs1111ToARGB4, VK_FORMAT_B4G4R4A4_UNORM_PACK16},
     {kLoadShaderIndexUnknown},
     xenos::REXGPU_SWIZZLE_RGBA},
    // k_8_8_8_8_GAMMA_EDRAM, not usable as a texture.
    {{kLoadShaderIndexUnknown}, {kLoadShaderIndexUnknown}, xenos::REXGPU_SWIZZLE_RGBA},
    // k_2_10_10_10_FLOAT_EDRAM, not usable as a texture.
    {{kLoadShaderIndexUnknown}, {kLoadShaderIndexUnknown}, xenos::REXGPU_SWIZZLE_RGBA},
};

// 4:2:2 subsampled images need an even width on Vulkan, so unaligned ones decompress to RGBA8.

const VulkanTextureCache::HostFormatPair VulkanTextureCache::kHostFormatGBGRUnaligned = {
    {kLoadShaderIndexGBGR8ToRGB8, VK_FORMAT_R8G8B8A8_UNORM, false, true},
    {kLoadShaderIndexUnknown},
    xenos::REXGPU_SWIZZLE_RGBB,
    false};

const VulkanTextureCache::HostFormatPair VulkanTextureCache::kHostFormatBGRGUnaligned = {
    {kLoadShaderIndexBGRG8ToRGB8, VK_FORMAT_R8G8B8A8_UNORM, false, true},
    {kLoadShaderIndexUnknown},
    xenos::REXGPU_SWIZZLE_RGBB,
    false};

const VulkanTextureCache::HostFormatPair VulkanTextureCache::kHostFormatDXT1Unaligned = {
    {kLoadShaderIndexDXT1ToRGBA8, VK_FORMAT_R8G8B8A8_UNORM, false, true},
    {kLoadShaderIndexUnknown},
    xenos::REXGPU_SWIZZLE_RGBA,
    false};

const VulkanTextureCache::HostFormatPair VulkanTextureCache::kHostFormatDXT23Unaligned = {
    {kLoadShaderIndexDXT3ToRGBA8, VK_FORMAT_R8G8B8A8_UNORM, false, true},
    {kLoadShaderIndexUnknown},
    xenos::REXGPU_SWIZZLE_RGBA,
    false};

const VulkanTextureCache::HostFormatPair VulkanTextureCache::kHostFormatDXT45Unaligned = {
    {kLoadShaderIndexDXT5ToRGBA8, VK_FORMAT_R8G8B8A8_UNORM, false, true},
    {kLoadShaderIndexUnknown},
    xenos::REXGPU_SWIZZLE_RGBA,
    false};

const VulkanTextureCache::HostFormatPair VulkanTextureCache::kHostFormatDXNUnaligned = {
    {kLoadShaderIndexDXNToRG8, VK_FORMAT_R8G8_UNORM, false, true},
    {kLoadShaderIndexUnknown},
    xenos::REXGPU_SWIZZLE_RGGG,
    false};

const VulkanTextureCache::HostFormatPair VulkanTextureCache::kHostFormatDXT5AUnaligned = {
    {kLoadShaderIndexDXT5AToR8, VK_FORMAT_R8_UNORM, false, true},
    {kLoadShaderIndexUnknown},
    xenos::REXGPU_SWIZZLE_RRRR,
    false};

const VkDescriptorPoolSize VulkanTextureCache::kDirectStorageImagePoolSize = {
    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1024};

VulkanTextureCache::~VulkanTextureCache() {
  const gpu::vulkan::VulkanDevice* const vulkan_device = command_processor_.GetVulkanDevice();
  const gpu::vulkan::VulkanDevice::Functions& dfn = vulkan_device->GetFunctions();
  const VkDevice device = vulkan_device->GetDevice();

  for (const std::pair<const SamplerParameters, Sampler>& sampler_pair : samplers_) {
    dfn.vkDestroySampler(device, sampler_pair.second.sampler, nullptr);
  }
  samplers_.clear();
  custom_border_color_sampler_count_ = 0;
  REX_PROFILE_PLOT("gpu/texture_cache/vulkan/samplers", 0);
  sampler_used_last_ = nullptr;
  sampler_used_first_ = nullptr;

  ShutdownScaledResolveBuffer();

  if (null_image_view_3d_ != VK_NULL_HANDLE) {
    dfn.vkDestroyImageView(device, null_image_view_3d_, nullptr);
  }
  if (null_image_view_cube_ != VK_NULL_HANDLE) {
    dfn.vkDestroyImageView(device, null_image_view_cube_, nullptr);
  }
  if (null_image_view_2d_array_ != VK_NULL_HANDLE) {
    dfn.vkDestroyImageView(device, null_image_view_2d_array_, nullptr);
  }
  if (null_image_3d_ != VK_NULL_HANDLE) {
    dfn.vkDestroyImage(device, null_image_3d_, nullptr);
  }
  if (null_image_2d_array_cube_ != VK_NULL_HANDLE) {
    dfn.vkDestroyImage(device, null_image_2d_array_cube_, nullptr);
  }
  for (VkDeviceMemory null_images_memory : null_images_memory_) {
    if (null_images_memory != VK_NULL_HANDLE) {
      dfn.vkFreeMemory(device, null_images_memory, nullptr);
    }
  }
  for (VkPipeline load_pipeline : load_pipelines_scaled_) {
    if (load_pipeline != VK_NULL_HANDLE) {
      dfn.vkDestroyPipeline(device, load_pipeline, nullptr);
    }
  }
  for (VkPipeline load_pipeline : load_pipelines_) {
    if (load_pipeline != VK_NULL_HANDLE) {
      dfn.vkDestroyPipeline(device, load_pipeline, nullptr);
    }
  }
  if (load_pipeline_layout_ != VK_NULL_HANDLE) {
    dfn.vkDestroyPipelineLayout(device, load_pipeline_layout_, nullptr);
  }
  for (VkPipeline direct_pipeline : direct_load_pipelines_) {
    if (direct_pipeline != VK_NULL_HANDLE) {
      dfn.vkDestroyPipeline(device, direct_pipeline, nullptr);
    }
  }
  if (direct_load_pipeline_layout_ != VK_NULL_HANDLE) {
    dfn.vkDestroyPipelineLayout(device, direct_load_pipeline_layout_, nullptr);
  }
  if (direct_load_source_pool_ != VK_NULL_HANDLE) {
    dfn.vkDestroyDescriptorPool(device, direct_load_source_pool_, nullptr);
  }

  // Destroy all textures before VMA, which allocated their memory.
  DestroyAllTextures(true);

  direct_storage_descriptor_sets_free_.clear();
  direct_storage_descriptor_allocator_.reset();
  if (direct_load_storage_image_set_layout_ != VK_NULL_HANDLE) {
    dfn.vkDestroyDescriptorSetLayout(device, direct_load_storage_image_set_layout_, nullptr);
  }

  if (vma_allocator_ != VK_NULL_HANDLE) {
    vmaDestroyAllocator(vma_allocator_);
  }
}

void VulkanTextureCache::BeginSubmission(u64 new_submission_index) {
  TextureCache::BeginSubmission(new_submission_index);

  if (!null_images_cleared_ && null_image_2d_array_cube_ != VK_NULL_HANDLE &&
      null_image_3d_ != VK_NULL_HANDLE) {
    VkImage null_images[] = {null_image_2d_array_cube_, null_image_3d_};
    VkImageSubresourceRange null_image_subresource_range(
        gpu::vulkan::objects::BuildSubresourceRange());
    for (VkImage image : null_images) {
      command_processor_.PushImageMemoryBarrier(
          image, null_image_subresource_range, 0, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
          VK_ACCESS_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
          false);
    }
    command_processor_.SubmitBarriers(true);
    DeferredCommandBuffer& command_buffer = command_processor_.GetDeferredCommandBuffer();
    VkClearColorValue null_image_clear_color = kInvalidTextureFetchFallbackColor;
    for (VkImage image : null_images) {
      command_buffer.CmdVkClearColorImage(image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                          &null_image_clear_color, 1,
                                          &null_image_subresource_range);
    }
    for (VkImage image : null_images) {
      command_processor_.PushImageMemoryBarrier(
          image, null_image_subresource_range, VK_PIPELINE_STAGE_TRANSFER_BIT,
          guest_shader_pipeline_stages_, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
          VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, false);
    }
    null_images_cleared_ = true;
  }
}

void VulkanTextureCache::BeginFrame() {
  TextureCache::BeginFrame();

  std::memset(unsupported_format_features_used_, 0, sizeof(unsupported_format_features_used_));
}

void VulkanTextureCache::EndFrame() {
  bool unsupported_header_written = false;
  for (u32 i = 0; i < 64; ++i) {
    u32 unsupported_features = unsupported_format_features_used_[i];
    if (!unsupported_features) {
      continue;
    }
    if (!unsupported_header_written) {
      REXGPU_ERROR("Unsupported texture formats used in the frame");
      unsupported_header_written = true;
    }
    REXGPU_ERROR("* {}{}{}{}", xenos::FormatInfo::Get(static_cast<xenos::TextureFormat>(i))->name,
                 unsupported_features & kUnsupportedResourceBit ? " resource" : "",
                 unsupported_features & kUnsupportedUnormBit ? " unsigned" : "",
                 unsupported_features & kUnsupportedSnormBit ? " signed" : "");
    unsupported_format_features_used_[i] = 0;
  }
}

void VulkanTextureCache::MarkTexturesSampledInRenderPass(u32 used_texture_mask,
                                                         u64 hoist_render_pass_serial) {
  u32 index;
  while (rex::bit_scan_forward(used_texture_mask, &index)) {
    used_texture_mask &= ~(static_cast<u32>(1) << index);
    const TextureBinding* binding = GetValidTextureBinding(index);
    if (!binding) {
      continue;
    }
    for (Texture* t : {binding->texture, binding->texture_signed}) {
      if (t) {
        static_cast<VulkanTexture*>(t)->hoist_sampled_serial = hoist_render_pass_serial;
      }
    }
  }
}

void VulkanTextureCache::RequestTextures(u32 used_texture_mask) {
#if REXGPU_FINE_GRAINED_DRAW_SCOPES
  REX_PROFILE_SCOPE("gpu");
#endif  // REXGPU_FINE_GRAINED_DRAW_SCOPES

  TextureCache::RequestTextures(used_texture_mask);

  if (command_processor_.GetXenosSettings().texture_3d_to_2d.Get()) {
    u32 textures_3d = used_texture_mask;
    u32 index_3d;
    while (rex::bit_scan_forward(textures_3d, &index_3d)) {
      textures_3d &= ~(static_cast<u32>(1) << index_3d);
      const TextureBinding* binding = GetValidTextureBinding(index_3d);
      if (!binding || binding->key.dimension != xenos::DataDimension::k3D) {
        continue;
      }
      VulkanTexture* texture = static_cast<VulkanTexture*>(binding->texture);
      if (texture) {
        texture->GetOrCreate3DAs2DImageView(false, binding->host_swizzle);
      }
      VulkanTexture* texture_signed = static_cast<VulkanTexture*>(binding->texture_signed);
      if (texture_signed) {
        texture_signed->GetOrCreate3DAs2DImageView(true, binding->host_swizzle);
      }
    }
  }

  VkPipelineStageFlags dst_stage_mask;
  VkAccessFlags dst_access_mask;
  VkImageLayout new_layout;
  GetTextureUsageMasks(VulkanTexture::Usage::kGuestShaderSampled, dst_stage_mask, dst_access_mask,
                       new_layout);
  u32 textures_remaining = used_texture_mask;
  u32 index;
  while (rex::bit_scan_forward(textures_remaining, &index)) {
    textures_remaining &= ~(static_cast<u32>(1) << index);
    const TextureBinding* binding = GetValidTextureBinding(index);
    if (!binding) {
      continue;
    }
    VulkanTexture* binding_texture = static_cast<VulkanTexture*>(binding->texture);
    if (binding_texture != nullptr) {
      binding_texture->MarkAsUsed();
      VulkanTexture::Usage old_usage =
          binding_texture->SetUsage(VulkanTexture::Usage::kGuestShaderSampled);
      if (old_usage != VulkanTexture::Usage::kGuestShaderSampled) {
        VkPipelineStageFlags src_stage_mask;
        VkAccessFlags src_access_mask;
        VkImageLayout old_layout;
        GetTextureUsageMasks(old_usage, src_stage_mask, src_access_mask, old_layout);
        command_processor_.PushImageMemoryBarrier(binding_texture->GetImage(),
                                                  gpu::vulkan::objects::BuildSubresourceRange(),
                                                  src_stage_mask, dst_stage_mask, src_access_mask,
                                                  dst_access_mask, old_layout, new_layout);
      }
    }
    VulkanTexture* binding_texture_signed = static_cast<VulkanTexture*>(binding->texture_signed);
    if (binding_texture_signed != nullptr) {
      binding_texture_signed->MarkAsUsed();
      VulkanTexture::Usage old_usage =
          binding_texture_signed->SetUsage(VulkanTexture::Usage::kGuestShaderSampled);
      if (old_usage != VulkanTexture::Usage::kGuestShaderSampled) {
        VkPipelineStageFlags src_stage_mask;
        VkAccessFlags src_access_mask;
        VkImageLayout old_layout;
        GetTextureUsageMasks(old_usage, src_stage_mask, src_access_mask, old_layout);
        command_processor_.PushImageMemoryBarrier(binding_texture_signed->GetImage(),
                                                  gpu::vulkan::objects::BuildSubresourceRange(),
                                                  src_stage_mask, dst_stage_mask, src_access_mask,
                                                  dst_access_mask, old_layout, new_layout);
      }
    }
  }
}

VkImageView VulkanTextureCache::GetActiveBindingOrNullImageView(u32 fetch_constant_index,
                                                                xenos::FetchOpDimension dimension,
                                                                bool is_signed) {
  VkImageView image_view = VK_NULL_HANDLE;
  const TextureBinding* binding = GetValidTextureBinding(fetch_constant_index);
  if (binding && AreDimensionsCompatible(dimension, binding->key.dimension)) {
    bool force_special_view =
        binding->key.dimension == xenos::DataDimension::k3D &&
        (dimension == xenos::FetchOpDimension::k1D || dimension == xenos::FetchOpDimension::k2D);
    if (force_special_view) {
      Texture* texture = nullptr;
      bool use_signed = is_signed && xenos::HasSignedComponent(binding->swizzled_signs);
      if (use_signed && IsSignedVersionSeparateForFormat(binding->key)) {
        texture = binding->texture_signed;
      } else {
        texture = binding->texture;
      }
      if (texture) {
        image_view = static_cast<VulkanTexture*>(texture)->GetOrCreate3DAs2DImageView(
            use_signed, binding->host_swizzle);
      }
    } else {
      const VulkanTextureBinding& vulkan_binding = vulkan_texture_bindings_[fetch_constant_index];
      image_view =
          is_signed ? vulkan_binding.image_view_signed : vulkan_binding.image_view_unsigned;
    }
  }
  if (image_view != VK_NULL_HANDLE) {
    return image_view;
  }
  if (command_processor_.GetVulkanDevice()->GetProperties().nullDescriptor) {
    return VK_NULL_HANDLE;
  }
  switch (dimension) {
    case xenos::FetchOpDimension::k3DOrStacked:
      return null_image_view_3d_;
    case xenos::FetchOpDimension::kCube:
      return null_image_view_cube_;
    default:
      return null_image_view_2d_array_;
  }
}

VulkanTextureCache::SamplerParameters VulkanTextureCache::GetSamplerParameters(
    const VulkanShader::SamplerBinding& binding) const {
  const auto& regs = GetRegisterFile();
  xenos::TextureFetch fetch = regs.GetTextureFetch(binding.fetch_constant);

  SamplerParameters parameters;

  xenos::ClampMode fetch_clamp_x, fetch_clamp_y, fetch_clamp_z;
  xenos::GetClampModesForDimension(fetch, fetch_clamp_x, fetch_clamp_y, fetch_clamp_z);
  parameters.clamp_x = NormalizeClampMode(fetch_clamp_x);
  parameters.clamp_y = NormalizeClampMode(fetch_clamp_y);
  parameters.clamp_z = NormalizeClampMode(fetch_clamp_z);
  if (xenos::ClampModeUsesBorder(parameters.clamp_x) ||
      xenos::ClampModeUsesBorder(parameters.clamp_y) ||
      xenos::ClampModeUsesBorder(parameters.clamp_z)) {
    parameters.border_color = fetch.border_color;
  } else {
    parameters.border_color = xenos::BorderColor::k_ABGR_Black;
  }

  xenos::TextureFilter mag_filter = binding.mag_filter == xenos::TextureFilter::kUseFetchConst
                                        ? fetch.mag_filter
                                        : binding.mag_filter;
  parameters.mag_linear = mag_filter == xenos::TextureFilter::kLinear;
  xenos::TextureFilter min_filter = binding.min_filter == xenos::TextureFilter::kUseFetchConst
                                        ? fetch.min_filter
                                        : binding.min_filter;
  parameters.min_linear = min_filter == xenos::TextureFilter::kLinear;
  xenos::TextureFilter mip_filter = binding.mip_filter == xenos::TextureFilter::kUseFetchConst
                                        ? fetch.mip_filter
                                        : binding.mip_filter;
  parameters.mip_linear = mip_filter == xenos::TextureFilter::kLinear;
  xenos::AnisoFilter aniso_filter = binding.aniso_filter == xenos::AnisoFilter::kUseFetchConst
                                        ? fetch.aniso_filter
                                        : binding.aniso_filter;
  aniso_filter = std::min(aniso_filter, max_anisotropy_);
  if (parameters.mag_linear || parameters.min_linear || parameters.mip_linear ||
      aniso_filter != xenos::AnisoFilter::kDisabled) {
    bool linear_filterable = true;
    TextureKey texture_key;
    u8 texture_swizzled_signs;
    GetTextureKeyFromFetchConstant(fetch, texture_key, &texture_swizzled_signs);
    if (texture_key.is_valid) {
      const HostFormatPair& host_format_pair = GetHostFormatPair(texture_key);
      if ((xenos::HasNonSignedComponent(texture_swizzled_signs) &&
           !host_format_pair.format_unsigned.linear_filterable) ||
          (xenos::HasSignedComponent(texture_swizzled_signs) &&
           !host_format_pair.format_signed.linear_filterable)) {
        linear_filterable = false;
      }
    } else {
      linear_filterable = false;
    }
    if (!linear_filterable) {
      parameters.mag_linear = 0;
      parameters.min_linear = 0;
      parameters.mip_linear = 0;
      aniso_filter = xenos::AnisoFilter::kDisabled;
    }
  }
  bool min_mag_linear = parameters.mag_linear && parameters.min_linear;
  bool mip_filter_bilinear_or_trilinear =
      mip_filter == xenos::TextureFilter::kPoint || mip_filter == xenos::TextureFilter::kLinear;
  parameters.mip_base_map = mip_filter == xenos::TextureFilter::kBaseMap;
  u32 mip_min_level, mip_max_level;
  xenos::GetSubresourcesFromFetchConstant(fetch, nullptr, nullptr, nullptr, nullptr, nullptr,
                                          &mip_min_level, &mip_max_level);
  parameters.mip_min_level = mip_min_level;
  bool has_mips = mip_max_level > mip_min_level;
  i32 anisotropic_override = command_processor_.GetGraphicsDriver().GetAnisotropicOverride();
  if (anisotropic_override > -1 && anisotropic_override < 6 && has_mips &&
      !parameters.mip_base_map && min_mag_linear && mip_filter_bilinear_or_trilinear) {
    aniso_filter = static_cast<xenos::AnisoFilter>(anisotropic_override);
  }
  aniso_filter = std::min(aniso_filter, max_anisotropy_);
  if (aniso_filter != xenos::AnisoFilter::kDisabled) {
    // Anisotropic filtering forces linear min, mag and mip filters.
    parameters.mag_linear = 1;
    parameters.min_linear = 1;
    parameters.mip_linear = 1;
  }
  parameters.aniso_filter = aniso_filter;

  return parameters;
}

VkSampler VulkanTextureCache::UseSampler(SamplerParameters parameters, bool& has_overflown_out) {
  REX_ASSERT(command_processor_.IsSubmissionOpen());
  u64 submission_current = command_processor_.GetCurrentSubmission();

  auto it_existing = samplers_.find(parameters);
  if (it_existing != samplers_.end()) {
    std::pair<const SamplerParameters, Sampler>& sampler = *it_existing;
    REX_ASSERT(sampler.second.last_usage_submission <= submission_current);
    if (sampler.second.last_usage_submission < submission_current) {
      sampler.second.last_usage_submission = submission_current;
      if (sampler.second.used_next) {
        if (sampler.second.used_previous) {
          sampler.second.used_previous->second.used_next = sampler.second.used_next;
        } else {
          sampler_used_first_ = sampler.second.used_next;
        }
        sampler.second.used_next->second.used_previous = sampler.second.used_previous;
        sampler.second.used_previous = sampler_used_last_;
        sampler.second.used_next = nullptr;
        sampler_used_last_->second.used_next = &sampler;
        sampler_used_last_ = &sampler;
      }
    }
    has_overflown_out = false;
    return sampler.second.sampler;
  }

  const gpu::vulkan::VulkanDevice* const vulkan_device = command_processor_.GetVulkanDevice();
  const gpu::vulkan::VulkanDevice::Functions& dfn = vulkan_device->GetFunctions();
  const VkDevice device = vulkan_device->GetDevice();

  if (samplers_.size() >= sampler_max_count_) {
    REX_ASSERT(sampler_used_first_ != nullptr);
    if (!sampler_used_first_) {
      has_overflown_out = false;
      return VK_NULL_HANDLE;
    }
    if (sampler_used_first_->second.last_usage_submission >
        command_processor_.GetCompletedSubmission()) {
      has_overflown_out = true;
      return VK_NULL_HANDLE;
    }
    auto it_reuse = samplers_.find(sampler_used_first_->first);
    if (sampler_used_first_->second.uses_custom_border_color) {
      REX_ASSERT(custom_border_color_sampler_count_ > 0);
      if (custom_border_color_sampler_count_) {
        --custom_border_color_sampler_count_;
      }
    }
    command_processor_.InvalidateTextureDescriptorSetCache();
    dfn.vkDestroySampler(device, sampler_used_first_->second.sampler, nullptr);
    if (sampler_used_first_->second.used_next) {
      sampler_used_first_->second.used_next->second.used_previous =
          sampler_used_first_->second.used_previous;
    } else {
      sampler_used_last_ = sampler_used_first_->second.used_previous;
    }
    sampler_used_first_ = sampler_used_first_->second.used_next;
    REX_ASSERT(it_reuse != samplers_.end());
    if (it_reuse != samplers_.end()) {
      samplers_.erase(it_reuse);
      REX_PROFILE_PLOT("gpu/texture_cache/vulkan/samplers", samplers_.size());
    } else {
      has_overflown_out = false;
      return VK_NULL_HANDLE;
    }
  }

  // Values are normalized and unsupported ones excluded in GetSamplerParameters.
  VkSamplerCreateInfo sampler_create_info = {};
  sampler_create_info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
  if (vulkan_device->GetProperties().nonSeamlessCubeMap &&
      command_processor_.GetVulkanSettings().cube_map_edge_filtering_off.Get()) {
    sampler_create_info.flags |= VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT;
  }
  sampler_create_info.magFilter = parameters.mag_linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
  sampler_create_info.minFilter = parameters.min_linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
  sampler_create_info.mipmapMode =
      parameters.mip_linear ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
  static const VkSamplerAddressMode kAddressModeMap[] = {
      // kRepeat
      VK_SAMPLER_ADDRESS_MODE_REPEAT,
      // kMirroredRepeat
      VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT,
      // kClampToEdge
      VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      // kMirrorClampToEdge
      VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE,
      // kClampToHalfway
      VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      // kMirrorClampToHalfway
      VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE,
      // kClampToBorder
      VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
      // kMirrorClampToBorder
      VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE,
  };
  sampler_create_info.addressModeU = kAddressModeMap[static_cast<u32>(parameters.clamp_x)];
  sampler_create_info.addressModeV = kAddressModeMap[static_cast<u32>(parameters.clamp_y)];
  sampler_create_info.addressModeW = kAddressModeMap[static_cast<u32>(parameters.clamp_z)];
  // LOD biasing is performed in shaders.
  if (parameters.aniso_filter != xenos::AnisoFilter::kDisabled) {
    sampler_create_info.anisotropyEnable = VK_TRUE;
    sampler_create_info.maxAnisotropy =
        static_cast<f32>(UINT32_C(1) << (static_cast<u32>(parameters.aniso_filter) -
                                         std::to_underlying(xenos::AnisoFilter::kMax11)));
  }
  sampler_create_info.minLod = static_cast<f32>(parameters.mip_min_level);
  if (parameters.mip_base_map) {
    REX_ASSERT(!parameters.mip_linear);
    sampler_create_info.maxLod = sampler_create_info.minLod + 0.25f;
  } else {
    sampler_create_info.maxLod = VK_LOD_CLAMP_NONE;
  }
  bool uses_custom_border_color = false;
  VkSamplerCustomBorderColorCreateInfoEXT sampler_custom_border_color_create_info = {};
  const bool custom_border_colors_supported = vulkan_device->GetProperties().customBorderColors;
  const bool custom_border_color_slots_available =
      custom_border_color_sampler_count_ <
      vulkan_device->GetProperties().maxCustomBorderColorSamplers;
  switch (parameters.border_color) {
    case xenos::BorderColor::k_ABGR_White:
      sampler_create_info.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
      break;
    case xenos::BorderColor::k_ACBYCR_Black:
    case xenos::BorderColor::k_ACBCRY_Black:
      if (custom_border_colors_supported && custom_border_color_slots_available) {
        sampler_create_info.borderColor = VK_BORDER_COLOR_FLOAT_CUSTOM_EXT;
        sampler_custom_border_color_create_info.sType =
            VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT;
        sampler_custom_border_color_create_info.pNext = sampler_create_info.pNext;
        sampler_custom_border_color_create_info.customBorderColor.float32[0] =
            parameters.border_color == xenos::BorderColor::k_ACBYCR_Black ? 0.5f : 0.0f;
        sampler_custom_border_color_create_info.customBorderColor.float32[1] =
            parameters.border_color == xenos::BorderColor::k_ACBYCR_Black ? 0.0f : 0.5f;
        sampler_custom_border_color_create_info.customBorderColor.float32[2] = 0.5f;
        sampler_custom_border_color_create_info.customBorderColor.float32[3] = 0.0f;
        sampler_custom_border_color_create_info.format =
            vulkan_device->GetProperties().customBorderColorWithoutFormat
                ? VK_FORMAT_UNDEFINED
                : VK_FORMAT_R32G32B32A32_SFLOAT;
        sampler_create_info.pNext = &sampler_custom_border_color_create_info;
        uses_custom_border_color = true;
      } else {
        static bool custom_border_color_fallback_logged = false;
        if (!custom_border_color_fallback_logged) {
          custom_border_color_fallback_logged = true;
          if (!custom_border_colors_supported) {
            REXGPU_WARN(
                "VulkanTextureCache: VK_EXT_custom_border_color support is unavailable, "
                "falling back to transparent black for YCbCr border color sampling");
          } else {
            REXGPU_WARN(
                "VulkanTextureCache: maxCustomBorderColorSamplers limit ({}) reached, "
                "falling back to transparent black for additional YCbCr border samplers",
                vulkan_device->GetProperties().maxCustomBorderColorSamplers);
          }
        }
        sampler_create_info.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
      }
      break;
    default:
      sampler_create_info.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
      break;
  }
  VkSampler vulkan_sampler;
  if (dfn.vkCreateSampler(device, &sampler_create_info, nullptr, &vulkan_sampler) != VK_SUCCESS) {
    REXGPU_ERROR(
        "VulkanTextureCache: Failed to create the sampler for parameters "
        "0x{:08X}",
        parameters.value);
    has_overflown_out = false;
    return VK_NULL_HANDLE;
  }
  std::pair<const SamplerParameters, Sampler>& new_sampler =
      *(samplers_
            .emplace(std::piecewise_construct, std::forward_as_tuple(parameters),
                     std::forward_as_tuple())
            .first);
  REX_PROFILE_PLOT("gpu/texture_cache/vulkan/samplers", samplers_.size());
  new_sampler.second.sampler = vulkan_sampler;
  new_sampler.second.uses_custom_border_color = uses_custom_border_color;
  new_sampler.second.last_usage_submission = submission_current;
  new_sampler.second.used_previous = sampler_used_last_;
  new_sampler.second.used_next = nullptr;
  if (uses_custom_border_color) {
    ++custom_border_color_sampler_count_;
  }
  if (sampler_used_last_) {
    sampler_used_last_->second.used_next = &new_sampler;
  } else {
    sampler_used_first_ = &new_sampler;
  }
  sampler_used_last_ = &new_sampler;
  return vulkan_sampler;
}

u64 VulkanTextureCache::GetSubmissionToAwaitOnSamplerOverflow(u32 overflowed_sampler_count) const {
  if (!overflowed_sampler_count) {
    return 0;
  }
  std::pair<const SamplerParameters, Sampler>* sampler_used = sampler_used_first_;
  if (!sampler_used_first_) {
    return 0;
  }
  for (u32 samplers_remaining = overflowed_sampler_count - 1; samplers_remaining;
       --samplers_remaining) {
    std::pair<const SamplerParameters, Sampler>* sampler_used_next = sampler_used->second.used_next;
    if (!sampler_used_next) {
      break;
    }
    sampler_used = sampler_used_next;
  }
  return sampler_used->second.last_usage_submission;
}

VkImageView VulkanTextureCache::RequestSwapTexture(u32& width_scaled_out, u32& height_scaled_out,
                                                   xenos::TextureFormat& format_out,
                                                   u32* width_unscaled_out,
                                                   u32* height_unscaled_out,
                                                   bool* swap_source_needs_rb_swap_out) {
  const auto& regs = GetRegisterFile();
  xenos::TextureFetch fetch = regs.GetTextureFetch(0);
  TextureKey key;
  GetTextureKeyFromFetchConstant(fetch, key, nullptr);
  if (!key.is_valid || key.base_page == 0 || key.dimension != xenos::DataDimension::k2DOrStacked) {
    return nullptr;
  }
  VulkanTexture* texture = static_cast<VulkanTexture*>(FindOrCreateTexture(key));
  if (!texture) {
    return VK_NULL_HANDLE;
  }
  u32 host_swizzle = GuestToHostSwizzle(fetch.swizzle, GetHostFormatSwizzle(key));
  if (swap_source_needs_rb_swap_out) {
    auto swizzle_component = [](u32 swizzle, u32 component_index) -> xenos::TextureSwizzle {
      return static_cast<xenos::TextureSwizzle>((swizzle >> (3 * component_index)) & 0b111);
    };
    *swap_source_needs_rb_swap_out =
        swizzle_component(host_swizzle, 0) == xenos::REXGPU_SWIZZLE_B &&
        swizzle_component(host_swizzle, 1) == xenos::REXGPU_SWIZZLE_G &&
        swizzle_component(host_swizzle, 2) == xenos::REXGPU_SWIZZLE_R;
  }
  VkImageView texture_view = texture->GetView(false, host_swizzle, false);
  if (texture_view == VK_NULL_HANDLE) {
    return VK_NULL_HANDLE;
  }
  if (!LoadTextureData(*texture)) {
    return VK_NULL_HANDLE;
  }
  texture->MarkAsUsed();
  VulkanTexture::Usage old_usage = texture->SetUsage(VulkanTexture::Usage::kSwapSampled);
  if (old_usage != VulkanTexture::Usage::kSwapSampled) {
    VkPipelineStageFlags src_stage_mask, dst_stage_mask;
    VkAccessFlags src_access_mask, dst_access_mask;
    VkImageLayout old_layout, new_layout;
    GetTextureUsageMasks(old_usage, src_stage_mask, src_access_mask, old_layout);
    GetTextureUsageMasks(VulkanTexture::Usage::kSwapSampled, dst_stage_mask, dst_access_mask,
                         new_layout);
    command_processor_.PushImageMemoryBarrier(
        texture->GetImage(), gpu::vulkan::objects::BuildSubresourceRange(), src_stage_mask,
        dst_stage_mask, src_access_mask, dst_access_mask, old_layout, new_layout);
  }
  // Only the texture key decides whether it is scaled.
  key = texture->GetKey();
  if (width_unscaled_out) {
    *width_unscaled_out = key.GetWidth();
  }
  if (height_unscaled_out) {
    *height_unscaled_out = key.GetHeight();
  }
  width_scaled_out = key.GetWidth() * (key.scaled_resolve ? GetDrawResolutionScaleX() : 1);
  height_scaled_out = key.GetHeight() * (key.scaled_resolve ? GetDrawResolutionScaleY() : 1);
  format_out = key.format;
  return texture_view;
}

bool VulkanTextureCache::IsSignedVersionSeparateForFormat(TextureKey key) const {
  const HostFormatPair& host_format_pair = GetHostFormatPair(key);
  if (host_format_pair.format_unsigned.format == VK_FORMAT_UNDEFINED ||
      host_format_pair.format_signed.format == VK_FORMAT_UNDEFINED) {
    return false;
  }
  return !host_format_pair.unsigned_signed_compatible;
}

bool VulkanTextureCache::IsScaledResolveSupportedForFormat(TextureKey key) const {
  if (!IsDrawResolutionScaled()) {
    return false;
  }
  const HostFormatPair& host_format_pair = GetHostFormatPair(key);
  bool host_format_is_signed;
  if (IsSignedVersionSeparateForFormat(key)) {
    host_format_is_signed = static_cast<bool>(key.signed_separate);
  } else {
    host_format_is_signed = host_format_pair.format_unsigned.load_shader == kLoadShaderIndexUnknown;
  }
  LoadShaderIndex load_shader =
      (host_format_is_signed ? host_format_pair.format_signed : host_format_pair.format_unsigned)
          .load_shader;
  return load_shader != kLoadShaderIndexUnknown &&
         load_pipelines_scaled_[load_shader] != VK_NULL_HANDLE;
}

u32 VulkanTextureCache::GetHostFormatSwizzle(TextureKey key) const {
  return GetHostFormatPair(key).swizzle;
}

u32 VulkanTextureCache::GetMaxHostTextureWidthHeight(xenos::DataDimension dimension) const {
  const gpu::vulkan::VulkanDevice::Properties& device_properties =
      command_processor_.GetVulkanDevice()->GetProperties();
  switch (dimension) {
    case xenos::DataDimension::k1D:
    case xenos::DataDimension::k2DOrStacked:
      // 1D and 2D are emulated as 2D arrays.
      return device_properties.maxImageDimension2D;
    case xenos::DataDimension::k3D:
      return device_properties.maxImageDimension3D;
    case xenos::DataDimension::kCube:
      return device_properties.maxImageDimensionCube;
    default:
      REX_UNHANDLED_CASE(dimension);
      return 0;
  }
}

u32 VulkanTextureCache::GetMaxHostTextureDepthOrArraySize(xenos::DataDimension dimension) const {
  const gpu::vulkan::VulkanDevice::Properties& device_properties =
      command_processor_.GetVulkanDevice()->GetProperties();
  switch (dimension) {
    case xenos::DataDimension::k1D:
    case xenos::DataDimension::k2DOrStacked:
      // 1D and 2D are emulated as 2D arrays.
      return device_properties.maxImageArrayLayers;
    case xenos::DataDimension::k3D:
      return device_properties.maxImageDimension3D;
    case xenos::DataDimension::kCube:
      // imageCubeArray is not requested and the Xenos has no cube map arrays.
      return 6;
    default:
      REX_UNHANDLED_CASE(dimension);
      return 0;
  }
}

std::unique_ptr<TextureCache::Texture> VulkanTextureCache::CreateTexture(TextureKey key) {
  VkFormat formats[3] = {VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED};
  u32 format_count = 0;
  const HostFormatPair& host_format = GetHostFormatPair(key);
  if (host_format.format_signed.format == VK_FORMAT_UNDEFINED) {
    formats[0] = host_format.format_unsigned.format;
  } else if (host_format.format_unsigned.format == VK_FORMAT_UNDEFINED) {
    formats[0] = host_format.format_signed.format;
  } else {
    if (IsSignedVersionSeparateForFormat(key)) {
      formats[0] = key.signed_separate ? host_format.format_signed.format
                                       : host_format.format_unsigned.format;
    } else {
      formats[0] = host_format.format_unsigned.format;
      if (host_format.format_signed.format != host_format.format_unsigned.format) {
        REX_ASSERT(host_format.unsigned_signed_compatible != 0);
        formats[1] = host_format.format_signed.format;
      }
    }
  }
  if (formats[0] == VK_FORMAT_UNDEFINED) {
    unsupported_format_features_used_[static_cast<u32>(key.format)] |= kUnsupportedResourceBit;
    return nullptr;
  }
  format_count = (formats[1] != VK_FORMAT_UNDEFINED) ? 2 : 1;

  const VkFormat direct_storage_format = GetDirectStorageFormat(key);
  if (direct_storage_format != VK_FORMAT_UNDEFINED) {
    bool already_listed = false;
    for (u32 i = 0; i < format_count; ++i) {
      if (formats[i] == direct_storage_format) {
        already_listed = true;
        break;
      }
    }
    if (!already_listed) {
      formats[format_count++] = direct_storage_format;
    }
  }

  const gpu::vulkan::VulkanDevice* const vulkan_device = command_processor_.GetVulkanDevice();

  bool is_3d = key.dimension == xenos::DataDimension::k3D;
  u32 depth_or_array_size = key.GetDepthOrArraySize();

  VkImageCreateInfo image_create_info;
  VkImageCreateInfo* image_create_info_last = &image_create_info;
  image_create_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
  image_create_info.pNext = nullptr;
  image_create_info.flags = 0;
  if (format_count > 1) {
    image_create_info.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
  }
  if (key.dimension == xenos::DataDimension::kCube) {
    image_create_info.flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
  }
  image_create_info.imageType = is_3d ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
  image_create_info.format = formats[0];
  image_create_info.extent.width = key.GetWidth();
  image_create_info.extent.height = key.GetHeight();
  if (key.scaled_resolve) {
    image_create_info.extent.width *= GetDrawResolutionScaleX();
    image_create_info.extent.height *= GetDrawResolutionScaleY();
  }
  image_create_info.extent.depth = is_3d ? depth_or_array_size : 1;
  image_create_info.mipLevels = key.mip_max_level + 1;
  image_create_info.arrayLayers = is_3d ? 1 : depth_or_array_size;
  image_create_info.samples = VK_SAMPLE_COUNT_1_BIT;
  image_create_info.tiling = VK_IMAGE_TILING_OPTIMAL;
  image_create_info.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
  if (direct_storage_format != VK_FORMAT_UNDEFINED) {
    image_create_info.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
  }
  image_create_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  image_create_info.queueFamilyIndexCount = 0;
  image_create_info.pQueueFamilyIndices = nullptr;
  image_create_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  VkImageFormatListCreateInfo image_format_list_create_info;
  if (format_count > 1 && vulkan_device->GetExtensions().ext_1_2_KHR_image_format_list) {
    image_create_info_last->pNext = &image_format_list_create_info;
    image_create_info_last = reinterpret_cast<VkImageCreateInfo*>(&image_format_list_create_info);
    image_format_list_create_info.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO;
    image_format_list_create_info.pNext = nullptr;
    image_format_list_create_info.viewFormatCount = format_count;
    image_format_list_create_info.pViewFormats = formats;
  }

  VmaAllocationCreateInfo allocation_create_info = {};
  allocation_create_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;

  VkImage image;
  VmaAllocation allocation;
  if (vmaCreateImage(vma_allocator_, &image_create_info, &allocation_create_info, &image,
                     &allocation, nullptr)) {
    return nullptr;
  }

  return std::make_unique<VulkanTexture>(*this, key, image, allocation, true,
                                         direct_storage_format);
}

bool VulkanTextureCache::CommitScaledResolveMemory(u32 start_unscaled, u32 length_unscaled,
                                                   u32 length_scaled_alignment_log2) {
  u64 start_scaled, length_scaled;
  if (!GetScaledResolveRange(start_unscaled, length_unscaled, length_scaled_alignment_log2,
                             start_scaled, length_scaled)) {
    return false;
  }
  return AllocateScaledResolveBuffer(start_scaled, length_scaled);
}

bool VulkanTextureCache::LoadHostTextureDataFromResidentMemory(Texture& texture, bool load_base,
                                                               bool load_mips) {
  VulkanTexture& vulkan_texture = static_cast<VulkanTexture&>(texture);
  TextureKey texture_key = vulkan_texture.GetKey();

  const HostFormatPair& host_format_pair = GetHostFormatPair(texture_key);
  bool host_format_is_signed;
  if (IsSignedVersionSeparateForFormat(texture_key)) {
    host_format_is_signed = static_cast<bool>(texture_key.signed_separate);
  } else {
    host_format_is_signed = host_format_pair.format_unsigned.load_shader == kLoadShaderIndexUnknown;
  }
  const HostFormat& host_format =
      host_format_is_signed ? host_format_pair.format_signed : host_format_pair.format_unsigned;
  LoadShaderIndex load_shader = host_format.load_shader;
  if (load_shader == kLoadShaderIndexUnknown) {
    return false;
  }
  VkPipeline pipeline = texture_key.scaled_resolve ? load_pipelines_scaled_[load_shader]
                                                   : load_pipelines_[load_shader];
  if (pipeline == VK_NULL_HANDLE) {
    return false;
  }
  const LoadShaderInfo& load_shader_info = GetLoadShaderInfo(load_shader);
  LoadShaderIndex load_shader_float_convert = kLoadShaderIndexUnknown;
  if (host_format.format == VK_FORMAT_R16G16B16A16_SFLOAT) {
    switch (load_shader) {
      case kLoadShaderIndexR10G11B11ToRGBA16:
      case kLoadShaderIndexR11G11B10ToRGBA16:
        load_shader_float_convert = kLoadShaderIndexRGBA16UNormToFloat;
        break;
      case kLoadShaderIndexR10G11B11ToRGBA16SNorm:
      case kLoadShaderIndexR11G11B10ToRGBA16SNorm:
        load_shader_float_convert = kLoadShaderIndexRGBA16SNormToFloat;
        break;
      default:
        break;
    }
  }
  const LoadShaderInfo* load_shader_info_float_convert = nullptr;
  VkPipeline pipeline_float_convert = VK_NULL_HANDLE;
  if (load_shader_float_convert != kLoadShaderIndexUnknown) {
    pipeline_float_convert = texture_key.scaled_resolve
                                 ? load_pipelines_scaled_[load_shader_float_convert]
                                 : load_pipelines_[load_shader_float_convert];
    if (pipeline_float_convert == VK_NULL_HANDLE) {
      return false;
    }
    load_shader_info_float_convert = &GetLoadShaderInfo(load_shader_float_convert);
  }

  const xenos::GuestTextureLayout& guest_layout = vulkan_texture.GetGuestLayout();
  xenos::DataDimension dimension = texture_key.dimension;
  bool is_3d = dimension == xenos::DataDimension::k3D;
  bool is_3d_tiling = is_3d || vulkan_texture.IsForceLoad3DTiling();
  u32 width = texture_key.GetWidth();
  u32 height = texture_key.GetHeight();
  u32 depth_or_array_size = texture_key.GetDepthOrArraySize();
  u32 depth = is_3d ? depth_or_array_size : 1;
  u32 array_size = is_3d ? 1 : depth_or_array_size;
  xenos::TextureFormat guest_format = texture_key.format;
  const xenos::FormatInfo* guest_format_info = xenos::FormatInfo::Get(guest_format);
  u32 block_width = guest_format_info->block_width;
  u32 block_height = guest_format_info->block_height;
  u32 bytes_per_block = guest_format_info->GetBytesPerBlock();
  u32 level_first = load_base ? 0 : 1;
  u32 level_last = load_mips ? texture_key.mip_max_level : 0;
  REX_ASSERT(level_first <= level_last);
  u32 level_packed = guest_layout.packed_level;
  u32 level_stored_first = std::min(level_first, level_packed);
  u32 level_stored_last = std::min(level_last, level_packed);
  u32 texture_resolution_scale_x = texture_key.scaled_resolve ? GetDrawResolutionScaleX() : 1;
  u32 texture_resolution_scale_y = texture_key.scaled_resolve ? GetDrawResolutionScaleY() : 1;

  // Iteration 0 is the base packed tail and 1 the mips packed tail when level 0 is packed.
  u32 loop_level_first, loop_level_last;
  if (level_packed == 0) {
    loop_level_first = static_cast<u32>(level_first != 0);
    loop_level_last = static_cast<u32>(level_last != 0);
  } else {
    loop_level_first = level_stored_first;
    loop_level_last = level_stored_last;
  }

  const bool use_subresource_mask = vulkan_texture.UsesSubresourceWatches() && array_size <= 64;
  const auto& active_dirty_masks = vulkan_texture.GetActiveLoadDirtyLayersMask();
  const u64 all_layers_mask =
      array_size >= 64 ? UINT64_MAX : ((UINT64_C(1) << array_size) - 1);
  std::array<u64, Texture::kMaxSubresourceLoopLevels> loop_level_layer_masks{};

  u32 host_block_width = host_format.block_compressed ? block_width : 1;
  u32 host_block_height = host_format.block_compressed ? block_height : 1;
  u32 host_x_blocks_per_thread = UINT32_C(1) << load_shader_info.guest_x_blocks_per_thread_log2;
  if (!host_format.block_compressed) {
    host_x_blocks_per_thread *= block_width;
  }
  VkDeviceSize host_buffer_size = 0;
  struct HostLayout {
    VkDeviceSize offset_bytes;
    VkDeviceSize layer_size_bytes;
    u32 x_pitch_blocks;
    u32 y_pitch_blocks;
  };
  HostLayout host_layout_base;
  // Holds mips 1 to min(level_last, level_packed), or only mip 0 when level_packed is 0.
  HostLayout host_layout_mips[xenos::kTextureMaxMips];
  for (u32 loop_level = loop_level_first; loop_level <= loop_level_last; ++loop_level) {
    u64 layer_mask =
        use_subresource_mask ? (active_dirty_masks[loop_level] & all_layers_mask) : all_layers_mask;
    loop_level_layer_masks[loop_level] = layer_mask;
    if (!layer_mask) {
      continue;
    }
    u32 dirty_layer_count = rex::BitCount(layer_mask);
    bool is_base = loop_level == 0;
    u32 level = (level_packed == 0) ? 0 : loop_level;
    HostLayout& level_host_layout = is_base ? host_layout_base : host_layout_mips[level];
    level_host_layout.offset_bytes = host_buffer_size;
    u32 level_guest_x_extent_texels_unscaled;
    u32 level_guest_y_extent_texels_unscaled;
    u32 level_guest_z_extent_texels;
    if (level == level_packed) {
      // The whole packed tail loads to copy regions out of it.
      const xenos::GuestTextureLayout::Level& guest_layout_packed =
          is_base ? guest_layout.base : guest_layout.mips[level];
      level_guest_x_extent_texels_unscaled = guest_layout_packed.x_extent_blocks * block_width;
      level_guest_y_extent_texels_unscaled = guest_layout_packed.y_extent_blocks * block_height;
      level_guest_z_extent_texels = guest_layout_packed.z_extent;
    } else {
      level_guest_x_extent_texels_unscaled = std::max(width >> level, UINT32_C(1));
      level_guest_y_extent_texels_unscaled = std::max(height >> level, UINT32_C(1));
      level_guest_z_extent_texels = std::max(depth >> level, UINT32_C(1));
    }
    level_host_layout.x_pitch_blocks =
        rex::RoundUpNonZero((level_guest_x_extent_texels_unscaled * texture_resolution_scale_x +
                             (host_block_width - 1)) /
                                host_block_width,
                            host_x_blocks_per_thread);
    level_host_layout.y_pitch_blocks =
        (level_guest_y_extent_texels_unscaled * texture_resolution_scale_y +
         (host_block_height - 1)) /
        host_block_height;
    level_host_layout.layer_size_bytes =
        static_cast<VkDeviceSize>(load_shader_info.bytes_per_host_block) *
        level_host_layout.x_pitch_blocks * level_host_layout.y_pitch_blocks *
        level_guest_z_extent_texels;
    host_buffer_size += level_host_layout.layer_size_bytes * dirty_layer_count;
  }
  if (!host_buffer_size) {
    return true;
  }
  if (!is_3d && !is_3d_tiling && !texture_key.scaled_resolve && array_size <= 64 &&
      load_shader_float_convert == kLoadShaderIndexUnknown &&
      vulkan_texture.GetDirectStorageFormat() != VK_FORMAT_UNDEFINED &&
      TryDirectLoadHostTextureData(vulkan_texture, load_shader, level_first, level_last,
                                   level_packed, loop_level_layer_masks, array_size)) {
    return true;
  }
  VulkanCommandProcessor::ScratchBufferAcquisition scratch_buffer_acquisition(
      command_processor_.AcquireScratchGPUBuffer(
          host_buffer_size, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT));
  VkBuffer scratch_buffer = scratch_buffer_acquisition.GetBuffer();
  if (scratch_buffer == VK_NULL_HANDLE) {
    return false;
  }

  const gpu::vulkan::VulkanDevice* const vulkan_device = command_processor_.GetVulkanDevice();
  const gpu::vulkan::VulkanDevice::Functions& dfn = vulkan_device->GetFunctions();
  const VkDevice device = vulkan_device->GetDevice();
  VulkanSharedMemory& vulkan_shared_memory = static_cast<VulkanSharedMemory&>(GetSharedMemory());
  std::array<VkWriteDescriptorSet, 3> write_descriptor_sets;
  u32 write_descriptor_set_count = 0;
  VkDescriptorSet descriptor_set_dest = command_processor_.AllocateSingleTransientDescriptor(
      VulkanCommandProcessor::SingleTransientDescriptorLayout ::kStorageBufferCompute);
  if (!descriptor_set_dest) {
    return false;
  }
  VkDescriptorBufferInfo write_descriptor_set_dest_buffer_info;
  {
    write_descriptor_set_dest_buffer_info.buffer = scratch_buffer;
    write_descriptor_set_dest_buffer_info.offset = 0;
    write_descriptor_set_dest_buffer_info.range = host_buffer_size;
    VkWriteDescriptorSet& write_descriptor_set_dest =
        write_descriptor_sets[write_descriptor_set_count++];
    write_descriptor_set_dest.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write_descriptor_set_dest.pNext = nullptr;
    write_descriptor_set_dest.dstSet = descriptor_set_dest;
    write_descriptor_set_dest.dstBinding = 0;
    write_descriptor_set_dest.dstArrayElement = 0;
    write_descriptor_set_dest.descriptorCount = 1;
    write_descriptor_set_dest.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write_descriptor_set_dest.pImageInfo = nullptr;
    write_descriptor_set_dest.pBufferInfo = &write_descriptor_set_dest_buffer_info;
    write_descriptor_set_dest.pTexelBufferView = nullptr;
  }
  // Aligned because a partially provided vector reads as zero and breaks small linear textures.
  u32 source_length_alignment = UINT32_C(1) << load_shader_info.source_bpe_log2;
  VkDescriptorSet descriptor_set_source_base = VK_NULL_HANDLE;
  VkDescriptorSet descriptor_set_source_mips = VK_NULL_HANDLE;
  VkDescriptorBufferInfo write_descriptor_set_source_base_buffer_info;
  VkDescriptorBufferInfo write_descriptor_set_source_mips_buffer_info;
  if (level_first == 0) {
    descriptor_set_source_base = command_processor_.AllocateSingleTransientDescriptor(
        VulkanCommandProcessor::SingleTransientDescriptorLayout ::kStorageBufferCompute);
    if (!descriptor_set_source_base) {
      return false;
    }
    u32 source_base_start_unscaled = texture_key.base_page << 12;
    u64 source_base_start;
    u64 source_base_range;
    if (texture_key.scaled_resolve) {
      if (!GetScaledResolveRange(source_base_start_unscaled, vulkan_texture.GetGuestBaseSize(),
                                 load_shader_info.source_bpe_log2, source_base_start,
                                 source_base_range)) {
        return false;
      }
      write_descriptor_set_source_base_buffer_info.buffer = scaled_resolve_buffer_;
    } else {
      source_base_start = source_base_start_unscaled;
      source_base_range = rex::RoundUpPow2(static_cast<u64>(vulkan_texture.GetGuestBaseSize()),
                                           static_cast<u64>(source_length_alignment));
      if (source_base_range > static_cast<u64>(SharedMemory::kBufferSize) - source_base_start) {
        return false;
      }
      write_descriptor_set_source_base_buffer_info.buffer = vulkan_shared_memory.GetBuffer();
    }
    write_descriptor_set_source_base_buffer_info.offset = source_base_start;
    write_descriptor_set_source_base_buffer_info.range = source_base_range;
    VkWriteDescriptorSet& write_descriptor_set_source_base =
        write_descriptor_sets[write_descriptor_set_count++];
    write_descriptor_set_source_base.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write_descriptor_set_source_base.pNext = nullptr;
    write_descriptor_set_source_base.dstSet = descriptor_set_source_base;
    write_descriptor_set_source_base.dstBinding = 0;
    write_descriptor_set_source_base.dstArrayElement = 0;
    write_descriptor_set_source_base.descriptorCount = 1;
    write_descriptor_set_source_base.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write_descriptor_set_source_base.pImageInfo = nullptr;
    write_descriptor_set_source_base.pBufferInfo = &write_descriptor_set_source_base_buffer_info;
    write_descriptor_set_source_base.pTexelBufferView = nullptr;
  }
  if (level_last != 0) {
    descriptor_set_source_mips = command_processor_.AllocateSingleTransientDescriptor(
        VulkanCommandProcessor::SingleTransientDescriptorLayout ::kStorageBufferCompute);
    if (!descriptor_set_source_mips) {
      return false;
    }
    u32 source_mips_start_unscaled = texture_key.mip_page << 12;
    u64 source_mips_start;
    u64 source_mips_range;
    if (texture_key.scaled_resolve) {
      if (!GetScaledResolveRange(source_mips_start_unscaled, vulkan_texture.GetGuestMipsSize(),
                                 load_shader_info.source_bpe_log2, source_mips_start,
                                 source_mips_range)) {
        return false;
      }
      write_descriptor_set_source_mips_buffer_info.buffer = scaled_resolve_buffer_;
    } else {
      source_mips_start = source_mips_start_unscaled;
      source_mips_range = rex::RoundUpPow2(static_cast<u64>(vulkan_texture.GetGuestMipsSize()),
                                           static_cast<u64>(source_length_alignment));
      if (source_mips_range > static_cast<u64>(SharedMemory::kBufferSize) - source_mips_start) {
        return false;
      }
      write_descriptor_set_source_mips_buffer_info.buffer = vulkan_shared_memory.GetBuffer();
    }
    write_descriptor_set_source_mips_buffer_info.offset = source_mips_start;
    write_descriptor_set_source_mips_buffer_info.range = source_mips_range;
    VkWriteDescriptorSet& write_descriptor_set_source_mips =
        write_descriptor_sets[write_descriptor_set_count++];
    write_descriptor_set_source_mips.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write_descriptor_set_source_mips.pNext = nullptr;
    write_descriptor_set_source_mips.dstSet = descriptor_set_source_mips;
    write_descriptor_set_source_mips.dstBinding = 0;
    write_descriptor_set_source_mips.dstArrayElement = 0;
    write_descriptor_set_source_mips.descriptorCount = 1;
    write_descriptor_set_source_mips.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write_descriptor_set_source_mips.pImageInfo = nullptr;
    write_descriptor_set_source_mips.pBufferInfo = &write_descriptor_set_source_mips_buffer_info;
    write_descriptor_set_source_mips.pTexelBufferView = nullptr;
  }
  if (write_descriptor_set_count) {
    dfn.vkUpdateDescriptorSets(device, write_descriptor_set_count, write_descriptor_sets.data(), 0,
                               nullptr);
  }
  if (texture_key.scaled_resolve) {
    UseScaledResolveBufferForRead();
  } else {
    vulkan_shared_memory.Use(VulkanSharedMemory::Usage::kRead);
  }

  DeferredCommandBuffer& command_buffer = command_processor_.GetDeferredCommandBuffer();

  command_processor_.BindExternalComputePipeline(pipeline);

  command_buffer.CmdVkBindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE, load_pipeline_layout_,
                                         kLoadDescriptorSetIndexDestination, 1,
                                         &descriptor_set_dest, 0, nullptr);

  VkDescriptorSet descriptor_set_source_current = VK_NULL_HANDLE;

  LoadConstants load_constants;
  // 3 bits for each.
  REX_ASSERT(texture_resolution_scale_x <= 7);
  REX_ASSERT(texture_resolution_scale_y <= 7);
  load_constants.is_tiled_3d_endian_scale =
      static_cast<u32>(texture_key.tiled) | (static_cast<u32>(is_3d_tiling) << 1) |
      (static_cast<u32>(texture_key.endianness) << 2) | (texture_resolution_scale_x << 4) |
      (texture_resolution_scale_y << 7);

  u32 total_slice_dispatches = 0;
  u32 guest_x_blocks_per_group_log2 = load_shader_info.GetGuestXBlocksPerGroupLog2();
  for (u32 loop_level = loop_level_first; loop_level <= loop_level_last; ++loop_level) {
    u64 layer_mask = loop_level_layer_masks[loop_level];
    if (!layer_mask) {
      continue;
    }
    bool is_base = loop_level == 0;
    u32 level = (level_packed == 0) ? 0 : loop_level;

    VkDescriptorSet descriptor_set_source =
        is_base ? descriptor_set_source_base : descriptor_set_source_mips;
    if (descriptor_set_source_current != descriptor_set_source) {
      descriptor_set_source_current = descriptor_set_source;
      command_buffer.CmdVkBindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE, load_pipeline_layout_,
                                             kLoadDescriptorSetIndexSource, 1,
                                             &descriptor_set_source, 0, nullptr);
    }

    u32 level_guest_base_offset = 0;
    if (!is_base) {
      level_guest_base_offset = guest_layout.mip_offsets_bytes[level] *
                                (texture_resolution_scale_x * texture_resolution_scale_y);
    }
    const xenos::GuestTextureLayout::Level& level_guest_layout =
        is_base ? guest_layout.base : guest_layout.mips[level];
    u32 level_guest_pitch = level_guest_layout.row_pitch_bytes;
    if (texture_key.tiled) {
      // Shaders expect pitch in blocks for tiled textures.
      level_guest_pitch /= bytes_per_block;
      REX_ASSERT((level_guest_pitch & (xenos::kTextureTileWidthHeight - 1)) == 0);
    }
    load_constants.guest_pitch_aligned = level_guest_pitch;
    load_constants.guest_z_stride_block_rows_aligned = level_guest_layout.z_layer_stride_block_rows;
    REX_ASSERT(!is_3d_tiling || !(load_constants.guest_z_stride_block_rows_aligned &
                                  (xenos::kTextureTileWidthHeight - 1)));

    u32 level_width, level_height, level_depth;
    if (level == level_packed) {
      // The packed mip tail holds other levels at other offsets, so the extents load.
      level_width = level_guest_layout.x_extent_blocks * block_width;
      level_height = level_guest_layout.y_extent_blocks * block_height;
      level_depth = level_guest_layout.z_extent;
    } else {
      level_width = std::max(width >> level, UINT32_C(1));
      level_height = std::max(height >> level, UINT32_C(1));
      level_depth = std::max(depth >> level, UINT32_C(1));
    }
    load_constants.size_blocks[0] =
        (level_width + (block_width - 1)) / block_width * texture_resolution_scale_x;
    load_constants.size_blocks[1] =
        (level_height + (block_height - 1)) / block_height * texture_resolution_scale_y;
    load_constants.size_blocks[2] = level_depth;
    load_constants.height_texels = level_height;

    u32 group_count_x =
        (load_constants.size_blocks[0] + ((UINT32_C(1) << guest_x_blocks_per_group_log2) - 1)) >>
        guest_x_blocks_per_group_log2;
    u32 group_count_y =
        (load_constants.size_blocks[1] + ((UINT32_C(1) << kLoadGuestYBlocksPerGroupLog2) - 1)) >>
        kLoadGuestYBlocksPerGroupLog2;

    const HostLayout& level_host_layout = is_base ? host_layout_base : host_layout_mips[level];
    load_constants.host_offset = static_cast<u32>(level_host_layout.offset_bytes);
    load_constants.host_pitch =
        load_shader_info.bytes_per_host_block * level_host_layout.x_pitch_blocks;

    u32 level_array_layer_stride_bytes_scaled =
        level_guest_layout.array_layer_stride_bytes *
        (texture_resolution_scale_x * texture_resolution_scale_y);
    u64 layers_remaining = layer_mask;
    u32 layer = 0;
    bool first_dirty_layer = true;
    while (rex::bit_scan_forward(layers_remaining, &layer)) {
      layers_remaining &= ~(UINT64_C(1) << layer);
      load_constants.guest_offset =
          level_guest_base_offset + layer * level_array_layer_stride_bytes_scaled;
      if (first_dirty_layer) {
        first_dirty_layer = false;
        command_buffer.CmdVkPushConstants(load_pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                          sizeof(load_constants), &load_constants);
      } else {
        command_buffer.CmdVkPushConstants(load_pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                                          offsetof(LoadConstants, guest_offset),
                                          sizeof(load_constants.guest_offset),
                                          &load_constants.guest_offset);
        command_buffer.CmdVkPushConstants(load_pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                                          offsetof(LoadConstants, host_offset),
                                          sizeof(load_constants.host_offset),
                                          &load_constants.host_offset);
      }
      command_processor_.SubmitBarriers(true);
      if (!MwSkip('t')) command_buffer.CmdVkDispatch(group_count_x, group_count_y, load_constants.size_blocks[2]);
      ++total_slice_dispatches;
      load_constants.host_offset += static_cast<u32>(level_host_layout.layer_size_bytes);
    }
  }

  if (pipeline_float_convert != VK_NULL_HANDLE) {
    REX_ASSERT(load_shader_info_float_convert != nullptr);
    static std::array<u8, 64> float_fallback_log_mask = {};
    u8 float_fallback_log_bit =
        host_format_is_signed ? static_cast<u8>(1 << 1) : static_cast<u8>(1 << 0);
    u8& float_fallback_log_state = float_fallback_log_mask[static_cast<u32>(texture_key.format)];
    if ((float_fallback_log_state & float_fallback_log_bit) == 0) {
      float_fallback_log_state |= float_fallback_log_bit;
      REXGPU_INFO("VulkanTextureCache: Using 2 pass float fallback for format {} ({})",
                  xenos::FormatInfo::Get(texture_key.format)->name,
                  host_format_is_signed ? "signed" : "unsigned");
    }
    // The normalized data must be visible and stay writable for the in place float16 pass.
    command_processor_.PushBufferMemoryBarrier(
        scratch_buffer, 0, VK_WHOLE_SIZE,
        scratch_buffer_acquisition.SetStageMask(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT),
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        scratch_buffer_acquisition.SetAccessMask(VK_ACCESS_SHADER_READ_BIT |
                                                 VK_ACCESS_SHADER_WRITE_BIT),
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

    command_processor_.BindExternalComputePipeline(pipeline_float_convert);
    command_buffer.CmdVkBindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE, load_pipeline_layout_,
                                           kLoadDescriptorSetIndexDestination, 1,
                                           &descriptor_set_dest, 0, nullptr);
    command_buffer.CmdVkBindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE, load_pipeline_layout_,
                                           kLoadDescriptorSetIndexSource, 1, &descriptor_set_dest,
                                           0, nullptr);

    LoadConstants load_constants_float_convert;
    // Linear source and destination in the same scratch buffer, 1x1 scaling.
    load_constants_float_convert.is_tiled_3d_endian_scale =
        (static_cast<u32>(is_3d) << 1) | (UINT32_C(1) << 4) | (UINT32_C(1) << 7);
    u32 guest_x_blocks_per_group_log2_float_convert =
        load_shader_info_float_convert->GetGuestXBlocksPerGroupLog2();

    for (u32 loop_level = loop_level_first; loop_level <= loop_level_last; ++loop_level) {
      u64 layer_mask = loop_level_layer_masks[loop_level];
      if (!layer_mask) {
        continue;
      }
      u32 dirty_layer_count = rex::BitCount(layer_mask);
      bool is_base = loop_level == 0;
      u32 level = (level_packed == 0) ? 0 : loop_level;

      const xenos::GuestTextureLayout::Level& level_guest_layout =
          is_base ? guest_layout.base : guest_layout.mips[level];
      u32 level_width, level_height, level_depth;
      if (level == level_packed) {
        level_width = level_guest_layout.x_extent_blocks * block_width;
        level_height = level_guest_layout.y_extent_blocks * block_height;
        level_depth = level_guest_layout.z_extent;
      } else {
        level_width = std::max(width >> level, UINT32_C(1));
        level_height = std::max(height >> level, UINT32_C(1));
        level_depth = std::max(depth >> level, UINT32_C(1));
      }
      load_constants_float_convert.size_blocks[0] =
          (level_width + (block_width - 1)) / block_width * texture_resolution_scale_x;
      load_constants_float_convert.size_blocks[1] =
          (level_height + (block_height - 1)) / block_height * texture_resolution_scale_y;
      load_constants_float_convert.size_blocks[2] = level_depth;
      load_constants_float_convert.height_texels = level_height;

      u32 group_count_x = (load_constants_float_convert.size_blocks[0] +
                           ((UINT32_C(1) << guest_x_blocks_per_group_log2_float_convert) - 1)) >>
                          guest_x_blocks_per_group_log2_float_convert;
      u32 group_count_y = (load_constants_float_convert.size_blocks[1] +
                           ((UINT32_C(1) << kLoadGuestYBlocksPerGroupLog2) - 1)) >>
                          kLoadGuestYBlocksPerGroupLog2;

      const HostLayout& level_host_layout = is_base ? host_layout_base : host_layout_mips[level];
      load_constants_float_convert.guest_offset = static_cast<u32>(level_host_layout.offset_bytes);
      load_constants_float_convert.guest_pitch_aligned =
          load_shader_info_float_convert->bytes_per_host_block * level_host_layout.x_pitch_blocks;
      load_constants_float_convert.guest_z_stride_block_rows_aligned =
          level_host_layout.y_pitch_blocks;
      load_constants_float_convert.host_offset = static_cast<u32>(level_host_layout.offset_bytes);
      load_constants_float_convert.host_pitch =
          load_shader_info_float_convert->bytes_per_host_block * level_host_layout.x_pitch_blocks;

      command_buffer.CmdVkPushConstants(load_pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                        sizeof(load_constants_float_convert),
                                        &load_constants_float_convert);

      u32 level_array_layer_stride_bytes = static_cast<u32>(level_host_layout.layer_size_bytes);
      for (u32 layer = 0; layer < dirty_layer_count; ++layer) {
        if (layer != 0) {
          command_buffer.CmdVkPushConstants(load_pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                                            offsetof(LoadConstants, guest_offset),
                                            sizeof(load_constants_float_convert.guest_offset),
                                            &load_constants_float_convert.guest_offset);
          command_buffer.CmdVkPushConstants(load_pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                                            offsetof(LoadConstants, host_offset),
                                            sizeof(load_constants_float_convert.host_offset),
                                            &load_constants_float_convert.host_offset);
        }
        command_processor_.SubmitBarriers(true);
        command_buffer.CmdVkDispatch(group_count_x, group_count_y,
                                     load_constants_float_convert.size_blocks[2]);
        ++total_slice_dispatches;
        load_constants_float_convert.guest_offset += level_array_layer_stride_bytes;
        load_constants_float_convert.host_offset += level_array_layer_stride_bytes;
      }
    }
  }

  command_processor_.PushBufferMemoryBarrier(
      scratch_buffer, 0, VK_WHOLE_SIZE,
      scratch_buffer_acquisition.SetStageMask(VK_PIPELINE_STAGE_TRANSFER_BIT),
      VK_PIPELINE_STAGE_TRANSFER_BIT,
      scratch_buffer_acquisition.SetAccessMask(VK_ACCESS_TRANSFER_READ_BIT),
      VK_ACCESS_TRANSFER_READ_BIT);
  vulkan_texture.MarkAsUsed();
  VulkanTexture::Usage texture_old_usage =
      vulkan_texture.SetUsage(VulkanTexture::Usage::kTransferDestination);
  if (texture_old_usage != VulkanTexture::Usage::kTransferDestination) {
    VkPipelineStageFlags texture_src_stage_mask, texture_dst_stage_mask;
    VkAccessFlags texture_src_access_mask, texture_dst_access_mask;
    VkImageLayout texture_old_layout, texture_new_layout;
    GetTextureUsageMasks(texture_old_usage, texture_src_stage_mask, texture_src_access_mask,
                         texture_old_layout);
    GetTextureUsageMasks(VulkanTexture::Usage::kTransferDestination, texture_dst_stage_mask,
                         texture_dst_access_mask, texture_new_layout);
    command_processor_.PushImageMemoryBarrier(
        vulkan_texture.GetImage(), gpu::vulkan::objects::BuildSubresourceRange(),
        texture_src_stage_mask, texture_dst_stage_mask, texture_src_access_mask,
        texture_dst_access_mask, texture_old_layout, texture_new_layout);
  }
  command_processor_.SubmitBarriers(true);

  auto get_src_loop_level = [level_packed](u32 level) -> u32 {
    if (level == 0) {
      return 0;
    }
    return level_packed == 0 ? 1 : std::min(level, level_packed);
  };
  u32 total_copy_regions = 0;
  for (u32 level = level_first; level <= level_last; ++level) {
    u64 mask = loop_level_layer_masks[get_src_loop_level(level)];
    while (mask) {
      u32 first = static_cast<u32>(std::countr_zero(mask));
      u32 count = static_cast<u32>(std::countr_one(mask >> first));
      ++total_copy_regions;
      mask = (first + count >= 64) ? 0 : (mask & (~UINT64_C(0) << (first + count)));
    }
  }
  if (!total_copy_regions) {
    return true;
  }

  VkBufferImageCopy* copy_regions = command_buffer.CmdVkCopyBufferToImageEmplace(
      scratch_buffer, vulkan_texture.GetImage(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      total_copy_regions);
  u32 region_idx = 0;
  for (u32 level = level_first; level <= level_last; ++level) {
    u64 mask = loop_level_layer_masks[get_src_loop_level(level)];
    if (!mask) {
      continue;
    }
    const HostLayout& level_host_layout =
        level != 0 ? host_layout_mips[std::min(level, level_packed)] : host_layout_base;
    VkDeviceSize packed_offset_bytes = 0;
    if (level >= level_packed) {
      u32 level_offset_blocks_x, level_offset_blocks_y, level_offset_z;
      xenos::GetPackedMipOffset(width, height, depth, guest_format, level, level_offset_blocks_x,
                                level_offset_blocks_y, level_offset_z);
      u32 level_offset_host_blocks_x = texture_resolution_scale_x * level_offset_blocks_x;
      u32 level_offset_host_blocks_y = texture_resolution_scale_y * level_offset_blocks_y;
      if (!host_format.block_compressed) {
        level_offset_host_blocks_x *= block_width;
        level_offset_host_blocks_y *= block_height;
      }
      packed_offset_bytes =
          load_shader_info.bytes_per_host_block *
          (level_offset_host_blocks_x +
           level_host_layout.x_pitch_blocks *
               (level_offset_host_blocks_y +
                level_host_layout.y_pitch_blocks * static_cast<VkDeviceSize>(level_offset_z)));
    }
    u32 packed_slot = 0;
    while (mask) {
      u32 first_layer = static_cast<u32>(std::countr_zero(mask));
      u32 run_count = static_cast<u32>(std::countr_one(mask >> first_layer));
      VkBufferImageCopy& copy_region = copy_regions[region_idx++];
      copy_region.bufferOffset = level_host_layout.offset_bytes +
                                 packed_slot * level_host_layout.layer_size_bytes +
                                 packed_offset_bytes;
      copy_region.bufferRowLength = level_host_layout.x_pitch_blocks * host_block_width;
      copy_region.bufferImageHeight = level_host_layout.y_pitch_blocks * host_block_height;
      copy_region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
      copy_region.imageSubresource.mipLevel = level;
      copy_region.imageSubresource.baseArrayLayer = first_layer;
      copy_region.imageSubresource.layerCount = run_count;
      copy_region.imageOffset.x = 0;
      copy_region.imageOffset.y = 0;
      copy_region.imageOffset.z = 0;
      copy_region.imageExtent.width =
          std::max((width * texture_resolution_scale_x) >> level, UINT32_C(1));
      copy_region.imageExtent.height =
          std::max((height * texture_resolution_scale_y) >> level, UINT32_C(1));
      copy_region.imageExtent.depth = std::max(depth >> level, UINT32_C(1));
      packed_slot += run_count;
      mask = (first_layer + run_count >= 64) ? 0
                                             : (mask & (~UINT64_C(0) << (first_layer + run_count)));
    }
  }
  command_processor_.RecordTextureLoadStat(total_slice_dispatches, total_copy_regions);
  if (command_processor_.IsXrayRecording()) {
    command_processor_.RecordXrayTextureLoad(
        static_cast<u32>(guest_format), static_cast<u32>(load_shader),
        load_shader_float_convert != kLoadShaderIndexUnknown, width, height,
        texture_key.mip_max_level, array_size, vulkan_texture.UsesSubresourceWatches(),
        total_slice_dispatches, total_copy_regions);
  }

  return true;
}

void VulkanTextureCache::UpdateHostTextureBindings(u32 fetch_constant_mask) {
  u32 bindings_remaining = fetch_constant_mask;
  u32 binding_index;
  while (rex::bit_scan_forward(bindings_remaining, &binding_index)) {
    bindings_remaining &= ~(UINT32_C(1) << binding_index);
    VulkanTextureBinding& vulkan_binding = vulkan_texture_bindings_[binding_index];
    vulkan_binding.Reset();
    const TextureBinding* binding = GetValidTextureBinding(binding_index);
    if (!binding) {
      continue;
    }
    const HostFormatPair& host_format_pair = GetHostFormatPair(binding->key);
    bool uses_unsigned = xenos::HasNonSignedComponent(binding->swizzled_signs);
    bool uses_signed = xenos::HasSignedComponent(binding->swizzled_signs);
    xenos::TextureFormat format = binding->key.format;
    if (uses_unsigned && host_format_pair.format_unsigned.format == VK_FORMAT_UNDEFINED) {
      unsupported_format_features_used_[static_cast<u32>(format)] |= kUnsupportedUnormBit;
    }
    if (uses_signed && host_format_pair.format_signed.format == VK_FORMAT_UNDEFINED) {
      unsupported_format_features_used_[static_cast<u32>(format)] |= kUnsupportedSnormBit;
    }
    if (IsSignedVersionSeparateForFormat(binding->key)) {
      if (binding->texture && uses_unsigned &&
          host_format_pair.format_unsigned.format != VK_FORMAT_UNDEFINED) {
        vulkan_binding.image_view_unsigned =
            static_cast<VulkanTexture*>(binding->texture)->GetView(false, binding->host_swizzle);
      }
      if (binding->texture_signed && uses_signed &&
          host_format_pair.format_signed.format != VK_FORMAT_UNDEFINED) {
        vulkan_binding.image_view_signed = static_cast<VulkanTexture*>(binding->texture_signed)
                                               ->GetView(true, binding->host_swizzle);
      }
    } else {
      VulkanTexture* texture = static_cast<VulkanTexture*>(binding->texture);
      if (texture) {
        if (uses_unsigned && host_format_pair.format_unsigned.format != VK_FORMAT_UNDEFINED) {
          vulkan_binding.image_view_unsigned = texture->GetView(false, binding->host_swizzle);
        }
        if (uses_signed && host_format_pair.format_signed.format != VK_FORMAT_UNDEFINED) {
          vulkan_binding.image_view_signed = texture->GetView(true, binding->host_swizzle);
        }
      }
    }
  }
}

VulkanTextureCache::VulkanTexture::VulkanTexture(VulkanTextureCache& texture_cache,
                                                 const TextureKey& key, VkImage image,
                                                 VmaAllocation allocation, bool track_usage,
                                                 VkFormat direct_storage_format)
    : Texture(texture_cache, key, track_usage),
      image_(image),
      allocation_(allocation),
      direct_storage_format_(direct_storage_format) {
  VmaAllocationInfo allocation_info;
  vmaGetAllocationInfo(texture_cache.vma_allocator_, allocation_, &allocation_info);
  SetHostMemoryUsage(static_cast<u64>(allocation_info.size));
}

VulkanTextureCache::VulkanTexture::~VulkanTexture() {
  VulkanTextureCache& vulkan_texture_cache = static_cast<VulkanTextureCache&>(GetTextureCache());
  vulkan_texture_cache.command_processor_.InvalidateTextureDescriptorSetCache();
  const gpu::vulkan::VulkanDevice* const vulkan_device =
      vulkan_texture_cache.command_processor_.GetVulkanDevice();
  const gpu::vulkan::VulkanDevice::Functions& dfn = vulkan_device->GetFunctions();
  const VkDevice device = vulkan_device->GetDevice();
  for (const auto& view_pair : views_) {
    dfn.vkDestroyImageView(device, view_pair.second, nullptr);
  }
  for (VkImageView view : direct_storage_views_) {
    if (view != VK_NULL_HANDLE) {
      dfn.vkDestroyImageView(device, view, nullptr);
    }
  }
  for (VkDescriptorSet set : direct_storage_descriptor_sets_) {
    if (set != VK_NULL_HANDLE) {
      vulkan_texture_cache.direct_storage_descriptor_sets_free_.push_back(set);
    }
  }
  if (image_view_3d_as_2d_unsigned_ != VK_NULL_HANDLE) {
    dfn.vkDestroyImageView(device, image_view_3d_as_2d_unsigned_, nullptr);
  }
  if (image_view_3d_as_2d_signed_ != VK_NULL_HANDLE) {
    dfn.vkDestroyImageView(device, image_view_3d_as_2d_signed_, nullptr);
  }
  vmaDestroyImage(vulkan_texture_cache.vma_allocator_, image_, allocation_);
}

VkDescriptorSet VulkanTextureCache::VulkanTexture::GetOrCreateDirectStorageDescriptorSet(
    u32 mip_level) {
  if (mip_level >= direct_storage_descriptor_sets_.size() ||
      direct_storage_format_ == VK_FORMAT_UNDEFINED) {
    return VK_NULL_HANDLE;
  }
  if (direct_storage_descriptor_sets_[mip_level] != VK_NULL_HANDLE) {
    return direct_storage_descriptor_sets_[mip_level];
  }
  VulkanTextureCache& vulkan_texture_cache = static_cast<VulkanTextureCache&>(GetTextureCache());
  const gpu::vulkan::VulkanDevice* const vulkan_device =
      vulkan_texture_cache.command_processor_.GetVulkanDevice();
  const gpu::vulkan::VulkanDevice::Functions& dfn = vulkan_device->GetFunctions();
  const VkDevice device = vulkan_device->GetDevice();

  if (direct_storage_views_[mip_level] == VK_NULL_HANDLE) {
    VkImageViewCreateInfo view_create_info = {};
    view_create_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view_create_info.image = image_;
    view_create_info.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    view_create_info.format = direct_storage_format_;
    view_create_info.components.r = VK_COMPONENT_SWIZZLE_IDENTITY;
    view_create_info.components.g = VK_COMPONENT_SWIZZLE_IDENTITY;
    view_create_info.components.b = VK_COMPONENT_SWIZZLE_IDENTITY;
    view_create_info.components.a = VK_COMPONENT_SWIZZLE_IDENTITY;
    view_create_info.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    view_create_info.subresourceRange.baseMipLevel = mip_level;
    view_create_info.subresourceRange.levelCount = 1;
    view_create_info.subresourceRange.baseArrayLayer = 0;
    view_create_info.subresourceRange.layerCount = GetKey().GetDepthOrArraySize();
    if (dfn.vkCreateImageView(device, &view_create_info, nullptr,
                              &direct_storage_views_[mip_level]) != VK_SUCCESS) {
      return VK_NULL_HANDLE;
    }
  }

  VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
  if (!vulkan_texture_cache.direct_storage_descriptor_sets_free_.empty()) {
    descriptor_set = vulkan_texture_cache.direct_storage_descriptor_sets_free_.back();
    vulkan_texture_cache.direct_storage_descriptor_sets_free_.pop_back();
  } else if (vulkan_texture_cache.direct_storage_descriptor_allocator_) {
    VkDescriptorPoolSize pool_size = {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1};
    descriptor_set = vulkan_texture_cache.direct_storage_descriptor_allocator_->Allocate(
        vulkan_texture_cache.direct_load_storage_image_set_layout_, &pool_size, 1);
  }
  if (descriptor_set == VK_NULL_HANDLE) {
    return VK_NULL_HANDLE;
  }

  VkDescriptorImageInfo image_info = {};
  image_info.imageView = direct_storage_views_[mip_level];
  image_info.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
  VkWriteDescriptorSet write = {};
  write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
  write.dstSet = descriptor_set;
  write.dstBinding = 0;
  write.descriptorCount = 1;
  write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
  write.pImageInfo = &image_info;
  dfn.vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);

  direct_storage_descriptor_sets_[mip_level] = descriptor_set;
  return descriptor_set;
}

VkImageView VulkanTextureCache::VulkanTexture::GetView(bool is_signed, u32 host_swizzle,
                                                       bool is_array) {
  xenos::DataDimension dimension = GetKey().dimension;
  if (dimension == xenos::DataDimension::k3D || dimension == xenos::DataDimension::kCube) {
    is_array = false;
  }

  const VulkanTextureCache& vulkan_texture_cache =
      static_cast<const VulkanTextureCache&>(GetTextureCache());

  ViewKey view_key;

  const HostFormatPair& host_format_pair = vulkan_texture_cache.GetHostFormatPair(GetKey());
  VkFormat format =
      (is_signed ? host_format_pair.format_signed : host_format_pair.format_unsigned).format;
  if (format == VK_FORMAT_UNDEFINED) {
    return VK_NULL_HANDLE;
  }
  // Unsigned and signed share one view when the formats match within an image.
  view_key.is_signed_separate_view = is_signed && (host_format_pair.format_signed.format !=
                                                   host_format_pair.format_unsigned.format);

  const gpu::vulkan::VulkanDevice* const vulkan_device =
      vulkan_texture_cache.command_processor_.GetVulkanDevice();

  if (!vulkan_device->GetProperties().imageViewFormatSwizzle) {
    host_swizzle = xenos::REXGPU_SWIZZLE_RGBA;
  }
  view_key.host_swizzle = host_swizzle;

  view_key.is_array = static_cast<u32>(is_array);

  if (last_view_ != VK_NULL_HANDLE && last_view_key_ == view_key) {
    return last_view_;
  }

  auto it = views_.find(view_key);
  if (it != views_.end()) {
    last_view_key_ = view_key;
    last_view_ = it->second;
    return it->second;
  }

  const gpu::vulkan::VulkanDevice::Functions& dfn = vulkan_device->GetFunctions();
  const VkDevice device = vulkan_device->GetDevice();
  VkImageViewCreateInfo view_create_info;
  view_create_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
  view_create_info.pNext = nullptr;
  view_create_info.flags = 0;
  view_create_info.image = GetImage();
  view_create_info.format = format;
  view_create_info.components.r = GetComponentSwizzle(host_swizzle, 0);
  view_create_info.components.g = GetComponentSwizzle(host_swizzle, 1);
  view_create_info.components.b = GetComponentSwizzle(host_swizzle, 2);
  view_create_info.components.a = GetComponentSwizzle(host_swizzle, 3);
  view_create_info.subresourceRange = gpu::vulkan::objects::BuildSubresourceRange();
  switch (dimension) {
    case xenos::DataDimension::k3D:
      view_create_info.viewType = VK_IMAGE_VIEW_TYPE_3D;
      break;
    case xenos::DataDimension::kCube:
      view_create_info.viewType = VK_IMAGE_VIEW_TYPE_CUBE;
      break;
    default:
      if (is_array) {
        view_create_info.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
      } else {
        view_create_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
        view_create_info.subresourceRange.layerCount = 1;
      }
      break;
  }
  VkImageView view;
  if (dfn.vkCreateImageView(device, &view_create_info, nullptr, &view) != VK_SUCCESS) {
    REXGPU_FAIL(VK_NULL_HANDLE,
                "VulkanTextureCache: Failed to create an image view for Vulkan format "
                "{} ({}signed) with swizzle 0x{:3X}",
                static_cast<u32>(format), is_signed ? "" : "un", host_swizzle);
  }
  views_.emplace(view_key, view);
  return view;
}

VkImageView VulkanTextureCache::VulkanTexture::GetOrCreate3DAs2DImageView(bool is_signed,
                                                                          u32 host_swizzle) {
  if (!GetTextureCache().GetXenosSettings().texture_3d_to_2d.Get()) {
    return VK_NULL_HANDLE;
  }

  VkImageView& cached_view =
      is_signed ? image_view_3d_as_2d_signed_ : image_view_3d_as_2d_unsigned_;
  if (cached_view != VK_NULL_HANDLE) {
    return cached_view;
  }

  VulkanTextureCache& vulkan_texture_cache = static_cast<VulkanTextureCache&>(GetTextureCache());

  if (!texture_3d_as_2d_) {
    const HostFormatPair& host_format_pair = vulkan_texture_cache.GetHostFormatPair(GetKey());
    VkFormat texture_3d_as_2d_format = host_format_pair.format_unsigned.format;
    if (texture_3d_as_2d_format == VK_FORMAT_UNDEFINED) {
      texture_3d_as_2d_format = host_format_pair.format_signed.format;
    }
    if (texture_3d_as_2d_format == VK_FORMAT_UNDEFINED) {
      return VK_NULL_HANDLE;
    }

    const VkImageCreateInfo image_create_info = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = texture_3d_as_2d_format,
        .extent = {.width = GetKey().GetWidth(), .height = GetKey().GetHeight(), .depth = 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};

    VmaAllocationCreateInfo allocation_create_info = {};
    allocation_create_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;

    VkImage image_2d;
    VmaAllocation allocation_2d;
    if (vmaCreateImage(vulkan_texture_cache.vma_allocator_, &image_create_info,
                       &allocation_create_info, &image_2d, &allocation_2d, nullptr) != VK_SUCCESS) {
      REXGPU_FAIL(VK_NULL_HANDLE, "VulkanTextureCache: Failed to create 3D as 2D wrapper image");
    }

    TextureKey key_2d = GetKey();
    key_2d.depth_or_array_size_minus_1 = 0;
    key_2d.mip_max_level = 0;
    texture_3d_as_2d_ = std::make_unique<VulkanTexture>(vulkan_texture_cache, key_2d, image_2d,
                                                        allocation_2d, false);
    texture_3d_as_2d_->SetForceLoad3DTiling(true);

    if (!vulkan_texture_cache.LoadTextureData(*texture_3d_as_2d_)) {
      REXGPU_ERROR("VulkanTextureCache: Failed to load 3D as 2D wrapper data");
      texture_3d_as_2d_.reset();
      return VK_NULL_HANDLE;
    }

    if (!vulkan_texture_cache.command_processor_.PushImageMemoryBarrier(
            texture_3d_as_2d_->GetImage(), gpu::vulkan::objects::BuildSubresourceRange(),
            VK_PIPELINE_STAGE_TRANSFER_BIT, vulkan_texture_cache.guest_shader_pipeline_stages_,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)) {
      texture_3d_as_2d_.reset();
      return VK_NULL_HANDLE;
    }
    texture_3d_as_2d_->SetUsage(Usage::kGuestShaderSampled);
  }

  const HostFormatPair& host_format_pair = vulkan_texture_cache.GetHostFormatPair(GetKey());
  VkFormat view_format =
      (is_signed ? host_format_pair.format_signed : host_format_pair.format_unsigned).format;
  if (view_format == VK_FORMAT_UNDEFINED) {
    return VK_NULL_HANDLE;
  }

  const gpu::vulkan::VulkanDevice* const vulkan_device =
      vulkan_texture_cache.command_processor_.GetVulkanDevice();
  if (!vulkan_device->GetProperties().imageViewFormatSwizzle) {
    host_swizzle = xenos::REXGPU_SWIZZLE_RGBA;
  }

  const gpu::vulkan::VulkanDevice::Functions& dfn = vulkan_device->GetFunctions();
  const VkDevice device = vulkan_device->GetDevice();
  VkImageViewCreateInfo view_create_info = {};
  view_create_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
  view_create_info.pNext = nullptr;
  view_create_info.flags = 0;
  view_create_info.image = texture_3d_as_2d_->GetImage();
  view_create_info.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
  view_create_info.format = view_format;
  view_create_info.components.r = GetComponentSwizzle(host_swizzle, 0);
  view_create_info.components.g = GetComponentSwizzle(host_swizzle, 1);
  view_create_info.components.b = GetComponentSwizzle(host_swizzle, 2);
  view_create_info.components.a = GetComponentSwizzle(host_swizzle, 3);
  view_create_info.subresourceRange = gpu::vulkan::objects::BuildSubresourceRange();
  view_create_info.subresourceRange.layerCount = 1;

  if (dfn.vkCreateImageView(device, &view_create_info, nullptr, &cached_view) != VK_SUCCESS) {
    REXGPU_FAIL(VK_NULL_HANDLE, "VulkanTextureCache: Failed to create 3D as 2D wrapper image view");
  }

  return cached_view;
}

VulkanTextureCache::VulkanTextureCache(Key, const xenos::RegisterFile& register_file,
                                       const XenosSettings& settings,
                                       VulkanSharedMemory& shared_memory,
                                       u32 draw_resolution_scale_x, u32 draw_resolution_scale_y,
                                       VulkanCommandProcessor& command_processor,
                                       VkPipelineStageFlags guest_shader_pipeline_stages)
    : TextureCache(register_file, settings, shared_memory, draw_resolution_scale_x,
                   draw_resolution_scale_y),
      command_processor_(command_processor),
      guest_shader_pipeline_stages_(guest_shader_pipeline_stages) {}

bool VulkanTextureCache::InitializeScaledResolveBuffer() {
  REX_ASSERT(IsDrawResolutionScaled());

  u64 scale_area =
      static_cast<u64>(GetDrawResolutionScaleX()) * static_cast<u64>(GetDrawResolutionScaleY());
  scaled_resolve_buffer_size_ = static_cast<u64>(SharedMemory::kBufferSize) * scale_area;

  const gpu::vulkan::VulkanDevice* const vulkan_device = command_processor_.GetVulkanDevice();
  const gpu::vulkan::VulkanDevice::Functions& dfn = vulkan_device->GetFunctions();
  const VkDevice device = vulkan_device->GetDevice();

  const VkBufferCreateFlags sparse_flags =
      VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT;

  VkBufferCreateInfo buffer_create_info;
  buffer_create_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  buffer_create_info.pNext = nullptr;
  buffer_create_info.flags = sparse_flags;
  buffer_create_info.size = scaled_resolve_buffer_size_;
  buffer_create_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
  buffer_create_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  buffer_create_info.queueFamilyIndexCount = 0;
  buffer_create_info.pQueueFamilyIndices = nullptr;

  if (vulkan_device->GetProperties().sparseResidencyBuffer &&
      dfn.vkCreateBuffer(device, &buffer_create_info, nullptr, &scaled_resolve_buffer_) ==
          VK_SUCCESS) {
    VkMemoryRequirements memory_requirements;
    dfn.vkGetBufferMemoryRequirements(device, scaled_resolve_buffer_, &memory_requirements);
    if (rex::bit_scan_forward(
            memory_requirements.memoryTypeBits & vulkan_device->GetMemoryTypes().device_local,
            &scaled_resolve_buffer_memory_type_)) {
      u32 alignment_log2;
      rex::bit_scan_forward(std::max(memory_requirements.alignment, static_cast<VkDeviceSize>(1)),
                            &alignment_log2);
      u32 size_log2 = rex::log2_ceil(scaled_resolve_buffer_size_);
      u32 preferred_log2 = std::max(static_cast<u32>(0), size_log2 - static_cast<u32>(10));
      scaled_resolve_sparse_granularity_log2_ =
          std::max(alignment_log2, std::max(static_cast<u32>(22), preferred_log2));
      scaled_resolve_sparse_granularity_log2_ =
          std::min(scaled_resolve_sparse_granularity_log2_, size_log2);
      u32 allocation_count_log2 =
          std::max(static_cast<u32>(6), size_log2 - scaled_resolve_sparse_granularity_log2_);
      scaled_resolve_sparse_allocated_.resize(static_cast<size_t>(1)
                                              << (allocation_count_log2 - static_cast<u32>(6)));
      scaled_resolve_buffer_sparse_ = true;
    } else {
      dfn.vkDestroyBuffer(device, scaled_resolve_buffer_, nullptr);
      scaled_resolve_buffer_ = VK_NULL_HANDLE;
    }
  }

  if (scaled_resolve_buffer_ == VK_NULL_HANDLE) {
    buffer_create_info.flags = 0;
    if (!gpu::vulkan::objects::CreateDedicatedAllocationBuffer(
            vulkan_device, scaled_resolve_buffer_size_, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            gpu::vulkan::objects::MemoryPurpose::kDeviceLocal, scaled_resolve_buffer_,
            scaled_resolve_buffer_memory_.emplace_back(), &scaled_resolve_buffer_memory_type_)) {
      REXGPU_FAIL(false,
                  "VulkanTextureCache: Failed to create a scaled resolve buffer with "
                  "{} MB address space",
                  scaled_resolve_buffer_size_ >> 20);
    }
    scaled_resolve_buffer_sparse_ = false;
    scaled_resolve_sparse_granularity_log2_ = UINT32_MAX;
    scaled_resolve_sparse_allocated_.clear();
  }

  scaled_resolve_last_usage_write_ = false;
  scaled_resolve_last_written_range_ = std::make_pair(static_cast<u64>(0), static_cast<u64>(0));
  return true;
}

void VulkanTextureCache::ShutdownScaledResolveBuffer() {
  const gpu::vulkan::VulkanDevice* const vulkan_device = command_processor_.GetVulkanDevice();
  const gpu::vulkan::VulkanDevice::Functions& dfn = vulkan_device->GetFunctions();
  const VkDevice device = vulkan_device->GetDevice();

  gpu::vulkan::objects::DestroyAndNullHandle(dfn.vkDestroyBuffer, device, scaled_resolve_buffer_);
  for (VkDeviceMemory memory : scaled_resolve_buffer_memory_) {
    dfn.vkFreeMemory(device, memory, nullptr);
  }
  scaled_resolve_buffer_memory_.clear();
  scaled_resolve_sparse_allocated_.clear();
  scaled_resolve_buffer_size_ = 0;
  scaled_resolve_buffer_sparse_ = false;
  scaled_resolve_buffer_memory_type_ = UINT32_MAX;
  scaled_resolve_sparse_granularity_log2_ = UINT32_MAX;
  scaled_resolve_last_usage_write_ = false;
  scaled_resolve_last_written_range_ = std::make_pair(static_cast<u64>(0), static_cast<u64>(0));
}

bool VulkanTextureCache::GetScaledResolveRange(u32 start_unscaled, u32 length_unscaled,
                                               u32 length_scaled_alignment_log2,
                                               u64& start_scaled_out,
                                               u64& length_scaled_out) const {
  if (!IsDrawResolutionScaled()) {
    return false;
  }
  if (length_unscaled == 0) {
    start_scaled_out = 0;
    length_scaled_out = 0;
    return true;
  }
  if (start_unscaled > SharedMemory::kBufferSize ||
      (SharedMemory::kBufferSize - start_unscaled) < length_unscaled) {
    return false;
  }

  u64 scale_area =
      static_cast<u64>(GetDrawResolutionScaleX()) * static_cast<u64>(GetDrawResolutionScaleY());
  u64 start_scaled = static_cast<u64>(start_unscaled) * scale_area;
  u64 length_scaled = static_cast<u64>(length_unscaled) * scale_area;
  u64 alignment = static_cast<u64>(1) << length_scaled_alignment_log2;
  length_scaled = rex::RoundUpPow2(length_scaled, alignment);

  if (start_scaled > scaled_resolve_buffer_size_ ||
      length_scaled > scaled_resolve_buffer_size_ - start_scaled) {
    return false;
  }

  start_scaled_out = start_scaled;
  length_scaled_out = length_scaled;
  return true;
}

bool VulkanTextureCache::AllocateScaledResolveBuffer(u64 start_scaled, u64 length_scaled) {
  if (!length_scaled || !scaled_resolve_buffer_sparse_) {
    return true;
  }
  u32 allocation_first = static_cast<u32>(start_scaled >> scaled_resolve_sparse_granularity_log2_);
  u32 allocation_last = static_cast<u32>((start_scaled + (length_scaled - 1)) >>
                                         scaled_resolve_sparse_granularity_log2_);
  while (true) {
    std::pair<size_t, size_t> allocation_range =
        rex::GetNextRangeUnset(scaled_resolve_sparse_allocated_.data(), allocation_first,
                               allocation_last - allocation_first + 1);
    if (!allocation_range.second) {
      break;
    }

    const gpu::vulkan::VulkanDevice* const vulkan_device = command_processor_.GetVulkanDevice();
    const gpu::vulkan::VulkanDevice::Functions& dfn = vulkan_device->GetFunctions();
    const VkDevice device = vulkan_device->GetDevice();

    VkMemoryAllocateInfo memory_allocate_info;
    memory_allocate_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    memory_allocate_info.pNext = nullptr;
    memory_allocate_info.allocationSize = static_cast<VkDeviceSize>(allocation_range.second)
                                          << scaled_resolve_sparse_granularity_log2_;
    memory_allocate_info.memoryTypeIndex = scaled_resolve_buffer_memory_type_;
    VkDeviceMemory allocation_memory;
    if (dfn.vkAllocateMemory(device, &memory_allocate_info, nullptr, &allocation_memory) !=
        VK_SUCCESS) {
      REXGPU_FAIL(false,
                  "VulkanTextureCache: Failed to allocate sparse memory for the "
                  "scaled resolve buffer");
    }
    scaled_resolve_buffer_memory_.push_back(allocation_memory);

    VkSparseMemoryBind bind;
    bind.resourceOffset = static_cast<VkDeviceSize>(allocation_range.first)
                          << scaled_resolve_sparse_granularity_log2_;
    bind.size = memory_allocate_info.allocationSize;
    bind.memory = allocation_memory;
    bind.memoryOffset = 0;
    bind.flags = 0;
    command_processor_.SparseBindBuffer(
        scaled_resolve_buffer_, 1, &bind,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT);

    rex::SetRange(scaled_resolve_sparse_allocated_.data(), allocation_range.first,
                  allocation_range.second);
    allocation_first = static_cast<u32>(allocation_range.first + allocation_range.second);
  }
  return true;
}

void VulkanTextureCache::GetScaledResolveUsageMasks(VkPipelineStageFlags& stage_mask_out,
                                                    VkAccessFlags& access_mask_out,
                                                    bool write) const {
  stage_mask_out = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
  access_mask_out = VK_ACCESS_SHADER_READ_BIT;
  if (write) {
    access_mask_out |= VK_ACCESS_SHADER_WRITE_BIT;
  }
}

void VulkanTextureCache::UseScaledResolveBufferForRead() {
  if (!scaled_resolve_buffer_) {
    return;
  }
  if (!scaled_resolve_last_usage_write_ && !scaled_resolve_last_written_range_.second) {
    return;
  }

  VkPipelineStageFlags src_stage_mask, dst_stage_mask;
  VkAccessFlags src_access_mask, dst_access_mask;
  GetScaledResolveUsageMasks(src_stage_mask, src_access_mask, scaled_resolve_last_usage_write_);
  GetScaledResolveUsageMasks(dst_stage_mask, dst_access_mask, false);
  VkDeviceSize offset;
  VkDeviceSize size;
  if (!scaled_resolve_last_usage_write_) {
    offset = static_cast<VkDeviceSize>(scaled_resolve_last_written_range_.first);
    size = static_cast<VkDeviceSize>(scaled_resolve_last_written_range_.second);
  } else {
    offset = 0;
    size = VK_WHOLE_SIZE;
    scaled_resolve_last_usage_write_ = false;
  }
  command_processor_.PushBufferMemoryBarrier(
      scaled_resolve_buffer_, offset, size, src_stage_mask, dst_stage_mask, src_access_mask,
      dst_access_mask, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, false);
  scaled_resolve_last_written_range_ = std::make_pair(static_cast<u64>(0), static_cast<u64>(0));
}

bool VulkanTextureCache::TryDirectResolveFromColorImage(
    u32 copy_dest_base, xenos::ColorFormat copy_dest_format,
    xenos::ColorRenderTargetFormat src_rt_format, VkImage src_image, VkFormat src_vk_format,
    u32 src_x, u32 src_y, u32 width, u32 height, VkPipelineStageFlags& src_stage_mask_inout,
    VkAccessFlags& src_access_mask_inout, VkImageLayout& src_layout_inout) {
  if (src_vk_format == VK_FORMAT_UNDEFINED || !width || !height) {
    return false;
  }
  // Only allow exact 1:1 color encodings with zero format conversion or exponent/range remap.
  bool format_matches = false;
  switch (src_rt_format) {
    case xenos::ColorRenderTargetFormat::k_8_8_8_8:
      format_matches = (copy_dest_format == xenos::ColorFormat::k_8_8_8_8);
      break;
    case xenos::ColorRenderTargetFormat::k_2_10_10_10:
      format_matches = (copy_dest_format == xenos::ColorFormat::k_2_10_10_10);
      break;
    case xenos::ColorRenderTargetFormat::k_16_16_FLOAT:
      format_matches = (copy_dest_format == xenos::ColorFormat::k_16_16_FLOAT);
      break;
    case xenos::ColorRenderTargetFormat::k_16_16_16_16_FLOAT:
      format_matches = (copy_dest_format == xenos::ColorFormat::k_16_16_16_16_FLOAT);
      break;
    case xenos::ColorRenderTargetFormat::k_32_FLOAT:
      format_matches = (copy_dest_format == xenos::ColorFormat::k_32_FLOAT);
      break;
    case xenos::ColorRenderTargetFormat::k_32_32_FLOAT:
      format_matches = (copy_dest_format == xenos::ColorFormat::k_32_32_FLOAT);
      break;
    default:
      break;
  }
  if (!format_matches) {
    return false;
  }

  Texture* base_tex = FindUniqueTextureAtBasePage(copy_dest_base >> 12);
  if (!base_tex) {
    return false;
  }
  const TextureKey key = base_tex->GetKey();
  if (key.dimension != xenos::DataDimension::k2DOrStacked || key.depth_or_array_size_minus_1 != 0 ||
      key.mip_max_level != 0 || key.signed_separate != 0 || key.GetWidth() > width ||
      width - key.GetWidth() >= 8 || key.GetHeight() > height || height - key.GetHeight() >= 8 ||
      key.format != static_cast<xenos::TextureFormat>(copy_dest_format)) {
    return false;
  }
  const u32 copy_width = key.GetWidth();
  const u32 copy_height = key.GetHeight();
  const HostFormatPair& host_format_pair = GetHostFormatPair(key);
  if (host_format_pair.format_unsigned.format != src_vk_format) {
    return false;
  }

  auto& vulkan_texture = *static_cast<VulkanTexture*>(base_tex);
  vulkan_texture.MarkAsUsed();

  command_processor_.PushImageMemoryBarrier(
      src_image, gpu::vulkan::objects::BuildSubresourceRange(VK_IMAGE_ASPECT_COLOR_BIT),
      src_stage_mask_inout, VK_PIPELINE_STAGE_TRANSFER_BIT, src_access_mask_inout,
      VK_ACCESS_TRANSFER_READ_BIT, src_layout_inout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
  src_stage_mask_inout = VK_PIPELINE_STAGE_TRANSFER_BIT;
  src_access_mask_inout = VK_ACCESS_TRANSFER_READ_BIT;
  src_layout_inout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

  VulkanTexture::Usage old_usage =
      vulkan_texture.SetUsage(VulkanTexture::Usage::kTransferDestination);
  VkPipelineStageFlags dst_src_stage, dst_dst_stage;
  VkAccessFlags dst_src_access, dst_dst_access;
  VkImageLayout dst_old_layout, dst_new_layout;
  GetTextureUsageMasks(old_usage, dst_src_stage, dst_src_access, dst_old_layout);
  GetTextureUsageMasks(VulkanTexture::Usage::kTransferDestination, dst_dst_stage, dst_dst_access,
                       dst_new_layout);
  command_processor_.PushImageMemoryBarrier(
      vulkan_texture.GetImage(),
      gpu::vulkan::objects::BuildSubresourceRange(VK_IMAGE_ASPECT_COLOR_BIT), dst_src_stage,
      dst_dst_stage, dst_src_access, dst_dst_access, dst_old_layout, dst_new_layout);

  command_processor_.SubmitBarriers(true);

  VkImageCopy copy_region = {};
  copy_region.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
  copy_region.srcSubresource.mipLevel = 0;
  copy_region.srcSubresource.baseArrayLayer = 0;
  copy_region.srcSubresource.layerCount = 1;
  copy_region.srcOffset = {static_cast<i32>(src_x), static_cast<i32>(src_y), 0};
  copy_region.dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
  copy_region.dstSubresource.mipLevel = 0;
  copy_region.dstSubresource.baseArrayLayer = 0;
  copy_region.dstSubresource.layerCount = 1;
  copy_region.dstOffset = {0, 0, 0};
  copy_region.extent = {copy_width, copy_height, 1};
  command_processor_.GetDeferredCommandBuffer().CmdVkCopyImage(
      src_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, vulkan_texture.GetImage(),
      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy_region);

  MarkTextureBaseDirectlyResolved(vulkan_texture);
  return true;
}

bool VulkanTextureCache::TryDirectResolve8888ToTexture(
    u32 copy_dest_base, u32 dest_start, u32 dest_length, u32 dest_pitch_pixels, u32 dest_offset_x,
    u32 dest_offset_y, u32 dest_endian, bool swap, VkImage src_image,
    VkDescriptorSet src_descriptor_set, VkDescriptorSetLayout src_descriptor_set_layout, u32 src_x,
    u32 src_y, u32 width, u32 height, VkPipelineStageFlags& src_stage_mask_inout,
    VkAccessFlags& src_access_mask_inout, VkImageLayout& src_layout_inout, bool& aliased_out,
    void*& target_out, bool is_depth) {
  const u32 kind = is_depth ? 1 : 0;
  aliased_out = false;
  target_out = nullptr;
  if (!direct_load_supported_ || !direct_storage_format_supported_[0] || !width || !height ||
      src_descriptor_set == VK_NULL_HANDLE) {
    { ++direct_resolve_fail_[1]; return false; }
  }
  const gpu::vulkan::VulkanDevice* const vulkan_device = command_processor_.GetVulkanDevice();
  const gpu::vulkan::VulkanDevice::Functions& dfn = vulkan_device->GetFunctions();
  const VkDevice device = vulkan_device->GetDevice();
  if (!direct_resolve_init_tried_[kind]) {
    direct_resolve_init_tried_[kind] = true;
    VkDescriptorSetLayout layouts[2] = {direct_load_storage_image_set_layout_,
                                        src_descriptor_set_layout};
    VkPushConstantRange push_range = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(u32) * 7};
    VkPipelineLayoutCreateInfo pl_info = {};
    pl_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pl_info.setLayoutCount = 2;
    pl_info.pSetLayouts = layouts;
    pl_info.pushConstantRangeCount = 1;
    pl_info.pPushConstantRanges = &push_range;
    if (dfn.vkCreatePipelineLayout(device, &pl_info, nullptr, &direct_resolve_layout_[kind]) !=
        VK_SUCCESS) {
      return false;
    }
    // Color: k_8_8_8_8 render target to k_8_8_8_8 texture, optional red/blue swap.
    // Depth: kD24S8 to k_24_8, the dump's round-to-nearest-even 24-bit unorm, then the DepthUnorm
    // texture load conversion, so the texel matches the dump + resolve + load path exactly.
    std::string source = std::string(R"(#version 450
#extension GL_EXT_samplerless_texture_functions : require
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
layout(set = 0, binding = 0, r32ui) uniform writeonly uimage2DArray dst_img;
layout(set = 1, binding = 0) uniform texture2D src_rt;
layout(push_constant) uniform Constants {
  ivec2 src_offset;
  ivec2 dst_offset;
  uvec2 size;
  uint swap;
} pc;
void main() {
  uvec2 p = gl_GlobalInvocationID.xy;
  if (p.x >= pc.size.x || p.y >= pc.size.y) {
    return;
  }
  vec4 c = texelFetch(src_rt, pc.src_offset + ivec2(p), 0);
)") + (is_depth ? R"(  uint d24 = uint(roundEven(c.r * 16777215.0));
  uint texel = floatBitsToUint(float(d24 + (d24 >> 23u)) * 5.96046448e-08);
)" : R"(  if (pc.swap != 0u) {
    c = c.bgra;
  }
  uint texel = packUnorm4x8(c);
)") + R"(  imageStore(dst_img, ivec3(pc.dst_offset + ivec2(p), 0), uvec4(texel, 0u, 0u, 0u));
}
)";
    std::vector<u32> spirv;
    std::string err;
    if (!VulkanCommandProcessor::CompileGLSLComputeToSPIRV(source, spirv, err)) {
      REXGPU_ERROR("VulkanTextureCache: Failed to compile the direct resolve shader {}: {}", kind,
                   err);
      return false;
    }
    direct_resolve_pipeline_[kind] = gpu::vulkan::objects::CreateComputePipeline(
        vulkan_device, direct_resolve_layout_[kind], spirv.data(), spirv.size() * sizeof(u32));
  }
  if (direct_resolve_pipeline_[kind] == VK_NULL_HANDLE) {
    { ++direct_resolve_fail_[4]; return false; }
  }

  // The target is the one overlapping texture that this resolve writes as a whole 8888 surface.
  // With other textures aliasing the memory, the caller still runs the full resolve so they reload
  // correct data, and re-marks the target as up to date afterwards.
  const std::vector<Texture*>& overlapping = TexturesOverlapping(dest_start, dest_length);
  Texture* texture = nullptr;
  for (Texture* candidate : overlapping) {
    const TextureKey k = candidate->GetKey();
    const u32 base = k.base_page << 12;
    if (k.dimension == xenos::DataDimension::k2DOrStacked && !k.depth_or_array_size_minus_1 &&
        k.tiled && !k.scaled_resolve &&
        k.format == (is_depth ? xenos::TextureFormat::k_24_8 : xenos::TextureFormat::k_8_8_8_8) &&
        static_cast<u32>(k.endianness) == dest_endian && (u32(k.pitch) << 5) == dest_pitch_pixels &&
        copy_dest_base >= base &&
        u64(dest_start) + dest_length <=
            u64(base) + candidate->GetGuestLayout().base.level_data_extent_bytes) {
      if (texture) {
        { ++direct_resolve_fail_[13]; return false; }
      }
      texture = candidate;
    }
  }
  if (!texture) {
    static u32 logged = 0;
    if (width >= 1000 && logged < 12) {  // TEMP diag
      ++logged;
      std::string d;
      for (Texture* candidate : overlapping) {
        const TextureKey k = candidate->GetKey();
        d += std::format(" [f{} {}x{} dim{} arr{} tiled{} endian{}/{} pitch{}/{} base{:08X}/{:08X} ext{:X} start{:08X} len{:X}]",
                         u32(k.format), k.GetWidth(), k.GetHeight(), u32(k.dimension),
                         k.depth_or_array_size_minus_1, u32(k.tiled), u32(k.endianness), dest_endian,
                         u32(k.pitch) << 5, dest_pitch_pixels, k.base_page << 12, copy_dest_base,
                         candidate->GetGuestLayout().base.level_data_extent_bytes, dest_start, dest_length);
      }
      REXGPU_INFO("[direct-miss] depth{} {}x{} n{}{}", is_depth, width, height, overlapping.size(), d);
    }
    { ++direct_resolve_fail_[overlapping.empty() ? 5 : 6]; return false; }
  }
  // Other textures sharing this memory keep their own contents unless allowed to go stale: a game
  // reusing render target memory rewrites each alias before reading it again.
  aliased_out = overlapping.size() > 1 &&
                !command_processor_.GetVulkanSettings().direct_resolve_ignore_aliases.Get();
  const TextureKey key = texture->GetKey();
  const u32 texture_base = key.base_page << 12;
  const u32 pitch = key.pitch << 5;
  auto& vulkan_texture = *static_cast<VulkanTexture*>(texture);
  if (vulkan_texture.GetDirectStorageFormat() != VK_FORMAT_R32_UINT) {
    { ++direct_resolve_fail_[7]; return false; }
  }
  bool base_outdated;
  {
    auto watch_lock = GetSharedMemory().AcquireLock();
    base_outdated = texture->IsBaseOutdated(watch_lock);
  }

  // Tiled addressing is translation invariant in 32x32 macro tiles, so the resolve base is a macro
  // tile corner of the texture. Find it, then spot check that the mapping holds.
  const i32 delta = i32(copy_dest_base - texture_base);
  const u32 texture_width = key.GetWidth(), texture_height = key.GetHeight();
  i32 x0 = -1, y0 = -1;
  for (u32 y = 0; y < texture_height && x0 < 0; y += 32) {
    for (u32 x = 0; x < pitch; x += 32) {
      if (xenos::GetTiledOffset2D(i32(x), i32(y), pitch, 2) == delta) {
        x0 = i32(x);
        y0 = i32(y);
        break;
      }
    }
  }
  if (x0 < 0) {
    { ++direct_resolve_fail_[9]; return false; }
  }
  const i32 dx = x0 + i32(dest_offset_x), dy = y0 + i32(dest_offset_y);
  // A stale texture becomes valid when resolves within one frame have rewritten all of it. Until
  // then, partial writes also go through the full resolve, so guest memory stays correct.
  const bool write_through =
      base_outdated && !(dx == 0 && dy == 0 && width >= texture_width && height >= texture_height);
  // Resolve rectangles are 8-pixel aligned; the overhang is pitch padding inside this texture's
  // own memory (checked above), so it is clipped.
  if (u32(dx) >= texture_width || u32(dy) >= texture_height) {
    { ++direct_resolve_fail_[10]; return false; }
  }
  width = std::min(width, texture_width - u32(dx));
  height = std::min(height, texture_height - u32(dy));
  const i32 probes[][2] = {{0, 0}, {1, 1}, {7, 9}, {33, 17}, {i32(width) - 1, i32(height) - 1}};
  for (const auto& p : probes) {
    i32 rx = i32(dest_offset_x) + p[0], ry = i32(dest_offset_y) + p[1];
    if (xenos::GetTiledOffset2D(dx + p[0], dy + p[1], pitch, 2) !=
        delta + xenos::GetTiledOffset2D(rx, ry, pitch, 2)) {
      { ++direct_resolve_fail_[11]; return false; }
    }
  }
  bool complete = true;
  if (write_through) {
    const u32 tiles_x = (texture_width + 31) >> 5, tiles_y = (texture_height + 31) >> 5;
    std::vector<bool>& coverage = vulkan_texture.direct_resolve_coverage;
    const u64 frame = command_processor_.GetCurrentFrame();
    if (vulkan_texture.direct_resolve_coverage_frame != frame ||
        coverage.size() != size_t(tiles_x) * tiles_y) {
      coverage.assign(size_t(tiles_x) * tiles_y, false);
      vulkan_texture.direct_resolve_coverage_frame = frame;
    }
    // Only tiles the rectangle covers entirely (up to the texture edge) count.
    for (u32 ty = 0; ty < tiles_y; ++ty) {
      for (u32 tx = 0; tx < tiles_x; ++tx) {
        const u32 x0t = tx << 5, y0t = ty << 5;
        const u32 x1t = std::min(x0t + 32, texture_width), y1t = std::min(y0t + 32, texture_height);
        if (x0t >= u32(dx) && y0t >= u32(dy) && x1t <= u32(dx) + width &&
            y1t <= u32(dy) + height) {
          coverage[size_t(ty) * tiles_x + tx] = true;
        }
      }
    }
    complete = std::find(coverage.begin(), coverage.end(), false) == coverage.end();
    aliased_out = true;
  }
  VkDescriptorSet dst_set = vulkan_texture.GetOrCreateDirectStorageDescriptorSet(0);
  if (dst_set == VK_NULL_HANDLE) {
    { ++direct_resolve_fail_[12]; return false; }
  }

  vulkan_texture.MarkAsUsed();
  command_processor_.PushImageMemoryBarrier(
      src_image,
      gpu::vulkan::objects::BuildSubresourceRange(
          is_depth ? (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)
                   : VK_IMAGE_ASPECT_COLOR_BIT),
      src_stage_mask_inout, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, src_access_mask_inout,
      VK_ACCESS_SHADER_READ_BIT, src_layout_inout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
  src_stage_mask_inout = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
  src_access_mask_inout = VK_ACCESS_SHADER_READ_BIT;
  src_layout_inout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  VulkanTexture::Usage old_usage =
      vulkan_texture.SetUsage(VulkanTexture::Usage::kComputeStorageWrite);
  VkPipelineStageFlags dst_src_stage, dst_dst_stage;
  VkAccessFlags dst_src_access, dst_dst_access;
  VkImageLayout dst_old_layout, dst_new_layout;
  GetTextureUsageMasks(old_usage, dst_src_stage, dst_src_access, dst_old_layout);
  GetTextureUsageMasks(VulkanTexture::Usage::kComputeStorageWrite, dst_dst_stage, dst_dst_access,
                       dst_new_layout);
  command_processor_.PushImageMemoryBarrier(
      vulkan_texture.GetImage(), gpu::vulkan::objects::BuildSubresourceRange(), dst_src_stage,
      dst_dst_stage, dst_src_access, dst_dst_access, dst_old_layout, dst_new_layout);
  command_processor_.SubmitBarriers(true);

  DeferredCommandBuffer& command_buffer = command_processor_.GetDeferredCommandBuffer();
  command_processor_.BindExternalComputePipeline(direct_resolve_pipeline_[kind]);
  VkDescriptorSet sets[2] = {dst_set, src_descriptor_set};
  command_buffer.CmdVkBindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE,
                                         direct_resolve_layout_[kind], 0, 2, sets, 0, nullptr);
  u32 constants[7] = {src_x, src_y, u32(dx), u32(dy), width, height, swap ? 1u : 0u};
  command_buffer.CmdVkPushConstants(direct_resolve_layout_[kind], VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                    sizeof(constants), constants);
  command_buffer.CmdVkDispatch((width + 7) / 8, (height + 7) / 8, 1);

  if (aliased_out) {
    target_out = complete ? static_cast<Texture*>(&vulkan_texture) : nullptr;
  } else {
    if (overlapping.size() > 1) {
      // Aliases go stale (they reload guest memory, which this skips), the target stays valid.
      MarkRangeAsResolved(dest_start, dest_length);
    }
    MarkTextureBaseDirectlyResolved(vulkan_texture);
  }
  return true;
}

void VulkanTextureCache::MarkDirectResolveTargetUpToDate(void* texture) {
  if (texture) {
    MarkTextureBaseDirectlyResolved(*static_cast<Texture*>(texture));
  }
}

void VulkanTextureCache::UseScaledResolveBufferForWrite(u64 written_start_scaled,
                                                        u64 written_length_scaled) {
  if (!scaled_resolve_buffer_) {
    return;
  }
  if (written_start_scaled > scaled_resolve_buffer_size_) {
    written_start_scaled = scaled_resolve_buffer_size_;
  }
  written_length_scaled =
      std::min(written_length_scaled, scaled_resolve_buffer_size_ - written_start_scaled);

  if (scaled_resolve_last_usage_write_ && scaled_resolve_last_written_range_.second) {
    VkPipelineStageFlags stage_mask;
    VkAccessFlags access_mask;
    GetScaledResolveUsageMasks(stage_mask, access_mask, true);
    command_processor_.PushBufferMemoryBarrier(
        scaled_resolve_buffer_, static_cast<VkDeviceSize>(scaled_resolve_last_written_range_.first),
        static_cast<VkDeviceSize>(scaled_resolve_last_written_range_.second), stage_mask,
        stage_mask, access_mask, access_mask, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
        false);
  } else if (!scaled_resolve_last_usage_write_) {
    VkPipelineStageFlags src_stage_mask, dst_stage_mask;
    VkAccessFlags src_access_mask, dst_access_mask;
    GetScaledResolveUsageMasks(src_stage_mask, src_access_mask, false);
    GetScaledResolveUsageMasks(dst_stage_mask, dst_access_mask, true);
    command_processor_.PushBufferMemoryBarrier(
        scaled_resolve_buffer_, 0, VK_WHOLE_SIZE, src_stage_mask, dst_stage_mask, src_access_mask,
        dst_access_mask, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, false);
    scaled_resolve_last_usage_write_ = true;
  }

  scaled_resolve_last_written_range_ = std::make_pair(written_start_scaled, written_length_scaled);
}

bool VulkanTextureCache::Initialize() {
  const gpu::vulkan::VulkanDevice* const vulkan_device = command_processor_.GetVulkanDevice();
  const gpu::vulkan::VulkanInstance::Functions& ifn =
      vulkan_device->GetVulkanInstance()->GetFunctions();
  const VkPhysicalDevice physical_device = vulkan_device->GetPhysicalDevice();
  const gpu::vulkan::VulkanDevice::Functions& dfn = vulkan_device->GetFunctions();
  const VkDevice device = vulkan_device->GetDevice();
  const gpu::vulkan::VulkanDevice::Properties& device_properties = vulkan_device->GetProperties();

  vma_allocator_ = gpu::vulkan::CreateVMAAllocator(vulkan_device, true);
  if (vma_allocator_ == VK_NULL_HANDLE) {
    return false;
  }

  if (IsDrawResolutionScaled() && !InitializeScaledResolveBuffer()) {
    return false;
  }

  for (size_t i = 0; i < rex::CountOf(host_formats_); ++i) {
    host_formats_[i] = kBestHostFormats[i];
  }

  constexpr VkFormatFeatureFlags kLinearFilterFeatures =
      VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
  VkFormatProperties r16_unorm_properties;
  ifn.vkGetPhysicalDeviceFormatProperties(physical_device, VK_FORMAT_R16_UNORM,
                                          &r16_unorm_properties);
  VkFormatProperties r16_snorm_properties;
  ifn.vkGetPhysicalDeviceFormatProperties(physical_device, VK_FORMAT_R16_SNORM,
                                          &r16_snorm_properties);
  VkFormatProperties r16g16_unorm_properties;
  ifn.vkGetPhysicalDeviceFormatProperties(physical_device, VK_FORMAT_R16G16_UNORM,
                                          &r16g16_unorm_properties);
  VkFormatProperties r16g16_snorm_properties;
  ifn.vkGetPhysicalDeviceFormatProperties(physical_device, VK_FORMAT_R16G16_SNORM,
                                          &r16g16_snorm_properties);
  VkFormatProperties r16g16b16a16_unorm_properties;
  ifn.vkGetPhysicalDeviceFormatProperties(physical_device, VK_FORMAT_R16G16B16A16_UNORM,
                                          &r16g16b16a16_unorm_properties);
  VkFormatProperties r16g16b16a16_snorm_properties;
  ifn.vkGetPhysicalDeviceFormatProperties(physical_device, VK_FORMAT_R16G16B16A16_SNORM,
                                          &r16g16b16a16_snorm_properties);
  VkFormatProperties r16g16b16a16_sfloat_properties;
  ifn.vkGetPhysicalDeviceFormatProperties(physical_device, VK_FORMAT_R16G16B16A16_SFLOAT,
                                          &r16g16b16a16_sfloat_properties);
  VkFormatProperties format_properties;
  HostFormatPair& host_format_gbgr =
      host_formats_[std::to_underlying(xenos::TextureFormat::k_Cr_Y1_Cb_Y0_REP)];
  REX_ASSERT(host_format_gbgr.format_unsigned.format == VK_FORMAT_G8B8G8R8_422_UNORM_KHR);
  REX_ASSERT(host_format_gbgr.format_signed.format == VK_FORMAT_UNDEFINED);
  ifn.vkGetPhysicalDeviceFormatProperties(physical_device, VK_FORMAT_G8B8G8R8_422_UNORM_KHR,
                                          &format_properties);
  if ((format_properties.optimalTilingFeatures & kLinearFilterFeatures) != kLinearFilterFeatures) {
    host_format_gbgr.format_unsigned.load_shader = kLoadShaderIndexGBGR8ToRGB8;
    host_format_gbgr.format_unsigned.format = VK_FORMAT_R8G8B8A8_UNORM;
    host_format_gbgr.format_unsigned.block_compressed = false;
    host_format_gbgr.unsigned_signed_compatible = false;
  }
  HostFormatPair& host_format_bgrg =
      host_formats_[std::to_underlying(xenos::TextureFormat::k_Y1_Cr_Y0_Cb_REP)];
  REX_ASSERT(host_format_bgrg.format_unsigned.format == VK_FORMAT_B8G8R8G8_422_UNORM_KHR);
  REX_ASSERT(host_format_bgrg.format_signed.format == VK_FORMAT_UNDEFINED);
  ifn.vkGetPhysicalDeviceFormatProperties(physical_device, VK_FORMAT_B8G8R8G8_422_UNORM_KHR,
                                          &format_properties);
  if ((format_properties.optimalTilingFeatures & kLinearFilterFeatures) != kLinearFilterFeatures) {
    host_format_bgrg.format_unsigned.load_shader = kLoadShaderIndexBGRG8ToRGB8;
    host_format_bgrg.format_unsigned.format = VK_FORMAT_R8G8B8A8_UNORM;
    host_format_bgrg.format_unsigned.block_compressed = false;
    host_format_bgrg.unsigned_signed_compatible = false;
  }
  HostFormatPair& host_format_r5g6b5 =
      host_formats_[std::to_underlying(xenos::TextureFormat::k_5_6_5)];
  REX_ASSERT(host_format_r5g6b5.format_unsigned.format == VK_FORMAT_R5G6B5_UNORM_PACK16);
  ifn.vkGetPhysicalDeviceFormatProperties(physical_device, VK_FORMAT_R5G6B5_UNORM_PACK16,
                                          &format_properties);
  if ((format_properties.optimalTilingFeatures & kLinearFilterFeatures) != kLinearFilterFeatures) {
    host_format_r5g6b5.format_unsigned.load_shader = kLoadShaderIndexR5G6B5ToRGBA8;
    host_format_r5g6b5.format_unsigned.format = VK_FORMAT_R8G8B8A8_UNORM;
    host_format_r5g6b5.format_unsigned.block_compressed = false;
    host_format_r5g6b5.unsigned_signed_compatible = false;
  }
  // MoltenVK lacks B4G4R4A4 sampling on some Metal devices, so RGBA4 expands to RGBA8.
  HostFormatPair& host_format_rgba4 =
      host_formats_[std::to_underlying(xenos::TextureFormat::k_4_4_4_4)];
  REX_ASSERT(host_format_rgba4.format_unsigned.format == VK_FORMAT_B4G4R4A4_UNORM_PACK16);
  ifn.vkGetPhysicalDeviceFormatProperties(physical_device, VK_FORMAT_B4G4R4A4_UNORM_PACK16,
                                          &format_properties);
  if ((format_properties.optimalTilingFeatures & kLinearFilterFeatures) != kLinearFilterFeatures) {
    host_format_rgba4.format_unsigned.load_shader = kLoadShaderIndexRGBA4ToRGBA8;
    host_format_rgba4.format_unsigned.format = VK_FORMAT_R8G8B8A8_UNORM;
    host_format_rgba4.format_unsigned.block_compressed = false;
    host_format_rgba4.unsigned_signed_compatible = false;
  }
  // Without filterable RGBA16 UNORM, 10_11_11 decodes to it and converts to float16 in place.
  bool rgba16_norm_filterable =
      (r16g16b16a16_unorm_properties.optimalTilingFeatures & kLinearFilterFeatures) ==
          kLinearFilterFeatures &&
      (r16g16b16a16_snorm_properties.optimalTilingFeatures & kLinearFilterFeatures) ==
          kLinearFilterFeatures;
  bool rgba16_float_filterable = (r16g16b16a16_sfloat_properties.optimalTilingFeatures &
                                  kLinearFilterFeatures) == kLinearFilterFeatures;
  if (!rgba16_norm_filterable) {
    if (!rgba16_float_filterable) {
      REXGPU_FAIL(false,
                  "VulkanTextureCache: Neither normalized nor float16 RGBA16 formats are linearly "
                  "filterable for 10_11_11/11_11_10 texture fallback");
    }
    REXGPU_WARN("VulkanTextureCache: Using RGBA16 float fallback for 10_11_11 / 11_11_10 textures");
    constexpr std::array<xenos::TextureFormat, 4> kR10G11B11Formats = {
        xenos::TextureFormat::k_10_11_11,
        xenos::TextureFormat::k_11_11_10,
        xenos::TextureFormat::k_10_11_11_AS_16_16_16_16,
        xenos::TextureFormat::k_11_11_10_AS_16_16_16_16,
    };
    for (xenos::TextureFormat format : kR10G11B11Formats) {
      HostFormatPair& host_format = host_formats_[static_cast<u32>(format)];
      REX_ASSERT(host_format.format_unsigned.format == VK_FORMAT_R16G16B16A16_UNORM);
      REX_ASSERT(host_format.format_signed.format == VK_FORMAT_R16G16B16A16_SNORM);
      host_format.format_unsigned.format = VK_FORMAT_R16G16B16A16_SFLOAT;
      host_format.format_signed.format = VK_FORMAT_R16G16B16A16_SFLOAT;
      // Different source signednesses need separate decoded data.
      host_format.unsigned_signed_compatible = false;
    }
  }
  // textureCompressionBC is not checked because devices may expose some BC formats without it.
  HostFormatPair& host_format_dxt1 =
      host_formats_[std::to_underlying(xenos::TextureFormat::k_DXT1)];
  REX_ASSERT(host_format_dxt1.format_unsigned.format == VK_FORMAT_BC1_RGBA_UNORM_BLOCK);
  ifn.vkGetPhysicalDeviceFormatProperties(physical_device, VK_FORMAT_BC1_RGBA_UNORM_BLOCK,
                                          &format_properties);
  if ((format_properties.optimalTilingFeatures & kLinearFilterFeatures) != kLinearFilterFeatures) {
    host_format_dxt1.format_unsigned.load_shader = kLoadShaderIndexDXT1ToRGBA8;
    host_format_dxt1.format_unsigned.format = VK_FORMAT_R8G8B8A8_UNORM;
    host_format_dxt1.format_unsigned.block_compressed = false;
    host_formats_[std::to_underlying(xenos::TextureFormat::k_DXT1_AS_16_16_16_16)] =
        host_format_dxt1;
  }
  HostFormatPair& host_format_dxt2_3 =
      host_formats_[std::to_underlying(xenos::TextureFormat::k_DXT2_3)];
  REX_ASSERT(host_format_dxt2_3.format_unsigned.format == VK_FORMAT_BC2_UNORM_BLOCK);
  ifn.vkGetPhysicalDeviceFormatProperties(physical_device, VK_FORMAT_BC2_UNORM_BLOCK,
                                          &format_properties);
  if ((format_properties.optimalTilingFeatures & kLinearFilterFeatures) != kLinearFilterFeatures) {
    host_format_dxt2_3.format_unsigned.load_shader = kLoadShaderIndexDXT3ToRGBA8;
    host_format_dxt2_3.format_unsigned.format = VK_FORMAT_R8G8B8A8_UNORM;
    host_format_dxt2_3.format_unsigned.block_compressed = false;
    host_formats_[std::to_underlying(xenos::TextureFormat::k_DXT2_3_AS_16_16_16_16)] =
        host_format_dxt2_3;
  }
  HostFormatPair& host_format_dxt4_5 =
      host_formats_[std::to_underlying(xenos::TextureFormat::k_DXT4_5)];
  REX_ASSERT(host_format_dxt4_5.format_unsigned.format == VK_FORMAT_BC3_UNORM_BLOCK);
  ifn.vkGetPhysicalDeviceFormatProperties(physical_device, VK_FORMAT_BC3_UNORM_BLOCK,
                                          &format_properties);
  if ((format_properties.optimalTilingFeatures & kLinearFilterFeatures) != kLinearFilterFeatures) {
    host_format_dxt4_5.format_unsigned.load_shader = kLoadShaderIndexDXT5ToRGBA8;
    host_format_dxt4_5.format_unsigned.format = VK_FORMAT_R8G8B8A8_UNORM;
    host_format_dxt4_5.format_unsigned.block_compressed = false;
    host_formats_[std::to_underlying(xenos::TextureFormat::k_DXT4_5_AS_16_16_16_16)] =
        host_format_dxt4_5;
  }
  HostFormatPair& host_format_dxn = host_formats_[std::to_underlying(xenos::TextureFormat::k_DXN)];
  REX_ASSERT(host_format_dxn.format_unsigned.format == VK_FORMAT_BC5_UNORM_BLOCK);
  ifn.vkGetPhysicalDeviceFormatProperties(physical_device, VK_FORMAT_BC5_UNORM_BLOCK,
                                          &format_properties);
  if ((format_properties.optimalTilingFeatures & kLinearFilterFeatures) != kLinearFilterFeatures) {
    host_format_dxn.format_unsigned.load_shader = kLoadShaderIndexDXNToRG8;
    host_format_dxn.format_unsigned.format = VK_FORMAT_R8G8_UNORM;
    host_format_dxn.format_unsigned.block_compressed = false;
  }
  HostFormatPair& host_format_dxt5a =
      host_formats_[std::to_underlying(xenos::TextureFormat::k_DXT5A)];
  REX_ASSERT(host_format_dxt5a.format_unsigned.format == VK_FORMAT_BC4_UNORM_BLOCK);
  ifn.vkGetPhysicalDeviceFormatProperties(physical_device, VK_FORMAT_BC4_UNORM_BLOCK,
                                          &format_properties);
  if ((format_properties.optimalTilingFeatures & kLinearFilterFeatures) != kLinearFilterFeatures) {
    host_format_dxt5a.format_unsigned.load_shader = kLoadShaderIndexDXT5AToR8;
    host_format_dxt5a.format_unsigned.format = VK_FORMAT_R8_UNORM;
    host_format_dxt5a.format_unsigned.block_compressed = false;
  }
  // These formats have no signed sampling path.
  constexpr std::array<xenos::TextureFormat, 19> kSignedUnsupportedFormats = {
      xenos::TextureFormat::k_1_5_5_5,
      xenos::TextureFormat::k_5_6_5,
      xenos::TextureFormat::k_6_5_5,
      xenos::TextureFormat::k_2_10_10_10,
      xenos::TextureFormat::k_Cr_Y1_Cb_Y0_REP,
      xenos::TextureFormat::k_Y1_Cr_Y0_Cb_REP,
      xenos::TextureFormat::k_4_4_4_4,
      xenos::TextureFormat::k_DXT1,
      xenos::TextureFormat::k_DXT2_3,
      xenos::TextureFormat::k_DXT4_5,
      xenos::TextureFormat::k_DXN,
      xenos::TextureFormat::k_DXT5A,
      xenos::TextureFormat::k_CTX1,
      xenos::TextureFormat::k_DXT1_AS_16_16_16_16,
      xenos::TextureFormat::k_DXT2_3_AS_16_16_16_16,
      xenos::TextureFormat::k_DXT4_5_AS_16_16_16_16,
      xenos::TextureFormat::k_2_10_10_10_AS_16_16_16_16,
      xenos::TextureFormat::k_DXT3A,
      xenos::TextureFormat::k_DXT3A_AS_1_1_1_1,
  };
  for (xenos::TextureFormat format : kSignedUnsupportedFormats) {
    HostFormatPair& host_format = host_formats_[static_cast<u32>(format)];
    host_format.format_signed.load_shader = kLoadShaderIndexUnknown;
    host_format.format_signed.format = VK_FORMAT_UNDEFINED;
    host_format.format_signed.linear_filterable = false;
    host_format.unsigned_signed_compatible = false;
  }
  // 16 bit UNORM and SNORM are optional, the mandatory filterable SFLOAT is the fallback.
  VkFormatFeatureFlags norm16_required_features = kLinearFilterFeatures;
  HostFormatPair& host_format_16 = host_formats_[std::to_underlying(xenos::TextureFormat::k_16)];
  REX_ASSERT(host_format_16.format_unsigned.format == VK_FORMAT_R16_UNORM);
  if ((r16_unorm_properties.optimalTilingFeatures & norm16_required_features) !=
      norm16_required_features) {
    host_format_16.format_unsigned.load_shader = kLoadShaderIndexR16UNormToFloat;
    host_format_16.format_unsigned.format = VK_FORMAT_R16_SFLOAT;
  }
  REX_ASSERT(host_format_16.format_signed.format == VK_FORMAT_R16_SNORM);
  if ((r16_snorm_properties.optimalTilingFeatures & norm16_required_features) !=
      norm16_required_features) {
    host_format_16.format_signed.load_shader = kLoadShaderIndexR16SNormToFloat;
    host_format_16.format_signed.format = VK_FORMAT_R16_SFLOAT;
  }
  host_format_16.unsigned_signed_compatible =
      (host_format_16.format_unsigned.format == VK_FORMAT_R16_UNORM &&
       host_format_16.format_signed.format == VK_FORMAT_R16_SNORM) ||
      (host_format_16.format_unsigned.format == VK_FORMAT_R16_SFLOAT &&
       host_format_16.format_signed.format == VK_FORMAT_R16_SFLOAT);
  HostFormatPair& host_format_16_16 =
      host_formats_[std::to_underlying(xenos::TextureFormat::k_16_16)];
  REX_ASSERT(host_format_16_16.format_unsigned.format == VK_FORMAT_R16G16_UNORM);
  if ((r16g16_unorm_properties.optimalTilingFeatures & norm16_required_features) !=
      norm16_required_features) {
    host_format_16_16.format_unsigned.load_shader = kLoadShaderIndexRG16UNormToFloat;
    host_format_16_16.format_unsigned.format = VK_FORMAT_R16G16_SFLOAT;
  }
  REX_ASSERT(host_format_16_16.format_signed.format == VK_FORMAT_R16G16_SNORM);
  if ((r16g16_snorm_properties.optimalTilingFeatures & norm16_required_features) !=
      norm16_required_features) {
    host_format_16_16.format_signed.load_shader = kLoadShaderIndexRG16SNormToFloat;
    host_format_16_16.format_signed.format = VK_FORMAT_R16G16_SFLOAT;
  }
  host_format_16_16.unsigned_signed_compatible =
      (host_format_16_16.format_unsigned.format == VK_FORMAT_R16G16_UNORM &&
       host_format_16_16.format_signed.format == VK_FORMAT_R16G16_SNORM) ||
      (host_format_16_16.format_unsigned.format == VK_FORMAT_R16G16_SFLOAT &&
       host_format_16_16.format_signed.format == VK_FORMAT_R16G16_SFLOAT);
  HostFormatPair& host_format_16_16_16_16 =
      host_formats_[std::to_underlying(xenos::TextureFormat::k_16_16_16_16)];
  REX_ASSERT(host_format_16_16_16_16.format_unsigned.format == VK_FORMAT_R16G16B16A16_UNORM);
  if ((r16g16b16a16_unorm_properties.optimalTilingFeatures & norm16_required_features) !=
      norm16_required_features) {
    host_format_16_16_16_16.format_unsigned.load_shader = kLoadShaderIndexRGBA16UNormToFloat;
    host_format_16_16_16_16.format_unsigned.format = VK_FORMAT_R16G16B16A16_SFLOAT;
  }
  REX_ASSERT(host_format_16_16_16_16.format_signed.format == VK_FORMAT_R16G16B16A16_SNORM);
  if ((r16g16b16a16_snorm_properties.optimalTilingFeatures & norm16_required_features) !=
      norm16_required_features) {
    host_format_16_16_16_16.format_signed.load_shader = kLoadShaderIndexRGBA16SNormToFloat;
    host_format_16_16_16_16.format_signed.format = VK_FORMAT_R16G16B16A16_SFLOAT;
  }
  host_format_16_16_16_16.unsigned_signed_compatible =
      (host_format_16_16_16_16.format_unsigned.format == VK_FORMAT_R16G16B16A16_UNORM &&
       host_format_16_16_16_16.format_signed.format == VK_FORMAT_R16G16B16A16_SNORM) ||
      (host_format_16_16_16_16.format_unsigned.format == VK_FORMAT_R16G16B16A16_SFLOAT &&
       host_format_16_16_16_16.format_signed.format == VK_FORMAT_R16G16B16A16_SFLOAT);

  for (size_t i = 0; i < rex::CountOf(host_formats_); ++i) {
    HostFormatPair& host_format = host_formats_[i];
    // load_shader is uninitialized for tail formats and kLoadShaderIndexUnknown may be nonzero.
    if (host_format.format_unsigned.format == VK_FORMAT_UNDEFINED) {
      host_format.format_unsigned.load_shader = kLoadShaderIndexUnknown;
    }
    REX_ASSERT(!(host_format.format_unsigned.load_shader == kLoadShaderIndexUnknown &&
                 host_format.format_unsigned.format != VK_FORMAT_UNDEFINED));
    if (host_format.format_unsigned.load_shader == kLoadShaderIndexUnknown) {
      host_format.format_unsigned.format = VK_FORMAT_UNDEFINED;
      host_format.format_unsigned.linear_filterable = false;
    }
    if (host_format.format_signed.format == VK_FORMAT_UNDEFINED) {
      host_format.format_signed.load_shader = kLoadShaderIndexUnknown;
    }
    REX_ASSERT(!(host_format.format_signed.load_shader == kLoadShaderIndexUnknown &&
                 host_format.format_signed.format != VK_FORMAT_UNDEFINED));
    if (host_format.format_signed.load_shader == kLoadShaderIndexUnknown) {
      host_format.format_signed.format = VK_FORMAT_UNDEFINED;
      host_format.format_signed.linear_filterable = false;
    }

    if (host_format.format_unsigned.format != VK_FORMAT_UNDEFINED) {
      ifn.vkGetPhysicalDeviceFormatProperties(physical_device, host_format.format_unsigned.format,
                                              &format_properties);
      if (format_properties.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) {
        host_format.format_unsigned.linear_filterable =
            (format_properties.optimalTilingFeatures &
             VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) != 0;
        host_format.format_unsigned.storage_image_supported =
            (format_properties.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0;
      } else {
        host_format.format_unsigned.format = VK_FORMAT_UNDEFINED;
        host_format.format_unsigned.load_shader = kLoadShaderIndexUnknown;
        host_format.format_unsigned.linear_filterable = false;
        host_format.format_unsigned.storage_image_supported = false;
      }
    }
    if (host_format.format_signed.format != VK_FORMAT_UNDEFINED) {
      ifn.vkGetPhysicalDeviceFormatProperties(physical_device, host_format.format_signed.format,
                                              &format_properties);
      if (format_properties.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) {
        host_format.format_signed.linear_filterable =
            (format_properties.optimalTilingFeatures &
             VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) != 0;
        host_format.format_signed.storage_image_supported =
            (format_properties.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0;
      } else {
        host_format.format_signed.format = VK_FORMAT_UNDEFINED;
        host_format.format_signed.load_shader = kLoadShaderIndexUnknown;
        host_format.format_signed.linear_filterable = false;
        host_format.format_signed.storage_image_supported = false;
      }
    }

    const HostFormatPair& best_host_format = kBestHostFormats[i];
    const char* guest_format_name =
        xenos::FormatInfo::Get(static_cast<xenos::TextureFormat>(i))->name;
    if (best_host_format.format_unsigned.format != VK_FORMAT_UNDEFINED) {
      REX_ASSERT(guest_format_name != nullptr);
      if (host_format.format_unsigned.format != VK_FORMAT_UNDEFINED) {
        if (host_format.format_unsigned.format != best_host_format.format_unsigned.format) {
          REXGPU_INFO(
              "VulkanTextureCache: Format {} (unsigned) is supported via a "
              "fallback format (using the Vulkan format {} instead of the "
              "preferred {})",
              guest_format_name, static_cast<u32>(host_format.format_unsigned.format),
              static_cast<u32>(best_host_format.format_unsigned.format));
        }
      } else {
        REXGPU_INFO(
            "VulkanTextureCache: Format {} (unsigned) is not supported by the "
            "device (preferred Vulkan format is {})",
            guest_format_name, static_cast<u32>(best_host_format.format_unsigned.format));
      }
    }
    if (best_host_format.format_signed.format != VK_FORMAT_UNDEFINED) {
      REX_ASSERT(guest_format_name != nullptr);
      if (host_format.format_signed.format != VK_FORMAT_UNDEFINED) {
        if (host_format.format_signed.format != best_host_format.format_signed.format) {
          REXGPU_INFO(
              "VulkanTextureCache: Format {} (signed) is supported via a "
              "fallback format (using the Vulkan format {} instead of the "
              "preferred {})",
              guest_format_name, static_cast<u32>(host_format.format_signed.format),
              static_cast<u32>(best_host_format.format_signed.format));
        }
      } else {
        REXGPU_INFO(
            "VulkanTextureCache: Format {} (signed) is not supported by the "
            "device (preferred Vulkan format is {})",
            guest_format_name, static_cast<u32>(best_host_format.format_signed.format));
      }
    }

    // Different load shaders need different data, so signednesses cannot share the image.
    if (host_format.format_unsigned.format != VK_FORMAT_UNDEFINED &&
        host_format.format_signed.format != VK_FORMAT_UNDEFINED) {
      if (host_format.format_unsigned.load_shader == host_format.format_signed.load_shader) {
        if (host_format.format_unsigned.format == host_format.format_signed.format) {
          host_format.unsigned_signed_compatible = true;
        }
      } else {
        host_format.unsigned_signed_compatible = false;
      }
      // Formats in one compatibility class must have the same block size.
      REX_ASSERT(!(host_format.unsigned_signed_compatible &&
                   host_format.format_unsigned.block_compressed !=
                       host_format.format_signed.block_compressed));
      if (host_format.unsigned_signed_compatible &&
          host_format.format_unsigned.block_compressed !=
              host_format.format_signed.block_compressed) {
        host_format.unsigned_signed_compatible = false;
      }
    } else {
      host_format.unsigned_signed_compatible = false;
    }
  }

  VkDescriptorSetLayout load_descriptor_set_layouts[kLoadDescriptorSetCount] = {};
  VkDescriptorSetLayout load_descriptor_set_layout_storage_buffer =
      command_processor_.GetSingleTransientDescriptorLayout(
          VulkanCommandProcessor::SingleTransientDescriptorLayout ::kStorageBufferCompute);
  REX_ASSERT(load_descriptor_set_layout_storage_buffer != VK_NULL_HANDLE);
  load_descriptor_set_layouts[kLoadDescriptorSetIndexDestination] =
      load_descriptor_set_layout_storage_buffer;
  load_descriptor_set_layouts[kLoadDescriptorSetIndexSource] =
      load_descriptor_set_layout_storage_buffer;
  VkPushConstantRange load_pipeline_layout_push_constant_range;
  load_pipeline_layout_push_constant_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  load_pipeline_layout_push_constant_range.offset = 0;
  load_pipeline_layout_push_constant_range.size = sizeof(LoadConstants);
  VkPipelineLayoutCreateInfo load_pipeline_layout_create_info;
  load_pipeline_layout_create_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  load_pipeline_layout_create_info.pNext = nullptr;
  load_pipeline_layout_create_info.flags = 0;
  load_pipeline_layout_create_info.setLayoutCount = kLoadDescriptorSetCount;
  load_pipeline_layout_create_info.pSetLayouts = load_descriptor_set_layouts;
  load_pipeline_layout_create_info.pushConstantRangeCount = 1;
  load_pipeline_layout_create_info.pPushConstantRanges = &load_pipeline_layout_push_constant_range;
  if (dfn.vkCreatePipelineLayout(device, &load_pipeline_layout_create_info, nullptr,
                                 &load_pipeline_layout_)) {
    REXGPU_FAIL(false, "VulkanTextureCache: Failed to create the texture load pipeline layout");
  }

  bool load_shaders_needed[kLoadShaderCount] = {};
  auto mark_host_format_pair_load_shaders_needed = [&](const HostFormatPair& host_format_pair) {
    if (host_format_pair.format_unsigned.load_shader != kLoadShaderIndexUnknown) {
      load_shaders_needed[host_format_pair.format_unsigned.load_shader] = true;
    }
    if (host_format_pair.format_signed.load_shader != kLoadShaderIndexUnknown) {
      load_shaders_needed[host_format_pair.format_signed.load_shader] = true;
    }
  };
  for (const auto& host_format : host_formats_) {
    mark_host_format_pair_load_shaders_needed(host_format);
  }
  mark_host_format_pair_load_shaders_needed(kHostFormatGBGRUnaligned);
  mark_host_format_pair_load_shaders_needed(kHostFormatBGRGUnaligned);
  mark_host_format_pair_load_shaders_needed(kHostFormatDXT1Unaligned);
  mark_host_format_pair_load_shaders_needed(kHostFormatDXT23Unaligned);
  mark_host_format_pair_load_shaders_needed(kHostFormatDXT45Unaligned);
  mark_host_format_pair_load_shaders_needed(kHostFormatDXNUnaligned);
  mark_host_format_pair_load_shaders_needed(kHostFormatDXT5AUnaligned);

  std::pair<const u32*, size_t> load_shader_code[kLoadShaderCount] = {};
  load_shader_code[kLoadShaderIndex8bpb] =
      std::make_pair(shaders::kTextureLoad8BPBCS, sizeof(shaders::kTextureLoad8BPBCS));
  load_shader_code[kLoadShaderIndex16bpb] =
      std::make_pair(shaders::kTextureLoad16BPBCS, sizeof(shaders::kTextureLoad16BPBCS));
  load_shader_code[kLoadShaderIndex32bpb] =
      std::make_pair(shaders::kTextureLoad32BPBCS, sizeof(shaders::kTextureLoad32BPBCS));
  load_shader_code[kLoadShaderIndex64bpb] =
      std::make_pair(shaders::kTextureLoad64BPBCS, sizeof(shaders::kTextureLoad64BPBCS));
  load_shader_code[kLoadShaderIndex128bpb] =
      std::make_pair(shaders::kTextureLoad128BPBCS, sizeof(shaders::kTextureLoad128BPBCS));
  load_shader_code[kLoadShaderIndexR5G5B5A1ToB5G5R5A1] = std::make_pair(
      shaders::kTextureLoadR5G5B5A1B5G5R5A1CS, sizeof(shaders::kTextureLoadR5G5B5A1B5G5R5A1CS));
  load_shader_code[kLoadShaderIndexR5G6B5ToB5G6R5] = std::make_pair(
      shaders::kTextureLoadR5G6B5B5G6R5CS, sizeof(shaders::kTextureLoadR5G6B5B5G6R5CS));
  load_shader_code[kLoadShaderIndexR5G6B5ToRGBA8] = std::make_pair(
      shaders::kTextureLoadR5G6B5RGBA8CS, sizeof(shaders::kTextureLoadR5G6B5RGBA8CS));
  load_shader_code[kLoadShaderIndexR5G5B6ToB5G6R5WithRBGASwizzle] =
      std::make_pair(shaders::kTextureLoadR5G5B6B5G6R5SwizzleRBGACS,
                     sizeof(shaders::kTextureLoadR5G5B6B5G6R5SwizzleRBGACS));
  load_shader_code[kLoadShaderIndexRGBA4ToARGB4] = std::make_pair(
      shaders::kTextureLoadR4G4B4A4A4R4G4B4CS, sizeof(shaders::kTextureLoadR4G4B4A4A4R4G4B4CS));
  load_shader_code[kLoadShaderIndexRGBA4ToRGBA8] = std::make_pair(
      shaders::kTextureLoadR4G4B4A4RGBA8CS, sizeof(shaders::kTextureLoadR4G4B4A4RGBA8CS));
  load_shader_code[kLoadShaderIndexGBGR8ToRGB8] =
      std::make_pair(shaders::kTextureLoadGBGR8RGB8CS, sizeof(shaders::kTextureLoadGBGR8RGB8CS));
  load_shader_code[kLoadShaderIndexBGRG8ToRGB8] =
      std::make_pair(shaders::kTextureLoadBGRG8RGB8CS, sizeof(shaders::kTextureLoadBGRG8RGB8CS));
  load_shader_code[kLoadShaderIndexR10G11B11ToRGBA16] = std::make_pair(
      shaders::kTextureLoadR10G11B11RGBA16CS, sizeof(shaders::kTextureLoadR10G11B11RGBA16CS));
  load_shader_code[kLoadShaderIndexR10G11B11ToRGBA16SNorm] =
      std::make_pair(shaders::kTextureLoadR10G11B11RGBA16SNormCS,
                     sizeof(shaders::kTextureLoadR10G11B11RGBA16SNormCS));
  load_shader_code[kLoadShaderIndexR11G11B10ToRGBA16] = std::make_pair(
      shaders::kTextureLoadR11G11B10RGBA16CS, sizeof(shaders::kTextureLoadR11G11B10RGBA16CS));
  load_shader_code[kLoadShaderIndexR11G11B10ToRGBA16SNorm] =
      std::make_pair(shaders::kTextureLoadR11G11B10RGBA16SNormCS,
                     sizeof(shaders::kTextureLoadR11G11B10RGBA16SNormCS));
  load_shader_code[kLoadShaderIndexR16UNormToFloat] = std::make_pair(
      shaders::kTextureLoadR16UNormFloatCS, sizeof(shaders::kTextureLoadR16UNormFloatCS));
  load_shader_code[kLoadShaderIndexR16SNormToFloat] = std::make_pair(
      shaders::kTextureLoadR16SNormFloatCS, sizeof(shaders::kTextureLoadR16SNormFloatCS));
  load_shader_code[kLoadShaderIndexRG16UNormToFloat] = std::make_pair(
      shaders::kTextureLoadRG16UNormFloatCS, sizeof(shaders::kTextureLoadRG16UNormFloatCS));
  load_shader_code[kLoadShaderIndexRG16SNormToFloat] = std::make_pair(
      shaders::kTextureLoadRG16SNormFloatCS, sizeof(shaders::kTextureLoadRG16SNormFloatCS));
  load_shader_code[kLoadShaderIndexRGBA16UNormToFloat] = std::make_pair(
      shaders::kTextureLoadRGBA16UNormFloatCS, sizeof(shaders::kTextureLoadRGBA16UNormFloatCS));
  load_shader_code[kLoadShaderIndexRGBA16SNormToFloat] = std::make_pair(
      shaders::kTextureLoadRGBA16SNormFloatCS, sizeof(shaders::kTextureLoadRGBA16SNormFloatCS));
  load_shader_code[kLoadShaderIndexDXT1ToRGBA8] =
      std::make_pair(shaders::kTextureLoadDXT1RGBA8CS, sizeof(shaders::kTextureLoadDXT1RGBA8CS));
  load_shader_code[kLoadShaderIndexDXT3ToRGBA8] =
      std::make_pair(shaders::kTextureLoadDXT3RGBA8CS, sizeof(shaders::kTextureLoadDXT3RGBA8CS));
  load_shader_code[kLoadShaderIndexDXT5ToRGBA8] =
      std::make_pair(shaders::kTextureLoadDXT5RGBA8CS, sizeof(shaders::kTextureLoadDXT5RGBA8CS));
  load_shader_code[kLoadShaderIndexDXNToRG8] =
      std::make_pair(shaders::kTextureLoadDXNRG8CS, sizeof(shaders::kTextureLoadDXNRG8CS));
  load_shader_code[kLoadShaderIndexDXT3A] =
      std::make_pair(shaders::kTextureLoadDXT3ACS, sizeof(shaders::kTextureLoadDXT3ACS));
  load_shader_code[kLoadShaderIndexDXT3AAs1111ToARGB4] = std::make_pair(
      shaders::kTextureLoadDXT3AAS1111ARGB4CS, sizeof(shaders::kTextureLoadDXT3AAS1111ARGB4CS));
  load_shader_code[kLoadShaderIndexDXT5AToR8] =
      std::make_pair(shaders::kTextureLoadDXT5AR8CS, sizeof(shaders::kTextureLoadDXT5AR8CS));
  load_shader_code[kLoadShaderIndexCTX1] =
      std::make_pair(shaders::kTextureLoadCTX1CS, sizeof(shaders::kTextureLoadCTX1CS));
  load_shader_code[kLoadShaderIndexDepthUnorm] =
      std::make_pair(shaders::kTextureLoadDepthUNormCS, sizeof(shaders::kTextureLoadDepthUNormCS));
  load_shader_code[kLoadShaderIndexDepthFloat] =
      std::make_pair(shaders::kTextureLoadDepthFloatCS, sizeof(shaders::kTextureLoadDepthFloatCS));
  std::pair<const u32*, size_t> load_shader_code_scaled[kLoadShaderCount] = {};
  if (IsDrawResolutionScaled()) {
    load_shader_code_scaled[kLoadShaderIndex8bpb] = std::make_pair(
        shaders::kTextureLoad8BPBScaledCS, sizeof(shaders::kTextureLoad8BPBScaledCS));
    load_shader_code_scaled[kLoadShaderIndex16bpb] = std::make_pair(
        shaders::kTextureLoad16BPBScaledCS, sizeof(shaders::kTextureLoad16BPBScaledCS));
    load_shader_code_scaled[kLoadShaderIndex32bpb] = std::make_pair(
        shaders::kTextureLoad32BPBScaledCS, sizeof(shaders::kTextureLoad32BPBScaledCS));
    load_shader_code_scaled[kLoadShaderIndex64bpb] = std::make_pair(
        shaders::kTextureLoad64BPBScaledCS, sizeof(shaders::kTextureLoad64BPBScaledCS));
    load_shader_code_scaled[kLoadShaderIndex128bpb] = std::make_pair(
        shaders::kTextureLoad128BPBScaledCS, sizeof(shaders::kTextureLoad128BPBScaledCS));
    load_shader_code_scaled[kLoadShaderIndexR5G5B5A1ToB5G5R5A1] =
        std::make_pair(shaders::kTextureLoadR5G5B5A1B5G5R5A1ScaledCS,
                       sizeof(shaders::kTextureLoadR5G5B5A1B5G5R5A1ScaledCS));
    load_shader_code_scaled[kLoadShaderIndexR5G6B5ToB5G6R5] =
        std::make_pair(shaders::kTextureLoadR5G6B5B5G6R5ScaledCS,
                       sizeof(shaders::kTextureLoadR5G6B5B5G6R5ScaledCS));
    load_shader_code_scaled[kLoadShaderIndexR5G6B5ToRGBA8] = std::make_pair(
        shaders::kTextureLoadR5G6B5RGBA8ScaledCS, sizeof(shaders::kTextureLoadR5G6B5RGBA8ScaledCS));
    load_shader_code_scaled[kLoadShaderIndexR5G5B6ToB5G6R5WithRBGASwizzle] =
        std::make_pair(shaders::kTextureLoadR5G5B6B5G6R5SwizzleRBGAScaledCS,
                       sizeof(shaders::kTextureLoadR5G5B6B5G6R5SwizzleRBGAScaledCS));
    load_shader_code_scaled[kLoadShaderIndexRGBA4ToARGB4] =
        std::make_pair(shaders::kTextureLoadR4G4B4A4A4R4G4B4ScaledCS,
                       sizeof(shaders::kTextureLoadR4G4B4A4A4R4G4B4ScaledCS));
    load_shader_code_scaled[kLoadShaderIndexRGBA4ToRGBA8] =
        std::make_pair(shaders::kTextureLoadR4G4B4A4RGBA8ScaledCS,
                       sizeof(shaders::kTextureLoadR4G4B4A4RGBA8ScaledCS));
    load_shader_code_scaled[kLoadShaderIndexR10G11B11ToRGBA16] =
        std::make_pair(shaders::kTextureLoadR10G11B11RGBA16ScaledCS,
                       sizeof(shaders::kTextureLoadR10G11B11RGBA16ScaledCS));
    load_shader_code_scaled[kLoadShaderIndexR10G11B11ToRGBA16SNorm] =
        std::make_pair(shaders::kTextureLoadR10G11B11RGBA16SNormScaledCS,
                       sizeof(shaders::kTextureLoadR10G11B11RGBA16SNormScaledCS));
    load_shader_code_scaled[kLoadShaderIndexR11G11B10ToRGBA16] =
        std::make_pair(shaders::kTextureLoadR11G11B10RGBA16ScaledCS,
                       sizeof(shaders::kTextureLoadR11G11B10RGBA16ScaledCS));
    load_shader_code_scaled[kLoadShaderIndexR11G11B10ToRGBA16SNorm] =
        std::make_pair(shaders::kTextureLoadR11G11B10RGBA16SNormScaledCS,
                       sizeof(shaders::kTextureLoadR11G11B10RGBA16SNormScaledCS));
    load_shader_code_scaled[kLoadShaderIndexR16UNormToFloat] =
        std::make_pair(shaders::kTextureLoadR16UNormFloatScaledCS,
                       sizeof(shaders::kTextureLoadR16UNormFloatScaledCS));
    load_shader_code_scaled[kLoadShaderIndexR16SNormToFloat] =
        std::make_pair(shaders::kTextureLoadR16SNormFloatScaledCS,
                       sizeof(shaders::kTextureLoadR16SNormFloatScaledCS));
    load_shader_code_scaled[kLoadShaderIndexRG16UNormToFloat] =
        std::make_pair(shaders::kTextureLoadRG16UNormFloatScaledCS,
                       sizeof(shaders::kTextureLoadRG16UNormFloatScaledCS));
    load_shader_code_scaled[kLoadShaderIndexRG16SNormToFloat] =
        std::make_pair(shaders::kTextureLoadRG16SNormFloatScaledCS,
                       sizeof(shaders::kTextureLoadRG16SNormFloatScaledCS));
    load_shader_code_scaled[kLoadShaderIndexRGBA16UNormToFloat] =
        std::make_pair(shaders::kTextureLoadRGBA16UNormFloatScaledCS,
                       sizeof(shaders::kTextureLoadRGBA16UNormFloatScaledCS));
    load_shader_code_scaled[kLoadShaderIndexRGBA16SNormToFloat] =
        std::make_pair(shaders::kTextureLoadRGBA16SNormFloatScaledCS,
                       sizeof(shaders::kTextureLoadRGBA16SNormFloatScaledCS));
    load_shader_code_scaled[kLoadShaderIndexDepthUnorm] = std::make_pair(
        shaders::kTextureLoadDepthUNormScaledCS, sizeof(shaders::kTextureLoadDepthUNormScaledCS));
    load_shader_code_scaled[kLoadShaderIndexDepthFloat] = std::make_pair(
        shaders::kTextureLoadDepthFloatScaledCS, sizeof(shaders::kTextureLoadDepthFloatScaledCS));
  }

  for (size_t i = 0; i < kLoadShaderCount; ++i) {
    if (!load_shaders_needed[i]) {
      continue;
    }
    const std::pair<const u32*, size_t>& current_load_shader_code = load_shader_code[i];
    REX_ASSERT(current_load_shader_code.first != nullptr);
    load_pipelines_[i] = gpu::vulkan::objects::CreateComputePipeline(
        vulkan_device, load_pipeline_layout_, current_load_shader_code.first,
        current_load_shader_code.second);
    if (load_pipelines_[i] == VK_NULL_HANDLE) {
      REXGPU_FAIL(false,
                  "VulkanTextureCache: Failed to create the texture loading pipeline "
                  "for shader {}",
                  i);
    }
    if (IsDrawResolutionScaled()) {
      const std::pair<const u32*, size_t>& current_load_shader_code_scaled =
          load_shader_code_scaled[i];
      if (current_load_shader_code_scaled.first) {
        load_pipelines_scaled_[i] = gpu::vulkan::objects::CreateComputePipeline(
            vulkan_device, load_pipeline_layout_, current_load_shader_code_scaled.first,
            current_load_shader_code_scaled.second);
        if (load_pipelines_scaled_[i] == VK_NULL_HANDLE) {
          REXGPU_FAIL(false,
                      "VulkanTextureCache: Failed to create the resolution scaled "
                      "texture loading pipeline for shader {}",
                      i);
        }
      }
    }
  }

  if (device_properties.nullDescriptor) {
    null_images_cleared_ = true;
  } else {
    VkImageCreateInfo null_image_create_info;
    null_image_create_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    null_image_create_info.pNext = nullptr;
    null_image_create_info.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
    null_image_create_info.imageType = VK_IMAGE_TYPE_2D;
    null_image_create_info.format = kInvalidTextureFetchFallbackFormat;
    null_image_create_info.extent.width = 1;
    null_image_create_info.extent.height = 1;
    null_image_create_info.extent.depth = 1;
    null_image_create_info.mipLevels = 1;
    null_image_create_info.arrayLayers = 6;
    null_image_create_info.samples = VK_SAMPLE_COUNT_1_BIT;
    null_image_create_info.tiling = VK_IMAGE_TILING_OPTIMAL;
    null_image_create_info.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    null_image_create_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    null_image_create_info.queueFamilyIndexCount = 0;
    null_image_create_info.pQueueFamilyIndices = nullptr;
    null_image_create_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (dfn.vkCreateImage(device, &null_image_create_info, nullptr, &null_image_2d_array_cube_) !=
        VK_SUCCESS) {
      REXGPU_FAIL(false,
                  "VulkanTextureCache: Failed to create the null 2D array and cube "
                  "image");
    }

    null_image_create_info.flags &= ~VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
    null_image_create_info.imageType = VK_IMAGE_TYPE_3D;
    null_image_create_info.arrayLayers = 1;
    if (dfn.vkCreateImage(device, &null_image_create_info, nullptr, &null_image_3d_) !=
        VK_SUCCESS) {
      REXGPU_FAIL(false, "VulkanTextureCache: Failed to create the null 3D image");
    }

    VkMemoryRequirements null_image_memory_requirements_2d_array_cube;
    dfn.vkGetImageMemoryRequirements(device, null_image_2d_array_cube_,
                                     &null_image_memory_requirements_2d_array_cube);
    VkMemoryRequirements null_image_memory_requirements_3d;
    dfn.vkGetImageMemoryRequirements(device, null_image_3d_, &null_image_memory_requirements_3d);
    u32 null_image_memory_type_common = gpu::vulkan::objects::ChooseMemoryType(
        vulkan_device->GetMemoryTypes(),
        null_image_memory_requirements_2d_array_cube.memoryTypeBits &
            null_image_memory_requirements_3d.memoryTypeBits,
        gpu::vulkan::objects::MemoryPurpose::kDeviceLocal);
    if (null_image_memory_type_common != UINT32_MAX) {
      // One allocation for both null images because the total allocation count is limited.
      VkDeviceSize null_image_memory_offset_3d = rex::RoundUpPow2(
          null_image_memory_requirements_2d_array_cube.size,
          std::max(null_image_memory_requirements_3d.alignment, static_cast<VkDeviceSize>(1)));
      VkMemoryAllocateInfo null_image_memory_allocate_info;
      null_image_memory_allocate_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
      null_image_memory_allocate_info.pNext = nullptr;
      null_image_memory_allocate_info.allocationSize =
          null_image_memory_offset_3d + null_image_memory_requirements_3d.size;
      null_image_memory_allocate_info.memoryTypeIndex = null_image_memory_type_common;
      if (dfn.vkAllocateMemory(device, &null_image_memory_allocate_info, nullptr,
                               &null_images_memory_[0]) != VK_SUCCESS) {
        REXGPU_FAIL(false,
                    "VulkanTextureCache: Failed to allocate the memory for the null "
                    "images");
      }
      if (dfn.vkBindImageMemory(device, null_image_2d_array_cube_, null_images_memory_[0], 0) !=
          VK_SUCCESS) {
        REXGPU_FAIL(false,
                    "VulkanTextureCache: Failed to bind the memory to the null 2D array "
                    "and cube image");
      }
      if (dfn.vkBindImageMemory(device, null_image_3d_, null_images_memory_[0],
                                null_image_memory_offset_3d) != VK_SUCCESS) {
        REXGPU_FAIL(false, "VulkanTextureCache: Failed to bind the memory to the null 3D image");
      }
    } else {
      const u32 null_image_memory_type_2d_array_cube = gpu::vulkan::objects::ChooseMemoryType(
          vulkan_device->GetMemoryTypes(),
          null_image_memory_requirements_2d_array_cube.memoryTypeBits,
          gpu::vulkan::objects::MemoryPurpose::kDeviceLocal);
      const u32 null_image_memory_type_3d = gpu::vulkan::objects::ChooseMemoryType(
          vulkan_device->GetMemoryTypes(), null_image_memory_requirements_3d.memoryTypeBits,
          gpu::vulkan::objects::MemoryPurpose::kDeviceLocal);
      if (null_image_memory_type_2d_array_cube == UINT32_MAX ||
          null_image_memory_type_3d == UINT32_MAX) {
        REXGPU_FAIL(false,
                    "VulkanTextureCache: Failed to get the memory types for the null "
                    "images");
      }

      VkMemoryAllocateInfo null_image_memory_allocate_info;
      VkMemoryAllocateInfo* null_image_memory_allocate_info_last = &null_image_memory_allocate_info;
      null_image_memory_allocate_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
      null_image_memory_allocate_info.pNext = nullptr;
      null_image_memory_allocate_info.allocationSize =
          null_image_memory_requirements_2d_array_cube.size;
      null_image_memory_allocate_info.memoryTypeIndex = null_image_memory_type_2d_array_cube;
      VkMemoryDedicatedAllocateInfo null_image_memory_dedicated_allocate_info;
      if (vulkan_device->GetExtensions().ext_1_1_KHR_dedicated_allocation) {
        null_image_memory_allocate_info_last->pNext = &null_image_memory_dedicated_allocate_info;
        null_image_memory_allocate_info_last =
            reinterpret_cast<VkMemoryAllocateInfo*>(&null_image_memory_dedicated_allocate_info);
        null_image_memory_dedicated_allocate_info.sType =
            VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
        null_image_memory_dedicated_allocate_info.pNext = nullptr;
        null_image_memory_dedicated_allocate_info.image = null_image_2d_array_cube_;
        null_image_memory_dedicated_allocate_info.buffer = VK_NULL_HANDLE;
      }
      if (dfn.vkAllocateMemory(device, &null_image_memory_allocate_info, nullptr,
                               &null_images_memory_[0]) != VK_SUCCESS) {
        REXGPU_FAIL(false,
                    "VulkanTextureCache: Failed to allocate the memory for the null 2D "
                    "array and cube image");
      }
      if (dfn.vkBindImageMemory(device, null_image_2d_array_cube_, null_images_memory_[0], 0) !=
          VK_SUCCESS) {
        REXGPU_FAIL(false,
                    "VulkanTextureCache: Failed to bind the memory to the null 2D array "
                    "and cube image");
      }

      null_image_memory_allocate_info.allocationSize = null_image_memory_requirements_3d.size;
      null_image_memory_allocate_info.memoryTypeIndex = null_image_memory_type_3d;
      null_image_memory_dedicated_allocate_info.image = null_image_3d_;
      if (dfn.vkAllocateMemory(device, &null_image_memory_allocate_info, nullptr,
                               &null_images_memory_[1]) != VK_SUCCESS) {
        REXGPU_FAIL(false,
                    "VulkanTextureCache: Failed to allocate the memory for the null 3D "
                    "image");
      }
      if (dfn.vkBindImageMemory(device, null_image_3d_, null_images_memory_[1], 0) != VK_SUCCESS) {
        REXGPU_FAIL(false, "VulkanTextureCache: Failed to bind the memory to the null 3D image");
      }
    }

    VkImageViewCreateInfo null_image_view_create_info;
    null_image_view_create_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    null_image_view_create_info.pNext = nullptr;
    null_image_view_create_info.flags = 0;
    null_image_view_create_info.image = null_image_2d_array_cube_;
    null_image_view_create_info.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    null_image_view_create_info.format = null_image_create_info.format;
    VkComponentSwizzle null_image_view_swizzle = device_properties.imageViewFormatSwizzle
                                                     ? VK_COMPONENT_SWIZZLE_ZERO
                                                     : VK_COMPONENT_SWIZZLE_IDENTITY;
    null_image_view_create_info.components.r = null_image_view_swizzle;
    null_image_view_create_info.components.g = null_image_view_swizzle;
    null_image_view_create_info.components.b = null_image_view_swizzle;
    null_image_view_create_info.components.a = null_image_view_swizzle;
    null_image_view_create_info.subresourceRange = gpu::vulkan::objects::BuildSubresourceRange(
        VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, 1);
    if (dfn.vkCreateImageView(device, &null_image_view_create_info, nullptr,
                              &null_image_view_2d_array_) != VK_SUCCESS) {
      REXGPU_FAIL(false, "VulkanTextureCache: Failed to create the null 2D array image view");
    }
    null_image_view_create_info.viewType = VK_IMAGE_VIEW_TYPE_CUBE;
    null_image_view_create_info.subresourceRange.layerCount = 6;
    if (dfn.vkCreateImageView(device, &null_image_view_create_info, nullptr,
                              &null_image_view_cube_) != VK_SUCCESS) {
      REXGPU_FAIL(false, "VulkanTextureCache: Failed to create the null cube image view");
    }
    null_image_view_create_info.image = null_image_3d_;
    null_image_view_create_info.viewType = VK_IMAGE_VIEW_TYPE_3D;
    null_image_view_create_info.subresourceRange.layerCount = 1;
    if (dfn.vkCreateImageView(device, &null_image_view_create_info, nullptr,
                              &null_image_view_3d_) != VK_SUCCESS) {
      REXGPU_FAIL(false, "VulkanTextureCache: Failed to create the null 3D image view");
    }

    null_images_cleared_ = false;
  }

  // Some MoltenVK devices allow only 96 to 2048 samplers, below the Vulkan minimum of 4000.
  sampler_max_count_ =
      device_properties.maxSamplerAllocationCount - gpu::vulkan::UISamplerSet::kSamplerCount - 16;

  if (device_properties.samplerAnisotropy) {
    max_anisotropy_ = static_cast<xenos::AnisoFilter>(
        std::to_underlying(xenos::AnisoFilter::kMax11) +
        (31 - rex::lzcnt(static_cast<u32>(
                  std::min(16.0f, std::max(1.0f, device_properties.maxSamplerAnisotropy))))));
  } else {
    max_anisotropy_ = xenos::AnisoFilter::kDisabled;
  }

  if (!InitializeDirectLoad()) {
    REXGPU_WARN("VulkanTextureCache: Direct storage-image texture load unavailable, using scratch copy");
  }

  return true;
}

bool VulkanTextureCache::InitializeDirectLoad() {
  const gpu::vulkan::VulkanDevice* const vulkan_device = command_processor_.GetVulkanDevice();
  const gpu::vulkan::VulkanInstance::Functions& ifn =
      vulkan_device->GetVulkanInstance()->GetFunctions();
  const gpu::vulkan::VulkanDevice::Functions& dfn = vulkan_device->GetFunctions();
  const VkPhysicalDevice physical_device = vulkan_device->GetPhysicalDevice();
  const VkDevice device = vulkan_device->GetDevice();

  if (vulkan_device->GetProperties().maxStorageBufferRange < SharedMemory::kBufferSize) {
    return false;
  }

  static constexpr VkFormat kStorageFormats[3] = {
      VK_FORMAT_R32_UINT,
      VK_FORMAT_R32G32_UINT,
      VK_FORMAT_R32G32B32A32_UINT,
  };
  bool any_supported = false;
  for (u32 i = 0; i < 3; ++i) {
    VkFormatProperties props = {};
    ifn.vkGetPhysicalDeviceFormatProperties(physical_device, kStorageFormats[i], &props);
    direct_storage_format_supported_[i] =
        (props.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0;
    any_supported |= direct_storage_format_supported_[i];
  }
  if (!any_supported) {
    return false;
  }

  VkDescriptorSetLayoutBinding storage_img_binding = {};
  storage_img_binding.binding = 0;
  storage_img_binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
  storage_img_binding.descriptorCount = 1;
  storage_img_binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  VkDescriptorSetLayoutCreateInfo set_layout_info = {};
  set_layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  set_layout_info.bindingCount = 1;
  set_layout_info.pBindings = &storage_img_binding;
  if (dfn.vkCreateDescriptorSetLayout(device, &set_layout_info, nullptr,
                                      &direct_load_storage_image_set_layout_) != VK_SUCCESS) {
    return false;
  }

  VkDescriptorSetLayout source_layout = command_processor_.GetSingleTransientDescriptorLayout(
      VulkanCommandProcessor::SingleTransientDescriptorLayout::kStorageBufferCompute);
  VkDescriptorSetLayout layouts[2] = {direct_load_storage_image_set_layout_, source_layout};
  VkPushConstantRange push_range = {};
  push_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  push_range.offset = 0;
  push_range.size = sizeof(DirectLoadConstants);
  VkPipelineLayoutCreateInfo pl_info = {};
  pl_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  pl_info.setLayoutCount = 2;
  pl_info.pSetLayouts = layouts;
  pl_info.pushConstantRangeCount = 1;
  pl_info.pPushConstantRanges = &push_range;
  if (dfn.vkCreatePipelineLayout(device, &pl_info, nullptr, &direct_load_pipeline_layout_) !=
      VK_SUCCESS) {
    return false;
  }

  VkDescriptorPoolSize source_pool_size = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
  VkDescriptorPoolCreateInfo pool_info = {};
  pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  pool_info.maxSets = 1;
  pool_info.poolSizeCount = 1;
  pool_info.pPoolSizes = &source_pool_size;
  if (dfn.vkCreateDescriptorPool(device, &pool_info, nullptr, &direct_load_source_pool_) !=
      VK_SUCCESS) {
    return false;
  }
  VkDescriptorSetAllocateInfo alloc_info = {};
  alloc_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  alloc_info.descriptorPool = direct_load_source_pool_;
  alloc_info.descriptorSetCount = 1;
  alloc_info.pSetLayouts = &source_layout;
  if (dfn.vkAllocateDescriptorSets(device, &alloc_info, &direct_load_source_descriptor_set_) !=
      VK_SUCCESS) {
    return false;
  }
  const VulkanSharedMemory& vulkan_shared_memory =
      static_cast<const VulkanSharedMemory&>(GetSharedMemory());
  VkDescriptorBufferInfo src_buf_info = {};
  src_buf_info.buffer = vulkan_shared_memory.GetBuffer();
  src_buf_info.offset = 0;
  src_buf_info.range = VK_WHOLE_SIZE;
  VkWriteDescriptorSet src_write = {};
  src_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
  src_write.dstSet = direct_load_source_descriptor_set_;
  src_write.dstBinding = 0;
  src_write.descriptorCount = 1;
  src_write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  src_write.pBufferInfo = &src_buf_info;
  dfn.vkUpdateDescriptorSets(device, 1, &src_write, 0, nullptr);

  direct_storage_descriptor_allocator_ =
      std::make_unique<gpu::vulkan::LinkedTypeDescriptorSetAllocator>(
          vulkan_device, &kDirectStorageImagePoolSize, 1, 1024);

  auto compile_direct_pipeline = [&](DirectLoadShaderIndex idx, const char* img_fmt,
                                     const char* bpb_log2_str, const char* body_code) -> bool {
    std::string src = std::string(R"(#version 450
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
layout(set = 0, binding = 0, )") + img_fmt + R"() uniform writeonly uimage2DArray dst_img;
layout(set = 1, binding = 0, std430) readonly buffer GuestMem { uint guest_mem[]; };
layout(push_constant) uniform DirectLoadConstants {
  uint guest_offset_bytes;
  uint guest_layer_stride;
  uint guest_pitch;
  uint flags;
  uint width;
  uint height;
  uint packed_x;
  uint packed_y;
  uint base_layer;
  uint layer_count;
} pc;
uint SwapEndian32(uint v, uint endian) {
  if (endian == 1u || endian == 2u) {
    v = ((v & 0x00FF00FFu) << 8u) | ((v & 0xFF00FF00u) >> 8u);
  }
  if (endian == 2u || endian == 3u) {
    v = (v << 16u) | (v >> 16u);
  }
  return v;
}
uint GetTiledOffset2D(uint x, uint y, uint pitch_blocks, uint bpb_log2) {
  uint macro = ((x >> 5u) + (y >> 5u) * (pitch_blocks >> 5u)) << (bpb_log2 + 7u);
  uint micro = ((x & 7u) + ((y & 14u) << 2u)) << bpb_log2;
  uint off = macro + ((micro & ~15u) << 1u) + (micro & 15u) + ((y & 1u) << 4u);
  return ((off & ~511u) << 3u) + ((y & 16u) << 7u) + ((off & 448u) << 2u) +
         (((((y & 8u) >> 2u) + (x >> 3u)) & 3u) << 6u) + (off & 63u);
}
void main() {
  uint x = gl_GlobalInvocationID.x;
  uint y = gl_GlobalInvocationID.y;
  uint local_layer = gl_GlobalInvocationID.z;
  if (x >= pc.width || y >= pc.height || local_layer >= pc.layer_count) {
    return;
  }
  uint gx = pc.packed_x + x;
  uint gy = pc.packed_y + y;
  uint pixel_off = ((pc.flags & 1u) != 0u)
      ? GetTiledOffset2D(gx, gy, pc.guest_pitch, )" + bpb_log2_str + R"()
      : (gy * pc.guest_pitch + (gx << )" + bpb_log2_str + R"());
  uint layer = pc.base_layer + local_layer;
  uint byte_off = pc.guest_offset_bytes + layer * pc.guest_layer_stride + pixel_off;
  uint word_idx = (byte_off >> 2u) & 0x07FFFFFFu;
  uint endian = (pc.flags >> 1u) & 3u;
)" + body_code + "\n}\n";
    std::vector<u32> spirv;
    std::string err;
    if (!VulkanCommandProcessor::CompileGLSLComputeToSPIRV(src, spirv, err)) {
      REXGPU_ERROR("VulkanTextureCache: Failed to compile direct load shader {}: {}",
                   static_cast<u32>(idx), err);
      return false;
    }
    direct_load_pipelines_[idx] = gpu::vulkan::objects::CreateComputePipeline(
        vulkan_device, direct_load_pipeline_layout_, spirv.data(), spirv.size() * sizeof(u32));
    return direct_load_pipelines_[idx] != VK_NULL_HANDLE;
  };

  bool ok = true;
  if (direct_storage_format_supported_[0]) {
    ok &= compile_direct_pipeline(
        kDirectLoad32bpb, "r32ui", "2u",
        "  uint w0 = SwapEndian32(guest_mem[word_idx], endian);\n"
        "  imageStore(dst_img, ivec3(int(x), int(y), int(layer)), uvec4(w0, 0u, 0u, 0u));");
    ok &= compile_direct_pipeline(
        kDirectLoadDepthUnorm, "r32ui", "2u",
        "  uint w0 = SwapEndian32(guest_mem[word_idx], endian);\n"
        "  uint d24 = w0 >> 8u;\n"
        "  uint out_u = floatBitsToUint(float(d24 + (d24 >> 23u)) * 5.96046448e-08);\n"
        "  imageStore(dst_img, ivec3(int(x), int(y), int(layer)), uvec4(out_u, 0u, 0u, 0u));");
  }
  if (direct_storage_format_supported_[1]) {
    ok &= compile_direct_pipeline(
        kDirectLoad64bpb, "rg32ui", "3u",
        "  uint w0 = SwapEndian32(guest_mem[word_idx], endian);\n"
        "  uint w1 = SwapEndian32(guest_mem[(word_idx + 1u) & 0x07FFFFFFu], endian);\n"
        "  imageStore(dst_img, ivec3(int(x), int(y), int(layer)), uvec4(w0, w1, 0u, 0u));");
  }
  if (direct_storage_format_supported_[2]) {
    ok &= compile_direct_pipeline(
        kDirectLoad128bpb, "rgba32ui", "4u",
        "  uint w0 = SwapEndian32(guest_mem[word_idx], endian);\n"
        "  uint w1 = SwapEndian32(guest_mem[(word_idx + 1u) & 0x07FFFFFFu], endian);\n"
        "  uint w2 = SwapEndian32(guest_mem[(word_idx + 2u) & 0x07FFFFFFu], endian);\n"
        "  uint w3 = SwapEndian32(guest_mem[(word_idx + 3u) & 0x07FFFFFFu], endian);\n"
        "  imageStore(dst_img, ivec3(int(x), int(y), int(layer)), uvec4(w0, w1, w2, w3));");
  }
  direct_load_supported_ = ok;
  if (direct_load_supported_) {
    REXGPU_INFO(
        "VulkanTextureCache: Direct storage-image texture untile enabled (32/64/128bpb + DepthUnorm)");
  }
  return direct_load_supported_;
}

VkFormat VulkanTextureCache::GetDirectStorageFormat(TextureKey key) const {
  if (!direct_load_supported_ || key.dimension == xenos::DataDimension::k3D || key.scaled_resolve) {
    return VK_FORMAT_UNDEFINED;
  }
  const xenos::FormatInfo* guest_format_info = xenos::FormatInfo::Get(key.format);
  if (!guest_format_info || guest_format_info->block_width != 1 ||
      guest_format_info->block_height != 1) {
    return VK_FORMAT_UNDEFINED;
  }
  const HostFormatPair& host_format_pair = GetHostFormatPair(key);
  bool host_format_is_signed;
  if (IsSignedVersionSeparateForFormat(key)) {
    host_format_is_signed = static_cast<bool>(key.signed_separate);
  } else {
    host_format_is_signed = host_format_pair.format_unsigned.load_shader == kLoadShaderIndexUnknown;
  }
  const HostFormat& host_format =
      host_format_is_signed ? host_format_pair.format_signed : host_format_pair.format_unsigned;
  if (host_format.block_compressed || host_format.format == VK_FORMAT_UNDEFINED ||
      !host_format.storage_image_supported) {
    return VK_FORMAT_UNDEFINED;
  }
  switch (host_format.load_shader) {
    case kLoadShaderIndex32bpb:
    case kLoadShaderIndexDepthUnorm:
      return direct_storage_format_supported_[0] ? VK_FORMAT_R32_UINT : VK_FORMAT_UNDEFINED;
    case kLoadShaderIndex64bpb:
      return direct_storage_format_supported_[1] ? VK_FORMAT_R32G32_UINT : VK_FORMAT_UNDEFINED;
    case kLoadShaderIndex128bpb:
      return direct_storage_format_supported_[2] ? VK_FORMAT_R32G32B32A32_UINT
                                                 : VK_FORMAT_UNDEFINED;
    default:
      return VK_FORMAT_UNDEFINED;
  }
}

bool VulkanTextureCache::TryDirectLoadHostTextureData(
    VulkanTexture& vulkan_texture, LoadShaderIndex load_shader, u32 level_first, u32 level_last,
    u32 level_packed,
    const std::array<u64, Texture::kMaxSubresourceLoopLevels>& loop_level_layer_masks,
    u32 array_size) {
  if (!direct_load_supported_ || direct_load_source_descriptor_set_ == VK_NULL_HANDLE) {
    return false;
  }
  DirectLoadShaderIndex direct_idx;
  switch (load_shader) {
    case kLoadShaderIndex32bpb:
      direct_idx = kDirectLoad32bpb;
      break;
    case kLoadShaderIndex64bpb:
      direct_idx = kDirectLoad64bpb;
      break;
    case kLoadShaderIndex128bpb:
      direct_idx = kDirectLoad128bpb;
      break;
    case kLoadShaderIndexDepthUnorm:
      direct_idx = kDirectLoadDepthUnorm;
      break;
    default:
      return false;
  }
  VkPipeline pipeline = direct_load_pipelines_[direct_idx];
  if (pipeline == VK_NULL_HANDLE) {
    return false;
  }

  const TextureKey texture_key = vulkan_texture.GetKey();
  const xenos::GuestTextureLayout& guest_layout = vulkan_texture.GetGuestLayout();
  const xenos::TextureFormat guest_format = texture_key.format;
  const xenos::FormatInfo* guest_format_info = xenos::FormatInfo::Get(guest_format);
  const u32 bytes_per_block = guest_format_info->GetBytesPerBlock();
  const u32 width = texture_key.GetWidth();
  const u32 height = texture_key.GetHeight();

  auto get_src_loop_level = [level_packed](u32 level) -> u32 {
    if (level == 0) {
      return 0;
    }
    return level_packed == 0 ? 1 : std::min(level, level_packed);
  };

  // Pre-validate packed offsets (z == 0) and acquire per-mip storage descriptor sets before
  // transitioning the image or recording commands so fallback is atomic.
  std::array<VkDescriptorSet, xenos::kTextureMaxMips> mip_sets{};
  std::array<u32, xenos::kTextureMaxMips> mip_packed_x{};
  std::array<u32, xenos::kTextureMaxMips> mip_packed_y{};
  bool any_dirty = false;
  for (u32 level = level_first; level <= level_last; ++level) {
    const u64 mask = loop_level_layer_masks[get_src_loop_level(level)];
    if (!mask) {
      continue;
    }
    any_dirty = true;
    if (level >= level_packed) {
      u32 px = 0, py = 0, pz = 0;
      xenos::GetPackedMipOffset(width, height, 1, guest_format, level, px, py, pz);
      if (pz != 0) {
        return false;
      }
      mip_packed_x[level] = px;
      mip_packed_y[level] = py;
    }
    VkDescriptorSet set = vulkan_texture.GetOrCreateDirectStorageDescriptorSet(level);
    if (set == VK_NULL_HANDLE) {
      return false;
    }
    mip_sets[level] = set;
  }
  if (!any_dirty) {
    return true;
  }

  VulkanSharedMemory& vulkan_shared_memory = static_cast<VulkanSharedMemory&>(GetSharedMemory());
  DeferredCommandBuffer& command_buffer = command_processor_.GetDeferredCommandBuffer();

  // Untile before the current render pass instead of ending it, if no draw in it sampled this
  // texture or touched its guest pages, and the shared memory is readable at that point.
  bool hoist = false;
  if (command_processor_.GetVulkanSettings().hoist_texture_loads.Get() &&
      command_processor_.CanHoistSharedMemoryRead() &&
      vulkan_texture.hoist_sampled_serial != command_processor_.GetHoistRenderPassSerial() &&
      vulkan_shared_memory.IsReadyForHoistedRead()) {
    hoist = true;
  }

  vulkan_texture.MarkAsUsed();
  VulkanTexture::Usage old_usage =
      vulkan_texture.SetUsage(VulkanTexture::Usage::kComputeStorageWrite);
  VkPipelineStageFlags src_stage_mask, dst_stage_mask;
  VkAccessFlags src_access_mask, dst_access_mask;
  VkImageLayout old_layout, new_layout;
  GetTextureUsageMasks(old_usage, src_stage_mask, src_access_mask, old_layout);
  GetTextureUsageMasks(VulkanTexture::Usage::kComputeStorageWrite, dst_stage_mask, dst_access_mask,
                       new_layout);
  auto image_barrier = [&](VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage,
                           VkAccessFlags src_access, VkAccessFlags dst_access,
                           VkImageLayout from_layout, VkImageLayout to_layout) {
    VkImageMemoryBarrier barrier = {};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.srcAccessMask = src_access;
    barrier.dstAccessMask = dst_access;
    barrier.oldLayout = from_layout;
    barrier.newLayout = to_layout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = vulkan_texture.GetImage();
    barrier.subresourceRange = gpu::vulkan::objects::BuildSubresourceRange();
    command_buffer.CmdVkPipelineBarrier(src_stage ? src_stage : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                        dst_stage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
  };
  if (hoist) {
    command_processor_.BeginHoistedCommands();
    image_barrier(src_stage_mask, dst_stage_mask, src_access_mask, dst_access_mask, old_layout,
                  new_layout);
  } else {
    vulkan_shared_memory.Use(VulkanSharedMemory::Usage::kRead);
    command_processor_.PushImageMemoryBarrier(
        vulkan_texture.GetImage(), gpu::vulkan::objects::BuildSubresourceRange(), src_stage_mask,
        dst_stage_mask, src_access_mask, dst_access_mask, old_layout, new_layout);
    command_processor_.SubmitBarriers(true);
  }

  command_processor_.BindExternalComputePipeline(pipeline);
  command_buffer.CmdVkBindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE,
                                         direct_load_pipeline_layout_, 1, 1,
                                         &direct_load_source_descriptor_set_, 0, nullptr);

  const u32 flags =
      static_cast<u32>(texture_key.tiled) | (static_cast<u32>(texture_key.endianness) << 1);
  u32 total_dispatches = 0;
  for (u32 level = level_first; level <= level_last; ++level) {
    u64 mask = loop_level_layer_masks[get_src_loop_level(level)];
    if (!mask) {
      continue;
    }
    const bool is_base = (level == 0);
    const u32 stored_level = (level_packed == 0) ? 0 : std::min(level, level_packed);
    const xenos::GuestTextureLayout::Level& level_guest_layout =
        is_base ? guest_layout.base : guest_layout.mips[stored_level];
    const u32 guest_base_bytes =
        is_base ? (texture_key.base_page << 12)
                : ((texture_key.mip_page << 12) + guest_layout.mip_offsets_bytes[stored_level]);
    u32 guest_pitch = level_guest_layout.row_pitch_bytes;
    if (texture_key.tiled) {
      guest_pitch /= bytes_per_block;
    }
    const u32 level_w = std::max(width >> level, UINT32_C(1));
    const u32 level_h = std::max(height >> level, UINT32_C(1));
    const u32 groups_x = (level_w + 7u) >> 3;
    const u32 groups_y = (level_h + 7u) >> 3;

    command_buffer.CmdVkBindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE,
                                           direct_load_pipeline_layout_, 0, 1, &mip_sets[level], 0,
                                           nullptr);

    DirectLoadConstants pc = {};
    pc.guest_offset_bytes = guest_base_bytes;
    pc.guest_layer_stride = level_guest_layout.array_layer_stride_bytes;
    pc.guest_pitch = guest_pitch;
    pc.flags = flags;
    pc.width = level_w;
    pc.height = level_h;
    pc.packed_x = mip_packed_x[level];
    pc.packed_y = mip_packed_y[level];

    while (mask) {
      const u32 first_layer = static_cast<u32>(std::countr_zero(mask));
      const u32 run_count = static_cast<u32>(std::countr_one(mask >> first_layer));
      pc.base_layer = first_layer;
      pc.layer_count = run_count;
      command_buffer.CmdVkPushConstants(direct_load_pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                                        0, sizeof(pc), &pc);
      if (!MwSkip('t') && !(MwSkip('T') && level_w * level_h >= 600000)) command_buffer.CmdVkDispatch(groups_x, groups_y, run_count);
      ++total_dispatches;
      mask = (first_layer + run_count >= 64)
                 ? 0
                 : (mask & (~UINT64_C(0) << (first_layer + run_count)));
    }
  }

  if (hoist) {
    VkPipelineStageFlags sampled_stage_mask;
    VkAccessFlags sampled_access_mask;
    VkImageLayout sampled_layout;
    GetTextureUsageMasks(VulkanTexture::Usage::kGuestShaderSampled, sampled_stage_mask,
                         sampled_access_mask, sampled_layout);
    image_barrier(dst_stage_mask, sampled_stage_mask, dst_access_mask, sampled_access_mask,
                  new_layout, sampled_layout);
    vulkan_texture.SetUsage(VulkanTexture::Usage::kGuestShaderSampled);
    command_processor_.EndHoistedCommands();
    vulkan_shared_memory.BreakHoistedUploadBarrierReuse();
    command_processor_.RecordTextureLoadHoisted();
  }
  command_processor_.RecordTextureLoadStat(total_dispatches, 0);
  if (command_processor_.IsXrayRecording()) {
    command_processor_.RecordXrayTextureLoad(static_cast<u32>(guest_format),
                                             static_cast<u32>(load_shader), false, width, height,
                                             texture_key.mip_max_level, array_size,
                                             vulkan_texture.UsesSubresourceWatches(),
                                             total_dispatches, 0);
  }
  return true;
}

const VulkanTextureCache::HostFormatPair& VulkanTextureCache::GetHostFormatPair(
    TextureKey key) const {
  const HostFormatPair& host_format_pair = host_formats_[static_cast<u32>(key.format)];
  if (!host_format_pair.format_unsigned.block_compressed &&
      !host_format_pair.format_signed.block_compressed) {
    return host_format_pair;
  }

  // Unaligned fallback mappings apply only when the guest format block alignment is violated.
  const xenos::FormatInfo* format_info = xenos::FormatInfo::Get(key.format);
  if (!(key.GetWidth() & (format_info->block_width - 1)) &&
      !(key.GetHeight() & (format_info->block_height - 1))) {
    return host_format_pair;
  }

  switch (key.format) {
    case xenos::TextureFormat::k_Cr_Y1_Cb_Y0_REP:
      return kHostFormatGBGRUnaligned;
    case xenos::TextureFormat::k_Y1_Cr_Y0_Cb_REP:
      return kHostFormatBGRGUnaligned;
    case xenos::TextureFormat::k_DXT1:
    case xenos::TextureFormat::k_DXT1_AS_16_16_16_16:
      return kHostFormatDXT1Unaligned;
    case xenos::TextureFormat::k_DXT2_3:
    case xenos::TextureFormat::k_DXT2_3_AS_16_16_16_16:
      return kHostFormatDXT23Unaligned;
    case xenos::TextureFormat::k_DXT4_5:
    case xenos::TextureFormat::k_DXT4_5_AS_16_16_16_16:
      return kHostFormatDXT45Unaligned;
    case xenos::TextureFormat::k_DXN:
      return kHostFormatDXNUnaligned;
    case xenos::TextureFormat::k_DXT5A:
      return kHostFormatDXT5AUnaligned;
    default:
      return host_format_pair;
  }
}

void VulkanTextureCache::GetTextureUsageMasks(VulkanTexture::Usage usage,
                                              VkPipelineStageFlags& stage_mask,
                                              VkAccessFlags& access_mask,
                                              VkImageLayout& layout) const {
  stage_mask = 0;
  access_mask = 0;
  layout = VK_IMAGE_LAYOUT_UNDEFINED;
  switch (usage) {
    case VulkanTexture::Usage::kUndefined:
      break;
    case VulkanTexture::Usage::kTransferDestination:
      stage_mask = VK_PIPELINE_STAGE_TRANSFER_BIT;
      access_mask = VK_ACCESS_TRANSFER_WRITE_BIT;
      layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
      break;
    case VulkanTexture::Usage::kComputeStorageWrite:
      stage_mask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
      access_mask = VK_ACCESS_SHADER_WRITE_BIT;
      layout = VK_IMAGE_LAYOUT_GENERAL;
      break;
    case VulkanTexture::Usage::kGuestShaderSampled:
      stage_mask = guest_shader_pipeline_stages_;
      access_mask = VK_ACCESS_SHADER_READ_BIT;
      layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
      break;
    case VulkanTexture::Usage::kSwapSampled:
      // The swap texture is used only by the presentation post processing passes.
      stage_mask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
      access_mask = VK_ACCESS_SHADER_READ_BIT;
      layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
      break;
  }
}

xenos::ClampMode VulkanTextureCache::NormalizeClampMode(xenos::ClampMode clamp_mode) const {
  if (clamp_mode == xenos::ClampMode::kClampToHalfway) {
    // Vulkan has no GL_CLAMP equivalent (clamp to half edge, half border), so clamp to edge.
    return xenos::ClampMode::kClampToEdge;
  }
  if (clamp_mode == xenos::ClampMode::kMirrorClampToEdge ||
      clamp_mode == xenos::ClampMode::kMirrorClampToHalfway ||
      clamp_mode == xenos::ClampMode::kMirrorClampToBorder) {
    // No equivalents for anything other than kMirrorClampToEdge in Vulkan.
    return command_processor_.GetVulkanDevice()->GetProperties().samplerMirrorClampToEdge
               ? xenos::ClampMode::kMirrorClampToEdge
               : xenos::ClampMode::kMirroredRepeat;
  }
  return clamp_mode;
}

}  // namespace rex::gpu::vulkan
