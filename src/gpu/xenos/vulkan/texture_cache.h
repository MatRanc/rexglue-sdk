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

#pragma once

#include <array>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gpu/xenos/pipeline/texture/cache.h"
#include "gpu/xenos/vulkan/shader.h"
#include "gpu/xenos/vulkan/shared_memory.h"
#include <rex/hash.h>
#include "gpu/xenos/host/vulkan/linked_type_descriptor_set_allocator.h"
#include "gpu/xenos/host/vulkan/vulkan_mem_alloc.h"

namespace rex::gpu::vulkan {

class VulkanCommandProcessor;

class VulkanTextureCache final : public TextureCache {
  struct Key {};

 public:
  explicit VulkanTextureCache(Key, const xenos::RegisterFile& register_file,
                              const XenosSettings& settings, VulkanSharedMemory& shared_memory,
                              u32 draw_resolution_scale_x, u32 draw_resolution_scale_y,
                              VulkanCommandProcessor& command_processor,
                              VkPipelineStageFlags guest_shader_pipeline_stages);

  union SamplerParameters {
    u32 value;
    struct {
      xenos::ClampMode clamp_x : 3;
      xenos::ClampMode clamp_y : 3;
      xenos::ClampMode clamp_z : 3;
      xenos::BorderColor border_color : 2;
      u32 mag_linear : 1;
      u32 min_linear : 1;
      u32 mip_linear : 1;
      xenos::AnisoFilter aniso_filter : 3;
      u32 mip_min_level : 4;
      u32 mip_base_map : 1; /**< True when fetching is limited to mip_min_level. */
    };

    SamplerParameters() : value(0) { REX_STATIC_ASSERT_SIZE(*this, sizeof(value)); }
    struct Hasher {
      size_t operator()(const SamplerParameters& parameters) const {
        return std::hash<u32>{}(parameters.value);
      }
    };
    bool operator==(const SamplerParameters& parameters) const { return value == parameters.value; }
    bool operator!=(const SamplerParameters& parameters) const { return value != parameters.value; }
  };

  static std::unique_ptr<VulkanTextureCache> Create(
      const xenos::RegisterFile& register_file, const XenosSettings& settings,
      VulkanSharedMemory& shared_memory, u32 draw_resolution_scale_x, u32 draw_resolution_scale_y,
      VulkanCommandProcessor& command_processor,
      VkPipelineStageFlags guest_shader_pipeline_stages) {
    auto texture_cache = std::make_unique<VulkanTextureCache>(
        Key{}, register_file, settings, shared_memory, draw_resolution_scale_x,
        draw_resolution_scale_y, command_processor, guest_shader_pipeline_stages);
    if (!texture_cache->Initialize()) {
      return nullptr;
    }
    return texture_cache;
  }

  ~VulkanTextureCache();

  void BeginSubmission(u64 new_submission_index) override;
  void BeginFrame() override;
  void EndFrame();

  /**
   * Creates and untiles the textures shaders need and enqueues their transition to the sampled
   * usage. Runs within a frame and may bind compute pipelines.
   *
   * @param used_texture_mask Mask of used fetch constants.
   */
  void RequestTextures(u32 used_texture_mask) override;
  /** Records that the textures of the current draw are sampled in the current render pass. */
  void MarkTexturesSampledInRenderPass(u32 used_texture_mask, u64 hoist_render_pass_serial);

  VkImageView GetActiveBindingOrNullImageView(u32 fetch_constant_index,
                                              xenos::FetchOpDimension dimension, bool is_signed);

  SamplerParameters GetSamplerParameters(const VulkanShader::SamplerBinding& binding) const;

  /**
   * Returns the sampler and updates its last usage submission index, or VK_NULL_HANDLE on overflow
   * or on failure to create it. Needs an open submission and must run once per submission for every
   * used sampler.
   *
   * @param parameters Sampler configuration to look up or create.
   * @param has_overflown_out Receives true on a sampler overflow in a pending submission.
   */
  VkSampler UseSampler(SamplerParameters parameters, bool& has_overflown_out);
  /**
   * Returns the submission index to await so samplers can be freed after an overflow. It may be
   * the current submission, which then must be ended and a new one started.
   */
  u64 GetSubmissionToAwaitOnSamplerOverflow(u32 overflowed_sampler_count) const;

  /**
   * Returns the 2D view of the front buffer texture for fragment shader reading, or VK_NULL_HANDLE
   * on failure. The red and blue swap flag is set for a guest to host swizzle that swaps red and
   * blue, which devices without imageViewFormatSwizzle need in the presentation fallback.
   *
   * @param width_scaled_out Receives the scaled width.
   * @param height_scaled_out Receives the scaled height.
   * @param format_out Receives the texture format.
   * @param width_unscaled_out Receives the unscaled width when not null.
   * @param height_unscaled_out Receives the unscaled height when not null.
   * @param swap_source_needs_rb_swap_out Receives whether red and blue are swapped, when not null.
   */
  VkImageView RequestSwapTexture(u32& width_scaled_out, u32& height_scaled_out,
                                 xenos::TextureFormat& format_out,
                                 u32* width_unscaled_out = nullptr,
                                 u32* height_unscaled_out = nullptr,
                                 bool* swap_source_needs_rb_swap_out = nullptr);

  bool GetScaledResolveRange(u32 start_unscaled, u32 length_unscaled,
                             u32 length_scaled_alignment_log2, u64& start_scaled_out,
                             u64& length_scaled_out) const;
  bool CommitScaledResolveRange(u32 start_unscaled, u32 length_unscaled,
                                u32 length_scaled_alignment_log2 = 0) {
    return CommitScaledResolveMemory(start_unscaled, length_unscaled, length_scaled_alignment_log2);
  }
  VkBuffer GetScaledResolveBuffer() const { return scaled_resolve_buffer_; }
  void UseScaledResolveBufferForRead();
  void UseScaledResolveBufferForWrite(u64 written_start_scaled, u64 written_length_scaled);

  /**
   * Attempts a direct VkImage->VkImage copy from a 1x MSAA color render target into a uniquely
   * matching existing 2D texture at copy_dest_base, bypassing DumpRenderTargets + ResolveCopy +
   * TextureLoad when readback_resolve == "none" and host VkFormats match bit-for-bit.
   */
  std::string DebugDescribeTexturesAt(u32 address) const {  // TEMP diagnostic
    auto* list = TexturesAtBasePage((address & 0x1FFFFFFF) >> 12);
    if (!list) return "none";
    std::string out;
    for (const Texture* t : *list) {
      const TextureKey k = t->GetKey();
      out += std::format("[f{} {}x{}x{} mip{} st{}]", static_cast<u32>(k.format), k.GetWidth(),
                         k.GetHeight(), k.depth_or_array_size_minus_1 + 1, k.mip_max_level,
                         static_cast<const VulkanTexture*>(t)->GetDirectStorageFormat() != VK_FORMAT_UNDEFINED);
    }
    return out;
  }
  /**
   * Resolves a 1x k_8_8_8_8 color render target region straight into the base level of the only
   * texture that owns the destination memory (tiled 2D, k_8_8_8_8, same endianness), applying the
   * red/blue swap in a compute shader. Skips the EDRAM dump, the resolve copy and the reload of the
   * whole texture. Shared memory is left stale, as with TryDirectResolveFromColorImage.
   */
  u32 direct_resolve_fail_[24] = {};  // TEMP diag
  bool TryDirectResolve8888ToTexture(u32 copy_dest_base, u32 dest_start, u32 dest_length,
                                     u32 dest_pitch_pixels, u32 dest_offset_x, u32 dest_offset_y,
                                     u32 dest_endian, bool swap, VkImage src_image,
                                     VkDescriptorSet src_descriptor_set,
                                     VkDescriptorSetLayout src_descriptor_set_layout, u32 src_x,
                                     u32 src_y, u32 width, u32 height,
                                     VkPipelineStageFlags& src_stage_mask_inout,
                                     VkAccessFlags& src_access_mask_inout,
                                     VkImageLayout& src_layout_inout, bool& aliased_out,
                                     void*& target_out, bool is_depth = false);
  /** After the full resolve of an aliased TryDirectResolve8888ToTexture target. */
  void MarkDirectResolveTargetUpToDate(void* texture);

  bool TryDirectResolveFromColorImage(u32 copy_dest_base, xenos::ColorFormat copy_dest_format,
                                      xenos::ColorRenderTargetFormat src_rt_format,
                                      VkImage src_image, VkFormat src_vk_format, u32 src_x,
                                      u32 src_y, u32 width, u32 height,
                                      VkPipelineStageFlags& src_stage_mask_inout,
                                      VkAccessFlags& src_access_mask_inout,
                                      VkImageLayout& src_layout_inout);

 protected:
  bool IsSignedVersionSeparateForFormat(TextureKey key) const override;
  bool IsScaledResolveSupportedForFormat(TextureKey key) const override;
  u32 GetHostFormatSwizzle(TextureKey key) const override;

  u32 GetMaxHostTextureWidthHeight(xenos::DataDimension dimension) const override;
  u32 GetMaxHostTextureDepthOrArraySize(xenos::DataDimension dimension) const override;

  std::unique_ptr<Texture> CreateTexture(TextureKey key) override;

  bool CommitScaledResolveMemory(u32 start_unscaled, u32 length_unscaled,
                                 u32 length_scaled_alignment_log2 = 0) override;

  /**
   * When the packed mip tail is level 0, the loop counter counts the base tail and the mips tail
   * instead of the stored level.
   *
   * @return True when the load was queued.
   */
  bool LoadHostTextureDataFromResidentMemory(Texture& texture, bool load_base,
                                             bool load_mips) override;

  void UpdateHostTextureBindings(u32 fetch_constant_mask) override;

 private:
  enum LoadDescriptorSetIndex : u8 {
    kLoadDescriptorSetIndexDestination,
    kLoadDescriptorSetIndexSource,
    kLoadDescriptorSetCount,
  };

  struct HostFormat {
    LoadShaderIndex load_shader;
    VkFormat format = VK_FORMAT_UNDEFINED; /**< No integer formats, which are not filterable. */
    bool block_compressed = false; /**< True when kept compressed with the guest block size. */

    bool linear_filterable = false;
    bool storage_image_supported = false;
  };

  struct HostFormatPair {
    HostFormat format_unsigned;
    HostFormat format_signed;
    u32 swizzle = 0; /**< Maps Xenos swizzle components to Vulkan format components. */
    bool unsigned_signed_compatible = false;
  };

  class VulkanTexture final : public Texture {
   public:
    /** Hoist render pass serial of the last render pass a draw sampled this texture in. */
    u64 hoist_sampled_serial = 0;
    /** 32x32 tiles a stale texture got from direct resolves in this frame. */
    std::vector<bool> direct_resolve_coverage;
    u64 direct_resolve_coverage_frame = 0;

    enum class Usage : u8 {
      kUndefined,
      kTransferDestination,
      kComputeStorageWrite,
      kGuestShaderSampled,
      kSwapSampled,
    };

    /**
     * Takes ownership of the image and its memory.
     *
     * @param texture_cache Texture cache supplying the allocator and command processor.
     * @param image Image destroyed with the texture.
     * @param allocation Allocation backing the image.
     * @param track_usage Whether usage transitions are tracked.
     */
    explicit VulkanTexture(VulkanTextureCache& texture_cache, const TextureKey& key, VkImage image,
                           VmaAllocation allocation, bool track_usage = true,
                           VkFormat direct_storage_format = VK_FORMAT_UNDEFINED);
    ~VulkanTexture();

    VkImage GetImage() const { return image_; }
    VkFormat GetDirectStorageFormat() const { return direct_storage_format_; }
    VkDescriptorSet GetOrCreateDirectStorageDescriptorSet(u32 mip_level);

    /**
     * Sets the usage without a transition, the caller inserts the barrier.
     *
     * @return The previous usage.
     */
    Usage SetUsage(Usage new_usage) {
      Usage old_usage = usage_;
      usage_ = new_usage;
      return old_usage;
    }

    VkImageView GetView(bool is_signed, u32 host_swizzle, bool is_array = true);
    VkImageView GetOrCreate3DAs2DImageView(bool is_signed, u32 host_swizzle);

   private:
    union ViewKey {
      u32 key;
      struct {
        u32 is_signed_separate_view : 1;
        u32 host_swizzle : 12;
        u32 is_array : 1;
      };

      ViewKey() : key(0) { REX_STATIC_ASSERT_SIZE(*this, sizeof(key)); }

      using Hasher = rex::KeyHasher<ViewKey>;
      bool operator==(const ViewKey& other_key) const { return key == other_key.key; }
      bool operator!=(const ViewKey& other_key) const { return !(*this == other_key); }
    };

    static constexpr VkComponentSwizzle GetComponentSwizzle(u32 texture_swizzle,
                                                            u32 component_index) {
      xenos::TextureSwizzle texture_component_swizzle =
          static_cast<xenos::TextureSwizzle>((texture_swizzle >> (3 * component_index)) & 0b111);
      if (texture_component_swizzle == static_cast<xenos::TextureSwizzle>(component_index)) {
        // The portability subset requires IDENTITY here, not R, G, B, A.
        return VK_COMPONENT_SWIZZLE_IDENTITY;
      }
      switch (texture_component_swizzle) {
        case xenos::REXGPU_SWIZZLE_R:
          return VK_COMPONENT_SWIZZLE_R;
        case xenos::REXGPU_SWIZZLE_G:
          return VK_COMPONENT_SWIZZLE_G;
        case xenos::REXGPU_SWIZZLE_B:
          return VK_COMPONENT_SWIZZLE_B;
        case xenos::REXGPU_SWIZZLE_A:
          return VK_COMPONENT_SWIZZLE_A;
        case xenos::REXGPU_SWIZZLE_0:
          return VK_COMPONENT_SWIZZLE_ZERO;
        case xenos::REXGPU_SWIZZLE_1:
          return VK_COMPONENT_SWIZZLE_ONE;
        default:
          return VK_COMPONENT_SWIZZLE_IDENTITY;
      }
    }

    VkImage image_;
    VmaAllocation allocation_;
    VkFormat direct_storage_format_ = VK_FORMAT_UNDEFINED;

    Usage usage_ = Usage::kUndefined;

    std::unordered_map<ViewKey, VkImageView, ViewKey::Hasher> views_;
    ViewKey last_view_key_{};
    VkImageView last_view_ = VK_NULL_HANDLE;
    std::array<VkImageView, xenos::kTextureMaxMips> direct_storage_views_{};
    std::array<VkDescriptorSet, xenos::kTextureMaxMips> direct_storage_descriptor_sets_{};
    std::unique_ptr<VulkanTexture> texture_3d_as_2d_;
    VkImageView image_view_3d_as_2d_unsigned_ = VK_NULL_HANDLE;
    VkImageView image_view_3d_as_2d_signed_ = VK_NULL_HANDLE;
  };

  struct VulkanTextureBinding {
    VkImageView image_view_unsigned;
    VkImageView image_view_signed;

    VulkanTextureBinding() { Reset(); }

    void Reset() {
      image_view_unsigned = VK_NULL_HANDLE;
      image_view_signed = VK_NULL_HANDLE;
    }
  };

  struct Sampler {
    VkSampler sampler;
    bool uses_custom_border_color;
    u64 last_usage_submission;
    std::pair<const SamplerParameters, Sampler>* used_previous;
    std::pair<const SamplerParameters, Sampler>* used_next;
  };

  static constexpr bool AreDimensionsCompatible(xenos::FetchOpDimension binding_dimension,
                                                xenos::DataDimension resource_dimension) {
    switch (binding_dimension) {
      case xenos::FetchOpDimension::k1D:
      case xenos::FetchOpDimension::k2D:
        return resource_dimension == xenos::DataDimension::k1D ||
               resource_dimension == xenos::DataDimension::k2DOrStacked ||
               resource_dimension == xenos::DataDimension::k3D;
      case xenos::FetchOpDimension::k3DOrStacked:
        return resource_dimension == xenos::DataDimension::k3D;
      case xenos::FetchOpDimension::kCube:
        return resource_dimension == xenos::DataDimension::kCube;
      default:
        return false;
    }
  }

  /**
   * Creates the host formats, load pipelines, null images and sampler limit. Takes every sampler
   * allocation slot of the VkDevice except 16 kept for the overlay and the UI samplers.
   */
  bool Initialize();
  bool InitializeScaledResolveBuffer();
  void ShutdownScaledResolveBuffer();

  const HostFormatPair& GetHostFormatPair(TextureKey key) const;

  void GetTextureUsageMasks(VulkanTexture::Usage usage, VkPipelineStageFlags& stage_mask,
                            VkAccessFlags& access_mask, VkImageLayout& layout) const;
  bool AllocateScaledResolveBuffer(u64 start_scaled, u64 length_scaled);
  void GetScaledResolveUsageMasks(VkPipelineStageFlags& stage_mask_out,
                                  VkAccessFlags& access_mask_out, bool write) const;

  xenos::ClampMode NormalizeClampMode(xenos::ClampMode clamp_mode) const;

  VulkanCommandProcessor& command_processor_;
  VkPipelineStageFlags guest_shader_pipeline_stages_;

  // VMA suballocates because some drivers limit allocations to 4096.
  VmaAllocator vma_allocator_ = VK_NULL_HANDLE;

  static const HostFormatPair kBestHostFormats[64];
  static const HostFormatPair kHostFormatGBGRUnaligned;
  static const HostFormatPair kHostFormatBGRGUnaligned;
  static const HostFormatPair kHostFormatDXT1Unaligned;
  static const HostFormatPair kHostFormatDXT23Unaligned;
  static const HostFormatPair kHostFormatDXT45Unaligned;
  static const HostFormatPair kHostFormatDXNUnaligned;
  static const HostFormatPair kHostFormatDXT5AUnaligned;
  HostFormatPair host_formats_[64];

  VkPipelineLayout load_pipeline_layout_ = VK_NULL_HANDLE;
  std::array<VkPipeline, kLoadShaderCount> load_pipelines_{};
  std::array<VkPipeline, kLoadShaderCount> load_pipelines_scaled_{};

  enum DirectLoadShaderIndex : u8 {
    kDirectLoad32bpb,
    kDirectLoad64bpb,
    kDirectLoad128bpb,
    kDirectLoadDepthUnorm,
    kDirectLoadCount,
  };
  struct DirectLoadConstants {
    u32 guest_offset_bytes;
    u32 guest_layer_stride;
    u32 guest_pitch;
    u32 flags;
    u32 width;
    u32 height;
    u32 packed_x;
    u32 packed_y;
    u32 base_layer;
    u32 layer_count;
  };
  bool InitializeDirectLoad();
  VkFormat GetDirectStorageFormat(TextureKey key) const;
  bool TryDirectLoadHostTextureData(
      VulkanTexture& vulkan_texture, LoadShaderIndex load_shader, u32 level_first, u32 level_last,
      u32 level_packed,
      const std::array<u64, Texture::kMaxSubresourceLoopLevels>& loop_level_layer_masks,
      u32 array_size);

  bool direct_load_supported_ = false;
  // [0] k_8_8_8_8 color, [1] kD24S8 depth.
  VkPipelineLayout direct_resolve_layout_[2] = {};
  VkPipeline direct_resolve_pipeline_[2] = {};
  bool direct_resolve_init_tried_[2] = {};
  bool direct_storage_format_supported_[3] = {};
  VkDescriptorSetLayout direct_load_storage_image_set_layout_ = VK_NULL_HANDLE;
  VkPipelineLayout direct_load_pipeline_layout_ = VK_NULL_HANDLE;
  std::array<VkPipeline, kDirectLoadCount> direct_load_pipelines_{};
  VkDescriptorPool direct_load_source_pool_ = VK_NULL_HANDLE;
  VkDescriptorSet direct_load_source_descriptor_set_ = VK_NULL_HANDLE;
  static const VkDescriptorPoolSize kDirectStorageImagePoolSize;
  std::unique_ptr<gpu::vulkan::LinkedTypeDescriptorSetAllocator>
      direct_storage_descriptor_allocator_;
  std::vector<VkDescriptorSet> direct_storage_descriptor_sets_free_;

  std::array<VkDeviceMemory, 2> null_images_memory_{};
  VkImage null_image_2d_array_cube_ = VK_NULL_HANDLE;
  VkImage null_image_3d_ = VK_NULL_HANDLE;
  VkImageView null_image_view_2d_array_ = VK_NULL_HANDLE;
  VkImageView null_image_view_cube_ = VK_NULL_HANDLE;
  VkImageView null_image_view_3d_ = VK_NULL_HANDLE;
  bool null_images_cleared_ = false;

  std::array<VulkanTextureBinding, xenos::kTextureFetchConstantCount> vulkan_texture_bindings_;

  enum : u8 {
    kUnsupportedResourceBit = 1,
    kUnsupportedUnormBit = kUnsupportedResourceBit << 1,
    kUnsupportedSnormBit = kUnsupportedUnormBit << 1,
  };
  u8 unsupported_format_features_used_[64] = {};

  u32 sampler_max_count_;

  xenos::AnisoFilter max_anisotropy_;

  std::unordered_map<SamplerParameters, Sampler, SamplerParameters::Hasher> samplers_;
  std::pair<const SamplerParameters, Sampler>* sampler_used_first_ = nullptr;
  std::pair<const SamplerParameters, Sampler>* sampler_used_last_ = nullptr;
  u32 custom_border_color_sampler_count_ = 0;

  VkBuffer scaled_resolve_buffer_ = VK_NULL_HANDLE;
  u64 scaled_resolve_buffer_size_ = 0;
  bool scaled_resolve_buffer_sparse_ = false;
  u32 scaled_resolve_buffer_memory_type_ = UINT32_MAX;
  std::vector<VkDeviceMemory> scaled_resolve_buffer_memory_;
  u32 scaled_resolve_sparse_granularity_log2_ = UINT32_MAX;
  std::vector<u64> scaled_resolve_sparse_allocated_;
  bool scaled_resolve_last_usage_write_ = false;
  std::pair<u64, u64> scaled_resolve_last_written_range_{0, 0};
};

}  // namespace rex::gpu::vulkan
