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
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstdint>

#include <rex/bit.h>
#include <rex/assert.h>
#include <rex/platform/perf.h>
#include <rex/xenos/ucode.h>
#include <rex/xenos/register.h>
#include "gpu/xenos/draw_extent_estimator.h"
#include "gpu/xenos/physical_memory.h"
#include <rex/xenos/fetch.h>
#include <rex/xenos/format.h>
#include <rex/xenos/state.h>
#include <rex/memory.h>
#include "gpu/xenos/host/fixed_point.h"

namespace rex::gpu {

void DrawExtentEstimator::PositionYExportSink::Export(xenos::ucode::ExportRegister export_register,
                                                      const f32* value, u32 value_mask) {
  if (export_register == xenos::ucode::ExportRegister::kVSPosition) {
    if (value_mask & 0b0001) {
      position_x_ = value[0];
    }
    if (value_mask & 0b0010) {
      position_y_ = value[1];
    }
    if (value_mask & 0b0100) {
      position_z_ = value[2];
    }
    if (value_mask & 0b1000) {
      position_w_ = value[3];
    }
  } else if (export_register == xenos::ucode::ExportRegister::kVSPointSizeEdgeFlagKillVertex) {
    if (value_mask & 0b0001) {
      point_size_ = value[0];
    }
    if (value_mask & 0b0100) {
      vertex_kill_ = std::bit_cast<u32>(value[2]);
    }
  }
}

u32 DrawExtentEstimator::EstimateVertexMaxY(const Shader& vertex_shader) {
  REX_PROFILE_SCOPE("gpu");

  const xenos::RegisterFile& regs = register_file_;

  auto vgt_draw_initiator = regs.Get<xenos::reg::VGT_DRAW_INITIATOR>();
  if (!vgt_draw_initiator.num_indices) {
    return 0;
  }
  if (vgt_draw_initiator.source_select != xenos::SourceSelect::kDMA &&
      vgt_draw_initiator.source_select != xenos::SourceSelect::kAutoIndex) {
    return xenos::kTexture2DCubeMaxWidthHeight;
  }

  if (xenos::IsMajorModeExplicit(vgt_draw_initiator.major_mode, vgt_draw_initiator.prim_type) &&
      regs.Get<xenos::reg::VGT_OUTPUT_PATH_CNTL>().path_select ==
          xenos::VGTOutputPath::kTessellationEnable) {
    return xenos::kTexture2DCubeMaxWidthHeight;
  }

  REX_ASSERT(vertex_shader.GetType() == xenos::ShaderType::kVertex);
  REX_ASSERT(vertex_shader.IsUcodeAnalyzed());
  if (!ShaderInterpreter::CanInterpretShader(vertex_shader)) {
    return xenos::kTexture2DCubeMaxWidthHeight;
  }

  auto vgt_dma_size = regs.Get<xenos::reg::VGT_DMA_SIZE>();
  union {
    const void* index_buffer;
    const u16* index_buffer_16;
    const u32* index_buffer_32;
  };
  xenos::Endian index_endian = vgt_dma_size.swap_mode;
  if (vgt_draw_initiator.source_select == xenos::SourceSelect::kDMA) {
    xenos::IndexFormat index_format = vgt_draw_initiator.index_size;
    u32 index_buffer_base = regs[std::to_underlying(xenos::Register::VGT_DMA_BASE)];
    if (index_format == xenos::IndexFormat::kInt16) {
      // Index endianness is handled as in the PrimitiveProcessor.
      if (index_endian == xenos::Endian::k8in32) {
        index_endian = xenos::Endian::k8in16;
      } else if (index_endian == xenos::Endian::k16in32) {
        index_endian = xenos::Endian::kNone;
      }
      index_buffer_base &= ~static_cast<u32>(sizeof(u16) - 1);
    } else {
      REX_ASSERT(index_format == xenos::IndexFormat::kInt32);
      index_buffer_base &= ~static_cast<u32>(sizeof(u32) - 1);
    }
    index_buffer = GetPhysicalToEndForRead(physical_memory_, index_buffer_base);
    if (!index_buffer) {
      return xenos::kTexture2DCubeMaxWidthHeight;
    }
  }
  auto pa_su_sc_mode_cntl = regs.Get<xenos::reg::PA_SU_SC_MODE_CNTL>();
  u32 reset_index = regs.Get<xenos::reg::VGT_MULTI_PRIM_IB_RESET_INDX>().reset_indx;
  u32 index_offset = regs.Get<xenos::reg::VGT_INDX_OFFSET>().indx_offset;
  u32 min_index = regs.Get<xenos::reg::VGT_MIN_VTX_INDX>().min_indx;
  u32 max_index = regs.Get<xenos::reg::VGT_MAX_VTX_INDX>().max_indx;

  auto pa_cl_vte_cntl = regs.Get<xenos::reg::PA_CL_VTE_CNTL>();
  f32 viewport_y_scale =
      pa_cl_vte_cntl.vport_y_scale_ena ? regs.Get<f32>(xenos::Register::PA_CL_VPORT_YSCALE) : 1.0f;
  f32 viewport_y_offset = pa_cl_vte_cntl.vport_y_offset_ena
                              ? regs.Get<f32>(xenos::Register::PA_CL_VPORT_YOFFSET)
                              : 0.0f;

  i32 point_vertex_min_diameter_float = 0;
  i32 point_vertex_max_diameter_float = 0;
  f32 point_constant_radius_y = 0.0f;
  if (vgt_draw_initiator.prim_type == xenos::PrimitiveType::kPointList) {
    auto pa_su_point_minmax = regs.Get<xenos::reg::PA_SU_POINT_MINMAX>();
    point_vertex_min_diameter_float =
        std::bit_cast<i32>(static_cast<f32>(pa_su_point_minmax.min_size) * (2.0f / 16.0f));
    point_vertex_max_diameter_float =
        std::bit_cast<i32>(static_cast<f32>(pa_su_point_minmax.max_size) * (2.0f / 16.0f));
    point_constant_radius_y =
        static_cast<f32>(regs.Get<xenos::reg::PA_SU_POINT_SIZE>().height) * (1.0f / 16.0f);
  }

  f32 max_y = -FLT_MAX;

  shader_interpreter_.SetShader(vertex_shader);

  PositionYExportSink position_y_export_sink;
  shader_interpreter_.SetExportSink(&position_y_export_sink);
  for (u32 i = 0; i < vgt_draw_initiator.num_indices; ++i) {
    u32 vertex_index;
    if (vgt_draw_initiator.source_select == xenos::SourceSelect::kDMA) {
      if (i < vgt_dma_size.num_words) {
        if (vgt_draw_initiator.index_size == xenos::IndexFormat::kInt16) {
          vertex_index = index_buffer_16[i];
        } else {
          vertex_index = index_buffer_32[i];
        }
        // The Xenos uses 24 bits of the index, as reset_indx is 24 bit.
        vertex_index = xenos::GPUSwap(vertex_index, index_endian) & 0xFFFFFF;
      } else {
        vertex_index = 0;
      }
      if (pa_su_sc_mode_cntl.multi_prim_ib_ena && vertex_index == reset_index) {
        continue;
      }
    } else {
      REX_ASSERT(vgt_draw_initiator.source_select == xenos::SourceSelect::kAutoIndex);
      vertex_index = i;
    }
    vertex_index =
        std::min(max_index, std::max(min_index, (vertex_index + index_offset) & 0xFFFFFF));

    position_y_export_sink.Reset();

    shader_interpreter_.GetTempRegisters()[0] = static_cast<f32>(vertex_index);
    shader_interpreter_.Execute();

    if (position_y_export_sink.GetVertexKill().has_value() &&
        (position_y_export_sink.GetVertexKill().value() & ~(UINT32_C(1) << 31))) {
      continue;
    }
    if (!position_y_export_sink.GetPositionY().has_value()) {
      continue;
    }
    f32 vertex_y = position_y_export_sink.GetPositionY().value();
    if (!pa_cl_vte_cntl.vtx_xy_fmt) {
      if (!position_y_export_sink.GetPositionW().has_value()) {
        continue;
      }
      vertex_y /= position_y_export_sink.GetPositionW().value();
    }

    vertex_y = vertex_y * viewport_y_scale + viewport_y_offset;

    if (vgt_draw_initiator.prim_type == xenos::PrimitiveType::kPointList) {
      f32 point_radius_y;
      if (position_y_export_sink.GetPointSize().has_value()) {
        point_radius_y =
            0.5f *
            std::bit_cast<f32>(std::min(
                point_vertex_max_diameter_float,
                std::max(point_vertex_min_diameter_float,
                         std::bit_cast<i32>(position_y_export_sink.GetPointSize().value()))));
      } else {
        point_radius_y = point_constant_radius_y;
      }
      vertex_y += point_radius_y;
    }

    max_y = std::max(max_y, vertex_y);
  }
  shader_interpreter_.SetExportSink(nullptr);

  i32 max_y_24p8 = gpu::FloatToD3D11Fixed16p8(max_y);
  if (regs.Get<xenos::reg::PA_SU_VTX_CNTL>().pix_center == xenos::PixelCenter::kD3DZero) {
    max_y_24p8 += 128;
  }
  if (pa_su_sc_mode_cntl.vtx_window_offset_enable) {
    max_y_24p8 += regs.Get<xenos::reg::PA_SC_WINDOW_OFFSET>().window_y_offset * 256;
  }
  // Top left rule, so the 0.5 sample is exclusive without MSAA and the 1.0 sample with MSAA.
  auto rb_surface_info = regs.Get<xenos::reg::RB_SURFACE_INFO>();
  return (static_cast<u32>(std::max(static_cast<i32>(0), max_y_24p8)) +
          ((rb_surface_info.msaa_samples == xenos::MSAASamples::k1X) ? 127 : 255)) >>
         8;
}

u32 DrawExtentEstimator::EstimateMaxY(bool try_to_estimate_vertex_max_y,
                                      const Shader& vertex_shader) {
  REX_PROFILE_SCOPE("gpu");

  const xenos::RegisterFile& regs = register_file_;

  auto pa_sc_window_offset = regs.Get<xenos::reg::PA_SC_WINDOW_OFFSET>();
  i32 window_y_offset = pa_sc_window_offset.window_y_offset;

  auto pa_sc_window_scissor_br = regs.Get<xenos::reg::PA_SC_WINDOW_SCISSOR_BR>();
  i32 scissor_bottom = static_cast<i32>(pa_sc_window_scissor_br.br_y);
  bool scissor_window_offset =
      !regs.Get<xenos::reg::PA_SC_WINDOW_SCISSOR_TL>().window_offset_disable;
  if (scissor_window_offset) {
    scissor_bottom += window_y_offset;
  }
  auto pa_sc_screen_scissor_br = regs.Get<xenos::reg::PA_SC_SCREEN_SCISSOR_BR>();
  scissor_bottom = std::min(scissor_bottom, static_cast<i32>(pa_sc_screen_scissor_br.br_y));
  u32 max_y = static_cast<u32>(std::max(scissor_bottom, static_cast<i32>(0)));

  if (regs.Get<xenos::reg::PA_CL_CLIP_CNTL>().clip_disable) {
    if (try_to_estimate_vertex_max_y && settings_.execute_unclipped_draw_vs_on_cpu.Get()) {
      bool estimate_vertex_max_y;
      auto vgt_draw_initiator = regs.Get<xenos::reg::VGT_DRAW_INITIATOR>();
      if (settings_.execute_unclipped_draw_vs_on_cpu_with_scissor.Get() ||
          (vgt_draw_initiator.prim_type == xenos::PrimitiveType::kRectangleList &&
           vgt_draw_initiator.num_indices <= 12)) {
        estimate_vertex_max_y = true;
      } else {
        estimate_vertex_max_y = false;
        if (scissor_bottom >= static_cast<i32>(xenos::kTexture2DCubeMaxWidthHeight)) {
          i32 scissor_right = static_cast<i32>(pa_sc_window_scissor_br.br_x);
          if (scissor_window_offset) {
            scissor_right += pa_sc_window_offset.window_x_offset;
          }
          scissor_right = std::min(scissor_right, static_cast<i32>(pa_sc_screen_scissor_br.br_x));
          if (scissor_right >= static_cast<i32>(xenos::kTexture2DCubeMaxWidthHeight)) {
            estimate_vertex_max_y = true;
          }
        }
      }
      if (estimate_vertex_max_y) {
        max_y = std::min(max_y, EstimateVertexMaxY(vertex_shader));
      }
    }
  } else {
    auto pa_cl_vte_cntl = regs.Get<xenos::reg::PA_CL_VTE_CNTL>();
    f32 viewport_bottom = 0.0f;
    if (regs.Get<xenos::reg::PA_SU_SC_MODE_CNTL>().vtx_window_offset_enable) {
      viewport_bottom += static_cast<f32>(window_y_offset);
    }
    if (regs.Get<xenos::reg::PA_SU_VTX_CNTL>().pix_center == xenos::PixelCenter::kD3DZero) {
      viewport_bottom += 0.5f;
    }
    if (pa_cl_vte_cntl.vport_y_offset_ena) {
      viewport_bottom += regs.Get<f32>(xenos::Register::PA_CL_VPORT_YOFFSET);
    }
    viewport_bottom += pa_cl_vte_cntl.vport_y_scale_ena
                           ? std::abs(regs.Get<f32>(xenos::Register::PA_CL_VPORT_YSCALE))
                           : 1.0f;
    max_y = static_cast<u32>(std::min(static_cast<f32>(max_y), std::max(0.0f, viewport_bottom)));
  }

  return max_y;
}

bool DrawExtentEstimator::EstimateSingleRectListCoveredBounds(const Shader& vertex_shader,
                                                              u32& min_x_out, u32& min_y_out,
                                                              u32& max_x_out, u32& max_y_out,
                                                              f32* constant_z_out) {
  const xenos::RegisterFile& regs = register_file_;
  auto vgt_draw_initiator = regs.Get<xenos::reg::VGT_DRAW_INITIATOR>();
  if (vgt_draw_initiator.prim_type != xenos::PrimitiveType::kRectangleList ||
      vgt_draw_initiator.num_indices != 3) {
    return false;
  }
  if (vgt_draw_initiator.source_select != xenos::SourceSelect::kDMA &&
      vgt_draw_initiator.source_select != xenos::SourceSelect::kAutoIndex) {
    return false;
  }
  if (xenos::IsMajorModeExplicit(vgt_draw_initiator.major_mode, vgt_draw_initiator.prim_type) &&
      regs.Get<xenos::reg::VGT_OUTPUT_PATH_CNTL>().path_select ==
          xenos::VGTOutputPath::kTessellationEnable) {
    return false;
  }
  auto pa_cl_clip_cntl = regs.Get<xenos::reg::PA_CL_CLIP_CNTL>();
  if (!pa_cl_clip_cntl.clip_disable && pa_cl_clip_cntl.ucp_ena != 0) {
    return false;
  }
  if (!ShaderInterpreter::CanInterpretShader(vertex_shader)) {
    return false;
  }

  auto vgt_dma_size = regs.Get<xenos::reg::VGT_DMA_SIZE>();
  union {
    const void* index_buffer;
    const u16* index_buffer_16;
    const u32* index_buffer_32;
  };
  xenos::Endian index_endian = vgt_dma_size.swap_mode;
  if (vgt_draw_initiator.source_select == xenos::SourceSelect::kDMA) {
    xenos::IndexFormat index_format = vgt_draw_initiator.index_size;
    u32 index_buffer_base = regs[std::to_underlying(xenos::Register::VGT_DMA_BASE)];
    if (index_format == xenos::IndexFormat::kInt16) {
      if (index_endian == xenos::Endian::k8in32) {
        index_endian = xenos::Endian::k8in16;
      } else if (index_endian == xenos::Endian::k16in32) {
        index_endian = xenos::Endian::kNone;
      }
      index_buffer_base &= ~static_cast<u32>(sizeof(u16) - 1);
    } else {
      index_buffer_base &= ~static_cast<u32>(sizeof(u32) - 1);
    }
    index_buffer = GetPhysicalToEndForRead(physical_memory_, index_buffer_base);
    if (!index_buffer) {
      return false;
    }
  }

  auto pa_su_sc_mode_cntl = regs.Get<xenos::reg::PA_SU_SC_MODE_CNTL>();
  u32 reset_index = regs.Get<xenos::reg::VGT_MULTI_PRIM_IB_RESET_INDX>().reset_indx;
  u32 index_offset = regs.Get<xenos::reg::VGT_INDX_OFFSET>().indx_offset;
  u32 min_index = regs.Get<xenos::reg::VGT_MIN_VTX_INDX>().min_indx;
  u32 max_index = regs.Get<xenos::reg::VGT_MAX_VTX_INDX>().max_indx;

  auto pa_cl_vte_cntl = regs.Get<xenos::reg::PA_CL_VTE_CNTL>();
  f32 viewport_x_scale =
      pa_cl_vte_cntl.vport_x_scale_ena ? regs.Get<f32>(xenos::Register::PA_CL_VPORT_XSCALE) : 1.0f;
  f32 viewport_x_offset =
      pa_cl_vte_cntl.vport_x_offset_ena ? regs.Get<f32>(xenos::Register::PA_CL_VPORT_XOFFSET) : 0.0f;
  f32 viewport_y_scale =
      pa_cl_vte_cntl.vport_y_scale_ena ? regs.Get<f32>(xenos::Register::PA_CL_VPORT_YSCALE) : 1.0f;
  f32 viewport_y_offset =
      pa_cl_vte_cntl.vport_y_offset_ena ? regs.Get<f32>(xenos::Register::PA_CL_VPORT_YOFFSET) : 0.0f;
  f32 viewport_z_scale =
      pa_cl_vte_cntl.vport_z_scale_ena ? regs.Get<f32>(xenos::Register::PA_CL_VPORT_ZSCALE) : 1.0f;
  f32 viewport_z_offset =
      pa_cl_vte_cntl.vport_z_offset_ena ? regs.Get<f32>(xenos::Register::PA_CL_VPORT_ZOFFSET) : 0.0f;

  f32 min_x = FLT_MAX;
  f32 max_x = -FLT_MAX;
  f32 min_y = FLT_MAX;
  f32 max_y = -FLT_MAX;
  f32 vx[3], vy[3], vz[3];
  bool have_constant_z = (constant_z_out != nullptr);

  shader_interpreter_.SetShader(vertex_shader);
  PositionYExportSink export_sink;
  shader_interpreter_.SetExportSink(&export_sink);
  for (u32 i = 0; i < 3; ++i) {
    u32 vertex_index;
    if (vgt_draw_initiator.source_select == xenos::SourceSelect::kDMA) {
      if (i < vgt_dma_size.num_words) {
        vertex_index = (vgt_draw_initiator.index_size == xenos::IndexFormat::kInt16)
                           ? index_buffer_16[i]
                           : index_buffer_32[i];
        vertex_index = xenos::GPUSwap(vertex_index, index_endian) & 0xFFFFFF;
      } else {
        vertex_index = 0;
      }
      if (pa_su_sc_mode_cntl.multi_prim_ib_ena && vertex_index == reset_index) {
        shader_interpreter_.SetExportSink(nullptr);
        return false;
      }
    } else {
      vertex_index = i;
    }
    vertex_index =
        std::min(max_index, std::max(min_index, (vertex_index + index_offset) & 0xFFFFFF));

    export_sink.Reset();
    shader_interpreter_.GetTempRegisters()[0] = static_cast<f32>(vertex_index);
    shader_interpreter_.Execute();

    if (export_sink.GetVertexKill().has_value() &&
        (export_sink.GetVertexKill().value() & ~(UINT32_C(1) << 31))) {
      shader_interpreter_.SetExportSink(nullptr);
      return false;
    }
    if (!export_sink.GetPositionX().has_value() || !export_sink.GetPositionY().has_value()) {
      shader_interpreter_.SetExportSink(nullptr);
      return false;
    }
    f32 x = export_sink.GetPositionX().value();
    f32 y = export_sink.GetPositionY().value();
    f32 w_val = 1.0f;
    if (!pa_cl_vte_cntl.vtx_xy_fmt || (have_constant_z && !pa_cl_vte_cntl.vtx_z_fmt)) {
      if (!export_sink.GetPositionW().has_value()) {
        shader_interpreter_.SetExportSink(nullptr);
        return false;
      }
      w_val = export_sink.GetPositionW().value();
      if (!std::isfinite(w_val) || w_val <= 0.0f) {
        shader_interpreter_.SetExportSink(nullptr);
        return false;
      }
    }
    if (!pa_cl_vte_cntl.vtx_xy_fmt) {
      x /= w_val;
      y /= w_val;
    }
    x = x * viewport_x_scale + viewport_x_offset;
    y = y * viewport_y_scale + viewport_y_offset;
    if (!std::isfinite(x) || !std::isfinite(y)) {
      shader_interpreter_.SetExportSink(nullptr);
      return false;
    }
    if (have_constant_z) {
      if (!export_sink.GetPositionZ().has_value()) {
        have_constant_z = false;
      } else {
        f32 z = export_sink.GetPositionZ().value();
        if (!pa_cl_vte_cntl.vtx_z_fmt) {
          z /= w_val;
        }
        z = z * viewport_z_scale + viewport_z_offset;
        if (!std::isfinite(z)) {
          have_constant_z = false;
        } else {
          vz[i] = z;
        }
      }
    }
    vx[i] = x;
    vy[i] = y;
    min_x = std::min(min_x, x);
    max_x = std::max(max_x, x);
    min_y = std::min(min_y, y);
    max_y = std::max(max_y, y);
  }
  shader_interpreter_.SetExportSink(nullptr);

  // Verify the 3 vertices form an axis-aligned rectangle.
  if (!(min_x < max_x) || !(min_y < max_y)) {
    return false;
  }
  for (u32 i = 0; i < 3; ++i) {
    if ((vx[i] != min_x && vx[i] != max_x) || (vy[i] != min_y && vy[i] != max_y)) {
      return false;
    }
  }

  i32 min_x_24p8 = gpu::FloatToD3D11Fixed16p8(min_x);
  i32 max_x_24p8 = gpu::FloatToD3D11Fixed16p8(max_x);
  i32 min_y_24p8 = gpu::FloatToD3D11Fixed16p8(min_y);
  i32 max_y_24p8 = gpu::FloatToD3D11Fixed16p8(max_y);
  if (regs.Get<xenos::reg::PA_SU_VTX_CNTL>().pix_center == xenos::PixelCenter::kD3DZero) {
    min_x_24p8 += 128;
    max_x_24p8 += 128;
    min_y_24p8 += 128;
    max_y_24p8 += 128;
  }
  auto pa_sc_window_offset = regs.Get<xenos::reg::PA_SC_WINDOW_OFFSET>();
  if (pa_su_sc_mode_cntl.vtx_window_offset_enable) {
    min_x_24p8 += pa_sc_window_offset.window_x_offset * 256;
    max_x_24p8 += pa_sc_window_offset.window_x_offset * 256;
    min_y_24p8 += pa_sc_window_offset.window_y_offset * 256;
    max_y_24p8 += pa_sc_window_offset.window_y_offset * 256;
  }

  // Conservative inner pixel bounds: at 1x MSAA pixel centers are at +0.5 (128 in 24.8), so
  // min_24p8 <= 128 covers pixel 0 (top-left rule). At 2x/4x MSAA require full pixel coverage.
  const bool msaa_1x =
      regs.Get<xenos::reg::RB_SURFACE_INFO>().msaa_samples == xenos::MSAASamples::k1X;
  const i32 min_bias = msaa_1x ? 127 : 255;
  i32 rx0 = (std::max(static_cast<i32>(0), min_x_24p8) + min_bias) >> 8;
  i32 ry0 = (std::max(static_cast<i32>(0), min_y_24p8) + min_bias) >> 8;
  i32 rx1 = std::max(static_cast<i32>(0), max_x_24p8) >> 8;
  i32 ry1 = std::max(static_cast<i32>(0), max_y_24p8) >> 8;

  // Intersect with window and screen scissors.
  auto pa_sc_window_scissor_tl = regs.Get<xenos::reg::PA_SC_WINDOW_SCISSOR_TL>();
  auto pa_sc_window_scissor_br = regs.Get<xenos::reg::PA_SC_WINDOW_SCISSOR_BR>();
  i32 sc_l = static_cast<i32>(pa_sc_window_scissor_tl.tl_x);
  i32 sc_t = static_cast<i32>(pa_sc_window_scissor_tl.tl_y);
  i32 sc_r = static_cast<i32>(pa_sc_window_scissor_br.br_x);
  i32 sc_b = static_cast<i32>(pa_sc_window_scissor_br.br_y);
  if (!pa_sc_window_scissor_tl.window_offset_disable) {
    sc_l += pa_sc_window_offset.window_x_offset;
    sc_t += pa_sc_window_offset.window_y_offset;
    sc_r += pa_sc_window_offset.window_x_offset;
    sc_b += pa_sc_window_offset.window_y_offset;
  }
  auto pa_sc_screen_scissor_tl = regs.Get<xenos::reg::PA_SC_SCREEN_SCISSOR_TL>();
  auto pa_sc_screen_scissor_br = regs.Get<xenos::reg::PA_SC_SCREEN_SCISSOR_BR>();
  sc_l = std::max(sc_l, static_cast<i32>(pa_sc_screen_scissor_tl.tl_x));
  sc_t = std::max(sc_t, static_cast<i32>(pa_sc_screen_scissor_tl.tl_y));
  sc_r = std::min(sc_r, static_cast<i32>(pa_sc_screen_scissor_br.br_x));
  sc_b = std::min(sc_b, static_cast<i32>(pa_sc_screen_scissor_br.br_y));

  rx0 = std::max(rx0, std::max(static_cast<i32>(0), sc_l));
  ry0 = std::max(ry0, std::max(static_cast<i32>(0), sc_t));
  rx1 = std::min(rx1, std::max(static_cast<i32>(0), sc_r));
  ry1 = std::min(ry1, std::max(static_cast<i32>(0), sc_b));
  if (rx0 >= rx1 || ry0 >= ry1) {
    return false;
  }
  min_x_out = static_cast<u32>(rx0);
  min_y_out = static_cast<u32>(ry0);
  max_x_out = static_cast<u32>(rx1);
  max_y_out = static_cast<u32>(ry1);
  if (constant_z_out) {
    if (have_constant_z && vz[0] == vz[1] && vz[1] == vz[2]) {
      *constant_z_out = vz[0];
    } else {
      *constant_z_out = std::nanf("");
    }
  }
  return true;
}

bool DrawExtentEstimator::EstimateFullOverwriteCoveredBounds(const Shader& vertex_shader,
                                                             u32& min_x_out, u32& min_y_out,
                                                             u32& max_x_out, u32& max_y_out) {
  const xenos::RegisterFile& regs = register_file_;
  auto vgt_draw_initiator = regs.Get<xenos::reg::VGT_DRAW_INITIATOR>();
  const xenos::PrimitiveType prim_type = vgt_draw_initiator.prim_type;
  const u32 num_indices = vgt_draw_initiator.num_indices;
  if (prim_type == xenos::PrimitiveType::kRectangleList && num_indices == 3) {
    return EstimateSingleRectListCoveredBounds(vertex_shader, min_x_out, min_y_out, max_x_out,
                                               max_y_out);
  }
  const bool is_tri_3 = (prim_type == xenos::PrimitiveType::kTriangleList && num_indices == 3);
  const bool is_tri_6 = (prim_type == xenos::PrimitiveType::kTriangleList && num_indices == 6);
  const bool is_strip_4 = (prim_type == xenos::PrimitiveType::kTriangleStrip && num_indices == 4);
  const bool is_quad_4 = (prim_type == xenos::PrimitiveType::kQuadList && num_indices == 4);
  if (!is_tri_3 && !is_tri_6 && !is_strip_4 && !is_quad_4) {
    return false;
  }
  if (vgt_draw_initiator.source_select != xenos::SourceSelect::kDMA &&
      vgt_draw_initiator.source_select != xenos::SourceSelect::kAutoIndex) {
    return false;
  }
  if (xenos::IsMajorModeExplicit(vgt_draw_initiator.major_mode, prim_type) &&
      regs.Get<xenos::reg::VGT_OUTPUT_PATH_CNTL>().path_select ==
          xenos::VGTOutputPath::kTessellationEnable) {
    return false;
  }
  auto pa_su_sc_mode_cntl = regs.Get<xenos::reg::PA_SU_SC_MODE_CNTL>();
  if (pa_su_sc_mode_cntl.cull_front && pa_su_sc_mode_cntl.cull_back) {
    return false;
  }
  auto pa_cl_clip_cntl = regs.Get<xenos::reg::PA_CL_CLIP_CNTL>();
  if (!pa_cl_clip_cntl.clip_disable && pa_cl_clip_cntl.ucp_ena != 0) {
    return false;
  }
  if (!ShaderInterpreter::CanInterpretShader(vertex_shader)) {
    return false;
  }

  auto vgt_dma_size = regs.Get<xenos::reg::VGT_DMA_SIZE>();
  union {
    const void* index_buffer;
    const u16* index_buffer_16;
    const u32* index_buffer_32;
  };
  xenos::Endian index_endian = vgt_dma_size.swap_mode;
  if (vgt_draw_initiator.source_select == xenos::SourceSelect::kDMA) {
    xenos::IndexFormat index_format = vgt_draw_initiator.index_size;
    u32 index_buffer_base = regs[std::to_underlying(xenos::Register::VGT_DMA_BASE)];
    if (index_format == xenos::IndexFormat::kInt16) {
      if (index_endian == xenos::Endian::k8in32) {
        index_endian = xenos::Endian::k8in16;
      } else if (index_endian == xenos::Endian::k16in32) {
        index_endian = xenos::Endian::kNone;
      }
      index_buffer_base &= ~static_cast<u32>(sizeof(u16) - 1);
    } else {
      index_buffer_base &= ~static_cast<u32>(sizeof(u32) - 1);
    }
    index_buffer = GetPhysicalToEndForRead(physical_memory_, index_buffer_base);
    if (!index_buffer) {
      return false;
    }
  }

  u32 reset_index = regs.Get<xenos::reg::VGT_MULTI_PRIM_IB_RESET_INDX>().reset_indx;
  u32 index_offset = regs.Get<xenos::reg::VGT_INDX_OFFSET>().indx_offset;
  u32 min_index = regs.Get<xenos::reg::VGT_MIN_VTX_INDX>().min_indx;
  u32 max_index = regs.Get<xenos::reg::VGT_MAX_VTX_INDX>().max_indx;

  auto pa_cl_vte_cntl = regs.Get<xenos::reg::PA_CL_VTE_CNTL>();
  f32 viewport_x_scale =
      pa_cl_vte_cntl.vport_x_scale_ena ? regs.Get<f32>(xenos::Register::PA_CL_VPORT_XSCALE) : 1.0f;
  f32 viewport_x_offset =
      pa_cl_vte_cntl.vport_x_offset_ena ? regs.Get<f32>(xenos::Register::PA_CL_VPORT_XOFFSET) : 0.0f;
  f32 viewport_y_scale =
      pa_cl_vte_cntl.vport_y_scale_ena ? regs.Get<f32>(xenos::Register::PA_CL_VPORT_YSCALE) : 1.0f;
  f32 viewport_y_offset =
      pa_cl_vte_cntl.vport_y_offset_ena ? regs.Get<f32>(xenos::Register::PA_CL_VPORT_YOFFSET) : 0.0f;

  f32 vx[6], vy[6];
  f32 min_x = FLT_MAX, max_x = -FLT_MAX;
  f32 min_y = FLT_MAX, max_y = -FLT_MAX;

  shader_interpreter_.SetShader(vertex_shader);
  PositionYExportSink export_sink;
  shader_interpreter_.SetExportSink(&export_sink);
  for (u32 i = 0; i < num_indices; ++i) {
    u32 vertex_index;
    if (vgt_draw_initiator.source_select == xenos::SourceSelect::kDMA) {
      if (i < vgt_dma_size.num_words) {
        vertex_index = (vgt_draw_initiator.index_size == xenos::IndexFormat::kInt16)
                           ? index_buffer_16[i]
                           : index_buffer_32[i];
        vertex_index = xenos::GPUSwap(vertex_index, index_endian) & 0xFFFFFF;
      } else {
        vertex_index = 0;
      }
      if (pa_su_sc_mode_cntl.multi_prim_ib_ena && vertex_index == reset_index) {
        shader_interpreter_.SetExportSink(nullptr);
        return false;
      }
    } else {
      vertex_index = i;
    }
    vertex_index =
        std::min(max_index, std::max(min_index, (vertex_index + index_offset) & 0xFFFFFF));

    export_sink.Reset();
    shader_interpreter_.GetTempRegisters()[0] = static_cast<f32>(vertex_index);
    shader_interpreter_.Execute();

    if (export_sink.GetVertexKill().has_value() &&
        (export_sink.GetVertexKill().value() & ~(UINT32_C(1) << 31))) {
      shader_interpreter_.SetExportSink(nullptr);
      return false;
    }
    if (!export_sink.GetPositionX().has_value() || !export_sink.GetPositionY().has_value()) {
      shader_interpreter_.SetExportSink(nullptr);
      return false;
    }
    f32 x = export_sink.GetPositionX().value();
    f32 y = export_sink.GetPositionY().value();
    if (!pa_cl_vte_cntl.vtx_xy_fmt) {
      if (!export_sink.GetPositionW().has_value()) {
        shader_interpreter_.SetExportSink(nullptr);
        return false;
      }
      f32 w_val = export_sink.GetPositionW().value();
      if (!std::isfinite(w_val) || w_val <= 0.0f) {
        shader_interpreter_.SetExportSink(nullptr);
        return false;
      }
      x /= w_val;
      y /= w_val;
    }
    x = x * viewport_x_scale + viewport_x_offset;
    y = y * viewport_y_scale + viewport_y_offset;
    if (!std::isfinite(x) || !std::isfinite(y)) {
      shader_interpreter_.SetExportSink(nullptr);
      return false;
    }
    vx[i] = x;
    vy[i] = y;
    min_x = std::min(min_x, x);
    max_x = std::max(max_x, x);
    min_y = std::min(min_y, y);
    max_y = std::max(max_y, y);
  }
  shader_interpreter_.SetExportSink(nullptr);

  if (!(min_x < max_x) || !(min_y < max_y)) {
    return false;
  }

  // Compute active scissor rectangle.
  auto pa_sc_window_offset = regs.Get<xenos::reg::PA_SC_WINDOW_OFFSET>();
  auto pa_sc_window_scissor_tl = regs.Get<xenos::reg::PA_SC_WINDOW_SCISSOR_TL>();
  auto pa_sc_window_scissor_br = regs.Get<xenos::reg::PA_SC_WINDOW_SCISSOR_BR>();
  i32 sc_l = static_cast<i32>(pa_sc_window_scissor_tl.tl_x);
  i32 sc_t = static_cast<i32>(pa_sc_window_scissor_tl.tl_y);
  i32 sc_r = static_cast<i32>(pa_sc_window_scissor_br.br_x);
  i32 sc_b = static_cast<i32>(pa_sc_window_scissor_br.br_y);
  if (!pa_sc_window_scissor_tl.window_offset_disable) {
    sc_l += pa_sc_window_offset.window_x_offset;
    sc_t += pa_sc_window_offset.window_y_offset;
    sc_r += pa_sc_window_offset.window_x_offset;
    sc_b += pa_sc_window_offset.window_y_offset;
  }
  auto pa_sc_screen_scissor_tl = regs.Get<xenos::reg::PA_SC_SCREEN_SCISSOR_TL>();
  auto pa_sc_screen_scissor_br = regs.Get<xenos::reg::PA_SC_SCREEN_SCISSOR_BR>();
  sc_l = std::max(sc_l, static_cast<i32>(pa_sc_screen_scissor_tl.tl_x));
  sc_t = std::max(sc_t, static_cast<i32>(pa_sc_screen_scissor_tl.tl_y));
  sc_r = std::min(sc_r, static_cast<i32>(pa_sc_screen_scissor_br.br_x));
  sc_b = std::min(sc_b, static_cast<i32>(pa_sc_screen_scissor_br.br_y));
  sc_l = std::max(sc_l, static_cast<i32>(0));
  sc_t = std::max(sc_t, static_cast<i32>(0));
  if (sc_l >= sc_r || sc_t >= sc_b) {
    return false;
  }

  const bool cull_front = pa_su_sc_mode_cntl.cull_front != 0;
  const bool cull_back = pa_su_sc_mode_cntl.cull_back != 0;
  const bool front_is_cw = pa_su_sc_mode_cntl.face != 0;
  auto tri_passes_cull = [&](u32 a, u32 b, u32 c, f32& cross_out) -> bool {
    f32 cross = (vx[b] - vx[a]) * (vy[c] - vy[a]) - (vy[b] - vy[a]) * (vx[c] - vx[a]);
    cross_out = cross;
    if (cross == 0.0f) {
      return false;
    }
    bool is_cw = cross > 0.0f;
    if (cull_front && is_cw == front_is_cw) {
      return false;
    }
    if (cull_back && is_cw != front_is_cw) {
      return false;
    }
    return true;
  };

  const f32 pix_offset =
      (regs.Get<xenos::reg::PA_SU_VTX_CNTL>().pix_center == xenos::PixelCenter::kD3DZero) ? 0.5f
                                                                                          : 0.0f;
  const f32 win_off_x = pa_su_sc_mode_cntl.vtx_window_offset_enable
                            ? static_cast<f32>(pa_sc_window_offset.window_x_offset)
                            : 0.0f;
  const f32 win_off_y = pa_su_sc_mode_cntl.vtx_window_offset_enable
                            ? static_cast<f32>(pa_sc_window_offset.window_y_offset)
                            : 0.0f;

  if (is_tri_3) {
    f32 cross = 0.0f;
    if (!tri_passes_cull(0, 1, 2, cross)) {
      return false;
    }
    // Shift vertices into screen pixel coordinates and verify all 4 scissor corners are inside.
    f32 tx[3], ty[3];
    for (u32 i = 0; i < 3; ++i) {
      tx[i] = vx[i] + pix_offset + win_off_x;
      ty[i] = vy[i] + pix_offset + win_off_y;
    }
    const f32 sign = (cross > 0.0f) ? 1.0f : -1.0f;
    const f32 cx[4] = {static_cast<f32>(sc_l), static_cast<f32>(sc_r), static_cast<f32>(sc_l),
                       static_cast<f32>(sc_r)};
    const f32 cy[4] = {static_cast<f32>(sc_t), static_cast<f32>(sc_t), static_cast<f32>(sc_b),
                       static_cast<f32>(sc_b)};
    for (u32 c = 0; c < 4; ++c) {
      for (u32 e = 0; e < 3; ++e) {
        u32 e_next = (e + 1) % 3;
        f32 edge_val = (tx[e_next] - tx[e]) * (cy[c] - ty[e]) -
                       (ty[e_next] - ty[e]) * (cx[c] - tx[e]);
        if (edge_val * sign < 0.0f) {
          return false;
        }
      }
    }
    min_x_out = static_cast<u32>(sc_l);
    min_y_out = static_cast<u32>(sc_t);
    max_x_out = static_cast<u32>(sc_r);
    max_y_out = static_cast<u32>(sc_b);
    return true;
  }

  // Axis-aligned 2-triangle quad (kTriangleStrip 4v, kQuadList 4v, or kTriangleList 6v).
  u32 corner_id[6];
  for (u32 i = 0; i < num_indices; ++i) {
    bool is_min_x = (vx[i] == min_x);
    bool is_max_x = (vx[i] == max_x);
    bool is_min_y = (vy[i] == min_y);
    bool is_max_y = (vy[i] == max_y);
    if ((!is_min_x && !is_max_x) || (!is_min_y && !is_max_y)) {
      return false;
    }
    corner_id[i] = (is_max_x ? 1u : 0u) | (is_max_y ? 2u : 0u);
  }
  u32 t0[3], t1[3];
  if (is_strip_4) {
    t0[0] = 0; t0[1] = 1; t0[2] = 2;
    t1[0] = 2; t1[1] = 1; t1[2] = 3;
  } else if (is_quad_4) {
    t0[0] = 0; t0[1] = 1; t0[2] = 2;
    t1[0] = 0; t1[1] = 2; t1[2] = 3;
  } else {
    t0[0] = 0; t0[1] = 1; t0[2] = 2;
    t1[0] = 3; t1[1] = 4; t1[2] = 5;
  }
  f32 cross0 = 0.0f, cross1 = 0.0f;
  if (!tri_passes_cull(t0[0], t0[1], t0[2], cross0) ||
      !tri_passes_cull(t1[0], t1[1], t1[2], cross1)) {
    return false;
  }
  u32 mask0 = (1u << corner_id[t0[0]]) | (1u << corner_id[t0[1]]) | (1u << corner_id[t0[2]]);
  u32 mask1 = (1u << corner_id[t1[0]]) | (1u << corner_id[t1[1]]) | (1u << corner_id[t1[2]]);
  if ((mask0 | mask1) != 0xFu || mask0 == mask1) {
    return false;
  }

  i32 min_x_24p8 = gpu::FloatToD3D11Fixed16p8(min_x);
  i32 max_x_24p8 = gpu::FloatToD3D11Fixed16p8(max_x);
  i32 min_y_24p8 = gpu::FloatToD3D11Fixed16p8(min_y);
  i32 max_y_24p8 = gpu::FloatToD3D11Fixed16p8(max_y);
  if (regs.Get<xenos::reg::PA_SU_VTX_CNTL>().pix_center == xenos::PixelCenter::kD3DZero) {
    min_x_24p8 += 128;
    max_x_24p8 += 128;
    min_y_24p8 += 128;
    max_y_24p8 += 128;
  }
  if (pa_su_sc_mode_cntl.vtx_window_offset_enable) {
    min_x_24p8 += pa_sc_window_offset.window_x_offset * 256;
    max_x_24p8 += pa_sc_window_offset.window_x_offset * 256;
    min_y_24p8 += pa_sc_window_offset.window_y_offset * 256;
    max_y_24p8 += pa_sc_window_offset.window_y_offset * 256;
  }
  const bool msaa_1x =
      regs.Get<xenos::reg::RB_SURFACE_INFO>().msaa_samples == xenos::MSAASamples::k1X;
  const i32 min_bias = msaa_1x ? 127 : 255;
  i32 rx0 = std::max((std::max(static_cast<i32>(0), min_x_24p8) + min_bias) >> 8, sc_l);
  i32 ry0 = std::max((std::max(static_cast<i32>(0), min_y_24p8) + min_bias) >> 8, sc_t);
  i32 rx1 = std::min(std::max(static_cast<i32>(0), max_x_24p8) >> 8, sc_r);
  i32 ry1 = std::min(std::max(static_cast<i32>(0), max_y_24p8) >> 8, sc_b);
  if (rx0 >= rx1 || ry0 >= ry1) {
    return false;
  }
  min_x_out = static_cast<u32>(rx0);
  min_y_out = static_cast<u32>(ry0);
  max_x_out = static_cast<u32>(rx1);
  max_y_out = static_cast<u32>(ry1);
  return true;
}

}  // namespace rex::gpu
