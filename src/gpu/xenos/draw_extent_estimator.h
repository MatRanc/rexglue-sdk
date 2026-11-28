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

#include <cstdint>
#include <optional>

#include "gpu/xenos/pipeline/shader/interpreter.h"
#include "gpu/xenos/pipeline/shader/shader.h"
#include "gpu/xenos/xenos_settings.h"
#include <rex/xenos/register.h>
#include <rex/memory.h>
#include <rex/guest.h>

namespace rex::gpu {

class DrawExtentEstimator {
 public:
  DrawExtentEstimator(const xenos::RegisterFile& register_file, const XenosSettings& settings,
                      IPhysicalMemory& memory)
      : register_file_(register_file),
        settings_(settings),
        physical_memory_(memory),
        shader_interpreter_(register_file, memory) {}

  /**
   * Returns the maximum Y in pixels covered by the vertices of the current draw. The bound is
   * exclusive, 0 without indices and 8192 when not estimable.
   *
   * @param vertex_shader Vertex shader with analyzed ucode.
   */
  u32 EstimateVertexMaxY(const Shader& vertex_shader);

  /**
   * Returns the maximum Y in pixels of the EDRAM extent involved in the draw.
   *
   * @param try_to_estimate_vertex_max_y True to allow processing vertices on the CPU.
   * @param vertex_shader Vertex shader with analyzed ucode.
   */
  u32 EstimateMaxY(bool try_to_estimate_vertex_max_y, const Shader& vertex_shader);

  /**
   * Computes the conservative pixel-aligned bounding rectangle [min_x, max_x) x [min_y, max_y)
   * fully covered by a single-rectangle kRectangleList draw (3 vertices), intersected with the
   * active window and screen scissors. Returns false if the draw is not a single-rectangle
   * kRectangleList or cannot be interpreted conservatively.
   */
  bool EstimateSingleRectListCoveredBounds(const Shader& vertex_shader, u32& min_x_out,
                                           u32& min_y_out, u32& max_x_out, u32& max_y_out,
                                           f32* constant_z_out = nullptr);

  /**
   * Computes the conservative pixel-aligned bounding rectangle [min_x, max_x) x [min_y, max_y)
   * fully covered by a simple fullscreen/rect overwrite draw (kRectangleList 3v, kTriangleList
   * 3v/6v, kTriangleStrip 4v, or kQuadList 4v), intersected with active window/screen scissors
   * and respecting face culling.
   */
  bool EstimateFullOverwriteCoveredBounds(const Shader& vertex_shader, u32& min_x_out,
                                          u32& min_y_out, u32& max_x_out, u32& max_y_out);

 private:
  class PositionYExportSink : public ShaderInterpreter::ExportSink {
   public:
    void Export(xenos::ucode::ExportRegister export_register, const f32* value,
                u32 value_mask) override;

    void Reset() {
      position_x_.reset();
      position_y_.reset();
      position_z_.reset();
      position_w_.reset();
      point_size_.reset();
      vertex_kill_.reset();
    }

    const std::optional<f32>& GetPositionX() const { return position_x_; }
    const std::optional<f32>& GetPositionY() const { return position_y_; }
    const std::optional<f32>& GetPositionZ() const { return position_z_; }
    const std::optional<f32>& GetPositionW() const { return position_w_; }
    const std::optional<f32>& GetPointSize() const { return point_size_; }
    const std::optional<u32>& GetVertexKill() const { return vertex_kill_; }

   private:
    std::optional<f32> position_x_;
    std::optional<f32> position_y_;
    std::optional<f32> position_z_;
    std::optional<f32> position_w_;
    std::optional<f32> point_size_;
    std::optional<u32> vertex_kill_;
  };

  const xenos::RegisterFile& register_file_;
  const XenosSettings& settings_;
  IPhysicalMemory& physical_memory_;

  ShaderInterpreter shader_interpreter_;
};

}  // namespace rex::gpu
