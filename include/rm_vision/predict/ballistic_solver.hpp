#pragma once

#include "rm_vision/core/types.hpp"

namespace rmv {

class BallisticSolver {
 public:
  explicit BallisticSolver(BallisticParameters parameters);

  // velocity is target velocity in the OpenCV camera frame (m/s).
  AimSolution solve(const cv::Vec3d& position, const cv::Vec3d& velocity,
                    const cv::Vec3d& camera_to_barrel = {}) const;

 private:
  BallisticParameters parameters_;
};

}  // namespace rmv
