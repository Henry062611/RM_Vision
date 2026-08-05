#pragma once

#include "rm_vision/core/types.hpp"

namespace rmv {

class PnPSolver {
 public:
  PnPSolver(CameraParameters camera, ArmorDimensions dimensions);
  PoseResult solve(const ArmorCandidate& armor) const;

 private:
  CameraParameters camera_;
  ArmorDimensions dimensions_;
};

}  // namespace rmv
