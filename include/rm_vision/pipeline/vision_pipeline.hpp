#pragma once

#include "rm_vision/armor/hybrid_detector.hpp"
#include "rm_vision/pose/pnp_solver.hpp"
#include "rm_vision/predict/ballistic_solver.hpp"

namespace rmv {

struct FrameResult {
  std::vector<ArmorCandidate> armors;
  PoseResult pose;
  AimSolution aim;
};

class VisionPipeline {
 public:
  explicit VisionPipeline(VisionConfig config);
  FrameResult process(const cv::Mat& bgr, double timestamp_s);
  const VisionConfig& config() const { return config_; }

 private:
  VisionConfig config_;
  HybridArmorDetector detector_;
  PnPSolver pnp_;
  BallisticSolver ballistic_;
  cv::Vec3d previous_position_{};
  double previous_time_s{-1.0};
};

void draw_result(cv::Mat& image, const FrameResult& result);

}  // namespace rmv
