#pragma once

#include "rm_vision/core/types.hpp"
#include <memory>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace rmv {

class OnnxArmorDetector {
 public:
  OnnxArmorDetector(const std::string& model_path, const DetectorParameters& parameters);
  ~OnnxArmorDetector();
  OnnxArmorDetector(OnnxArmorDetector&&) noexcept;
  OnnxArmorDetector& operator=(OnnxArmorDetector&&) noexcept;
  OnnxArmorDetector(const OnnxArmorDetector&) = delete;
  OnnxArmorDetector& operator=(const OnnxArmorDetector&) = delete;

  bool is_ready() const;
  std::vector<ArmorCandidate> detect(const cv::Mat& bgr) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace rmv
