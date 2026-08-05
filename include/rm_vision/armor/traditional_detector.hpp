#pragma once

#include "rm_vision/core/types.hpp"
#include <opencv2/core.hpp>
#include <vector>

namespace rmv {

class TraditionalArmorDetector {
 public:
  explicit TraditionalArmorDetector(DetectorParameters parameters);
  std::vector<ArmorCandidate> detect(const cv::Mat& bgr, const cv::Rect& search_region = {}) const;

 private:
  DetectorParameters parameters_;
};

}  // namespace rmv
