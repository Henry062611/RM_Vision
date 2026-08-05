#pragma once

#include "rm_vision/armor/onnx_detector.hpp"
#include "rm_vision/armor/traditional_detector.hpp"
#include <memory>

namespace rmv {

// Neural detector provides a robust ROI; traditional CV verifies/refines its corners.
class HybridArmorDetector {
 public:
  explicit HybridArmorDetector(const DetectorParameters& parameters);
  std::vector<ArmorCandidate> detect(const cv::Mat& bgr) const;

 private:
  DetectorParameters parameters_;
  TraditionalArmorDetector traditional_;
  std::unique_ptr<OnnxArmorDetector> neural_;
};

}  // namespace rmv
