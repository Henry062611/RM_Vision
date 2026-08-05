#include "rm_vision/armor/hybrid_detector.hpp"

#include <algorithm>

namespace rmv {

HybridArmorDetector::HybridArmorDetector(const DetectorParameters& parameters)
    : parameters_(parameters), traditional_(parameters) {
  neural_ = std::make_unique<OnnxArmorDetector>(parameters.model_path, parameters);
}

std::vector<ArmorCandidate> HybridArmorDetector::detect(const cv::Mat& bgr) const {
  std::vector<ArmorCandidate> neural_candidates = neural_ ? neural_->detect(bgr) : std::vector<ArmorCandidate>{};
  std::vector<ArmorCandidate> verified;
  for (const auto& neural : neural_candidates) {
    const int pad_x = static_cast<int>(neural.box.width * 0.15F);
    const int pad_y = static_cast<int>(neural.box.height * 0.35F);
    const cv::Rect roi = (neural.box + cv::Size{2 * pad_x, 2 * pad_y} - cv::Point{pad_x, pad_y}) & cv::Rect{0, 0, bgr.cols, bgr.rows};
    auto local = traditional_.detect(bgr, roi);
    if (!local.empty()) {
      auto best = *std::max_element(local.begin(), local.end(), [](const ArmorCandidate& a, const ArmorCandidate& b) { return a.cv_score < b.cv_score; });
      best.confidence = 0.65F * neural.confidence + 0.35F * best.cv_score;
      best.class_id = neural.class_id;
      best.size = neural.size;
      best.source = "yolo+traditional";
      verified.push_back(best);
    } else {
      verified.push_back(neural);  // YOLO ROI remains usable when LEDs are occluded.
    }
  }
  if (verified.empty() && parameters_.use_traditional_fallback) verified = traditional_.detect(bgr);
  std::sort(verified.begin(), verified.end(), [](const ArmorCandidate& a, const ArmorCandidate& b) { return a.confidence > b.confidence; });
  return verified;
}

}  // namespace rmv
