#include "rm_vision/armor/traditional_detector.hpp"

#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>

namespace rmv {
namespace {
struct LightBar {
  cv::RotatedRect rect;
  float length{};
  float width{};
  float angle{};
};

float norm_angle(float angle) {
  while (angle > 90.0F) angle -= 180.0F;
  while (angle < -90.0F) angle += 180.0F;
  return angle;
}

bool rect_intersects(const cv::Rect& a, const cv::Rect& b) { return (a & b).area() > 0; }
}  // namespace

TraditionalArmorDetector::TraditionalArmorDetector(DetectorParameters parameters) : parameters_(std::move(parameters)) {}

std::vector<ArmorCandidate> TraditionalArmorDetector::detect(const cv::Mat& bgr, const cv::Rect& requested_region) const {
  if (bgr.empty() || bgr.channels() != 3) return {};
  const cv::Rect full{0, 0, bgr.cols, bgr.rows};
  const cv::Rect region = requested_region.area() > 0 ? (requested_region & full) : full;
  if (region.area() <= 0) return {};

  cv::Mat roi = bgr(region);
  std::vector<cv::Mat> channels;
  cv::split(roi, channels);
  cv::Mat difference, binary;
  if (parameters_.enemy_color == "blue") cv::subtract(channels[0], channels[2], difference);
  else cv::subtract(channels[2], channels[0], difference);
  cv::threshold(difference, binary, parameters_.light_threshold, 255, cv::THRESH_BINARY);
  cv::morphologyEx(binary, binary, cv::MORPH_CLOSE,
                   cv::getStructuringElement(cv::MORPH_RECT, {3, 3}));

  std::vector<std::vector<cv::Point>> contours;
  cv::findContours(binary, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
  std::vector<LightBar> lights;
  for (const auto& contour : contours) {
    if (cv::contourArea(contour) < 8.0) continue;
    const cv::RotatedRect rr = cv::minAreaRect(contour);
    const float long_side = std::max(rr.size.width, rr.size.height);
    const float short_side = std::max(1.0F, std::min(rr.size.width, rr.size.height));
    if (long_side < 6.0F || long_side / short_side < 1.35F) continue;
    float angle = rr.angle;
    if (rr.size.width > rr.size.height) angle += 90.0F;
    lights.push_back({rr, long_side, short_side, norm_angle(angle)});
  }

  std::sort(lights.begin(), lights.end(), [](const LightBar& a, const LightBar& b) { return a.rect.center.x < b.rect.center.x; });
  std::vector<ArmorCandidate> result;
  for (size_t i = 0; i < lights.size(); ++i) {
    for (size_t j = i + 1; j < lights.size(); ++j) {
      const LightBar& left = lights[i];
      const LightBar& right = lights[j];
      const float mean_len = (left.length + right.length) * 0.5F;
      const float dx = right.rect.center.x - left.rect.center.x;
      const float dy = std::abs(right.rect.center.y - left.rect.center.y);
      const float length_ratio = std::max(left.length, right.length) / std::min(left.length, right.length);
      const float angle_delta = std::abs(left.angle - right.angle);
      if (dx < 0.65F * mean_len || dx > 5.8F * mean_len || dy > 0.55F * mean_len ||
          length_ratio > 1.6F || angle_delta > 20.0F) continue;

      const float top = std::min(left.rect.center.y - left.length * 0.5F, right.rect.center.y - right.length * 0.5F);
      const float bottom = std::max(left.rect.center.y + left.length * 0.5F, right.rect.center.y + right.length * 0.5F);
      const float x0 = left.rect.center.x - left.width * 0.5F;
      const float x1 = right.rect.center.x + right.width * 0.5F;
      cv::Rect box{cv::Point{static_cast<int>(std::floor(x0)), static_cast<int>(std::floor(top))},
                   cv::Point{static_cast<int>(std::ceil(x1)), static_cast<int>(std::ceil(bottom))}};
      box &= cv::Rect{0, 0, roi.cols, roi.rows};
      if (box.area() <= 0) continue;
      const float geometry = std::clamp(1.0F - dy / (0.55F * mean_len) - (length_ratio - 1.0F) * 0.3F, 0.0F, 1.0F);
      ArmorCandidate armor;
      armor.box = box + region.tl();
      armor.corners = {cv::Point2f{x0 + region.x, top + region.y}, cv::Point2f{x1 + region.x, top + region.y},
                       cv::Point2f{x1 + region.x, bottom + region.y}, cv::Point2f{x0 + region.x, bottom + region.y}};
      armor.cv_score = geometry;
      armor.confidence = geometry;
      armor.size = (dx / mean_len > 3.2F) ? ArmorSize::Large : ArmorSize::Small;
      armor.source = "traditional";
      result.push_back(armor);
    }
  }

  std::sort(result.begin(), result.end(), [](const ArmorCandidate& a, const ArmorCandidate& b) { return a.confidence > b.confidence; });
  std::vector<ArmorCandidate> filtered;
  for (const auto& candidate : result) {
    const bool duplicate = std::any_of(filtered.begin(), filtered.end(), [&](const ArmorCandidate& kept) {
      const float inter = static_cast<float>((candidate.box & kept.box).area());
      const float uni = static_cast<float>(candidate.box.area() + kept.box.area()) - inter;
      return uni > 0.0F && inter / uni > 0.45F;
    });
    if (!duplicate) filtered.push_back(candidate);
  }
  return filtered;
}

}  // namespace rmv
