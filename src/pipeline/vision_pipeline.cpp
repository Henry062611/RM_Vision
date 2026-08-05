#include "rm_vision/pipeline/vision_pipeline.hpp"

#include <iomanip>
#include <opencv2/imgproc.hpp>
#include <sstream>

namespace rmv {

VisionPipeline::VisionPipeline(VisionConfig config)
    : config_(std::move(config)), detector_(config_.detector), pnp_(config_.camera, config_.armor), ballistic_(config_.ballistic) {}

FrameResult VisionPipeline::process(const cv::Mat& bgr, double timestamp_s) {
  FrameResult result;
  result.armors = detector_.detect(bgr);
  if (result.armors.empty()) return result;
  result.pose = pnp_.solve(result.armors.front());
  if (!result.pose.valid) return result;
  cv::Vec3d velocity{};
  if (previous_time_s >= 0.0 && timestamp_s > previous_time_s) {
    const double dt = timestamp_s - previous_time_s;
    velocity = (result.pose.tvec - previous_position_) * (1.0 / dt);
    // Reject an association jump before it reaches ballistic compensation.
    if (cv::norm(velocity) > 12.0) velocity = {};
  }
  previous_position_ = result.pose.tvec;
  previous_time_s = timestamp_s;
  result.aim = ballistic_.solve(result.pose.tvec, velocity, config_.camera.camera_to_barrel);
  return result;
}

void draw_result(cv::Mat& image, const FrameResult& result) {
  for (const auto& armor : result.armors) {
    const cv::Scalar color = armor.source == "traditional" ? cv::Scalar(0, 255, 255) : cv::Scalar(0, 255, 0);
    cv::polylines(image, std::vector<std::vector<cv::Point2f>>{{armor.corners.begin(), armor.corners.end()}}, true, color, 2);
    cv::putText(image, armor.source + " " + cv::format("%.2f", armor.confidence), armor.box.tl(),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv::LINE_AA);
  }
  if (result.pose.valid) {
    cv::putText(image, cv::format("PnP z=%.2fm err=%.2fpx", result.pose.tvec[2], result.pose.reprojection_error),
                {10, 25}, cv::FONT_HERSHEY_SIMPLEX, 0.65, {255, 255, 255}, 2, cv::LINE_AA);
  }
  if (result.aim.valid) {
    cv::putText(image, cv::format("yaw=%+.2f deg  pitch=%+.2f deg  t=%.3fs", result.aim.yaw_deg, result.aim.pitch_deg, result.aim.flight_time_s),
                {10, 52}, cv::FONT_HERSHEY_SIMPLEX, 0.65, {0, 255, 0}, 2, cv::LINE_AA);
  }
}

}  // namespace rmv
