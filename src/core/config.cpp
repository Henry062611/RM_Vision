#include "rm_vision/core/config.hpp"

#include <opencv2/core.hpp>
#include <stdexcept>

namespace rmv {

namespace {
template <typename T>
void read_if_present(const cv::FileNode& node, const char* key, T& value) {
  if (!node.empty() && !node[key].empty()) node[key] >> value;
}
}  // namespace

VisionConfig load_config(const std::string& file_path) {
  cv::FileStorage fs(file_path, cv::FileStorage::READ);
  if (!fs.isOpened()) throw std::runtime_error("Cannot open config: " + file_path);

  VisionConfig cfg;
  const cv::FileNode camera = fs["camera"];
  if (!camera["camera_matrix"].empty()) camera["camera_matrix"] >> cfg.camera.camera_matrix;
  if (!camera["distortion"].empty()) camera["distortion"] >> cfg.camera.distortion;
  cv::FileNode barrel = camera["camera_to_barrel"];
  if (barrel.isSeq() && barrel.size() == 3) {
    cfg.camera.camera_to_barrel = {static_cast<double>(barrel[0]), static_cast<double>(barrel[1]), static_cast<double>(barrel[2])};
  }
  if (cfg.camera.camera_matrix.empty()) cfg.camera.camera_matrix = cv::Mat::eye(3, 3, CV_64F);
  if (cfg.camera.distortion.empty()) cfg.camera.distortion = cv::Mat::zeros(1, 5, CV_64F);

  const cv::FileNode detector = fs["detector"];
  read_if_present(detector, "model_path", cfg.detector.model_path);
  read_if_present(detector, "input_width", cfg.detector.input_width);
  read_if_present(detector, "input_height", cfg.detector.input_height);
  read_if_present(detector, "confidence_threshold", cfg.detector.confidence_threshold);
  read_if_present(detector, "nms_threshold", cfg.detector.nms_threshold);
  read_if_present(detector, "enemy_color", cfg.detector.enemy_color);
  read_if_present(detector, "light_threshold", cfg.detector.light_threshold);
  int fallback = cfg.detector.use_traditional_fallback ? 1 : 0;
  read_if_present(detector, "use_traditional_fallback", fallback);
  cfg.detector.use_traditional_fallback = fallback != 0;

  const cv::FileNode armor = fs["armor"];
  read_if_present(armor, "small_width", cfg.armor.small_width);
  read_if_present(armor, "small_height", cfg.armor.small_height);
  read_if_present(armor, "large_width", cfg.armor.large_width);
  read_if_present(armor, "large_height", cfg.armor.large_height);

  const cv::FileNode ballistic = fs["ballistic"];
  read_if_present(ballistic, "bullet_speed", cfg.ballistic.bullet_speed);
  read_if_present(ballistic, "gravity", cfg.ballistic.gravity);
  double latency_ms = cfg.ballistic.system_latency_s * 1000.0;
  read_if_present(ballistic, "system_latency_ms", latency_ms);
  cfg.ballistic.system_latency_s = latency_ms / 1000.0;
  read_if_present(ballistic, "max_flight_time", cfg.ballistic.max_flight_time);
  return cfg;
}

}  // namespace rmv
