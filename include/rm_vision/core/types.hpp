#pragma once

#include <array>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace rmv {

enum class ArmorSize { Small, Large };

struct ArmorCandidate {
  std::array<cv::Point2f, 4> corners{};  // left-top, right-top, right-bottom, left-bottom
  cv::Rect box{};
  float confidence{0.0F};
  float cv_score{0.0F};
  int class_id{-1};
  ArmorSize size{ArmorSize::Small};
  std::string source{"traditional"};
};

struct PoseResult {
  bool valid{false};
  cv::Vec3d rvec{};
  cv::Vec3d tvec{};                 // target centre in camera frame, metres
  double reprojection_error{0.0};
};

struct AimSolution {
  bool valid{false};
  double yaw_deg{0.0};              // positive: camera right
  double pitch_deg{0.0};            // positive: barrel up
  double flight_time_s{0.0};
  cv::Vec3d predicted_position{};   // camera frame, metres
};

struct CameraParameters {
  cv::Mat camera_matrix;
  cv::Mat distortion;
  cv::Vec3d camera_to_barrel{};
};

struct ArmorDimensions {
  double small_width{0.135};
  double small_height{0.055};
  double large_width{0.225};
  double large_height{0.055};
};

struct DetectorParameters {
  std::string model_path;
  int input_width{640};
  int input_height{640};
  float confidence_threshold{0.4F};
  float nms_threshold{0.45F};
  std::string enemy_color{"red"};
  int light_threshold{60};
  bool use_traditional_fallback{true};
};

struct BallisticParameters {
  double bullet_speed{28.0};
  double gravity{9.80665};
  double system_latency_s{0.035};
  double max_flight_time{2.0};
};

struct VisionConfig {
  CameraParameters camera;
  ArmorDimensions armor;
  DetectorParameters detector;
  BallisticParameters ballistic;
};

}  // namespace rmv
