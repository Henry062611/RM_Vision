#include "rm_vision/pose/pnp_solver.hpp"

#include <cmath>
#include <opencv2/calib3d.hpp>

namespace rmv {

PnPSolver::PnPSolver(CameraParameters camera, ArmorDimensions dimensions)
    : camera_(std::move(camera)), dimensions_(dimensions) {}

PoseResult PnPSolver::solve(const ArmorCandidate& armor) const {
  const bool large = armor.size == ArmorSize::Large;
  const double width = large ? dimensions_.large_width : dimensions_.small_width;
  const double height = large ? dimensions_.large_height : dimensions_.small_height;
  const std::vector<cv::Point3d> object_points{
      {-width * 0.5, -height * 0.5, 0.0}, {width * 0.5, -height * 0.5, 0.0},
      {width * 0.5, height * 0.5, 0.0}, {-width * 0.5, height * 0.5, 0.0}};
  const std::vector<cv::Point2f> image_points(armor.corners.begin(), armor.corners.end());
  PoseResult result;
  if (!cv::solvePnP(object_points, image_points, camera_.camera_matrix, camera_.distortion,
                    result.rvec, result.tvec, false, cv::SOLVEPNP_IPPE)) return result;
  if (result.tvec[2] <= 0.02) return result;
  std::vector<cv::Point2f> projected;
  cv::projectPoints(object_points, result.rvec, result.tvec, camera_.camera_matrix, camera_.distortion, projected);
  double squared_error = 0.0;
  for (size_t i = 0; i < projected.size(); ++i) squared_error += cv::norm(projected[i] - image_points[i]) * cv::norm(projected[i] - image_points[i]);
  result.reprojection_error = std::sqrt(squared_error / projected.size());
  result.valid = std::isfinite(result.reprojection_error) && result.reprojection_error < 8.0;
  return result;
}

}  // namespace rmv
