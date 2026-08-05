#include "rm_vision/predict/ballistic_solver.hpp"

#include <cmath>

namespace rmv {

BallisticSolver::BallisticSolver(BallisticParameters parameters) : parameters_(parameters) {}

AimSolution BallisticSolver::solve(const cv::Vec3d& position, const cv::Vec3d& velocity,
                                   const cv::Vec3d& camera_to_barrel) const {
  AimSolution solution;
  if (parameters_.bullet_speed <= 0.1 || position[2] <= 0.02) return solution;
  cv::Vec3d target = position - camera_to_barrel + velocity * parameters_.system_latency_s;
  double flight_time = cv::norm(target) / parameters_.bullet_speed;
  // Fixed-point lead calculation. Gravity is applied in the physical up axis,
  // whose sign is negative OpenCV camera-y.
  for (int iteration = 0; iteration < 8; ++iteration) {
    target = position - camera_to_barrel + velocity * (parameters_.system_latency_s + flight_time);
    const double horizontal = std::hypot(target[0], target[2]);
    if (horizontal < 1e-4) return solution;
    const double physical_y = -target[1];
    const double distance = std::sqrt(horizontal * horizontal + physical_y * physical_y);
    const double next = distance / parameters_.bullet_speed;
    if (std::abs(next - flight_time) < 1e-4) { flight_time = next; break; }
    flight_time = next;
  }
  if (flight_time <= 0.0 || flight_time > parameters_.max_flight_time) return solution;
  const double horizontal = std::hypot(target[0], target[2]);
  const double physical_y = -target[1];
  // Aim above by gravity drop; accurate at normal RM engagement distances.
  const double compensated_y = physical_y + 0.5 * parameters_.gravity * flight_time * flight_time;
  solution.yaw_deg = std::atan2(target[0], target[2]) * 180.0 / CV_PI;
  solution.pitch_deg = std::atan2(compensated_y, horizontal) * 180.0 / CV_PI;
  solution.flight_time_s = flight_time;
  solution.predicted_position = target + camera_to_barrel;
  solution.valid = std::isfinite(solution.yaw_deg) && std::isfinite(solution.pitch_deg);
  return solution;
}

}  // namespace rmv
