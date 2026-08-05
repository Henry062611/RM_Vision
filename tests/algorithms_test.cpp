#include "rm_vision/predict/ballistic_solver.hpp"

#include <cmath>
#include <iostream>

int main() {
  rmv::BallisticParameters params;
  params.bullet_speed = 30.0;
  params.system_latency_s = 0.0;
  rmv::BallisticSolver solver(params);
  const auto result = solver.solve({0.0, 0.0, 10.0}, {0.0, 0.0, 0.0});
  if (!result.valid || std::abs(result.yaw_deg) > 0.01 || result.pitch_deg <= 0.0 || result.flight_time_s <= 0.0) {
    std::cerr << "ballistic solver smoke test failed\n";
    return 1;
  }
  std::cout << "ballistic solver smoke test passed\n";
  return 0;
}
