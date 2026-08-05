#include "rm_vision/core/config.hpp"
#include "rm_vision/pipeline/vision_pipeline.hpp"

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/videoio.hpp>

namespace {
bool is_camera_index(const std::string& text) {
  return !text.empty() && std::all_of(text.begin(), text.end(), [](unsigned char c) { return std::isdigit(c) != 0; });
}
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "Usage: rm_vision_app <image|video|camera-index> [config/vision.yaml] [model.onnx]\n";
    return 1;
  }
  try {
    rmv::VisionConfig config = rmv::load_config(argc > 2 ? argv[2] : "config/vision.yaml");
    if (argc > 3) config.detector.model_path = argv[3];
    rmv::VisionPipeline pipeline(config);
    const std::string input = argv[1];
    const bool headless = std::getenv("RMV_HEADLESS") != nullptr;
    cv::Mat frame = cv::imread(input);
    const auto start = std::chrono::steady_clock::now();
    if (!frame.empty()) {
      const auto result = pipeline.process(frame, 0.0);
      rmv::draw_result(frame, result);
      std::cout << "Detected " << result.armors.size() << " armor(s). Press any key to exit.\n";
      if (headless) return 0;
      cv::imshow("RM Vision", frame);
      cv::waitKey(0);
      return 0;
    }
    cv::VideoCapture capture;
    if (is_camera_index(input)) capture.open(std::stoi(input));
    else capture.open(input);
    if (!capture.isOpened()) {
      std::cerr << "Cannot open input: " << input << "\n";
      return 2;
    }
    while (capture.read(frame) && !frame.empty()) {
      const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      const auto result = pipeline.process(frame, elapsed);
      rmv::draw_result(frame, result);
      if (!headless) {
        cv::imshow("RM Vision", frame);
        const int key = cv::waitKey(1);
        if (key == 27 || key == 'q' || key == 'Q') break;
      }
    }
  } catch (const std::exception& error) {
    std::cerr << "Fatal error: " << error.what() << '\n';
    return 3;
  }
  return 0;
}
