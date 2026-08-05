#include "rm_vision/armor/onnx_detector.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <numeric>
#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>

#ifdef RMV_USE_ONNXRUNTIME
#include <onnxruntime_cxx_api.h>
#endif

namespace rmv {

struct OnnxArmorDetector::Impl {
  DetectorParameters parameters;
  bool ready{false};
#ifdef RMV_USE_ONNXRUNTIME
  Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "rm_vision"};
  Ort::SessionOptions options;
  std::unique_ptr<Ort::Session> session;
  std::string input_name;
  std::vector<std::string> output_names;
#endif
};

OnnxArmorDetector::OnnxArmorDetector(const std::string& model_path, const DetectorParameters& parameters)
    : impl_(std::make_unique<Impl>()) {
  impl_->parameters = parameters;
#ifdef RMV_USE_ONNXRUNTIME
  if (model_path.empty() || !std::filesystem::exists(model_path)) return;
  try {
    impl_->options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    impl_->options.SetIntraOpNumThreads(1);
#ifdef _WIN32
    const std::wstring path(model_path.begin(), model_path.end());
    impl_->session = std::make_unique<Ort::Session>(impl_->env, path.c_str(), impl_->options);
#else
    impl_->session = std::make_unique<Ort::Session>(impl_->env, model_path.c_str(), impl_->options);
#endif
    Ort::AllocatorWithDefaultOptions allocator;
    auto name = impl_->session->GetInputNameAllocated(0, allocator);
    impl_->input_name = name.get();
    const size_t output_count = impl_->session->GetOutputCount();
    impl_->output_names.reserve(output_count);
    for (size_t index = 0; index < output_count; ++index) {
      auto output_name = impl_->session->GetOutputNameAllocated(index, allocator);
      impl_->output_names.emplace_back(output_name.get());
    }
    impl_->ready = !impl_->output_names.empty();
  } catch (const Ort::Exception&) {
    impl_->session.reset();
  }
#else
  (void)model_path;
#endif
}

OnnxArmorDetector::~OnnxArmorDetector() = default;
OnnxArmorDetector::OnnxArmorDetector(OnnxArmorDetector&&) noexcept = default;
OnnxArmorDetector& OnnxArmorDetector::operator=(OnnxArmorDetector&&) noexcept = default;

bool OnnxArmorDetector::is_ready() const { return impl_ && impl_->ready; }

std::vector<ArmorCandidate> OnnxArmorDetector::detect(const cv::Mat& bgr) const {
  if (!is_ready() || bgr.empty()) return {};
#ifndef RMV_USE_ONNXRUNTIME
  return {};
#else
  const int net_w = impl_->parameters.input_width;
  const int net_h = impl_->parameters.input_height;
  const float scale = std::min(static_cast<float>(net_w) / bgr.cols, static_cast<float>(net_h) / bgr.rows);
  const int resized_w = static_cast<int>(std::round(bgr.cols * scale));
  const int resized_h = static_cast<int>(std::round(bgr.rows * scale));
  const int pad_x = (net_w - resized_w) / 2;
  const int pad_y = (net_h - resized_h) / 2;
  cv::Mat resized, letterbox(net_h, net_w, CV_8UC3, cv::Scalar(114, 114, 114));
  cv::resize(bgr, resized, {resized_w, resized_h});
  resized.copyTo(letterbox(cv::Rect(pad_x, pad_y, resized_w, resized_h)));

  cv::Mat blob = cv::dnn::blobFromImage(letterbox, 1.0 / 255.0, {net_w, net_h}, cv::Scalar(), true, false);
  std::vector<float> input(blob.ptr<float>(), blob.ptr<float>() + blob.total());
  const std::array<int64_t, 4> input_shape{1, 3, net_h, net_w};
  const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  Ort::Value input_tensor = Ort::Value::CreateTensor<float>(memory, input.data(), input.size(), input_shape.data(), input_shape.size());
  const char* input_names[] = {impl_->input_name.c_str()};
  std::vector<const char*> output_names;
  output_names.reserve(impl_->output_names.size());
  for (const auto& name : impl_->output_names) output_names.push_back(name.c_str());
  auto outputs = impl_->session->Run(Ort::RunOptions{nullptr}, input_names, &input_tensor, 1,
                                    output_names.data(), output_names.size());
  if (outputs.empty() || !outputs[0].IsTensor()) return {};

  const auto info = outputs[0].GetTensorTypeAndShapeInfo();
  const auto shape = info.GetShape();
  if (shape.size() != 3 || shape[0] != 1) return {};
  const float* data = outputs[0].GetTensorData<float>();
  const bool channels_first = shape[1] <= 128 && shape[2] > shape[1];  // [1, C, N], Ultralytics export
  const int attributes = static_cast<int>(channels_first ? shape[1] : shape[2]);
  const int predictions = static_cast<int>(channels_first ? shape[2] : shape[1]);
  if (attributes < 5) return {};

  std::vector<cv::Rect> boxes;
  std::vector<float> scores;
  std::vector<int> classes;
  const auto value = [&](int row, int column) -> float {
    return channels_first ? data[column * predictions + row] : data[row * attributes + column];
  };
  for (int row = 0; row < predictions; ++row) {
    int class_id = 0;
    float confidence = 0.0F;
    if (attributes == 5) {
      confidence = value(row, 4);
    } else if (attributes >= 6 && value(row, 4) <= 1.0F && !channels_first) {  // YOLOv5: objectness * class
      float best_class = 0.0F;
      for (int c = 5; c < attributes; ++c) {
        const float score = value(row, c);
        if (score > best_class) { best_class = score; class_id = c - 5; }
      }
      confidence = value(row, 4) * best_class;
    } else {  // YOLOv8: class scores begin at column 4
      for (int c = 4; c < attributes; ++c) {
        const float score = value(row, c);
        if (score > confidence) { confidence = score; class_id = c - 4; }
      }
    }
    if (confidence < impl_->parameters.confidence_threshold) continue;
    const float cx = value(row, 0), cy = value(row, 1), w = value(row, 2), h = value(row, 3);
    const float x = (cx - w * 0.5F - pad_x) / scale;
    const float y = (cy - h * 0.5F - pad_y) / scale;
    cv::Rect box{static_cast<int>(std::round(x)), static_cast<int>(std::round(y)),
                 static_cast<int>(std::round(w / scale)), static_cast<int>(std::round(h / scale))};
    box &= cv::Rect{0, 0, bgr.cols, bgr.rows};
    if (box.area() > 0) { boxes.push_back(box); scores.push_back(confidence); classes.push_back(class_id); }
  }
  std::vector<int> kept;
  cv::dnn::NMSBoxes(boxes, scores, impl_->parameters.confidence_threshold, impl_->parameters.nms_threshold, kept);
  std::vector<ArmorCandidate> result;
  for (const int index : kept) {
    const cv::Rect& box = boxes[index];
    ArmorCandidate armor;
    armor.box = box;
    armor.corners = {cv::Point2f{static_cast<float>(box.x), static_cast<float>(box.y)},
                     cv::Point2f{static_cast<float>(box.x + box.width), static_cast<float>(box.y)},
                     cv::Point2f{static_cast<float>(box.x + box.width), static_cast<float>(box.y + box.height)},
                     cv::Point2f{static_cast<float>(box.x), static_cast<float>(box.y + box.height)}};
    armor.confidence = scores[index];
    armor.class_id = classes[index];
    armor.size = box.width / static_cast<float>(std::max(1, box.height)) > 3.1F ? ArmorSize::Large : ArmorSize::Small;
    armor.source = "yolo";
    result.push_back(armor);
  }
  return result;
#endif
}

}  // namespace rmv
