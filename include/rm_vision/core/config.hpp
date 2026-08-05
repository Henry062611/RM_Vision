#pragma once

#include "rm_vision/core/types.hpp"
#include <string>

namespace rmv {

VisionConfig load_config(const std::string& file_path);

}  // namespace rmv
