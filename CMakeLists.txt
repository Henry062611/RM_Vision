cmake_minimum_required(VERSION 3.21)
cmake_policy(SET CMP0144 NEW)

project(RM_Vision VERSION 0.1.0 LANGUAGES CXX)

option(RMV_ENABLE_ONNXRUNTIME "Enable YOLO ONNX inference through ONNX Runtime" ON)
option(RMV_BUILD_TESTS "Build lightweight algorithm tests" ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# These defaults mirror E:\workspace\props, while Ubuntu users normally set
# OpenCV_DIR / ONNXRUNTIME_ROOT from their package manager or shell profile.
if(WIN32)
  list(APPEND CMAKE_PREFIX_PATH "D:/OpenCV/opencv/build")
  set(ONNXRUNTIME_ROOT "E:/workspace/libs/onnxruntime-1.28.0" CACHE PATH
      "ONNX Runtime installation prefix")
endif()

find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc calib3d highgui videoio imgcodecs dnn)

if(RMV_ENABLE_ONNXRUNTIME)
  list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
  find_package(OnnxRuntime REQUIRED)
endif()

add_library(rm_vision
  src/core/config.cpp
  src/armor/traditional_detector.cpp
  src/armor/onnx_detector.cpp
  src/armor/hybrid_detector.cpp
  src/pose/pnp_solver.cpp
  src/predict/ballistic_solver.cpp
  src/pipeline/vision_pipeline.cpp
)

target_include_directories(rm_vision PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(rm_vision PUBLIC ${OpenCV_LIBS})
target_compile_features(rm_vision PUBLIC cxx_std_17)

target_compile_options(rm_vision PRIVATE
  $<$<CXX_COMPILER_ID:MSVC>:/W4 /permissive->
  $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wall -Wextra -Wpedantic>
)

if(RMV_ENABLE_ONNXRUNTIME)
  target_compile_definitions(rm_vision PUBLIC RMV_USE_ONNXRUNTIME=1)
  target_link_libraries(rm_vision PUBLIC OnnxRuntime::OnnxRuntime)
endif()

add_executable(rm_vision_app apps/rm_vision_app.cpp)
target_link_libraries(rm_vision_app PRIVATE rm_vision)

install(TARGETS rm_vision rm_vision_app)
install(DIRECTORY config/ DESTINATION config)

if(RMV_BUILD_TESTS)
  enable_testing()
  add_executable(rm_vision_algorithms_test tests/algorithms_test.cpp)
  target_link_libraries(rm_vision_algorithms_test PRIVATE rm_vision)
  add_test(NAME algorithms COMMAND rm_vision_algorithms_test)
endif()

# The machine has an older System32 onnxruntime.dll. Place the linked runtime
# beside each executable, which is also the portable Windows deployment layout.
if(RMV_ENABLE_ONNXRUNTIME AND WIN32)
  foreach(target rm_vision_app rm_vision_algorithms_test)
    if(TARGET ${target})
      add_custom_command(TARGET ${target} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
          $<TARGET_FILE:OnnxRuntime::OnnxRuntime> $<TARGET_FILE_DIR:${target}>)
    endif()
  endforeach()
endif()
