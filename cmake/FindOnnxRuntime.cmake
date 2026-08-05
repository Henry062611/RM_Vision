# Locates a prebuilt ONNX Runtime package on Windows or Linux.
find_path(OnnxRuntime_INCLUDE_DIR
  NAMES onnxruntime_cxx_api.h
  HINTS ${ONNXRUNTIME_ROOT}
  PATH_SUFFIXES include include/onnxruntime/core/session)

find_library(OnnxRuntime_LIBRARY
  NAMES onnxruntime libonnxruntime
  HINTS ${ONNXRUNTIME_ROOT}
  PATH_SUFFIXES lib lib64)

if(WIN32)
  find_file(OnnxRuntime_DLL
    NAMES onnxruntime.dll
    HINTS ${ONNXRUNTIME_ROOT}
    PATH_SUFFIXES lib bin)
endif()

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(OnnxRuntime REQUIRED_VARS OnnxRuntime_INCLUDE_DIR OnnxRuntime_LIBRARY)

if(OnnxRuntime_FOUND AND NOT TARGET OnnxRuntime::OnnxRuntime)
  if(WIN32)
    if(NOT OnnxRuntime_DLL)
      message(FATAL_ERROR "Found ONNX Runtime import library but not onnxruntime.dll under ${ONNXRUNTIME_ROOT}")
    endif()
    add_library(OnnxRuntime::OnnxRuntime SHARED IMPORTED)
    set_target_properties(OnnxRuntime::OnnxRuntime PROPERTIES
      IMPORTED_IMPLIB "${OnnxRuntime_LIBRARY}"
      IMPORTED_LOCATION "${OnnxRuntime_DLL}"
      INTERFACE_INCLUDE_DIRECTORIES "${OnnxRuntime_INCLUDE_DIR}")
  else()
    add_library(OnnxRuntime::OnnxRuntime UNKNOWN IMPORTED)
    set_target_properties(OnnxRuntime::OnnxRuntime PROPERTIES
      IMPORTED_LOCATION "${OnnxRuntime_LIBRARY}"
      INTERFACE_INCLUDE_DIRECTORIES "${OnnxRuntime_INCLUDE_DIR}")
  endif()
endif()
