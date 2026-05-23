cmake_minimum_required(VERSION 3.10)
project(YOLOVideoInferencePipeline CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# necesario tener instalado opencv con gstreamer
set(OpenCV_DIR "/opt/opencv-gst/lib/cmake/opencv4")
find_package(OpenCV REQUIRED)

find_package(OpenCV REQUIRED)

# onnx
set(ONNXRUNTIME_INCLUDE_DIRS "/opt/homebrew/include/onnxruntime")
find_library(ONNXRUNTIME_LIBS NAMES onnxruntime PATHS "/opt/homebrew/lib" REQUIRED)

add_executable(inference_app
    src/inference/main.cpp
    src/inference/yolo_detector.cpp
    src/inference/tracker.cpp
)

target_include_directories(inference_app PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    ${ONNXRUNTIME_INCLUDE_DIRS}
    src/inference   # para que main.cpp pueda hacer #include "yolo_detector.h"
)

target_link_libraries(inference_app PRIVATE
    ${OpenCV_LIBS}
    ${ONNXRUNTIME_LIBS}
)