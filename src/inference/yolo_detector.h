#pragma once
#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>
#include <vector>
#include <string>

struct Detection {
    cv::Rect bbox;
    float confidence;
    int class_id;
};

class YoloDetector {
public:
    YoloDetector(const std::string& model_path, int num_classes,
                 float conf_threshold = 0.25f, float nms_threshold = 0.45f);

    std::vector<Detection> detect(const cv::Mat& frame);

private:
    Ort::Env env_;
    Ort::Session session_;
    Ort::MemoryInfo memory_info_;
    int num_classes_;
    float conf_threshold_;
    float nms_threshold_;
    static constexpr int INPUT_SIZE = 640;

    static std::string configure_execution_provider(Ort::SessionOptions& opts);

    std::vector<float> preprocess(const cv::Mat& frame, float& scale,
                                  int& pad_x, int& pad_y);
    std::vector<Detection> postprocess(float* output, int num_anchors,
                                       float scale, int pad_x, int pad_y,
                                       const cv::Size& orig_size);
};