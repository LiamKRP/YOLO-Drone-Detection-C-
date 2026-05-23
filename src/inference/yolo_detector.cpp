#include "yolo_detector.h"
#include <opencv2/dnn.hpp>
#include <algorithm>
#include <iostream>
#include <unordered_map>

// configurar el backend para inferencia (cuda, mps, o cpu)
std::string YoloDetector::configure_execution_provider(Ort::SessionOptions& opts) {
    auto available = Ort::GetAvailableProviders();

    auto has = [&](const std::string& name) {
        return std::find(available.begin(), available.end(), name) != available.end();
    };

    std::cout << "[YoloDetector] Execution providers compilados en ONNX Runtime:\n";
    for (const auto& p : available) {
        std::cout << "    - " << p << "\n";
    }

    // backend CUDA
    if (has("CUDAExecutionProvider")) {
        try {
            std::unordered_map<std::string, std::string> cuda_options = {
                {"device_id", "0"}
            };
            opts.AppendExecutionProvider("CUDA", cuda_options);
            return "CUDA";
        } catch (const Ort::Exception& e) {
            std::cerr << "[YoloDetector] CUDA disponible pero no se pudo activar: "
                      << e.what() << "\n";
        }
    }

    // backend coreml (mps para mac)
    if (has("CoreMLExecutionProvider")) {
        try {
            std::unordered_map<std::string, std::string> coreml_options = {
                {"ModelFormat",              "MLProgram"},
                {"MLComputeUnits",           "ALL"},
                {"RequireStaticInputShapes", "0"},
                {"EnableOnSubgraphs",        "0"}
            };
            opts.AppendExecutionProvider("CoreML", coreml_options);
            return "CoreML";
        } catch (const Ort::Exception& e) {
            std::cerr << "[YoloDetector] CoreML disponible pero no se pudo activar: "
                      << e.what() << "\n";
        }
    }

    // backend cpu (fallback)
    return "CPU";
}


YoloDetector::YoloDetector(const std::string& model_path, int num_classes,
                           float conf_threshold, float nms_threshold)
    : env_(ORT_LOGGING_LEVEL_WARNING, "YoloDetector"),
      session_(nullptr),
      memory_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)),
      num_classes_(num_classes),
      conf_threshold_(conf_threshold),
      nms_threshold_(nms_threshold)
{
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(4);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    std::string selected_ep = configure_execution_provider(opts);
    std::cout << "[YoloDetector] EP activo: " << selected_ep << "\n";

    session_ = Ort::Session(env_, model_path.c_str(), opts);
}

// preprocesado (letterbox a 640x640 + BGR→RGB + HWC→CHW + normalización)
std::vector<float> YoloDetector::preprocess(const cv::Mat& frame, float& scale,
                                            int& pad_x, int& pad_y)
{
    int w = frame.cols, h = frame.rows;
    scale = std::min(INPUT_SIZE / (float)w, INPUT_SIZE / (float)h);
    int new_w = int(w * scale);
    int new_h = int(h * scale);
    pad_x = (INPUT_SIZE - new_w) / 2;
    pad_y = (INPUT_SIZE - new_h) / 2;

    cv::Mat resized;
    cv::Mat padded(INPUT_SIZE, INPUT_SIZE, CV_8UC3, cv::Scalar(114, 114, 114));
    cv::resize(frame, resized, cv::Size(new_w, new_h));
    resized.copyTo(padded(cv::Rect(pad_x, pad_y, new_w, new_h)));
    cv::cvtColor(padded, padded, cv::COLOR_BGR2RGB);

    std::vector<float> tensor(3 * INPUT_SIZE * INPUT_SIZE);
    int plane = INPUT_SIZE * INPUT_SIZE;
    uint8_t* p = padded.data;
    for (int i = 0; i < plane; ++i) {
        tensor[i]               = p[i * 3 + 0] / 255.0f;
        tensor[i + plane]       = p[i * 3 + 1] / 255.0f;
        tensor[i + 2 * plane]   = p[i * 3 + 2] / 255.0f;
    }
    return tensor;
}

// postprocesado (parsea el tensor [1, 4+nc, num_anchors] y aplica NMS)
std::vector<Detection> YoloDetector::postprocess(float* output, int num_anchors,
                                                 float scale, int pad_x, int pad_y,
                                                 const cv::Size& orig_size)
{
    std::vector<cv::Rect> boxes;
    std::vector<float>    scores;
    std::vector<int>      class_ids;

    for (int i = 0; i < num_anchors; ++i) {
        float best_score = 0.f;
        int   best_cls   = -1;
        for (int c = 0; c < num_classes_; ++c) {
            float s = output[(4 + c) * num_anchors + i];
            if (s > best_score) {
                best_score = s;
                best_cls   = c;
            }
        }
        if (best_score < conf_threshold_) continue;

        float cx = output[0 * num_anchors + i];
        float cy = output[1 * num_anchors + i];
        float w  = output[2 * num_anchors + i];
        float h  = output[3 * num_anchors + i];

        float x1 = (cx - w / 2 - pad_x) / scale;
        float y1 = (cy - h / 2 - pad_y) / scale;
        float bw = w / scale;
        float bh = h / scale;

        x1 = std::max(0.f, std::min(x1, (float)orig_size.width  - 1));
        y1 = std::max(0.f, std::min(y1, (float)orig_size.height - 1));
        bw = std::min(bw, (float)orig_size.width  - x1);
        bh = std::min(bh, (float)orig_size.height - y1);

        boxes.emplace_back((int)x1, (int)y1, (int)bw, (int)bh);
        scores.push_back(best_score);
        class_ids.push_back(best_cls);
    }

    std::vector<int> keep;
    cv::dnn::NMSBoxes(boxes, scores, conf_threshold_, nms_threshold_, keep);

    std::vector<Detection> result;
    result.reserve(keep.size());
    for (int idx : keep) {
        result.push_back({boxes[idx], scores[idx], class_ids[idx]});
    }
    return result;
}

// inferencia sobre un frame
std::vector<Detection> YoloDetector::detect(const cv::Mat& frame) {
    float scale;
    int   pad_x, pad_y;
    auto input = preprocess(frame, scale, pad_x, pad_y);

    std::vector<int64_t> shape = {1, 3, INPUT_SIZE, INPUT_SIZE};
    Ort::Value tensor = Ort::Value::CreateTensor<float>(
        memory_info_, input.data(), input.size(), shape.data(), shape.size()
    );

    const char* in_names[]  = {"images"};
    const char* out_names[] = {"output0"};
    auto outputs = session_.Run(Ort::RunOptions{nullptr},
                                in_names, &tensor, 1,
                                out_names, 1);

    auto& out       = outputs.front();
    auto  info      = out.GetTensorTypeAndShapeInfo();
    auto  out_shape = info.GetShape();
    int   num_anchors = (int)out_shape[2];
    float* data       = out.GetTensorMutableData<float>();

    return postprocess(data, num_anchors, scale, pad_x, pad_y, frame.size());
}