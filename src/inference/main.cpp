#include "yolo_detector.h"
#include "tracker.h"
#include <opencv2/opencv.hpp>
#include <iostream>

int main() {
    auto providers = Ort::GetAvailableProviders();
    std::cout << "Execution providers disponibles:\n";
    for (const auto& p : providers) std::cout << "  - " << p << "\n";

    YoloDetector detector("../drone_model.onnx", 8);
    Tracker tracker;

    std::string pipeline =
    "udpsrc port=5000 "
    "caps=\"application/x-rtp, media=video, "
    "clock-rate=90000, encoding-name=H264, payload=96\" ! "
    "rtph264depay ! h264parse ! avdec_h264 ! "
    "videoconvert ! video/x-raw,format=BGR ! "
    "appsink drop=true max-buffers=1 sync=false";

cv::VideoCapture cap(pipeline, cv::CAP_GSTREAMER);
    if (!cap.isOpened()) {
        std::cerr << "No se pudo abrir el RTSP\n";
        return -1;
    }

    cv::Mat frame;
    auto t0 = std::chrono::steady_clock::now();
    int frames = 0;

    while (cap.read(frame)) {
        if (frame.empty()) continue;

        // hacemos inferencia sobre el frame
        auto dets = detector.detect(frame);

        // actualizamos el tracker
        tracker.update(dets, frame);

        // pintamos las bbox
        for (const auto& t : tracker.tracks()) {
            if (!t.confirmed) continue;
            cv::rectangle(frame, t.bbox, cv::Scalar(0,255,0), 2);
            cv::putText(frame, "ID " + std::to_string(t.id),
                        {t.bbox.x, t.bbox.y - 8},
                        cv::FONT_HERSHEY_SIMPLEX, 0.6, {0,255,0}, 2);
        }

        // calculamos fps
        frames++;
        auto now = std::chrono::steady_clock::now();
        double sec = std::chrono::duration<double>(now - t0).count();
        if (sec > 1.0) {
            std::cout << "FPS: " << frames / sec << "  tracks activos: "
                      << tracker.tracks().size() << "\n";
            t0 = now; 
            frames = 0;
        }

        cv::imshow("Drone Inference", frame);
        if (cv::waitKey(1) == 'q') break;
    }
    return 0;
}