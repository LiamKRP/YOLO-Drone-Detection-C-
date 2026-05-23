#pragma once
#include <opencv2/opencv.hpp>
#include <vector>
#include "yolo_detector.h"

struct Track {
    int id = 0;
    cv::Rect bbox;
    int class_id = 0;
    cv::Mat appearance;
    cv::Point2f velocity{0,0};
    int hits = 1;
    int time_since_update = 0;
    bool confirmed = false;
};

class Tracker {
public:
    Tracker(float iou_threshold = 0.3f,
            float reid_threshold = 0.5f,
            int max_age = 30,
            int n_init = 3);

    void update(const std::vector<Detection>& dets, const cv::Mat& frame);
    const std::vector<Track>& tracks() const {return active_;}

private:
    cv::Mat compute_appearance(const cv::Mat& frame, const cv::Rect& bbox) const;
    static float iou(const cv::Rect& a, const cv::Rect& b);

    std::vector<Track> active_;
    std::vector<Track> lost_;
    int next_id_ = 0;
    float iou_threshold_;
    float reid_threshold_;
    int max_age_;
    int n_init_;
};