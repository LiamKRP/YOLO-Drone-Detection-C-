#include "tracker.h"
#include <algorithm>

Tracker::Tracker(float iou_threshold, float reid_threshold,
                 int max_age, int n_init)
    : iou_threshold_(iou_threshold),
      reid_threshold_(reid_threshold),
      max_age_(max_age),
      n_init_(n_init)
{}

float Tracker::iou(const cv::Rect& a, const cv::Rect& b) {
    int x1 = std::max(a.x, b.x);
    int y1 = std::max(a.y, b.y);
    int x2 = std::min(a.x + a.width,  b.x + b.width);
    int y2 = std::min(a.y + a.height, b.y + b.height);
    int inter = std::max(0, x2 - x1) * std::max(0, y2 - y1);
    int uni   = a.area() + b.area() - inter;
    return uni > 0 ? (float)inter / uni : 0.f;
}

// calcular la apariencia (HSV -> solo h y s)
cv::Mat Tracker::compute_appearance(const cv::Mat& frame, const cv::Rect& bbox) const {
    cv::Rect safe = bbox & cv::Rect(0, 0, frame.cols, frame.rows);
    if (safe.area() <= 0) return cv::Mat();

    cv::Mat hsv;
    cv::cvtColor(frame(safe), hsv, cv::COLOR_BGR2HSV);

    int   h_bins = 30, s_bins = 32;
    int   hist_size[] = {h_bins, s_bins};
    float h_range[]   = {0.f, 180.f};
    float s_range[]   = {0.f, 256.f};
    const float* ranges[] = {h_range, s_range};
    int   channels[]  = {0, 1};

    cv::Mat hist;
    cv::calcHist(&hsv, 1, channels, cv::Mat(), hist,
                 2, hist_size, ranges);
    cv::normalize(hist, hist, 0, 1, cv::NORM_MINMAX);
    return hist;
}

// actualizamos los tracks con las detecciones nuevas
void Tracker::update(const std::vector<Detection>& dets, const cv::Mat& frame) {
    // calculamos la posicion nueva en base a la velocidad
    for (auto& t : active_) {
        t.bbox.x += (int)t.velocity.x;
        t.bbox.y += (int)t.velocity.y;
        t.time_since_update++;
    }

    // variables para controlar que tracks y predicciones ya hemos emparejado
    std::vector<bool> det_matched(dets.size(), false);
    std::vector<bool> track_matched(active_.size(), false);

    // objeto Pair para guardar los emparejamientos
    struct Pair { int t; int d; float iou_val; };
    std::vector<Pair> pairs;

    // recorremos los tracks y las detecciones y emparejamos si tienen misma clase y iou mayor que el threshold
    for (size_t ti = 0; ti < active_.size(); ++ti) {
        for (size_t di = 0; di < dets.size(); ++di) {
            if (active_[ti].class_id == dets[di].class_id) {
                float v = iou(active_[ti].bbox, dets[di].bbox);
                if (v >= iou_threshold_) {
                    pairs.push_back({(int)ti, (int)di, v});
                }
            }
        }
    }
    // ordenamos los emparejamientos por iou
    std::sort(pairs.begin(), pairs.end(),
              [](const Pair& a, const Pair& b){ return a.iou_val > b.iou_val; });

    // asignación greedy. 
    for (const auto& p : pairs) {
        if (track_matched[p.t] || det_matched[p.d]) continue;   // si alguno ya esta emparejado los ignoramos

        Track& t = active_[p.t];
        const Detection& d = dets[p.d];

        // calculamos la velocidad
        cv::Point2f c_old(t.bbox.x + t.bbox.width  * 0.5f,
                          t.bbox.y + t.bbox.height * 0.5f);
        cv::Point2f c_new(d.bbox.x + d.bbox.width  * 0.5f,
                          d.bbox.y + d.bbox.height * 0.5f);
        t.velocity = c_new - c_old;

        // actualizamos el track con la información nueva (bbox nuevo, velocidad, etc)
        t.bbox = d.bbox;
        t.appearance = compute_appearance(frame, d.bbox);
        t.hits++;
        t.time_since_update = 0;
        if (t.hits >= n_init_) t.confirmed = true;

        // establecemos como emparejados
        track_matched[p.t] = true;
        det_matched[p.d]   = true;
    }

    // para los tracks que no han sido emparejados aplicamos ReId (comparando apariencia)
    for (size_t di = 0; di < dets.size(); ++di) {
        if (det_matched[di]) continue;

        cv::Mat app = compute_appearance(frame, dets[di].bbox);  // declarar 'app'
        if (app.empty()) continue;

        int best = -1;
        float best_dist = reid_threshold_;
        for (size_t li = 0; li < lost_.size(); ++li) {
            if (lost_[li].class_id != dets[di].class_id) continue;
            if (lost_[li].appearance.empty()) continue;
            float dist = (float)cv::compareHist(app, lost_[li].appearance,
                                                cv::HISTCMP_BHATTACHARYYA);
            if (dist < best_dist) {
                best_dist = dist;
                best = (int)li;
            }
        }

        // si hemos encontrado por lo menos algun emparejamiento con apariencia mayor al threshold, lo asignamos al track
        if (best >= 0) {
            Track recovered = lost_[best];
            recovered.bbox = dets[di].bbox;
            recovered.appearance = app;
            recovered.time_since_update = 0;
            recovered.hits++;
            active_.push_back(recovered);
            lost_.erase(lost_.begin() + best);
            det_matched[di] = true;
        }
    }

    // para los tracks restantes que no han sido asignados, asignamos tracks nuevos
    for (size_t di = 0; di < dets.size(); ++di) {
        if (det_matched[di]) continue;
        Track t;
        t.id = next_id_++;
        t.bbox = dets[di].bbox;
        t.class_id = dets[di].class_id;
        t.appearance = compute_appearance(frame, dets[di].bbox);
        active_.push_back(t);
    }

    // los tracks que no han sido actualizados pasan a "perdidos"
    for (auto it = active_.begin(); it != active_.end();) {
        if (it->time_since_update > 1) {
            lost_.push_back(*it);
            it = active_.erase(it);
        } else {
            ++it;
        }
    }
    // limpia los tracks perdidos (tiempo sin verlos es mayor a la edad maxima)
    lost_.erase(std::remove_if(lost_.begin(), lost_.end(),
        [this](const Track& t){ return t.time_since_update > max_age_; }),
        lost_.end());
    for (auto& t : lost_) t.time_since_update++;
}