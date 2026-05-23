# Drone YOLO Inference Pipeline

Real-time C++ pipeline for object detection, multi-object tracking and re-identification on drone video streams. Built around a custom YOLOv8 model trained on the [AU-AIR aerial surveillance dataset](https://bozcani.github.io/auairdataset), with RTP/UDP streaming input, GStreamer-based ingestion and dynamic execution-provider selection (CUDA → CoreML → CPU) on top of ONNX Runtime.

![Demo](demo/drone_inference_demo.gif)

---

## Overview

This project simulates the full perception stack of an aerial platform: a drone emits video over RTP, a ground station receives it with near-real-time latency, runs YOLO detection on each frame, and tracks objects across time keeping stable IDs even through short occlusions.

Designed as a portfolio piece focused on the intersection of computer vision, real-time systems and edge inference. The full pipeline is written in C++, with Python only for dataset preparation utilities.

## Highlights

- **End-to-end real-time pipeline** — RTP/UDP ingest → GStreamer decode → YOLO inference → tracking + ReID → display, all in C++.
- **Custom-trained YOLO model** on the AU-AIR drone dataset (vehicles, pedestrians, bikes from aerial perspective).
- **Hardware-aware execution provider** — automatic selection of CUDA on NVIDIA, CoreML on Apple Silicon (Metal + Neural Engine), CPU as fallback. Same binary, multiple platforms.
- **Multi-object tracker** with motion prediction, IoU-based association and color-histogram re-identification to recover IDs after occlusion.
- **Low-latency streaming** via configured GStreamer pipeline (`drop=true max-buffers=1`) — newest frame always wins, no backlog.

---

## Architecture
┌──────────────┐     RTP/UDP      ┌────────────────────────────────────────┐
│ FFmpeg       │ ───────────────▶ │ GStreamer (udpsrc → rtph264depay →     │
│ (drone sim)  │   port 5000      │  avdec_h264 → BGR → appsink)           │
└──────────────┘                  └─────────────────┬──────────────────────┘
│ cv::Mat (BGR)
▼
┌────────────────────────────────────────┐
│ YoloDetector                           │
│  · letterbox 640×640                   │
│  · ONNX Runtime (CUDA / CoreML / CPU)  │
│  · NMS (cv::dnn)                       │
└─────────────────┬──────────────────────┘
│ vector<Detection>
▼
┌────────────────────────────────────────┐
│ Tracker                                │
│  · constant-velocity motion model      │
│  · greedy IoU association              │
│  · HSV histogram ReID (Bhattacharyya)  │
│  · tentative / confirmed / lost states │
└─────────────────┬──────────────────────┘
│ vector<Track>
▼
[render + display]

---

## Tech stack

| Layer | Tools |
|---|---|
| Inference | ONNX Runtime (CUDA / CoreML / CPU EPs) |
| Computer vision | OpenCV 4.13 (built from source with GStreamer support) |
| Streaming | FFmpeg, GStreamer, RTP over UDP |
| Training | Ultralytics YOLO (Python) |
| Build system | CMake 3.10+ |
| Language | C++17 (inference + tracking), Python (data utilities) |

---

## Performance

Measured on Apple M3 Pro, 1920×1080 input, YOLOv8n on AU-AIR (8 classes):

| Execution provider | Avg. inference / frame | End-to-end FPS |
|---|---|---|
| CPU                | ~80 ms                 | ~12 fps        |
| CoreML (ALL)       | ~22 ms                 | ~30 fps        |

> Reproduce by setting `YOLO_EP=CPU` or `YOLO_EP=CoreML` before launching the binary.

The CoreML execution provider compiles the model on first run (~10s warm-up) and caches the result, so subsequent runs are instant.

---

---

## Prerequisites

### macOS (Apple Silicon)

```bash
# Core dependencies
brew install cmake ffmpeg onnxruntime libffi pkg-config

# GStreamer with the H.264 decoder we need
brew install gstreamer gst-plugins-base gst-plugins-good \
             gst-plugins-bad gst-plugins-ugly gst-libav
```

OpenCV needs to be built **from source with GStreamer support** — the default Homebrew bottle does not include it. See [`docs/BUILDING_OPENCV.md`](docs/BUILDING_OPENCV.md) for the full build script (15–25 min on M3).

### Linux

```bash
sudo apt install -y cmake build-essential pkg-config \
                    libopencv-dev libgstreamer1.0-dev \
                    gstreamer1.0-plugins-{base,good,bad,ugly,libav} \
                    ffmpeg
# ONNX Runtime: download a release from
# https://github.com/microsoft/onnxruntime/releases
# and adjust ONNXRUNTIME_DIR in CMakeLists.txt
```

For NVIDIA hardware install `onnxruntime-gpu` instead so the CUDA EP becomes available.

---

## Build

```bash
git clone https://github.com/<your-user>/drone-yolo-inference.git
cd drone-yolo-inference
mkdir build && cd build
cmake ..
make -j$(sysctl -n hw.ncpu)   # use $(nproc) on Linux
```

Output binary: `build/inference_app`.

---

## Usage

### 1. Prepare a video from the AU-AIR dataset (optional)

AU-AIR stores sparse frames, not videos. The helper script reconstructs a real-time video by filling sampling gaps:

```bash
python src/utils/build_video.py \
    --input data/images/val \
    --output data/videos/drone_sample.mp4
```

### 2. Start the RTP simulator

In one terminal, this acts as the "drone" emitting video:

```bash
./src/utils/start_rtp_stream.sh
```

The stream is published on `udp://127.0.0.1:5000`.

### 3. Run the inference pipeline

In another terminal:

```bash
./build/inference_app
```

The window shows live detections with stable track IDs. Boxes only appear once a track has been confirmed (3 hits by default) to suppress flickering false positives.

---
