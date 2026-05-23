#!/bin/bash
# scripts/start_rtp_stream.sh
# Emite data/videos/drone_sample.mp4 como flujo RTP/UDP sin servidor.

set -e

VIDEO_PATH="data/videos/drone_sample5.mp4"
HOST="127.0.0.1"
PORT="5000"

if [ ! -f "$VIDEO_PATH" ]; then
    echo "ERROR: no encuentro el vídeo en $VIDEO_PATH"
    exit 1
fi

echo "→ Emitiendo $VIDEO_PATH como RTP en $HOST:$PORT"
echo "  Recuerda el caps en el receptor:"
echo "    application/x-rtp, media=video, clock-rate=90000,"
echo "    encoding-name=H264, payload=96"
echo ""
echo "  (Ctrl+C para parar)"
echo ""

ffmpeg -re -stream_loop -1 -i "$VIDEO_PATH" \
       -an \
       -c:v libx264 -preset ultrafast -tune zerolatency \
       -pix_fmt yuv420p \
       -f rtp "rtp://$HOST:$PORT"