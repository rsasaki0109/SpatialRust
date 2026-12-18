#!/usr/bin/env bash
# Rebuilds the EasyImageProcessing promo video (1080x1920, about 50 s, no audio).
#
# Usage: scripts/promo/make_promo.sh [output.mp4]
#
# Needs: Rust with the wasm32-unknown-unknown target, wasm-bindgen-cli matching
# the workspace's wasm-bindgen version, ffmpeg, python3, node and Playwright
# with Chromium. Everything is built and recorded under target/promo; the
# camera clip is downloaded once and kept there.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORK="$ROOT/target/promo"
OUT="$(realpath -m "${1:-$WORK/promo.mp4}")"
PORT="${PROMO_PORT:-8765}"
# Fake camera footage: TUM RGB-D freiburg1_xyz (Sturm et al., IROS 2012),
# CC BY 4.0. The stage page credits it on screen.
CLIP_URL="https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz-rgb.avi"

mkdir -p "$WORK/src"
cd "$ROOT"

echo "== build the image playground wasm"
cargo build -p spatialrust-web --release --target wasm32-unknown-unknown \
  --features wasm,image-playground --locked
rm -rf "$WORK/site"
mkdir -p "$WORK/site"
cp -r docs/site/. "$WORK/site/"
wasm-bindgen --target web --out-dir "$WORK/site/image/pkg" \
  target/wasm32-unknown-unknown/release/spatialrust_web.wasm
mkdir -p "$WORK/site/promo"
cp scripts/promo/stage.html scripts/promo/qr.png "$WORK/site/promo/"

echo "== prepare the fake camera clip"
if [ ! -s "$WORK/src/camera.y4m" ]; then
  [ -s "$WORK/src/clip.avi" ] || curl -fsSL --retry 3 -o "$WORK/src/clip.avi" "$CLIP_URL"
  ffmpeg -v error -y -i "$WORK/src/clip.avi" -t 24 -pix_fmt yuv420p "$WORK/src/camera.y4m"
fi

echo "== record"
python3 -m http.server "$PORT" --bind 127.0.0.1 --directory "$WORK/site" >/dev/null 2>&1 &
SERVER=$!
trap 'kill "$SERVER" 2>/dev/null || true' EXIT
for _ in $(seq 50); do
  curl -fs -o /dev/null "http://127.0.0.1:$PORT/promo/stage.html" && break
  sleep 0.1
done
node scripts/promo/record.mjs "$WORK/frames" "$WORK/src/camera.y4m" \
  "http://localhost:$PORT/promo/stage.html"

echo "== encode"
ffmpeg -v error -y -f concat -safe 0 -i "$WORK/frames/list.txt" \
  -vf "scale=1080:1920:flags=lanczos,fps=30,format=yuv420p" \
  -c:v libx264 -preset slow -crf 21 -movflags +faststart "$OUT"
echo "wrote $OUT"
