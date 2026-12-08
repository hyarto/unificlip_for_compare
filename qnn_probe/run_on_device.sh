#!/usr/bin/env bash
# Push qnn_clip_probe + QAIRT runtime + the two context binaries to an Android phone over adb and
# run: (1) info, (2) text encoder, (3) vision encoder.
#
#   QAIRT_SDK_ROOT=~/qairt/2.38.x HTP_ARCH=75 \
#   MODELS=/path/to/dir/with/TextEncoder.bin+SmartDetect_encoder.bin \
#   ./run_on_device.sh
#
# HTP_ARCH: 75 = Snapdragon 8 Gen 3 (SM8650), 73 = 8 Gen 2 / QCS8550 (what the binaries target),
#           79 = 8 Elite, 69 = 8 Gen 1, ...
# Use a QAIRT SDK >= 2.38 (the SDK that built the binaries).
#
# The first lines of the output ([device] ... HTP arch enum=..., [validate] ...) tell you whether
# the V73-targeted binary is accepted by your SoC *before* the full load is attempted.
set -euo pipefail
cd "$(dirname "$0")"
: "${QAIRT_SDK_ROOT:?}"; : "${MODELS:?}"
A="${HTP_ARCH:-75}"
D=/data/local/tmp/qnn_clip
LIB="$QAIRT_SDK_ROOT/lib/aarch64-android"
SKEL="$QAIRT_SDK_ROOT/lib/hexagon-v${A}/unsigned"

adb shell "mkdir -p $D"
adb push build/android/qnn_clip_probe "$D/"
for f in libQnnHtp.so libQnnSystem.so libQnnHtpPrepare.so "libQnnHtpV${A}Stub.so"; do adb push "$LIB/$f" "$D/"; done
adb push "$SKEL/libQnnHtpV${A}Skel.so" "$D/"
adb push "$MODELS/TextEncoder.bin" "$MODELS/SmartDetect_encoder.bin" "$D/"
adb push scripts/ids_example.txt "$D/ids.txt"

ENVS="cd $D && export LD_LIBRARY_PATH=$D ADSP_LIBRARY_PATH='$D;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp'"
echo "===== info (metadata only) ====="
adb shell "$ENVS && ./qnn_clip_probe info ./TextEncoder.bin"
echo "===== text encoder ====="
adb shell "$ENVS && ./qnn_clip_probe run ./TextEncoder.bin --kind text --ids-file ids.txt --iters 10 --dump txt.f32" || true
echo "===== vision encoder ====="
adb shell "$ENVS && ./qnn_clip_probe run ./SmartDetect_encoder.bin --kind vision --iters 10 --dump img.f32" || true
