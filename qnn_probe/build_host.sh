#!/usr/bin/env bash
# Build qnn_clip_probe for the build host (x86_64 Linux) — used for `info` and for the HTP
# *simulator* backend shipped for x86 (libQnnHtp.so from the QAIRT SDK or the onnxruntime-qnn wheel).
#
#   QAIRT_SDK_ROOT=/path/to/qairt/2.38.x ./build_host.sh
#   (or) QNN_INCLUDE=/path/containing/QnnInterface.h ./build_host.sh
set -euo pipefail
cd "$(dirname "$0")"
INC="${QNN_INCLUDE:-${QAIRT_SDK_ROOT:?set QAIRT_SDK_ROOT or QNN_INCLUDE}/include/QNN}"
mkdir -p build
g++ -std=c++17 -O2 -Wall -I"$INC" src/qnn_clip_probe.cpp -o build/qnn_clip_probe -ldl
echo "built build/qnn_clip_probe"
