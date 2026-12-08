#!/usr/bin/env bash
# Cross-compile qnn_clip_probe for Android arm64 (e.g. Snapdragon 8 Gen 3 phones).
#
#   ANDROID_NDK_ROOT=~/Android/ndk/27.x QAIRT_SDK_ROOT=~/qairt/2.38.x ./build_android.sh
#
# NOTE: this script has NOT been executed in the environment that produced the results in
# README.md (no NDK there). The C++ source is plain POSIX (dlopen/mmap) so it should build
# unchanged with the NDK, but treat the Android build as untested.
set -euo pipefail
cd "$(dirname "$0")"
: "${ANDROID_NDK_ROOT:?set ANDROID_NDK_ROOT}"
: "${QAIRT_SDK_ROOT:?set QAIRT_SDK_ROOT}"
API="${ANDROID_API:-31}"
CXX="$ANDROID_NDK_ROOT/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android${API}-clang++"
mkdir -p build/android
"$CXX" -std=c++17 -O2 -Wall -I"$QAIRT_SDK_ROOT/include/QNN" \
  src/qnn_clip_probe.cpp -o build/android/qnn_clip_probe -ldl
echo "built build/android/qnn_clip_probe"
