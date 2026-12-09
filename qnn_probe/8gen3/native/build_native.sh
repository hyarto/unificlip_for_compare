#!/usr/bin/env bash
# Cross-compile libunifyclip_qnn.so for the device (aarch64 glibc, e.g. Debian: apt install g++-aarch64-linux-gnu).
#   QNN_INCLUDE=/path/with/QnnInterface.h ./build_native.sh
# Headers: QAIRT SDK include/QNN (or the verbatim copy in github.com/qualcomm/geniex-qairt-plugin/qnn-api/include).
set -euo pipefail
cd "$(dirname "$0")"
: "${QNN_INCLUDE:?set QNN_INCLUDE to the dir containing QnnInterface.h}"
CXX=${CXX:-aarch64-linux-gnu-g++}
$CXX -std=c++17 -O2 -Wall -fPIC -shared -I"$QNN_INCLUDE" unifyclip_qnn.cpp \
  -o libunifyclip_qnn.so -static-libstdc++ -static-libgcc -ldl -pthread -Wl,--no-undefined
echo "built $(pwd)/libunifyclip_qnn.so"
