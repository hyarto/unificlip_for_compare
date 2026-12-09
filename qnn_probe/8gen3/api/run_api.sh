#!/bin/sh
# Start the UniFi CLIP HTTP API on the 8 Gen 3 device (foreground). See API.md.
# Background:  nohup setsid ./run_api.sh > api.log 2>&1 < /dev/null &      (or use ../service.sh)
D=$(cd "$(dirname "$0")" && pwd)
export UNIFYCLIP_MODELS=${UNIFYCLIP_MODELS:-/data/local/tmp/unifyclip}
export QNN_LIB_DIR=${QNN_LIB_DIR:-/data/local/tmp/yolo26/q252/lib}
export QNN_SKEL_DIR=${QNN_SKEL_DIR:-/data/local/tmp/yolo26/q252/skel}
export PYTHONPATH=${PYTHONPATH:-/data/local/tmp/vlproxy/pylibs}
export UNIFYCLIP_API_HOST=${UNIFYCLIP_API_HOST:-0.0.0.0}
export UNIFYCLIP_API_PORT=${UNIFYCLIP_API_PORT:-8080}
# The resident engine dlopen()s libQnnHtp.so and the HTP stub inside this process, so these must be
# set BEFORE python starts.
export LD_LIBRARY_PATH="$QNN_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ADSP_LIBRARY_PATH="$QNN_SKEL_DIR;/usr/lib/rfsa/adsp;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp"
exec python3 -u "$D/server.py" "$@"
