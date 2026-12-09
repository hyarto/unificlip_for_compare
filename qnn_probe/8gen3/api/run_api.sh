#!/bin/sh
# Start the UniFi CLIP HTTP API on the 8 Gen 3 device (foreground). See docs/API.md.
# Background:  nohup setsid ./run_api.sh > api.log 2>&1 &
D=$(cd "$(dirname "$0")" && pwd)
export UNIFYCLIP_MODELS=${UNIFYCLIP_MODELS:-/data/local/tmp/unifyclip}
export QNN_LIB_DIR=${QNN_LIB_DIR:-/data/local/tmp/yolo26/q252/lib}
export QNN_SKEL_DIR=${QNN_SKEL_DIR:-/data/local/tmp/yolo26/q252/skel}
export PYTHONPATH=${PYTHONPATH:-/data/local/tmp/vlproxy/pylibs}
export UNIFYCLIP_API_PORT=${UNIFYCLIP_API_PORT:-8080}
exec python3 -u "$D/server.py" "$@"
