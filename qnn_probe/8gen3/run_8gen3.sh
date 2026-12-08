#!/bin/sh
# Wrapper for the Snapdragon 8 Gen 3 test device. Edit paths for your layout.
D=$(cd "$(dirname "$0")" && pwd)
export UNIFYCLIP_MODELS=${UNIFYCLIP_MODELS:-/data/local/tmp/unifyclip}
export QNN_LIB_DIR=${QNN_LIB_DIR:-/data/local/tmp/yolo26/q252/lib}
export QNN_SKEL_DIR=${QNN_SKEL_DIR:-/data/local/tmp/yolo26/q252/skel}
export PYTHONPATH=${PYTHONPATH:-/data/local/tmp/vlproxy/pylibs}
exec python3 "$D/unifyclip_8gen3.py" "$@"
