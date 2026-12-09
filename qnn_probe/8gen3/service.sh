#!/bin/sh
# start | stop | restart | status | logs  for the resident UniFi CLIP API on the device.
D=$(cd "$(dirname "$0")" && pwd)
LOG=$D/api/api.log
PIDF=$D/api/api.pid
pids() { for p in /proc/[0-9]*; do
  c=$(tr '\0' ' ' < $p/cmdline 2>/dev/null); case "$c" in *unifyclip*server.py*|*8gen3/api/server.py*) echo ${p#/proc/};; esac; done; }
case "$1" in
  start)
    if [ -n "$(pids)" ]; then echo "already running: $(pids)"; exit 0; fi
    nohup setsid "$D/api/run_api.sh" > "$LOG" 2>&1 < /dev/null &
    echo $! > "$PIDF"
    for i in $(seq 60); do
      sleep 1
      if wget -q -O - http://127.0.0.1:${UNIFYCLIP_API_PORT:-8080}/health >/dev/null 2>&1; then echo "up after ${i}s"; exit 0; fi
    done
    echo "did not come up, see $LOG"; tail -20 "$LOG"; exit 1 ;;
  stop) p=$(pids); [ -n "$p" ] && kill $p && echo "stopped $p" || echo "not running" ;;
  restart) "$0" stop; sleep 2; "$0" start ;;
  status) p=$(pids); [ -n "$p" ] && echo "running pid(s) $p" || echo "not running" ;;
  logs) tail -${2:-50} "$LOG" ;;
  install)   # systemd: start on boot, restart on crash (recommended)
    "$0" stop >/dev/null 2>&1
    cp "$D/unifyclip-api.service" /etc/systemd/system/unifyclip-api.service &&
    systemctl daemon-reload && systemctl enable --now unifyclip-api.service && sleep 3 &&
    systemctl --no-pager status unifyclip-api.service | head -8 ;;
  uninstall) systemctl disable --now unifyclip-api.service; rm -f /etc/systemd/system/unifyclip-api.service; systemctl daemon-reload ;;
  *) echo "usage: $0 start|stop|restart|status|logs|install|uninstall"; exit 2 ;;
esac
