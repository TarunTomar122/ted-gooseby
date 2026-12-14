#!/bin/sh
# Start Ted's live 3D page: copy the server and page to the Pi, restart the server there, tunnel it to this
# computer and open http://localhost:8771/twin. The Pi keeps its own calibration file (never overwritten here).
#   sh tools/ted_live.sh            # real Ted (Pi at ted.local, servo board jumper on A)
#   sh tools/ted_live.sh mock       # pretend Ted on this computer, no robot needed
set -e
cd "$(dirname "$0")"
PY="${PY:-python3}"   # a Python with feetech-servo-sdk
pkill -f "ssh.*8771:localhost:8771" 2>/dev/null || true
pkill -f calib_server.py 2>/dev/null || true
if [ "$1" = "mock" ]; then
  TED_MOCK=1 "$PY" calib_server.py &
  sleep 2
else
  HOST="${TED_HOST:-ted@ted.local}"
  ssh "$HOST" 'mkdir -p ~/ted/tools/twin'
  scp -q servo_id.py calib_server.py calib_page.html "$HOST":~/ted/tools/
  scp -q twin/twin.html twin/model.json twin/mesh.bin "$HOST":~/ted/tools/twin/
  ssh "$HOST" 'pkill -f calib_server.py; sleep 1; cd ~/ted/tools && TED_CAL=$HOME/ted/calibration_zero.json nohup ~/venv/bin/python calib_server.py > ~/calib.log 2>&1 < /dev/null & sleep 3; tail -2 ~/calib.log'
  ssh -f -N -o ExitOnForwardFailure=yes -L 8771:localhost:8771 "$HOST"
fi
open -a "Google Chrome" http://localhost:8771/twin 2>/dev/null || echo "Open http://localhost:8771/twin"
