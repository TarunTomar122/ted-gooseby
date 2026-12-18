#!/bin/sh
# Start Ted's live 3D page: copy the server and page to the Pi, restart the server there, tunnel it to this
# computer and open http://localhost:8771/twin. The Pi keeps its own calibration file (never overwritten here).
#   sh tools/ted_live.sh            # real Ted (Pi at ted.local, servo board jumper on A)
#   sh tools/ted_live.sh mock       # pretend Ted on this computer, no robot needed
set -e
exec </dev/null          # ssh must not wait on this terminal
cd "$(dirname "$0")"
PY="${PY:-python3}"   # a Python with feetech-servo-sdk
pkill -f "ssh.*8771:localhost:8771" 2>/dev/null || true
pkill -f calib_server.py 2>/dev/null || true
if [ "$1" = "mock" ]; then
  TED_MOCK=1 "$PY" calib_server.py &
  sleep 2
else
  HOST="${TED_HOST:-ted@ted.local}"
  ssh "$HOST" 'mkdir -p ~/ted/tools/twin ~/ted/policies'
  scp -q servo_id.py calib_server.py calib_page.html bno085.py policy.py rl_forward.py "$HOST":~/ted/tools/
  scp -q twin/twin.html twin/model.json twin/mesh.bin "$HOST":~/ted/tools/twin/
  COPYFILE_DISABLE=1 tar -C ../policies -cf - $(cd ../policies && ls */policy.npz */info.json 2>/dev/null) | ssh "$HOST" 'tar -C ~/ted/policies -xf -'   # every walking style
  ssh "$HOST" 'pkill -f "[c]alib_server.py"; sleep 1; true'   # own ssh call: the pattern must not match its own shell
  ssh "$HOST" 'cd ~/ted/tools; export TED_CAL=$HOME/ted/calibration_zero.json
    setsid ~/venv/bin/python -u calib_server.py > ~/calib.log 2>&1 < /dev/null &
    sleep 4; tail -2 ~/calib.log'
  ssh -f -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -L 8771:localhost:8771 "$HOST" > /dev/null 2>&1
fi
open -a "Google Chrome" http://localhost:8771/twin 2>/dev/null || echo "Open http://localhost:8771/twin"
