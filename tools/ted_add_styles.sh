#!/bin/zsh
# Put new walking styles (and the controller they need) on Ted, then restart his page. Nothing moves: the motors are loose after it.
#   tools/ted_add_styles.sh STYLE [STYLE ...]        names of folders in policies/ (PAGE=1 in front: his page and its server too)
# Refuses while Ted runs or holds himself up, because the restart lets go of every motor. Old files are kept as *.before-<time>.
set -e
cd "$(dirname $0)/.."; T=$(date +%Y%m%d-%H%M); H=ted@$(cat ~/.ssh/cm/ted_addr 2>/dev/null || echo ted.local)
S=(-o BatchMode=yes -o ConnectTimeout=8 -o HostKeyAlias=ted.local -o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm/ted -o ControlPersist=4h)
[ $# -gt 0 ] || { echo "Which styles? For example: tools/ted_add_styles.sh r9_steady"; exit 1; }
for p in $@; do [ -f policies/$p/policy.npz -a -f policies/$p/info.json ] || { echo "policies/$p is not complete"; exit 1; }; done
ssh $S $H true || { echo "Ted does not answer. Is he switched on?"; exit 1; }
R=$(ssh $S $H 'systemctl show ted-live -p WorkingDirectory --value'); R=${R%/tools}; echo "Ted's program folder: $R"
ssh $S $H 'curl -s -m 5 localhost:8771/live' | python3 -c '
import json, sys
s = json.load(sys.stdin); r = s.get("run") or {}; held = [x["joint"] for x in s["joints"] if x.get("held")]
if r.get("on"): sys.exit("Ted is walking or busy. Press Stop first.")
if held: sys.exit("Ted is holding himself up (%s). Sit him down and press the loose button first." % ", ".join(held))'
ssh $S $H "cp -p $R/tools/policy.py $R/tools/policy.py.before-$T; for p in $*; do [ -d $R/policies/\$p ] && cp -rp $R/policies/\$p ~/ted/\$p.before-$T; mkdir -p $R/policies/\$p; done; true"
ssh $S $H "cat > $R/tools/policy.py" < tools/policy.py          # not scp: it cannot take an IPv6 address
for p in $@; do for f in policy.npz info.json; do ssh $S $H "cat > $R/policies/$p/$f" < policies/$p/$f; done; done
# PAGE=1: also his page and its server (both steering limits live there)
if [ "$PAGE" = 1 ]; then python3 -m py_compile tools/calib_server.py tools/rl_forward.py
  ssh $S $H "if [ -f $R/tools/rl_forward.py ]; then cp -p $R/tools/rl_forward.py $R/tools/rl_forward.py.before-$T; fi; cat > $R/tools/rl_forward.py" < tools/rl_forward.py
  for f in calib_server.py twin/twin.html; do ssh $S $H "cp -p $R/tools/$f $R/tools/$f.before-$T; cat > $R/tools/$f" < tools/$f; done; fi
# every style must load and take one step in his own Python before the page may use it
ssh $S $H "cd $R/tools && ~/venv/bin/python - $*" <<'P' || { ssh $S $H "cp -p $R/tools/policy.py.before-$T $R/tools/policy.py"; echo "A style did not load, so the old controller is back."; exit 1; }
import sys, time
import numpy as np
from pathlib import Path
if Path("rl_forward.py").exists():
    from rl_forward import load_policy as Policy
else:
    from policy import Policy
for f in sorted(Path("../policies").glob("*/policy.npz")):
    P = Policy(f); t = time.perf_counter()
    for _ in range(50): a = P.step(np.zeros(3), np.array([0, 0, -1.]), np.array([.08, 0, 0]), P.default, np.zeros(10))
    assert np.isfinite(a).all() and a.shape == (10,), f
    if f.parent.name in sys.argv[1:]: print(f"{f.parent.name}: loads, {1000 * (time.perf_counter() - t) / 50:.1f} ms a step")
P
# look once more right before the restart: someone may have pressed Balance meanwhile
ssh $S $H 'curl -s -m 5 localhost:8771/live' | python3 -c '
import json, sys
s = json.load(sys.stdin); sys.exit("Ted started to hold himself up meanwhile, so his page was not restarted. The new files count after the next restart." if (s.get("run") or {}).get("on") or any(x.get("held") for x in s["joints"]) else 0)'
ssh $S $H 'sudo -n systemctl restart ted-live'; sleep 12
ssh $S $H 'systemctl is-active ted-live; curl -s -m 5 localhost:8771/policies' | python3 -c '
import json, sys
print("service", sys.stdin.readline().strip()); [print("  ", p["title"]) for p in json.loads(sys.stdin.read())]' || echo "The page is still starting; look at http://localhost:8771/twin in a minute."
