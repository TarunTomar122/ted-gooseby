#!/bin/zsh
# Put the dance controller and the dances/emotes on Ted. Nothing moves: the motors are loose after it.
#   tools/ted_add_dance.sh            copies tools/rl_forward.py + tools/dance.py, then runs tools/ted_add_styles.sh with
#                                     dance_happy dance_curious dance_bow dance_sad
#   tools/ted_add_dance.sh dance_bow  the same with only the styles named
# Refuses while Ted runs or holds himself up (the restart at the end lets go of every motor). Never touches his page or its
# server (no PAGE=1: Ted's twin.html has a get-up patch the local copy lacks). Old files are kept as *.before-<time>.
# Refuses, too, when Ted's rl_forward.py has a line this one lacks (this one may only add routes; FORCE=1 overrides after
# you have read the lines it prints).
set -e
cd "$(dirname $0)/.."; T=$(date +%Y%m%d-%H%M); H=ted@$(cat ~/.ssh/cm/ted_addr 2>/dev/null || echo ted.local)
S=(-o BatchMode=yes -o ConnectTimeout=8 -o HostKeyAlias=ted.local -o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm/ted -o ControlPersist=4h)
PY=${PY:-$PWD/train/.venv/bin/python}
STYLES=($@); (( $#STYLES )) || STYLES=(dance_happy dance_curious dance_bow dance_sad)
for d in $STYLES; do
  [ -f policies/$d/policy.npz -a -f policies/$d/info.json ] || { echo "policies/$d is not complete"; exit 1; }
done
# 1. here first: both files compile and every style in policies/ loads and takes one step with them
$PY -m py_compile tools/rl_forward.py tools/dance.py
(cd tools && $PY - <<'P') || { echo "A style does not load here with the new rl_forward.py, so nothing was sent."; exit 1; }
import numpy as np
from pathlib import Path
from rl_forward import load_policy as Policy
for f in sorted(Path("../policies").glob("*/policy.npz")):
    P = Policy(f)
    for _ in range(50): a = P.step(np.zeros(3), np.array([0, 0, -1.]), np.array([.08, 0, 0]), P.default, np.zeros(10))
    assert np.isfinite(a).all() and a.shape == (10,), f
print("every style loads here")
P
# 2. Ted answers, is idle and loose
ssh $S $H true || { echo "Ted does not answer. Is he switched on?"; exit 1; }
R=$(ssh $S $H 'systemctl show ted-live -p WorkingDirectory --value'); R=${R%/tools}; echo "Ted's program folder: $R"
ssh $S $H 'curl -s -m 5 localhost:8771/live' | python3 -c '
import json, sys
s = json.load(sys.stdin); r = s.get("run") or {}; held = [x["joint"] for x in s["joints"] if x.get("held")]
if r.get("on"): sys.exit("Ted is walking or busy. Press Stop first.")
if held: sys.exit("Ted is holding himself up (%s). Sit him down and press the loose button first." % ", ".join(held))'
# 3. ours must keep every line of his rl_forward.py (only added routes allowed), else we would throw away something only he has
TMP=$(mktemp -d); trap "rm -rf $TMP" EXIT
ssh $S $H "cat $R/tools/rl_forward.py 2>/dev/null || true" > $TMP/ted.py
python3 - $TMP/ted.py tools/rl_forward.py <<'C' || [ "$FORCE" = 1 ] || { echo "Nothing was sent. Bring the difference into tools/rl_forward.py first (or FORCE=1)."; exit 1; }
import difflib, sys
ted, ours = (open(f).read().splitlines() for f in sys.argv[1:3])
lost = [l for l in difflib.ndiff(ted, ours) if l.startswith("- ")]
if lost:
    print("Ted's rl_forward.py has lines this one lacks:"); print("\n".join(lost[:40])); sys.exit(1)
added = sum(l.startswith("+ ") for l in difflib.ndiff(ted, ours)); print(f"rl_forward.py: keeps all of Ted's lines, adds {added}")
C
# 4. back up and copy only the two files
ssh $S $H "for f in rl_forward.py dance.py; do [ -f $R/tools/\$f ] && cp -p $R/tools/\$f $R/tools/\$f.before-$T; done; true"
for f in rl_forward.py dance.py; do ssh $S $H "cat > $R/tools/$f" < tools/$f; done   # not scp: it cannot take an IPv6 address
echo "rl_forward.py and dance.py are on Ted (old ones kept as *.before-$T)"
# 5. the style itself, his load check and the restart: the usual script (never PAGE=1)
PAGE= tools/ted_add_styles.sh $STYLES || {
  ssh $S $H "if [ -f $R/tools/rl_forward.py.before-$T ]; then cp -p $R/tools/rl_forward.py.before-$T $R/tools/rl_forward.py; fi; if [ -f $R/tools/dance.py.before-$T ]; then cp -p $R/tools/dance.py.before-$T $R/tools/dance.py; else rm -f $R/tools/dance.py; fi"
  echo "Adding the style failed, so Ted's old rl_forward.py is back."; exit 1; }
